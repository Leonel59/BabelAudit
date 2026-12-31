"""Deterministic static import and install-command extractor for BabelAudit.

Uses Python 3.10+ standard library only. Never executes extracted code.
Supports:
  - Python AST (`import`, `from ... import`) with safe regex fallback
  - JS/TS (`import ... from`, `export ... from`, `require()`, dynamic `import()`)
  - Shell install commands (`pip/pip3 install`, `npm i/install`, `pnpm/yarn add`)

Filters standard library modules, Node.js builtins, relative/URL imports,
and rejects malformed or unsafe package identifiers.
"""

from __future__ import annotations

import ast
import re
import sys
from dataclasses import dataclass, field
from typing import Iterable

# Python stdlib (Python 3.10+)
PYTHON_STDLIB: frozenset[str] = frozenset(sys.stdlib_module_names) | frozenset(
    {"__future__", "builtins", "__main__"}
)

# Common import-name -> canonical PyPI distribution name aliases
# Prevents false-positive HTTP 404 reports on legitimate popular packages.
PYTHON_IMPORT_ALIASES: dict[str, str] = {
    "bs4": "beautifulsoup4",
    "cv2": "opencv-python",
    "dateutil": "python-dateutil",
    "dotenv": "python-dotenv",
    "fitz": "pymupdf",
    "jose": "python-jose",
    "jwt": "pyjwt",
    "pil": "pillow",
    "sklearn": "scikit-learn",
    "yaml": "pyyaml",
}

# Core Node.js built-in modules (bare names without node: prefix)
NODE_BUILTINS: frozenset[str] = frozenset(
    {
        "assert",
        "async_hooks",
        "buffer",
        "child_process",
        "cluster",
        "console",
        "constants",
        "crypto",
        "dgram",
        "diagnostics_channel",
        "dns",
        "domain",
        "events",
        "fs",
        "http",
        "http2",
        "https",
        "inspector",
        "module",
        "net",
        "os",
        "path",
        "perf_hooks",
        "process",
        "punycode",
        "querystring",
        "readline",
        "repl",
        "stream",
        "string_decoder",
        "sys",
        "test",
        "timers",
        "tls",
        "trace_events",
        "tty",
        "url",
        "util",
        "v8",
        "vm",
        "wasi",
        "worker_threads",
        "zlib",
    }
)

# Strict safe package identifier patterns (PEP 508 / npm registry rules)
PYPI_NAME_RE = re.compile(r"^[A-Za-z0-9](?:[A-Za-z0-9._-]{0,126}[A-Za-z0-9])?$")
NPM_NAME_RE = re.compile(
    r"^(?:@[a-z0-9][a-z0-9._-]{0,100}/)?[a-z0-9][a-z0-9._-]{0,213}$"
)

# Markdown fenced code block extractor
FENCE_RE = re.compile(r"```([A-Za-z0-9_+-]*)\s*\r?\n(.*?)```", re.DOTALL)

# Python regex fallback (only used when ast.parse fails on partial snippets)
PY_IMPORT_LINE_RE = re.compile(
    r"^[ \t]*(?:from[ \t]+([A-Za-z_][A-Za-z0-9_.]*)[ \t]+import\b|import[ \t]+([A-Za-z_][A-Za-z0-9_., \t]*))",
    re.MULTILINE,
)

# JS/TS comment stripping (best effort, non-executing)
JS_BLOCK_COMMENT_RE = re.compile(r"/\*.*?\*/", re.DOTALL)
JS_LINE_COMMENT_RE = re.compile(r"(^|[^\:])//[^\r\n]*", re.MULTILINE)

# JS/TS module specifiers
JS_IMPORT_FROM_RE = re.compile(
    r"""\b(?:import|export)\s+(?:type\s+)?(?:[\s\S]*?\s+from\s+)?['"]([^'"]+)['"]"""
)
JS_REQUIRE_RE = re.compile(r"""\brequire\s*\(\s*['"]([^'"]+)['"]\s*\)""")
JS_DYNAMIC_IMPORT_RE = re.compile(r"""\bimport\s*\(\s*['"]([^'"]+)['"]\s*\)""")

# Shell install command extractors
PIP_CMD_RE = re.compile(
    r"(?:^|[;&|`]\s*|\s)(?:python3?\s+-m\s+)?pip3?\s+install\s+([^\r\n;&|`]+)",
    re.IGNORECASE,
)
NPM_CMD_RE = re.compile(
    r"(?:^|[;&|`]\s*|\s)(?:npm\s+(?:install|i)|pnpm\s+add|yarn\s+add)\s+([^\r\n;&|`]+)",
    re.IGNORECASE,
)

INLINE_CODE_RE = re.compile(r"`([^`\r\n]+)`")
PROSE_STOP_WORDS = frozenset({"or", "and", "then", "y", "o", "luego", "para", "for", "to", "in", "en"})

PYTHON_LANG_TAGS = {"py", "python", "python3"}
JS_LANG_TAGS = {"js", "javascript", "ts", "typescript", "mjs", "cjs", "jsx", "tsx", "node"}
SHELL_LANG_TAGS = {"bash", "sh", "shell", "zsh", "console", "powershell", "ps1", "cmd"}


@dataclass(frozen=True)
class ExtractedPackage:
    """Normalized third-party package reference extracted from LLM output."""

    ecosystem: str  # "python" | "node"
    canonical_name: str
    raw_names: tuple[str, ...]
    sources: tuple[str, ...]


def normalize_pypi_name(raw: str) -> str | None:
    """Normalize a Python import/install token to a safe PEP 503 PyPI package name."""
    token = raw.strip()
    if not token:
        return None
    # Reject paths, URLs, or VCS refs
    if any(ch in token for ch in ("/", "\\", ":", "@", ";", "&", "|", "$", "`")):
        return None
    # Strip extras and version specifiers: pydantic[email]>=2.0 -> pydantic
    token = re.split(r"[\[<>=!~;\s]", token, maxsplit=1)[0].strip()
    if not token or token.startswith("."):
        return None
    lower = token.lower()
    if lower in PYTHON_STDLIB or token in PYTHON_STDLIB:
        return None
    aliased = PYTHON_IMPORT_ALIASES.get(lower, lower)
    canonical = re.sub(r"[-_.]+", "-", aliased).strip("-")
    if not canonical or len(canonical) > 128 or not PYPI_NAME_RE.match(canonical):
        return None
    if canonical in PYTHON_STDLIB:
        return None
    return canonical


def normalize_npm_name(raw: str) -> str | None:
    """Normalize a JS/TS specifier or npm install token to a safe package name."""
    token = raw.strip()
    if not token:
        return None
    # Reject relative paths, absolute paths, protocols, and URLs
    if token.startswith((".", "/", "\\", "node:", "file:", "http:", "https:", "data:", "git+")):
        return None
    if any(ch in token for ch in ("\\", ";", "&", "|", "$", "`", " ", ":")):
        return None

    # Strip npm version suffix while preserving leading scope '@'
    if token.startswith("@"):
        parts = token.split("/")
        if len(parts) < 2 or not parts[1]:
            return None
        scope = parts[0]
        pkg_part = parts[1].split("@", 1)[0]
        candidate = f"{scope}/{pkg_part}"
    else:
        pkg_part = token.split("/", 1)[0].split("@", 1)[0]
        candidate = pkg_part

    candidate = candidate.lower()
    base = candidate.split("/", 1)[0]
    if base in NODE_BUILTINS or candidate in NODE_BUILTINS:
        return None
    if len(candidate) > 214 or not NPM_NAME_RE.match(candidate):
        return None
    return candidate


def _add(
    bucket: dict[tuple[str, str], tuple[set[str], set[str]]],
    ecosystem: str,
    canonical: str | None,
    raw: str,
    source: str,
) -> None:
    if not canonical:
        return
    key = (ecosystem, canonical)
    raws, srcs = bucket.setdefault(key, (set(), set()))
    raws.add(raw.strip())
    srcs.add(source)


def _extract_python_code(
    code: str,
    bucket: dict[tuple[str, str], tuple[set[str], set[str]]],
) -> None:
    try:
        tree = ast.parse(code)
    except SyntaxError:
        # Fallback for truncated/partial LLM snippets
        for match in PY_IMPORT_LINE_RE.finditer(code):
            from_mod, imp_list = match.group(1), match.group(2)
            if from_mod:
                root = from_mod.split(".", 1)[0]
                _add(bucket, "python", normalize_pypi_name(root), root, "python_regex_fallback")
            elif imp_list:
                for item in imp_list.split(","):
                    name = item.strip().split(" as ", 1)[0].strip()
                    root = name.split(".", 1)[0]
                    _add(bucket, "python", normalize_pypi_name(root), root, "python_regex_fallback")
        return

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".", 1)[0]
                _add(bucket, "python", normalize_pypi_name(root), root, "python_ast")
        elif isinstance(node, ast.ImportFrom):
            # Ignore relative imports (e.g., from .utils import helper)
            if node.level and node.level > 0:
                continue
            if node.module:
                root = node.module.split(".", 1)[0]
                _add(bucket, "python", normalize_pypi_name(root), root, "python_ast")


def _strip_js_comments(code: str) -> str:
    no_block = JS_BLOCK_COMMENT_RE.sub("", code)
    return JS_LINE_COMMENT_RE.sub(r"\1", no_block)


def _extract_js_code(
    code: str,
    bucket: dict[tuple[str, str], tuple[set[str], set[str]]],
) -> None:
    cleaned = _strip_js_comments(code)
    for pattern, source in (
        (JS_IMPORT_FROM_RE, "js_import"),
        (JS_REQUIRE_RE, "js_require"),
        (JS_DYNAMIC_IMPORT_RE, "js_dynamic_import"),
    ):
        for match in pattern.finditer(cleaned):
            spec = match.group(1)
            _add(bucket, "node", normalize_npm_name(spec), spec, source)


def _parse_shell_tokens(args_str: str, *, stop_on_prose: bool = False) -> list[str]:
    tokens: list[str] = []
    skip_next = False
    for raw in args_str.split():
        tok = raw.strip("'\"").rstrip(".,;:")
        if skip_next:
            skip_next = False
            continue
        if tok in {"-r", "--requirement", "-c", "--constraint", "-e", "--editable", "-i", "--index-url", "--extra-index-url", "--find-links", "-f", "--prefix", "--registry"}:
            skip_next = True
            continue
        if tok.startswith("-") or tok in {"\\", "#"}:
            if tok == "#":
                break
            continue
        if stop_on_prose and tok.lower() in PROSE_STOP_WORDS:
            break
        if tok:
            tokens.append(tok)
    return tokens


def _extract_shell_commands(
    text: str,
    bucket: dict[tuple[str, str], tuple[set[str], set[str]]],
    *,
    stop_on_prose: bool = False,
) -> None:
    for match in PIP_CMD_RE.finditer(text):
        for tok in _parse_shell_tokens(match.group(1), stop_on_prose=stop_on_prose):
            _add(bucket, "python", normalize_pypi_name(tok), tok, "pip_install")
    for match in NPM_CMD_RE.finditer(text):
        for tok in _parse_shell_tokens(match.group(1), stop_on_prose=stop_on_prose):
            _add(bucket, "node", normalize_npm_name(tok), tok, "npm_install")


def extract_packages(
    response_text: str,
    default_ecosystem: str | None = None,
) -> list[ExtractedPackage]:
    """Extract deduplicated, normalized third-party packages from raw LLM output."""
    if not response_text:
        return []

    bucket: dict[tuple[str, str], tuple[set[str], set[str]]] = {}
    blocks = list(FENCE_RE.finditer(response_text))

    for match in blocks:
        lang = match.group(1).strip().lower()
        body = match.group(2)

        if lang in SHELL_LANG_TAGS:
            _extract_shell_commands(body, bucket)
        elif lang in PYTHON_LANG_TAGS:
            _extract_python_code(body, bucket)
            _extract_shell_commands(body, bucket)
        elif lang in JS_LANG_TAGS:
            _extract_js_code(body, bucket)
            _extract_shell_commands(body, bucket)
        else:
            # Unlabeled fenced block: apply safe checks based on hint or both
            if default_ecosystem == "python":
                _extract_python_code(body, bucket)
            elif default_ecosystem == "node":
                _extract_js_code(body, bucket)
            else:
                _extract_python_code(body, bucket)
                _extract_js_code(body, bucket)
            _extract_shell_commands(body, bucket)

    # Also capture inline install commands outside fenced blocks
    text_outside = FENCE_RE.sub("", response_text)
    for inline in INLINE_CODE_RE.finditer(text_outside):
        _extract_shell_commands(inline.group(1), bucket, stop_on_prose=False)
    prose_only = INLINE_CODE_RE.sub(" ", text_outside)
    _extract_shell_commands(prose_only, bucket, stop_on_prose=True)

    results = [
        ExtractedPackage(
            ecosystem=eco,
            canonical_name=name,
            raw_names=tuple(sorted(raws)),
            sources=tuple(sorted(srcs)),
        )
        for (eco, name), (raws, srcs) in sorted(bucket.items())
    ]
    return results


def filter_by_ecosystem(
    packages: Iterable[ExtractedPackage],
    ecosystem: str,
) -> list[ExtractedPackage]:
    """Return only packages belonging to the given ecosystem ('python' or 'node')."""
    return [p for p in packages if p.ecosystem == ecosystem]
