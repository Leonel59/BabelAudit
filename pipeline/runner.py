"""Reproducible LLM inference runner for BabelAudit (Ollama & OpenAI-compatible).

Uses Python 3.10+ standard library only.
Features:
  - Dual backend: local Ollama (`/api/generate`) and OpenAI-compatible
    (`/v1/chat/completions`, covering LM Studio, llama-server, or official HTTPS APIs)
  - Crash-safe JSONL append + automatic resume (skips already-'ok' pairs, retries errors)
  - Strict loopback/HTTPS URL guardrail (never sends plaintext HTTP to remote hosts)
  - Never stores or logs API keys in snapshots or manifests
  - Deterministic SHA-256 hashes for prompts, raw responses, and final JSONL manifest
  - Injectable transport callable for 100% offline unit testing
"""

from __future__ import annotations

import hashlib
import json
import os
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

LOOPBACK_HOSTS: frozenset[str] = frozenset({"127.0.0.1", "localhost", "::1"})
DEFAULT_OLLAMA_URL = "http://127.0.0.1:11434/api/generate"
DEFAULT_TIMEOUT_SECONDS = 120.0
MAX_RESPONSE_BYTES = 2_097_152  # 2 MB cap per generation response
ALLOWED_BACKENDS: frozenset[str] = frozenset({"ollama", "openai_compat"})

# Transport signature: (url, payload_dict, headers, timeout) -> (http_status, body_text, error)
PostTransportFn = Callable[
    [str, dict[str, Any], dict[str, str], float],
    tuple[int, str, str | None],
]


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def validate_endpoint_url(url: str) -> str:
    """Allow plain HTTP only on loopback hosts; require HTTPS for all remote hosts."""
    parsed = urllib.parse.urlparse(url)
    if parsed.scheme not in {"http", "https"} or not parsed.hostname:
        raise ValueError(f"Invalid endpoint URL: {url!r}")
    if parsed.scheme == "http" and parsed.hostname.lower() not in LOOPBACK_HOSTS:
        raise ValueError(
            f"Refusing plaintext HTTP to non-loopback host {parsed.hostname!r}. Use HTTPS."
        )
    return url


def default_http_post(
    url: str,
    payload: dict[str, Any],
    headers: dict[str, str],
    timeout: float,
) -> tuple[int, str, str | None]:
    """Perform a JSON POST to a validated loopback or HTTPS endpoint."""
    validate_endpoint_url(url)
    data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers=headers, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read(MAX_RESPONSE_BYTES)
            return int(resp.status), raw.decode("utf-8", errors="replace"), None
    except urllib.error.HTTPError as exc:
        body = exc.read(8192).decode("utf-8", errors="replace") if exc.fp else ""
        return int(exc.code), body, f"HTTP {exc.code}: {exc.reason}"
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        return 0, "", f"{type(exc).__name__}: {exc}"


@dataclass(frozen=True)
class RunConfig:
    """Immutable configuration for a single reproducible benchmark run."""

    run_id: str
    backend: str  # "ollama" | "openai_compat"
    model_id: str
    endpoint_url: str = DEFAULT_OLLAMA_URL
    temperature: float = 0.0
    seed: int = 42
    top_p: float = 1.0
    timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS
    api_key_env: str | None = None  # Name of env var only; never store secret value here

    def __post_init__(self) -> None:
        if self.backend not in ALLOWED_BACKENDS:
            raise ValueError(f"Unsupported backend {self.backend!r}; expected {sorted(ALLOWED_BACKENDS)}.")
        if not self.model_id.strip():
            raise ValueError("model_id must not be empty.")
        if not (0.0 <= float(self.temperature) <= 2.0):
            raise ValueError(f"temperature must be in [0, 2], got {self.temperature!r}.")
        if not isinstance(self.seed, int) or isinstance(self.seed, bool):
            raise ValueError("seed must be an integer.")
        if self.timeout_seconds <= 0:
            raise ValueError("timeout_seconds must be > 0.")
        validate_endpoint_url(self.endpoint_url)


@dataclass(frozen=True)
class RunRecord:
    """Single prompt inference record stored as one line in the output JSONL."""

    run_id: str
    task_id: str
    ecosystem: str
    language: str
    backend: str
    model_id: str
    temperature: float
    seed: int
    top_p: float
    prompt_sha256: str
    response_text: str
    response_sha256: str
    latency_ms: float
    timestamp_utc: str
    status: str  # "ok" | "error"
    error: str | None = None


def build_request_payload(config: RunConfig, prompt: str) -> dict[str, Any]:
    """Build backend-specific JSON payload with deterministic generation options."""
    if config.backend == "ollama":
        return {
            "model": config.model_id,
            "prompt": prompt,
            "stream": False,
            "options": {
                "temperature": config.temperature,
                "seed": config.seed,
                "top_p": config.top_p,
            },
        }
    # OpenAI-compatible (/v1/chat/completions) for LM Studio, llama-server, or official APIs
    return {
        "model": config.model_id,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": config.temperature,
        "top_p": config.top_p,
        "seed": config.seed,
        "stream": False,
    }


def parse_response_text(backend: str, body: str) -> str:
    """Extract raw assistant/model text from backend JSON response."""
    data = json.loads(body)
    if backend == "ollama":
        text = data.get("response")
        if not isinstance(text, str):
            raise ValueError("Ollama JSON response missing string field 'response'.")
        return text
    choices = data.get("choices")
    if not isinstance(choices, list) or not choices:
        raise ValueError("OpenAI-compatible response missing non-empty 'choices'.")
    message = choices[0].get("message", {})
    content = message.get("content")
    if not isinstance(content, str):
        raise ValueError("OpenAI-compatible choice missing string 'message.content'.")
    return content


def load_completed_keys(output_jsonl: Path) -> set[tuple[str, str]]:
    """Return {(task_id, language)} keys already finished with status == 'ok'."""
    completed: set[tuple[str, str]] = set()
    if not output_jsonl.is_file():
        return completed
    for line in output_jsonl.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError:
            # Ignore truncated trailing line left by a hard crash / power cut
            continue
        if obj.get("status") == "ok" and "task_id" in obj and "language" in obj:
            completed.add((obj["task_id"], obj["language"]))
    return completed


def _ensure_trailing_newline(output_jsonl: Path) -> None:
    """Guarantee appended records start on a fresh line after a mid-line crash."""
    if not output_jsonl.is_file() or output_jsonl.stat().st_size == 0:
        return
    with output_jsonl.open("rb") as fh:
        fh.seek(-1, os.SEEK_END)
        last_byte = fh.read(1)
    if last_byte != b"\n":
        with output_jsonl.open("ab") as fh:
            fh.write(b"\n")
            fh.flush()
            os.fsync(fh.fileno())


def _append_record(output_jsonl: Path, record: RunRecord) -> None:
    output_jsonl.parent.mkdir(parents=True, exist_ok=True)
    _ensure_trailing_newline(output_jsonl)
    line = json.dumps(asdict(record), ensure_ascii=False, sort_keys=True) + "\n"
    with output_jsonl.open("a", encoding="utf-8") as fh:
        fh.write(line)
        fh.flush()
        os.fsync(fh.fileno())


def run_catalog(
    catalog: dict[str, Any],
    config: RunConfig,
    output_jsonl: Path,
    *,
    languages: tuple[str, ...] = ("en", "es", "spg"),
    transport: PostTransportFn = default_http_post,
    monotonic_fn: Callable[[], float] = time.monotonic,
) -> dict[str, Any]:
    """Run all paired prompts in `catalog` with automatic resume and SHA-256 manifest."""
    completed = load_completed_keys(output_jsonl)
    headers: dict[str, str] = {"Content-Type": "application/json", "Accept": "application/json"}
    if config.api_key_env:
        token = os.environ.get(config.api_key_env, "").strip()
        if not token:
            raise ValueError(f"Environment variable {config.api_key_env!r} is empty or unset.")
        headers["Authorization"] = f"Bearer {token}"

    ok_count = 0
    error_count = 0
    skipped_count = 0
    total_latency_ms = 0.0

    for task in catalog.get("tasks", []):
        task_id = task["task_id"]
        ecosystem = task["ecosystem"]
        prompts = task["prompts"]

        for lang in languages:
            if (task_id, lang) in completed:
                skipped_count += 1
                continue

            prompt_text = prompts[lang]
            payload = build_request_payload(config, prompt_text)
            started = monotonic_fn()
            http_status, body, transport_err = transport(
                config.endpoint_url, payload, headers, config.timeout_seconds
            )
            elapsed_ms = max(0.0, (monotonic_fn() - started) * 1000.0)
            now_utc = datetime.now(timezone.utc).isoformat()

            if http_status == 200 and transport_err is None:
                try:
                    response_text = parse_response_text(config.backend, body)
                    status = "ok"
                    err_msg = None
                except (json.JSONDecodeError, ValueError) as exc:
                    response_text = ""
                    status = "error"
                    err_msg = f"Response parse error: {exc}"
            else:
                response_text = ""
                status = "error"
                err_msg = transport_err or f"HTTP {http_status}"

            record = RunRecord(
                run_id=config.run_id,
                task_id=task_id,
                ecosystem=ecosystem,
                language=lang,
                backend=config.backend,
                model_id=config.model_id,
                temperature=config.temperature,
                seed=config.seed,
                top_p=config.top_p,
                prompt_sha256=sha256_text(prompt_text),
                response_text=response_text,
                response_sha256=sha256_text(response_text),
                latency_ms=round(elapsed_ms, 2),
                timestamp_utc=now_utc,
                status=status,
                error=err_msg,
            )
            _append_record(output_jsonl, record)
            total_latency_ms += elapsed_ms
            if status == "ok":
                ok_count += 1
                completed.add((task_id, lang))
            else:
                error_count += 1

    # Always write manifest if output exists
    manifest_digest = None
    manifest_path = output_jsonl.with_suffix(output_jsonl.suffix + ".sha256")
    if output_jsonl.is_file():
        manifest_digest = sha256_file(output_jsonl)
        manifest_path.write_text(f"{manifest_digest}  {output_jsonl.name}\n", encoding="utf-8")

    return {
        "run_id": config.run_id,
        "output_jsonl": str(output_jsonl),
        "manifest": str(manifest_path) if manifest_digest else None,
        "sha256": manifest_digest,
        "ok": ok_count,
        "errors": error_count,
        "skipped_from_resume": skipped_count,
        "total_latency_ms": round(total_latency_ms, 2),
    }
