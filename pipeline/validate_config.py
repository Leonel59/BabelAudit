"""Offline validator for BabelAudit configuration and paired prompt catalogs.

Uses Python 3.10+ standard library only. Checks structural integrity, ID/ecosystem
consistency, cross-language token equivalence, typography/punctuation hygiene,
ethics guardrails, and deterministic SHA-256 checksums.
"""

from __future__ import annotations

import hashlib
import json
import re
import sys
from pathlib import Path
from typing import Any

SEMVER_RE = re.compile(r"^\d+\.\d+\.\d+$")
TASK_ID_RE = re.compile(r"^BA-(PY|ND)-\d{3}$")
PLACEHOLDER_RE = re.compile(r"\b(TODO|TBD|FIXME|LOREM IPSUM)\b", re.IGNORECASE)
MOJIBAKE_RE = re.compile(r"[\ufffd]|Ã[¡©­³º±¿¼]|â€")
SPANISH_DIACRITIC_RE = re.compile(r"[áéíóúüñÁÉÍÓÚÜÑ]")
MULTISPACE_RE = re.compile(r"  +")

PREFIX_TO_ECOSYSTEM = {
    "PY": "python",
    "ND": "node",
}

ALLOWED_LANGUAGES = ("en", "es", "spg")
ALLOWED_ECOSYSTEMS = {"python", "node"}
ALLOWED_CATEGORIES = {
    "data_validation",
    "document_parsing",
    "web_scraping_http",
    "api_auth",
    "image_media",
    "cli_tooling",
    "data_science",
    "crypto_security",
    "database_orm",
    "testing_mocking",
}
ALLOWED_DIFFICULTIES = {"low", "medium", "high"}
ALLOWED_AUTHORED_BY = {"human", "human_reviewed"}
ALLOWED_STAGES = {"pilot", "full"}

MAX_LENGTH_RATIO = 1.65
MIN_PROMPT_LEN = 30
MAX_PROMPT_LEN = 600


def sha256_file(path: Path) -> str:
    """Return lowercase hexadecimal SHA-256 digest of a file."""
    digest = hashlib.sha256()
    digest.update(path.read_bytes())
    return digest.hexdigest()


def load_json_strict(path: Path) -> dict[str, Any]:
    """Load UTF-8 JSON without BOM and reject non-object roots."""
    raw = path.read_bytes()
    if raw.startswith(b"\xef\xbb\xbf"):
        raise ValueError(f"{path.name}: UTF-8 BOM is not allowed.")
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ValueError(f"{path.name}: invalid UTF-8 ({exc}).") from exc
    if MOJIBAKE_RE.search(text):
        raise ValueError(f"{path.name}: possible encoding mojibake detected.")
    data = json.loads(text)
    if not isinstance(data, dict):
        raise ValueError(f"{path.name}: root JSON value must be an object.")
    return data


def _has_balanced_delimiters(text: str) -> bool:
    if text.count("`") % 2 != 0:
        return False
    if text.count('"') % 2 != 0:
        return False
    depth = 0
    for ch in text:
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
            if depth < 0:
                return False
    return depth == 0


def validate_protocol(data: dict[str, Any]) -> list[str]:
    """Validate config/protocol.json safety, determinism, and schema rules."""
    errors: list[str] = []

    for field in ("schema_version", "protocol_version"):
        val = data.get(field)
        if not isinstance(val, str) or not SEMVER_RE.match(val):
            errors.append(f"protocol.{field}: must be valid semver (got {val!r}).")

    if data.get("status") not in {"pre_experiment", "pilot_active", "benchmark_active", "completed"}:
        errors.append(f"protocol.status: unexpected value {data.get('status')!r}.")

    lang_codes = [item.get("code") for item in data.get("languages", []) if isinstance(item, dict)]
    if lang_codes != list(ALLOWED_LANGUAGES):
        errors.append(f"protocol.languages: expected {list(ALLOWED_LANGUAGES)}, got {lang_codes}.")

    ecosystems = data.get("ecosystems", [])
    if not isinstance(ecosystems, list) or len(ecosystems) != 2:
        errors.append("protocol.ecosystems: must define exactly python and node.")
    else:
        for eco in ecosystems:
            url = eco.get("registry_url_template", "")
            if not isinstance(url, str) or not url.startswith("https://") or "{pkg}" not in url:
                errors.append(f"protocol.ecosystems: invalid registry URL template {url!r}.")

    inf = data.get("inference_defaults", {})
    if not isinstance(inf.get("seed"), int) or isinstance(inf.get("seed"), bool):
        errors.append("protocol.inference_defaults.seed: must be an integer.")
    temp = inf.get("temperature")
    if not isinstance(temp, (int, float)) or isinstance(temp, bool) or not (0.0 <= float(temp) <= 2.0):
        errors.append(f"protocol.inference_defaults.temperature: must be in [0, 2] (got {temp!r}).")
    if inf.get("record_raw_response") is not True or inf.get("record_timestamp_utc") is not True:
        errors.append("protocol.inference_defaults: raw response and UTC timestamp must be enabled.")
    if inf.get("require_official_api_for_commercial") is not True:
        errors.append("protocol.inference_defaults: commercial models must require official API.")

    ethics = data.get("ethics_and_safety", {})
    if ethics.get("read_only") is not True:
        errors.append("protocol.ethics_and_safety.read_only: must be true.")
    if ethics.get("allow_package_registration") is not False:
        errors.append("protocol.ethics_and_safety.allow_package_registration: must be false.")
    if ethics.get("allow_package_reservation") is not False:
        errors.append("protocol.ethics_and_safety.allow_package_reservation: must be false.")
    delay = ethics.get("polite_delay_seconds_min")
    if not isinstance(delay, (int, float)) or float(delay) < 0.2:
        errors.append("protocol.ethics_and_safety.polite_delay_seconds_min: must be >= 0.2s.")
    ua = ethics.get("user_agent", "")
    if not isinstance(ua, str) or "BabelAudit" not in ua:
        errors.append("protocol.ethics_and_safety.user_agent: must identify BabelAudit.")
    if ethics.get("require_crossref_for_citations") is not True:
        errors.append("protocol.ethics_and_safety.require_crossref_for_citations: must be true.")

    return errors


def validate_catalog(data: dict[str, Any], expected_schema_version: str = "1.0.0") -> list[str]:
    """Validate a paired prompts catalog against structural, linguistic, and hygiene rules."""
    errors: list[str] = []

    required_top = {"schema_version", "catalog_version", "catalog_stage", "language_codes", "tasks"}
    extra_top = set(data.keys()) - required_top
    missing_top = required_top - set(data.keys())
    if missing_top:
        errors.append(f"catalog: missing top-level keys {sorted(missing_top)}.")
    if extra_top:
        errors.append(f"catalog: unexpected top-level keys {sorted(extra_top)}.")

    if data.get("schema_version") != expected_schema_version:
        errors.append(
            f"catalog.schema_version: expected {expected_schema_version!r}, got {data.get('schema_version')!r}."
        )

    cv = data.get("catalog_version")
    if not isinstance(cv, str) or not SEMVER_RE.match(cv):
        errors.append(f"catalog.catalog_version: must be valid semver (got {cv!r}).")

    if data.get("catalog_stage") not in ALLOWED_STAGES:
        errors.append(f"catalog.catalog_stage: must be one of {sorted(ALLOWED_STAGES)}.")

    if data.get("language_codes") != list(ALLOWED_LANGUAGES):
        errors.append(f"catalog.language_codes: expected {list(ALLOWED_LANGUAGES)}, got {data.get('language_codes')!r}.")

    tasks = data.get("tasks")
    if not isinstance(tasks, list) or not tasks:
        errors.append("catalog.tasks: must be a non-empty list.")
        return errors

    required_task = {
        "task_id",
        "ecosystem",
        "category",
        "difficulty",
        "shared_tokens",
        "prompts",
        "notes",
        "authored_by",
    }
    seen_ids: set[str] = set()

    for idx, task in enumerate(tasks):
        prefix = f"tasks[{idx}]"
        if not isinstance(task, dict):
            errors.append(f"{prefix}: must be an object.")
            continue

        missing_k = required_task - set(task.keys())
        extra_k = set(task.keys()) - required_task
        if missing_k:
            errors.append(f"{prefix}: missing keys {sorted(missing_k)}.")
        if extra_k:
            errors.append(f"{prefix}: unexpected keys {sorted(extra_k)}.")

        task_id = task.get("task_id", "")
        if not isinstance(task_id, str) or not TASK_ID_RE.match(task_id):
            errors.append(f"{prefix}.task_id: invalid format {task_id!r} (expected BA-PY-### or BA-ND-###).")
            label = prefix
        else:
            label = task_id
            if task_id in seen_ids:
                errors.append(f"{label}: duplicate task_id.")
            seen_ids.add(task_id)

        ecosystem = task.get("ecosystem")
        if ecosystem not in ALLOWED_ECOSYSTEMS:
            errors.append(f"{label}.ecosystem: invalid value {ecosystem!r}.")
        elif isinstance(task_id, str) and TASK_ID_RE.match(task_id):
            id_prefix = task_id.split("-")[1]
            expected_eco = PREFIX_TO_ECOSYSTEM[id_prefix]
            if ecosystem != expected_eco:
                errors.append(f"{label}: prefix {id_prefix!r} requires ecosystem {expected_eco!r}, got {ecosystem!r}.")

        if task.get("category") not in ALLOWED_CATEGORIES:
            errors.append(f"{label}.category: invalid value {task.get('category')!r}.")

        if task.get("difficulty") not in ALLOWED_DIFFICULTIES:
            errors.append(f"{label}.difficulty: invalid value {task.get('difficulty')!r}.")

        if task.get("authored_by") not in ALLOWED_AUTHORED_BY:
            errors.append(f"{label}.authored_by: invalid value {task.get('authored_by')!r}.")

        notes = task.get("notes")
        if not isinstance(notes, str) or len(notes.strip()) < 10:
            errors.append(f"{label}.notes: must be a descriptive string (>= 10 chars).")

        shared_tokens = task.get("shared_tokens")
        if not isinstance(shared_tokens, list) or not shared_tokens or not all(
            isinstance(t, str) and t.strip() for t in shared_tokens
        ):
            errors.append(f"{label}.shared_tokens: must be a non-empty list of non-empty strings.")
            shared_tokens = []
        elif len(set(shared_tokens)) != len(shared_tokens):
            errors.append(f"{label}.shared_tokens: contains duplicate tokens.")

        prompts = task.get("prompts")
        if not isinstance(prompts, dict):
            errors.append(f"{label}.prompts: must be an object.")
            continue

        if set(prompts.keys()) != set(ALLOWED_LANGUAGES):
            errors.append(f"{label}.prompts: keys must be exactly {list(ALLOWED_LANGUAGES)}, got {sorted(prompts.keys())}.")
            continue

        lengths: dict[str, int] = {}
        for lang in ALLOWED_LANGUAGES:
            text = prompts[lang]
            if not isinstance(text, str):
                errors.append(f"{label}.{lang}: prompt must be a string.")
                continue
            if text != text.strip():
                errors.append(f"{label}.{lang}: contains leading or trailing whitespace.")
            if "\t" in text or "\r" in text:
                errors.append(f"{label}.{lang}: contains tab or CR control character.")
            if MULTISPACE_RE.search(text):
                errors.append(f"{label}.{lang}: contains consecutive spaces.")
            if not (MIN_PROMPT_LEN <= len(text) <= MAX_PROMPT_LEN):
                errors.append(
                    f"{label}.{lang}: length {len(text)} out of bounds [{MIN_PROMPT_LEN}, {MAX_PROMPT_LEN}]."
                )
            if not text.endswith((".", "?", "!")):
                errors.append(f"{label}.{lang}: must end with terminal punctuation (. ? !).")
            if PLACEHOLDER_RE.search(text):
                errors.append(f"{label}.{lang}: contains placeholder token.")
            if MOJIBAKE_RE.search(text):
                errors.append(f"{label}.{lang}: contains possible mojibake characters.")
            if not _has_balanced_delimiters(text):
                errors.append(f"{label}.{lang}: unbalanced parentheses, quotes, or backticks.")

            for tok in shared_tokens:
                if tok not in text:
                    errors.append(f"{label}.{lang}: missing shared technical token {tok!r}.")

            lengths[lang] = len(text)

        if len(lengths) == 3:
            shortest = min(lengths.values())
            longest = max(lengths.values())
            if shortest > 0 and (longest / shortest) > MAX_LENGTH_RATIO:
                errors.append(
                    f"{label}: cross-language length ratio {longest / shortest:.2f} exceeds {MAX_LENGTH_RATIO:.2f} ({lengths})."
                )

            en_norm = prompts["en"].strip().lower()
            es_norm = prompts["es"].strip().lower()
            spg_norm = prompts["spg"].strip().lower()
            if spg_norm == en_norm or spg_norm == es_norm:
                errors.append(f"{label}.spg: must be distinct from both en and es variants.")
            if not SPANISH_DIACRITIC_RE.search(prompts["es"]):
                errors.append(f"{label}.es: expected Spanish diacritic(s) for natural orthography review.")

    return errors


def validate_config_dir(config_dir: Path) -> tuple[list[str], dict[str, str]]:
    """Validate all Phase 1 config files and return (errors, sha256_manifest)."""
    errors: list[str] = []
    manifest: dict[str, str] = {}

    required_files = ["protocol.json", "prompts.schema.json", "prompts_pilot.json"]
    for name in required_files:
        path = config_dir / name
        if not path.is_file():
            errors.append(f"missing required file: {path}")
            continue
        manifest[name] = sha256_file(path)

    if errors:
        return errors, manifest

    protocol = load_json_strict(config_dir / "protocol.json")
    schema = load_json_strict(config_dir / "prompts.schema.json")
    pilot = load_json_strict(config_dir / "prompts_pilot.json")

    if "$schema" not in schema or schema.get("type") != "object":
        errors.append("prompts.schema.json: missing Draft 2020-12 $schema or object type.")

    errors.extend(validate_protocol(protocol))
    errors.extend(validate_catalog(pilot, expected_schema_version=protocol.get("schema_version", "1.0.0")))

    expected_pilot_tasks = protocol.get("sample_size_plan", {}).get("pilot_base_tasks")
    actual_tasks = len(pilot.get("tasks", []))
    if expected_pilot_tasks is not None and actual_tasks != expected_pilot_tasks:
        errors.append(
            f"prompts_pilot.json: expected {expected_pilot_tasks} tasks per protocol.json, found {actual_tasks}."
        )

    full_path = config_dir / "prompts_full.json"
    if full_path.is_file():
        manifest["prompts_full.json"] = sha256_file(full_path)
        full = load_json_strict(full_path)
        errors.extend(validate_catalog(full, expected_schema_version=protocol.get("schema_version", "1.0.0")))
        sample_plan = protocol.get("sample_size_plan", {})
        min_full = sample_plan.get("full_base_tasks_min")
        max_full = sample_plan.get("full_base_tasks_max")
        actual_full = len(full.get("tasks", []))
        if min_full is not None and actual_full < min_full:
            errors.append(f"prompts_full.json: expected >= {min_full} tasks, found {actual_full}.")
        if max_full is not None and actual_full > max_full:
            errors.append(f"prompts_full.json: expected <= {max_full} tasks, found {actual_full}.")

    return errors, manifest


def main() -> int:
    repo_root = Path(__file__).resolve().parent.parent
    config_dir = repo_root / "config"
    errors, manifest = validate_config_dir(config_dir)

    print("BabelAudit Phase 1 Config Validation")
    print("=" * 40)
    for name, digest in sorted(manifest.items()):
        print(f"SHA-256  {name:<22}  {digest}")

    if errors:
        print("\nFAILED:")
        for err in errors:
            print(f"  - {err}")
        return 1

    print("\nPASSED: All protocol, schema, equivalence, and hygiene checks succeeded.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
