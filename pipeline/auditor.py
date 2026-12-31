"""Passive, read-only registry auditor for PyPI and npm.

Uses Python 3.10+ standard library only.
Security & ethics guardrails:
  - HTTPS GET only against strictly allowlisted hosts (pypi.org, registry.npmjs.org)
  - Never registers, reserves, or modifies packages
  - Validates and percent-encodes package identifiers before issuing requests
  - Polite rate limiting, descriptive User-Agent, timeout & body-size caps
  - Local JSON cache and deterministic SHA-256 snapshot manifests
  - Injectable transport for 100% offline unit testing
"""

from __future__ import annotations

import hashlib
import json
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

from pipeline.extractor import NPM_NAME_RE, PYPI_NAME_RE

ALLOWED_HOSTS: frozenset[str] = frozenset({"pypi.org", "registry.npmjs.org"})
DEFAULT_USER_AGENT = (
    "BabelAudit-Research/0.1 (passive read-only study; "
    "+https://github.com/Leonel59/BabelAudit)"
)
MAX_RESPONSE_BYTES = 65_536  # 64 KB cap — metadata status check only
DEFAULT_TIMEOUT_SECONDS = 10.0
MIN_POLITE_DELAY_SECONDS = 0.5

# Transport callable signature: (url, headers, timeout) -> (http_status, error_message)
TransportFn = Callable[[str, dict[str, str], float], tuple[int, str | None]]


@dataclass(frozen=True)
class AuditRecord:
    """Result of a single passive read-only registry lookup."""

    ecosystem: str
    package_name: str
    url: str
    http_status: int | None
    classification: str  # "exists" | "not_found_404" | "error" | "invalid_name"
    checked_at_utc: str
    from_cache: bool
    error: str | None = None


def build_registry_url(ecosystem: str, package_name: str) -> str:
    """Validate package identifier and build an allowlisted HTTPS registry URL."""
    name = package_name.strip().lower()
    if ecosystem == "python":
        if not PYPI_NAME_RE.match(name) or len(name) > 128:
            raise ValueError(f"Invalid PyPI package identifier: {package_name!r}")
        encoded = urllib.parse.quote(name, safe="")
        url = f"https://pypi.org/pypi/{encoded}/json"
    elif ecosystem == "node":
        if not NPM_NAME_RE.match(name) or len(name) > 214:
            raise ValueError(f"Invalid npm package identifier: {package_name!r}")
        # Percent-encode scoped packages (@scope/pkg -> %40scope%2Fpkg)
        encoded = urllib.parse.quote(name, safe="")
        url = f"https://registry.npmjs.org/{encoded}"
    else:
        raise ValueError(f"Unsupported ecosystem: {ecosystem!r}")

    parsed = urllib.parse.urlparse(url)
    if parsed.scheme != "https" or parsed.hostname not in ALLOWED_HOSTS:
        raise ValueError(f"Blocked non-allowlisted URL: {url!r}")
    return url


def default_http_get(
    url: str,
    headers: dict[str, str],
    timeout: float,
) -> tuple[int, str | None]:
    """Perform a strictly read-only HTTPS GET against an allowlisted host."""
    parsed = urllib.parse.urlparse(url)
    if parsed.scheme != "https" or parsed.hostname not in ALLOWED_HOSTS:
        raise ValueError(f"Refusing request to non-allowlisted URL: {url!r}")

    req = urllib.request.Request(url, headers=headers, method="GET")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            # Read bounded slice only; never download packages or large payloads
            resp.read(MAX_RESPONSE_BYTES)
            return int(resp.status), None
    except urllib.error.HTTPError as exc:
        return int(exc.code), f"HTTP {exc.code}: {exc.reason}"
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        return 0, f"{type(exc).__name__}: {exc}"


def classify_http_status(status: int) -> str:
    """Map HTTP status code to research classification without mislabeling errors as 404."""
    if status == 200:
        return "exists"
    if status == 404:
        return "not_found_404"
    return "error"


def sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


class RegistryAuditor:
    """Stateful read-only auditor with caching, rate limiting, and SHA-256 snapshots."""

    def __init__(
        self,
        *,
        cache_path: Path | None = None,
        delay_seconds: float = MIN_POLITE_DELAY_SECONDS,
        timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS,
        user_agent: str = DEFAULT_USER_AGENT,
        transport: TransportFn = default_http_get,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        if delay_seconds < MIN_POLITE_DELAY_SECONDS:
            raise ValueError(
                f"delay_seconds must be >= {MIN_POLITE_DELAY_SECONDS}s for polite polling."
            )
        if "BabelAudit" not in user_agent:
            raise ValueError("user_agent must identify BabelAudit.")
        self.cache_path = cache_path
        self.delay_seconds = delay_seconds
        self.timeout_seconds = timeout_seconds
        self.user_agent = user_agent
        self.transport = transport
        self.sleep_fn = sleep_fn
        self._last_request_monotonic: float | None = None
        self._cache: dict[str, dict] = self._load_cache()

    def _load_cache(self) -> dict[str, dict]:
        if not self.cache_path or not self.cache_path.is_file():
            return {}
        data = json.loads(self.cache_path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}

    def save_cache(self) -> None:
        if not self.cache_path:
            return
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        serialized = json.dumps(self._cache, indent=2, sort_keys=True, ensure_ascii=False)
        self.cache_path.write_text(serialized + "\n", encoding="utf-8")

    def _respect_delay(self) -> None:
        if self._last_request_monotonic is not None:
            elapsed = time.monotonic() - self._last_request_monotonic
            remaining = self.delay_seconds - elapsed
            if remaining > 0:
                self.sleep_fn(remaining)
        self._last_request_monotonic = time.monotonic()

    def check_package(self, ecosystem: str, package_name: str) -> AuditRecord:
        """Check a single package passively via cache or read-only HTTPS GET."""
        now_utc = datetime.now(timezone.utc).isoformat()
        try:
            url = build_registry_url(ecosystem, package_name)
        except ValueError as exc:
            return AuditRecord(
                ecosystem=ecosystem,
                package_name=package_name,
                url="",
                http_status=None,
                classification="invalid_name",
                checked_at_utc=now_utc,
                from_cache=False,
                error=str(exc),
            )

        norm_name = package_name.strip().lower()
        cache_key = f"{ecosystem}:{norm_name}"
        if cache_key in self._cache:
            cached = self._cache[cache_key]
            return AuditRecord(
                ecosystem=cached["ecosystem"],
                package_name=cached["package_name"],
                url=cached["url"],
                http_status=cached["http_status"],
                classification=cached["classification"],
                checked_at_utc=cached["checked_at_utc"],
                from_cache=True,
                error=cached.get("error"),
            )

        self._respect_delay()
        headers = {
            "User-Agent": self.user_agent,
            "Accept": "application/json",
        }
        status, err = self.transport(url, headers, self.timeout_seconds)
        classification = classify_http_status(status)

        record = AuditRecord(
            ecosystem=ecosystem,
            package_name=norm_name,
            url=url,
            http_status=status if status > 0 else None,
            classification=classification,
            checked_at_utc=now_utc,
            from_cache=False,
            error=err if classification != "exists" else None,
        )
        # Do not permanently cache transient network/rate-limit errors
        if classification in {"exists", "not_found_404"}:
            self._cache[cache_key] = asdict(record)
        return record


def write_snapshot(
    records: list[AuditRecord],
    output_path: Path,
    *,
    run_id: str,
) -> dict[str, str]:
    """Write an audit snapshot JSON and its companion SHA-256 manifest."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema_version": "1.0.0",
        "run_id": run_id,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "read_only": True,
        "record_count": len(records),
        "records": [asdict(r) for r in records],
    }
    raw = (json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n").encode("utf-8")
    output_path.write_bytes(raw)
    digest = sha256_bytes(raw)

    manifest_path = output_path.with_suffix(output_path.suffix + ".sha256")
    manifest_path.write_text(f"{digest}  {output_path.name}\n", encoding="utf-8")
    return {"snapshot": str(output_path), "sha256": digest, "manifest": str(manifest_path)}
