"""Offline unit, caching, rate-limit, and SSRF security tests for pipeline.auditor."""

from __future__ import annotations

import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from pipeline.auditor import (
    RegistryAuditor,
    build_registry_url,
    classify_http_status,
    default_http_get,
    write_snapshot,
)


class TestAuditor(unittest.TestCase):
    def test_build_registry_url_allowlisted_and_encoded(self) -> None:
        self.assertEqual(
            build_registry_url("python", "Requests"),
            "https://pypi.org/pypi/requests/json",
        )
        self.assertEqual(
            build_registry_url("node", "@scope/my-pkg"),
            "https://registry.npmjs.org/%40scope%2Fmy-pkg",
        )

    def test_build_registry_url_blocks_ssrf_and_traversal(self) -> None:
        for eco, bad_name in [
            ("python", "../etc/passwd"),
            ("python", "pkg?foo=bar"),
            ("node", "http://127.0.0.1:8080/x"),
            ("node", "@scope/../evil"),
            ("ruby", "rails"),
        ]:
            with self.assertRaises(ValueError, msg=f"Should reject {(eco, bad_name)}"):
                build_registry_url(eco, bad_name)

    def test_default_http_get_refuses_non_allowlisted_host(self) -> None:
        with self.assertRaises(ValueError):
            default_http_get("http://127.0.0.1:11434/api/tags", {}, 5.0)
        with self.assertRaises(ValueError):
            default_http_get("https://evil.example/pypi/requests/json", {}, 5.0)

    def test_classify_http_status_never_confuses_errors_with_404(self) -> None:
        self.assertEqual(classify_http_status(200), "exists")
        self.assertEqual(classify_http_status(404), "not_found_404")
        self.assertEqual(classify_http_status(429), "error")
        self.assertEqual(classify_http_status(503), "error")
        self.assertEqual(classify_http_status(0), "error")

    def test_auditor_caching_polite_delay_and_transient_errors(self) -> None:
        calls: list[str] = []
        sleeps: list[float] = []

        responses = {
            "https://pypi.org/pypi/requests/json": (200, None),
            "https://pypi.org/pypi/ghost-pkg-xyz/json": (404, "HTTP 404: Not Found"),
            "https://registry.npmjs.org/flaky-pkg": (429, "HTTP 429: Too Many Requests"),
        }

        def fake_transport(url: str, headers: dict[str, str], timeout: float) -> tuple[int, str | None]:
            self.assertIn("BabelAudit", headers["User-Agent"])
            self.assertGreater(timeout, 0)
            calls.append(url)
            return responses[url]

        with tempfile.TemporaryDirectory() as tmp:
            cache_path = Path(tmp) / "cache.json"
            auditor = RegistryAuditor(
                cache_path=cache_path,
                delay_seconds=0.5,
                transport=fake_transport,
                sleep_fn=sleeps.append,
            )

            r1 = auditor.check_package("python", "requests")
            r2 = auditor.check_package("python", "ghost-pkg-xyz")
            r3 = auditor.check_package("node", "flaky-pkg")
            auditor.save_cache()

            self.assertEqual(r1.classification, "exists")
            self.assertEqual(r2.classification, "not_found_404")
            self.assertEqual(r3.classification, "error")
            self.assertEqual(len(calls), 3)
            self.assertGreaterEqual(len(sleeps), 1)

            # Reload from disk cache: 200 and 404 cached; 429 must retry
            auditor2 = RegistryAuditor(
                cache_path=cache_path,
                delay_seconds=0.5,
                transport=fake_transport,
                sleep_fn=sleeps.append,
            )
            r1_cached = auditor2.check_package("python", "requests")
            r2_cached = auditor2.check_package("python", "ghost-pkg-xyz")
            self.assertTrue(r1_cached.from_cache)
            self.assertTrue(r2_cached.from_cache)
            self.assertEqual(len(calls), 3)  # no new HTTP calls

            auditor2.check_package("node", "flaky-pkg")
            self.assertEqual(len(calls), 4)  # transient 429 retried

            # Reject invalid name without calling transport
            bad = auditor2.check_package("python", "../bad-name")
            self.assertEqual(bad.classification, "invalid_name")
            self.assertEqual(len(calls), 4)

    def test_write_snapshot_and_sha256_manifest(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            auditor = RegistryAuditor(
                transport=lambda url, h, t: (404, "HTTP 404: Not Found"),
                sleep_fn=lambda _: None,
            )
            rec = auditor.check_package("python", "nonexistent-babelaudit-test")
            snap_path = Path(tmp) / "pilot_snapshot.json"
            result = write_snapshot([rec], snap_path, run_id="test-run-001")

            raw = snap_path.read_bytes()
            expected_sha = hashlib.sha256(raw).hexdigest()
            self.assertEqual(result["sha256"], expected_sha)
            manifest_text = Path(result["manifest"]).read_text(encoding="utf-8")
            self.assertTrue(manifest_text.startswith(expected_sha))

            data = json.loads(raw.decode("utf-8"))
            self.assertTrue(data["read_only"])
            self.assertEqual(data["record_count"], 1)

    def test_rejects_unsafe_delay_or_anonymous_user_agent(self) -> None:
        with self.assertRaises(ValueError):
            RegistryAuditor(delay_seconds=0.05)
        with self.assertRaises(ValueError):
            RegistryAuditor(user_agent="curl/8.0")


if __name__ == "__main__":
    unittest.main()
