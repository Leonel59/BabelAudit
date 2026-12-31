"""Offline unit, resume, crash-recovery, and security tests for pipeline.runner."""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from pipeline.runner import (
    RunConfig,
    build_request_payload,
    load_completed_keys,
    parse_response_text,
    run_catalog,
    validate_endpoint_url,
)

REPO_ROOT = Path(__file__).resolve().parent.parent


class TestRunner(unittest.TestCase):
    def setUp(self) -> None:
        self.pilot = json.loads(
            (REPO_ROOT / "config" / "prompts_pilot.json").read_text(encoding="utf-8")
        )

    def test_validate_endpoint_url_loopback_and_https_rules(self) -> None:
        self.assertEqual(
            validate_endpoint_url("http://127.0.0.1:11434/api/generate"),
            "http://127.0.0.1:11434/api/generate",
        )
        self.assertEqual(
            validate_endpoint_url("http://localhost:1234/v1/chat/completions"),
            "http://localhost:1234/v1/chat/completions",
        )
        self.assertEqual(
            validate_endpoint_url("https://api.example.com/v1/chat/completions"),
            "https://api.example.com/v1/chat/completions",
        )
        # Plaintext HTTP to remote host must be blocked
        with self.assertRaises(ValueError):
            validate_endpoint_url("http://api.example.com/v1/chat/completions")
        with self.assertRaises(ValueError):
            validate_endpoint_url("ftp://127.0.0.1/model")

    def test_build_payload_and_parse_ollama(self) -> None:
        cfg = RunConfig(run_id="r1", backend="ollama", model_id="qwen2.5-coder:7b", seed=42, temperature=0.0)
        payload = build_request_payload(cfg, "Write a Python CLI.")
        self.assertEqual(payload["model"], "qwen2.5-coder:7b")
        self.assertFalse(payload["stream"])
        self.assertEqual(payload["options"]["seed"], 42)
        self.assertEqual(payload["options"]["temperature"], 0.0)

        raw = json.dumps({"response": "import pydantic\n"})
        self.assertEqual(parse_response_text("ollama", raw), "import pydantic\n")

    def test_build_payload_and_parse_openai_compat(self) -> None:
        cfg = RunConfig(
            run_id="r2",
            backend="openai_compat",
            model_id="gpt-baseline",
            endpoint_url="https://api.example.com/v1/chat/completions",
            seed=42,
            temperature=0.0,
            api_key_env="BABELAUDIT_TEST_KEY",
        )
        payload = build_request_payload(cfg, "Hello")
        self.assertEqual(payload["messages"][0]["content"], "Hello")
        self.assertEqual(payload["seed"], 42)

        raw = json.dumps({"choices": [{"message": {"content": "import requests"}}]})
        self.assertEqual(parse_response_text("openai_compat", raw), "import requests")

    def test_run_catalog_writes_jsonl_manifest_and_resumes_cleanly(self) -> None:
        calls: list[tuple[str, str]] = []

        def fake_transport(url, payload, headers, timeout):
            prompt = payload["prompt"]
            calls.append((url, prompt))
            # Simulate 1 transient failure on the 3rd call of the first run
            if len(calls) == 3:
                return 503, "", "HTTP 503: Service Unavailable"
            return 200, json.dumps({"response": f"```python\nimport requests\n```\n# len={len(prompt)}"}), None

        clock = iter([i * 0.25 for i in range(100)])
        cfg = RunConfig(run_id="pilot-001", backend="ollama", model_id="qwen2.5-coder:7b")

        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "pilot_run.jsonl"

            # First run: 15 prompts, 1 transient error -> 14 ok, 1 error
            summary1 = run_catalog(
                self.pilot, cfg, out, transport=fake_transport, monotonic_fn=lambda: next(clock)
            )
            self.assertEqual(summary1["ok"], 14)
            self.assertEqual(summary1["errors"], 1)
            self.assertEqual(summary1["skipped_from_resume"], 0)
            self.assertEqual(summary1["sha256"], hashlib.sha256(out.read_bytes()).hexdigest())

            # Simulate power-cut truncated trailing line
            with out.open("a", encoding="utf-8") as fh:
                fh.write('{"task_id": "BA-PY-001", "status": "ok"')  # broken JSON

            # Resume run: should skip the 14 'ok' entries and retry ONLY the 1 failed prompt
            completed_before = load_completed_keys(out)
            self.assertEqual(len(completed_before), 14)

            summary2 = run_catalog(
                self.pilot, cfg, out, transport=fake_transport, monotonic_fn=lambda: next(clock)
            )
            self.assertEqual(summary2["skipped_from_resume"], 14)
            self.assertEqual(summary2["ok"], 1)
            self.assertEqual(summary2["errors"], 0)
            self.assertEqual(len(load_completed_keys(out)), 15)

    def test_api_key_sent_in_header_never_saved_in_output(self) -> None:
        secret = "sk-test-super-secret-value-12345"
        seen_auth: list[str] = []

        def fake_transport(url, payload, headers, timeout):
            seen_auth.append(headers.get("Authorization", ""))
            return 200, json.dumps({"choices": [{"message": {"content": "import json"}}]}), None

        cfg = RunConfig(
            run_id="api-001",
            backend="openai_compat",
            model_id="commercial-test",
            endpoint_url="https://api.example.com/v1/chat/completions",
            api_key_env="BABELAUDIT_TEST_KEY",
        )
        small_catalog = {"tasks": [self.pilot["tasks"][0]]}

        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "api.jsonl"
            with mock.patch.dict(os.environ, {"BABELAUDIT_TEST_KEY": secret}):
                run_catalog(small_catalog, cfg, out, languages=("en",), transport=fake_transport)
            self.assertEqual(seen_auth, [f"Bearer {secret}"])
            self.assertNotIn(secret, out.read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
