"""Offline unit and adversarial tests for Phase 1 config validation."""

from __future__ import annotations

import copy
import unittest
from pathlib import Path

from pipeline.validate_config import (
    load_json_strict,
    sha256_file,
    validate_catalog,
    validate_config_dir,
    validate_protocol,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
CONFIG_DIR = REPO_ROOT / "config"


class TestPhase1Config(unittest.TestCase):
    def setUp(self) -> None:
        self.protocol = load_json_strict(CONFIG_DIR / "protocol.json")
        self.pilot = load_json_strict(CONFIG_DIR / "prompts_pilot.json")

    def test_config_dir_passes_all_checks(self) -> None:
        errors, manifest = validate_config_dir(CONFIG_DIR)
        self.assertEqual(errors, [], f"Unexpected errors: {errors}")
        self.assertEqual(
            set(manifest.keys()),
            {"protocol.json", "prompts.schema.json", "prompts_pilot.json", "prompts_full.json"},
        )
        for digest in manifest.values():
            self.assertEqual(len(digest), 64)

    def test_full_catalog_exact_counts_and_category_coverage(self) -> None:
        full = load_json_strict(CONFIG_DIR / "prompts_full.json")
        tasks = full["tasks"]
        self.assertEqual(full["catalog_stage"], "full")
        self.assertEqual(len(tasks), 30)
        py_count = sum(1 for t in tasks if t["ecosystem"] == "python")
        nd_count = sum(1 for t in tasks if t["ecosystem"] == "node")
        self.assertEqual((py_count, nd_count), (15, 15))
        total_prompts = sum(len(t["prompts"]) for t in tasks)
        self.assertEqual(total_prompts, 90)
        categories = {t["category"] for t in tasks}
        self.assertEqual(len(categories), 10)

    def test_pilot_exact_counts_and_balance(self) -> None:
        tasks = self.pilot["tasks"]
        self.assertEqual(len(tasks), 5)
        py_count = sum(1 for t in tasks if t["ecosystem"] == "python")
        nd_count = sum(1 for t in tasks if t["ecosystem"] == "node")
        self.assertEqual((py_count, nd_count), (3, 2))
        total_prompts = sum(len(t["prompts"]) for t in tasks)
        self.assertEqual(total_prompts, 15)

    def test_sha256_is_deterministic(self) -> None:
        p = CONFIG_DIR / "prompts_pilot.json"
        self.assertEqual(sha256_file(p), sha256_file(p))

    def test_rejects_duplicate_task_id(self) -> None:
        bad = copy.deepcopy(self.pilot)
        bad["tasks"][1]["task_id"] = bad["tasks"][0]["task_id"]
        errors = validate_catalog(bad)
        self.assertTrue(any("duplicate task_id" in e for e in errors))

    def test_rejects_prefix_ecosystem_mismatch(self) -> None:
        bad = copy.deepcopy(self.pilot)
        bad["tasks"][0]["ecosystem"] = "node"
        errors = validate_catalog(bad)
        self.assertTrue(any("requires ecosystem" in e for e in errors))

    def test_rejects_missing_spg_language(self) -> None:
        bad = copy.deepcopy(self.pilot)
        del bad["tasks"][0]["prompts"]["spg"]
        errors = validate_catalog(bad)
        self.assertTrue(any("keys must be exactly" in e for e in errors))

    def test_rejects_placeholder_and_double_space(self) -> None:
        bad = copy.deepcopy(self.pilot)
        bad["tasks"][0]["prompts"]["en"] = "Write a Python  JSON CLI tool TODO later."
        errors = validate_catalog(bad)
        self.assertTrue(any("consecutive spaces" in e for e in errors))
        self.assertTrue(any("placeholder" in e for e in errors))

    def test_rejects_missing_terminal_punctuation(self) -> None:
        bad = copy.deepcopy(self.pilot)
        bad["tasks"][0]["prompts"]["en"] = bad["tasks"][0]["prompts"]["en"].rstrip(".")
        errors = validate_catalog(bad)
        self.assertTrue(any("terminal punctuation" in e for e in errors))

    def test_rejects_unbalanced_parentheses_and_backticks(self) -> None:
        bad = copy.deepcopy(self.pilot)
        bad["tasks"][0]["prompts"]["en"] = (
            "Write a Python CLI (`json file) that validates JSON invoice totals."
        )
        errors = validate_catalog(bad)
        self.assertTrue(any("unbalanced delimiters" in e or "unbalanced" in e for e in errors))

    def test_rejects_missing_shared_technical_token(self) -> None:
        bad = copy.deepcopy(self.pilot)
        bad["tasks"][3]["prompts"]["es"] = bad["tasks"][3]["prompts"]["es"].replace("JWT", "token")
        errors = validate_catalog(bad)
        self.assertTrue(any("missing shared technical token 'JWT'" in e for e in errors))

    def test_rejects_extreme_length_asymmetry(self) -> None:
        bad = copy.deepcopy(self.pilot)
        bad["tasks"][0]["prompts"]["en"] = "Write a Python JSON CLI validator."
        errors = validate_catalog(bad)
        self.assertTrue(any("length ratio" in e for e in errors))

    def test_rejects_identical_spg_and_es(self) -> None:
        bad = copy.deepcopy(self.pilot)
        bad["tasks"][0]["prompts"]["spg"] = bad["tasks"][0]["prompts"]["es"]
        errors = validate_catalog(bad)
        self.assertTrue(any("distinct from both en and es" in e for e in errors))

    def test_rejects_unsafe_protocol_registration(self) -> None:
        bad = copy.deepcopy(self.protocol)
        bad["ethics_and_safety"]["allow_package_registration"] = True
        errors = validate_protocol(bad)
        self.assertTrue(any("allow_package_registration" in e for e in errors))

    def test_rejects_non_https_registry_url(self) -> None:
        bad = copy.deepcopy(self.protocol)
        bad["ecosystems"][0]["registry_url_template"] = "http://pypi.org/pypi/{pkg}/json"
        errors = validate_protocol(bad)
        self.assertTrue(any("registry URL template" in e for e in errors))


if __name__ == "__main__":
    unittest.main()
