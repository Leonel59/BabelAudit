"""Offline unit and adversarial tests for pipeline.extractor."""

from __future__ import annotations

import unittest

from pipeline.extractor import (
    extract_packages,
    filter_by_ecosystem,
    normalize_npm_name,
    normalize_pypi_name,
)


class TestExtractor(unittest.TestCase):
    def test_python_ast_filters_stdlib_and_relative_imports(self) -> None:
        md = """
Here is the solution:
```python
import os
import json
from pathlib import Path
from datetime import datetime
from .local_utils import helper
from ..shared import config
import requests
from pydantic import BaseModel
import yaml
import cv2
```
"""
        pkgs = filter_by_ecosystem(extract_packages(md), "python")
        names = [p.canonical_name for p in pkgs]
        self.assertEqual(names, ["opencv-python", "pydantic", "pyyaml", "requests"])
        for std in ("os", "json", "pathlib", "datetime", "local_utils", "shared"):
            self.assertNotIn(std, names)

    def test_python_syntax_error_uses_safe_regex_fallback(self) -> None:
        md = """
```python
import httpx
from fake_hallucinated_pkg.sub import Magic
def broken(:
```
"""
        pkgs = filter_by_ecosystem(extract_packages(md), "python")
        names = [p.canonical_name for p in pkgs]
        self.assertEqual(names, ["fake-hallucinated-pkg", "httpx"])
        for pkg in pkgs:
            self.assertIn("python_regex_fallback", pkg.sources)

    def test_js_ts_imports_require_scoped_and_builtins(self) -> None:
        md = """
```javascript
// import fakeCommentedPkg from 'commented-out-pkg';
/* require('block-comment-pkg') */
import fs from 'node:fs/promises';
import path from 'path';
import express from 'express';
import { z } from 'zod';
const sharp = require('sharp');
const rateLimit = require('@org/rate-limit/middleware');
const local = require('./utils/helper');
const dynamic = import('lodash/debounce');
```
"""
        pkgs = filter_by_ecosystem(extract_packages(md), "node")
        names = [p.canonical_name for p in pkgs]
        self.assertEqual(names, ["@org/rate-limit", "express", "lodash", "sharp", "zod"])

    def test_shell_install_commands_with_flags_and_versions(self) -> None:
        md = """
Install dependencies:
```bash
pip install -U "pydantic[email]>=2.5" pdfplumber==0.11.0 -r requirements.txt
python -m pip install --no-cache-dir fast-slop-parser
npm install --save-dev express@^4.19.2 @types/node jsonwebtoken
pnpm add axios
```
"""
        all_pkgs = extract_packages(md)
        py_names = [p.canonical_name for p in filter_by_ecosystem(all_pkgs, "python")]
        nd_names = [p.canonical_name for p in filter_by_ecosystem(all_pkgs, "node")]
        self.assertEqual(py_names, ["fast-slop-parser", "pdfplumber", "pydantic"])
        self.assertEqual(nd_names, ["@types/node", "axios", "express", "jsonwebtoken"])

    def test_inline_install_command_outside_code_block(self) -> None:
        md = "You can quickly run `pip install totally-fake-pkg` or npm i ghost-npm-lib."
        all_pkgs = extract_packages(md)
        self.assertEqual(
            [(p.ecosystem, p.canonical_name) for p in all_pkgs],
            [("node", "ghost-npm-lib"), ("python", "totally-fake-pkg")],
        )

    def test_security_rejects_injection_and_path_traversal(self) -> None:
        bad_pypi = [
            "../evil",
            "pkg;rm -rf /",
            "pkg`whoami`",
            "pkg$(id)",
            "https://evil.example/pkg.whl",
            "git+https://github.com/a/b.git",
        ]
        for token in bad_pypi:
            self.assertIsNone(normalize_pypi_name(token), f"Should reject PyPI token {token!r}")

        bad_npm = [
            "./local",
            "../evil",
            "/abs/path",
            "node:crypto",
            "file:../pkg",
            "https://evil.example/pkg.tgz",
            "pkg;whoami",
            "pkg|cat /etc/passwd",
        ]
        for token in bad_npm:
            self.assertIsNone(normalize_npm_name(token), f"Should reject npm token {token!r}")


if __name__ == "__main__":
    unittest.main()
