"""Offline release checks; no weights, network or accelerator needed."""
import os
from pathlib import Path
import subprocess
import sys
import unittest
from unittest.mock import patch

import serve_dsv41 as server


class ReleaseTests(unittest.TestCase):
    def test_inline_images(self):
        for record in ({"url": "data:image/png;base64,YWJj"}, {"source": {"data": "YWJj"}}):
            self.assertEqual(server._load_image_bytes(record), b"abc")

    def test_image_paths_require_opt_in(self):
        with patch.dict(os.environ, {"DSV41_TRUST_IMAGE_LOCATIONS": "0"}):
            with self.assertRaises(ValueError):
                server._load_image_bytes({"url": __file__})
        with patch.dict(os.environ, {"DSV41_TRUST_IMAGE_LOCATIONS": "1"}):
            self.assertEqual(server._load_image_bytes({"url": __file__}), Path(__file__).read_bytes())

    def test_no_url_fetch_by_default(self):
        with patch.dict(os.environ, {"DSV41_TRUST_IMAGE_LOCATIONS": "0"}), patch.object(server, "urlopen") as fetch:
            with self.assertRaises(ValueError):
                server._load_image_bytes({"source": {"url": "https://example.invalid/test.png"}})
            fetch.assert_not_called()

    def test_explicit_compiler_is_not_silently_replaced(self):
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            missing = str(Path(tmp) / "absent-compiler")
            r = subprocess.run([sys.executable, "tools/gen_bfp16_prefill_32t.py", "--out", str(Path(tmp) / "probe")],
                               env={**os.environ, "LOOM_COMPILE": missing}, capture_output=True, text=True)
            self.assertNotEqual(r.returncode, 0)
            self.assertIn(missing, r.stderr)
