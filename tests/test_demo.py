"""Static checks for the Slice C demo (no browser required)."""

import re
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
WEB = ROOT / "web"
WEB_FILES = [WEB / "index.html", WEB / "attention.js", WEB / "style.css"]


class DemoFilesTest(unittest.TestCase):
    def test_demo_files_exist_and_nonempty(self):
        for path in WEB_FILES:
            self.assertTrue(path.is_file(), f"missing {path}")
            self.assertGreater(path.stat().st_size, 0, f"empty {path}")

    def test_root_index_links_to_web(self):
        root_index = (ROOT / "index.html").read_text(encoding="utf-8")
        self.assertIn("web/", root_index)

    def test_simulation_label_present(self):
        html = (WEB / "index.html").read_text(encoding="utf-8").lower()
        self.assertIn("in-browser simulation", html)
        self.assertIn("synthetic", html)

    def test_no_external_resources(self):
        for path in WEB_FILES:
            text = path.read_text(encoding="utf-8")
            self.assertNotIn("http://", text, f"external URL in {path.name}")
            self.assertNotIn("https://", text, f"external URL in {path.name}")
            self.assertNotRegex(
                text,
                r'(?:src|href)\s*=\s*["\']//',
                f"protocol-relative external resource in {path.name}",
            )
            self.assertNotIn("@import", text, f"CSS import in {path.name}")

    def test_relative_asset_paths(self):
        html = (WEB / "index.html").read_text(encoding="utf-8")
        self.assertIn('href="style.css"', html)
        self.assertIn('src="attention.js"', html)

    def test_core_rules_mirrored_and_labelled(self):
        js = (WEB / "attention.js").read_text(encoding="utf-8")
        html = (WEB / "index.html").read_text(encoding="utf-8")
        # Floor, caps, EMA and fraud trust rules from CONTRACT.md.
        self.assertIn("FLOOR_FRACTION = 0.25", js)
        self.assertIn("MAX_SHARE = 0.6", js)
        self.assertIn("MAX_OWNER_SHARE = 0.8", js)
        self.assertIn("ALPHA = 0.35", js)
        self.assertIn("trust * 0.6", js)
        self.assertIn("invisible_interaction", js)
        self.assertIn("fairness floor", html.lower())

    def test_accessibility_hooks_present(self):
        html = (WEB / "index.html").read_text(encoding="utf-8")
        css = (WEB / "style.css").read_text(encoding="utf-8")
        self.assertIn('id="loading"', html)
        self.assertIn("aria-live", html)
        self.assertIn("prefers-reduced-motion", css)
        self.assertIn(":focus-visible", css)


if __name__ == "__main__":
    unittest.main()
