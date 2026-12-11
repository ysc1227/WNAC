"""Validate portable README artwork without fetching any external images."""

import base64
import hashlib
from pathlib import Path
import re
import struct
import unittest
import xml.etree.ElementTree as ET

from scripts.release.prepare_readme_assets import BADGES, badge_svg, figure_svg


ROOT = Path(__file__).resolve().parents[1]
SVG = "{http://www.w3.org/2000/svg}"
HREF = "{http://www.w3.org/1999/xlink}href"


class ReadmeAssetTests(unittest.TestCase):
    def test_badge_labels_and_dimensions(self):
        for name, values in BADGES.items():
            with self.subTest(name=name):
                path = ROOT / "assets/badges" / f"{name}.svg"
                self.assertEqual(path.read_text(), badge_svg(*values))
                root = ET.fromstring(path.read_text())
                self.assertEqual(root.attrib["height"], "38")
                self.assertEqual(root.find(SVG + "title").text, values[1])
                self.assertIsNone(root.find(".//" + SVG + "script"))

    def test_paper_figure_is_unchanged_and_has_white_canvas(self):
        text = (ROOT / "assets/figures/wnac-overview.svg").read_text()
        root = ET.fromstring(text)
        self.assertEqual(root.find(SVG + "rect").attrib["fill"], "#ffffff")
        image = root.find(SVG + "image")
        encoded = image.attrib[HREF].removeprefix("data:image/png;base64,")
        data = base64.b64decode(encoded, validate=True)
        self.assertTrue(data.startswith(b"\x89PNG\r\n\x1a\n"))
        width, height = struct.unpack(">II", data[16:24])
        self.assertEqual((width, height), (4567, 2257))
        self.assertIn(hashlib.sha256(data).hexdigest(), text)
        self.assertEqual(text, figure_svg(data))
        self.assertIsNone(root.find(".//" + SVG + "script"))

    def test_readme_image_paths_and_resource_links(self):
        readme = (ROOT / "README.md").read_text()
        for path in re.findall(r'<img\s+[^>]*src="([^"]+)"', readme):
            self.assertTrue((ROOT / path).is_file(), path)
        self.assertIn('href="https://ysc1227.github.io/WNAC-demo/"', readme)
        self.assertIn('href="docs/REPRODUCIBILITY.md"', readme)
        self.assertNotIn("img.shields.io", readme)

    def test_paper_placeholder_points_to_the_proceedings_notice(self):
        readme = (ROOT / "README.md").read_text()
        self.assertIn('href="#paper"', readme)
        self.assertIn('src="assets/badges/paper.svg"', readme)
        self.assertIn("## Paper\n", readme)
        self.assertIn("official proceedings link", readme)

    def test_models_link_marks_the_private_prerelease(self):
        readme = (ROOT / "README.md").read_text()
        self.assertIn('href="https://huggingface.co/Ochodus/WNAC"', readme)
        self.assertIn('src="assets/badges/models.svg"', readme)
        self.assertIn("currently private", readme)
        self.assertIn("CC BY-NC 4.0", readme)


if __name__ == "__main__":
    unittest.main()
