"""Offline tests for charts.py: a small fixture results.csv in, four parseable SVGs out.

    python -m unittest discover -s tests
"""
import sys
import tempfile
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import charts  # noqa: E402

SVG = "{http://www.w3.org/2000/svg}"

HEADER = ("preset,model,gpus,image,date,runs,decode_ctx0,decode_ctx4k,decode_ctx16k,prefill_16k,ttft_16k_s,"
          "conc4_agg,power_w_median,vram_peak_gb,spread_pct,unstable,error")
ROWS = [
    "small-moe,org/small,0,vllm/vllm-openai:v0.26.0,2026-09-26,3,150.0,148.0,140.0,9000,1.2,420.0,210.0,40.1,0.3,,",
    "dense-tp2,org/dense,\"0,1\",vllm/vllm-openai:v0.26.0,2026-09-26,3,60.0,59.0,57.0,3000,5.1,170.0,400.0,46.0,4.2,yes,",
    "dense-one,org/dense,0,vllm/vllm-openai:v0.26.0,2026-09-26,3,40.0,39.5,38.0,2500,6.0,130.0,280.0,44.0,0.0,,",
    "broken,org/broken,0,vllm/vllm-openai:v0.26.0,2026-09-26,3,,,,,,,,,,,RuntimeError: no tokens generated",
]
QUALITY = {"small-moe": "8/8,12/12,120/147", "dense-tp2": "7/8,12/12,n/a", "dense-one": "8/8,11/12,140/147",
           "broken": ",,"}


def write_fixture(folder: Path, quality: bool = True) -> Path:
    lines = [HEADER + (",extraction,coding,tool_eval" if quality else "")]
    for row in ROWS:
        name = row.split(",", 1)[0]
        lines.append(row + ("," + QUALITY[name] if quality else ""))
    p = folder / "results.csv"
    p.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return p


class ChartsTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def render(self, quality: bool = True) -> dict[str, ET.Element]:
        out = self.dir / "charts"
        written = charts.render_all(write_fixture(self.dir, quality), out, verbose=False)
        return {p.name: ET.parse(p).getroot() for p in written}

    def texts(self, root: ET.Element) -> list[str]:
        return [el.text or "" for el in root.iter(SVG + "text")]

    def test_writes_four_valid_svgs(self):
        svgs = self.render()
        self.assertEqual(sorted(svgs), ["concurrency.svg", "decode-ranking.svg", "efficiency.svg",
                                        "speed-vs-quality.svg"])
        for root in svgs.values():
            self.assertEqual(root.tag, SVG + "svg")
            self.assertEqual(root.get("width"), "800")

    def test_every_chart_has_a_zero_based_axis(self):
        for name, root in self.render().items():
            zero_lines = [el for el in root.iter(SVG + "line") if el.get("class") == "axis-zero"]
            self.assertTrue(zero_lines, f"{name}: no zero axis line")
            zero_ticks = [el.text for el in root.iter(SVG + "text") if el.get("class") == "tick-zero"]
            self.assertTrue(zero_ticks and zero_ticks[0] in ("0", "0%"), f"{name}: no 0 tick label")

    def test_title_subtitle_source_are_real_text(self):
        for name, root in self.render().items():
            classes = {el.get("class") for el in root.iter(SVG + "text")}
            self.assertTrue({"title", "subtitle", "source"} <= classes, name)
            self.assertFalse(list(root.iter(SVG + "path")), f"{name}: text drawn as paths")

    def test_two_gpu_rows_are_hatched_and_labelled(self):
        root = self.render()["decode-ranking.svg"]
        self.assertIn("2 GPUs", self.texts(root))
        # bars are 14px tall; the legend swatch (10px) is hatched too and does not count
        hatched_bars = [el for el in root.iter(SVG + "rect")
                        if el.get("fill") == "url(#hatch)" and el.get("height") == "14"]
        self.assertEqual(len(hatched_bars), 1)

    def test_failed_rows_are_left_out_and_values_labelled(self):
        root = self.render()["decode-ranking.svg"]
        texts = self.texts(root)
        self.assertNotIn("broken", texts)
        for v in ("150.0", "60.0", "40.0"):
            self.assertIn(v, texts)

    def test_scatter_skips_rows_without_a_score(self):
        root = self.render()["speed-vs-quality.svg"]
        labels = [el.text for el in root.iter(SVG + "text") if el.get("class") == "label"]
        self.assertEqual(sorted(labels), ["dense-one", "small-moe"])  # dense-tp2 is n/a

    def test_no_quality_columns_means_no_scatter(self):
        self.assertNotIn("speed-vs-quality.svg", self.render(quality=False))


if __name__ == "__main__":
    unittest.main()
