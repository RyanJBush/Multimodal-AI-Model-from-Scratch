"""Frozen renderer holdout structure and isolation checks."""
import unittest
from collections import Counter, defaultdict
from pathlib import Path

from fixture import digest, load_fixture, read_json
from renderer_holdout import CONDITIONS, scenes

ROOT = Path(__file__).resolve().parent


class RendererHoldoutTests(unittest.TestCase):
    def test_frozen_pixels_are_new_and_answer_pairs_remain_balanced(self):
        data = ROOT / "recorded/data"
        freeze = read_json(ROOT / "recorded/renderer-v2/protocol.json")
        rows, images, manifest = scenes(data, freeze["seed"], freeze["blocks"])
        self.assertEqual(manifest, freeze["scene_manifest_sha256"])
        _, original = load_fixture(data)
        historical_pixels = {v["sha256"] for f in original for v in f["views"]}
        self.assertFalse(historical_pixels & {digest(img.tobytes()) for img in images.values()})
        for cond in CONDITIONS:
            subset = [r for r in rows if r["condition"] == cond]
            by_image, by_question = defaultdict(list), defaultdict(list)
            for row in subset:
                by_image[row["image"]].append(row["label"])
                by_question[row["family"], row["question"]].append(row["label"])
            self.assertEqual(set(Counter((r["shape"], r["label"]) for r in subset).values()), {24})
            for pairs in (by_image, by_question):
                self.assertEqual(len(pairs), 144)
                self.assertTrue(all(len(pair) == len(set(pair)) == 2 for pair in pairs.values()))
