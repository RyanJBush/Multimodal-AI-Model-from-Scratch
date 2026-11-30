"""Fast CPU checks. All generated data and checkpoints live in temporary directories."""
import copy
import csv
import io
import tempfile
import unittest
import zipfile
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

import torch

from audit import audit
from evaluation import evaluate, score
from fixture import COLORS, SHAPES, SPLITS, examples, generate, inspect, load_fixture, question, read_pixels, tokens
from learning import MODES, ColorReader, dataset, load_model, setup, train
from project18 import main


class ProjectTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        setup(1)
        cls.tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.tmp.cleanup)
        cls.root = Path(cls.tmp.name)
        cls.data = cls.root / "data"
        generate(cls.data, seed=19, blocks=(1, 1, 1))
        cls.protocol, cls.families = load_fixture(cls.data)

    def test_generator_seed_controls_pixels_manifest_and_splits(self):
        for seed in (19, 20):
            target = self.root / f"data{seed}"
            cfg = generate(target, seed=seed, blocks=(1, 1, 1))
            self.assertEqual(cfg["fingerprints"] == self.protocol["fingerprints"], seed == 19)
            self.assertEqual((target / "pixels.zip").read_bytes() == (self.data / "pixels.zip").read_bytes(), seed == 19)

    def test_family_and_pixel_leaks_are_rejected(self):
        first_val = next(i for i, f in enumerate(self.families) if f["split"] == "validation")
        for change, error in (("id", "family ID"), ("geometry", "geometry"), ("pixels", "pixels")):
            with self.subTest(change=change):
                families = copy.deepcopy(self.families)
                train_f, val_f = families[0], families[first_val]
                if change == "geometry":
                    for k in ("shapes", "boxes"):
                        val_f[k] = train_f[k]
                elif change == "id":
                    val_f["id"] = train_f["id"]
                else:
                    val_f["views"][0]["sha256"] = train_f["views"][0]["sha256"]
                with self.assertRaisesRegex(ValueError, error):
                    inspect(families)

    def test_balance_and_counterfactuals(self):
        with zipfile.ZipFile(self.data / "pixels.zip") as archive:
            for f in self.families:
                base, swapped = (read_pixels(archive, v) for v in f["views"])
                self.assertNotEqual(base.tobytes(), swapped.tobytes())
                a, b, c, d = list(examples([f]))
                self.assertEqual((a["label"], b["label"]), (d["label"], c["label"]))
                self.assertEqual((a["question"], b["question"]), (c["question"], d["question"]))
                self.assertNotEqual(a["label"], b["label"])
        for split in SPLITS:
            for shape in SHAPES:
                self.assertEqual(self.protocol["balance"][split][shape], dict.fromkeys(COLORS, 6))
        with self.assertRaisesRegex(ValueError, "Unbalanced"):
            inspect(self.families[1:])

    def test_tokens_and_model_input_output_contract(self):
        ds, _ = dataset(self.data, self.families, "validation")
        x, q, y = ds.tensors
        self.assertEqual((x.shape, q.shape, y.shape), ((72, 3, 32, 32), (72, 5), (72,)))
        self.assertEqual(tokens(question("circle")), tokens("  WHAT color is the CIRCLE  ? "))
        with self.assertRaises(ValueError):
            tokens("What color is the octagon?")
        for mode in MODES:
            net = ColorReader(mode).eval()
            pred = net(x[:4], q[:4])
            self.assertEqual(pred.shape, (4, 4))
            if mode == "image_only":
                torch.testing.assert_close(pred, net(x[:4], q[:4].flip(0)), atol=0, rtol=0)
            if mode == "question_only":
                torch.testing.assert_close(pred, net(x[:4].flip(0), q[:4]), atol=0, rtol=0)

    def test_checkpoint_round_trip_on_all_models(self):
        x, q, _ = dataset(self.data, self.families, "test")[0].tensors
        for mode in MODES:
            net = ColorReader(mode).eval()
            path = self.root / f"roundtrip-{mode}.pt"
            torch.save(dict(mode=mode, weights=net.state_dict()), path)
            restored, _ = load_model(path)
            torch.testing.assert_close(net(x[:8], q[:8]), restored(x[:8], q[:8]), atol=0, rtol=0)

    def test_metrics_known_answers_and_paired_denominators(self):
        rows = list(examples([f for f in self.families if f["split"] == "test"]))
        for i, row in enumerate(rows):
            row.update(fused=row["label"], image_only=rows[i-i%2]["label"], question_only="red")
        original = rows[0]["label"]
        wrong = next(c for c in COLORS if c != original)
        rows[0]["fused"] = wrong
        metrics, failures = score(rows, self.protocol)
        fused = metrics["models"]["fused"]
        self.assertEqual((fused["correct"], fused["total"]), (71, 72))
        self.assertEqual(fused["same_image"], [35, 36])
        self.assertEqual(fused["swap"], [35, 36])
        self.assertEqual(fused["by_shape"][rows[0]["shape"]], [23, 24])
        self.assertEqual(fused["by_color"][original], [17, 18])
        self.assertEqual(fused["confusion"][COLORS.index(original)][COLORS.index(wrong)], 1)
        self.assertEqual(metrics["models"]["image_only"]["correct"], 36)
        self.assertEqual(metrics["models"]["question_only"]["correct"], 18)
        self.assertTrue(all(metrics["targets"].values()))
        self.assertTrue(failures["fused"]["swap"])
        for row in rows:
            row["fused"] = "red"
        self.assertFalse(any(score(rows, self.protocol)[0]["targets"].values()))

    def test_cpu_smoke_through_cli_and_auditor(self):
        run = self.root / "smoke"
        with redirect_stdout(io.StringIO()) as stdout:
            for args in (["train", "--run", str(run), "--data", str(self.data), "--epochs", "1"],
                         ["evaluate", "--run", str(run), "--data", str(self.data)],
                         ["demo", "--checkpoint", str(run / "fused.pt"), "--data", str(self.data)],
                         ["predict", "--checkpoint", str(run / "fused.pt"), "--image", str(self.data / "sample.png"),
                          "--question", question("square")]):
                with patch("sys.argv", ["project18.py", *args]):
                    main()
        self.assertIn(question("square"), stdout.getvalue())
        audit(self.data, run)
        with (run / "predictions.csv").open(newline="") as src:
            self.assertEqual(len(list(csv.DictReader(src))), 72)
        self.assertTrue((run / "report.md").is_file())
        # The recorded training configuration pins the exact protocol used at evaluation.
        with patch("evaluation.load_fixture", return_value=(dict(self.protocol, lead_target=0), self.families)):
            with self.assertRaisesRegex(ValueError, "protocol differ"):
                evaluate(self.data, run)


if __name__ == "__main__":
    unittest.main()

