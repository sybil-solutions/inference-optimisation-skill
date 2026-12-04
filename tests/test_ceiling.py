import json
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "skills/inference-optimisation/scripts"))
from ceiling import decode_ceiling


class DecodeCeilingTests(unittest.TestCase):
    def test_c1_matches_captured_original_results(self):
        model = json.loads((ROOT / "skills/inference-optimisation/examples/ceiling-ornith-b390.json").read_text())
        # Captured by executing the original fda968e formula before patching it.
        original = [
            [68.0445977784421, 57.97337229574131, 38.45765050883083, 26.543691299030616],
            [88.44925512988563, 78.28897581020348, 56.16765837466264, 40.797388911449055],
            [101.98009746444339, 92.36120421514222, 69.79151771141154, 52.64035741169801],
        ]
        for spec, expected in zip(model["spec"], original):
            actual = [decode_ceiling(model, spec["drafts"], spec["accept"], ctx, 1)
                      for ctx in model["contexts"]]
            self.assertEqual(actual, expected)

    def test_aggregate_is_n_times_per_stream(self):
        model = {"bandwidth_gbs": 100, "dense_gb": 2, "lm_head_gb": 0.5,
                 "experts_gb": 8, "top_k": 2, "n_experts": 8,
                 "kv_bytes_per_token": 10000, "draft_layer_gb": 0.1, "draft_head_gb": 0.2}
        for n in (1, 2, 4, 8):
            for drafts, accept in ((0, 1), (1, 1.7), (2, 2.3)):
                for ctx in (0, 32768):
                    batch_bytes = 2.5 + 8 * (1 - 0.75 ** ((drafts + 1) * n))
                    batch_bytes += n * 10000 * ctx / 1e9 + drafts * n * 0.3
                    step_seconds = batch_bytes / 100
                    per_stream = accept / step_seconds
                    self.assertAlmostEqual(decode_ceiling(model, drafts, accept, ctx, n), n * per_stream)

    def test_shared_dense_weights_scale_linearly(self):
        model = {"bandwidth_gbs": 100, "dense_gb": 2, "lm_head_gb": 0.5}
        self.assertEqual(decode_ceiling(model, 0, 1, n=4), 4 * decode_ceiling(model, 0, 1))
