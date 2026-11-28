"""Regression tests for aggregate decode throughput."""

import unittest

from ceiling import decode_ceiling


class DecodeCeilingTests(unittest.TestCase):
    model = dict(
        bandwidth_gbs=400,
        dense_gb=3.5,
        lm_head_gb=0.5,
        kv_bytes_per_token=125_000,
        draft_layer_gb=0.125,
        draft_head_gb=0.125,
    )

    def test_two_requests(self):
        self.assertAlmostEqual(decode_ceiling(self.model, 0, 1, n=2), 200)

    def test_two_requests_with_kv(self):
        self.assertAlmostEqual(decode_ceiling(self.model, 0, 1, ctx=4000, n=2), 160)

    def test_speculative_decode_with_kv(self):
        self.assertAlmostEqual(
            decode_ceiling(self.model, 2, 2.5, ctx=4000, n=2), 2000 / 6
        )

    def test_single_request(self):
        self.assertAlmostEqual(decode_ceiling(self.model, 0, 1), 100)


if __name__ == "__main__":
    unittest.main()
