"""Unit tests for smoothed FAO species log-prior decoding and visual confidence gating."""

from __future__ import annotations

import math
import unittest
from pathlib import Path

import numpy as np

from main import DEFAULT_PRIORS_PATH, load_species_priors, score_species_logits


class TestSpeciesLogPrior(unittest.TestCase):
    def setUp(self) -> None:
        self.vocab = ["BET", "FAW", "MAK", "SKJ", "SLT", "YFT"]
        self.log_prior, self.alpha, self.visual_floor = load_species_priors(
            self.vocab, priors_path=DEFAULT_PRIORS_PATH
        )

    def test_prior_breaks_ambiguous_tie_toward_common_species(self) -> None:
        # Uncommon "SLT" edges out "SKJ" visually by only 0.4 log-units
        seq_scores = np.array([-10.0, -10.0, -10.0, -2.0, -1.6, -10.0], dtype=np.float32)
        char_sums = np.array([-9.0, -9.0, -9.0, -1.2, -1.1, -9.0], dtype=np.float32)

        unweighted_code, _ = score_species_logits(
            seq_scores, char_sums, self.vocab, log_prior=self.log_prior, alpha=0.0
        )
        weighted_code, weighted_conf = score_species_logits(
            seq_scores, char_sums, self.vocab, log_prior=self.log_prior, alpha=self.alpha
        )
        self.assertEqual(unweighted_code, "SLT")
        self.assertEqual(weighted_code, "SKJ")
        self.assertGreater(weighted_conf, 0.7)

    def test_clear_rare_species_still_wins_over_common_species(self) -> None:
        # Clearly written "FAW" beats "SKJ" visually by 8 log-units
        seq_scores = np.array([-10.0, -0.3, -10.0, -8.3, -10.0, -10.0], dtype=np.float32)
        char_sums = np.array([-9.0, -0.15, -9.0, -7.5, -9.0, -9.0], dtype=np.float32)

        code, conf = score_species_logits(
            seq_scores,
            char_sums,
            self.vocab,
            log_prior=self.log_prior,
            alpha=self.alpha,
            visual_floor=self.visual_floor,
        )
        self.assertEqual(code, "FAW")
        self.assertGreater(conf, 0.99)

    def test_visual_floor_prevents_prior_confidence_inflation_on_blank_cells(self) -> None:
        # Blank/noisy cell: all candidates have terrible visual likelihood (char_sum = -9.0 -> vis_geom ~ 0.05)
        seq_scores = np.full(len(self.vocab), -12.0, dtype=np.float32)
        char_sums = np.full(len(self.vocab), -9.0, dtype=np.float32)

        _, ungated_conf = score_species_logits(
            seq_scores,
            char_sums,
            self.vocab,
            log_prior=self.log_prior,
            alpha=self.alpha,
            visual_floor=0.0,
        )
        _, gated_conf = score_species_logits(
            seq_scores,
            char_sums,
            self.vocab,
            log_prior=self.log_prior,
            alpha=self.alpha,
            visual_floor=self.visual_floor,
        )
        vis_geom = math.exp(-9.0 / 3.0)
        self.assertLess(vis_geom, self.visual_floor)
        self.assertGreater(ungated_conf, 0.30)
        self.assertLess(gated_conf, 0.15)
        self.assertLess(gated_conf, ungated_conf * 0.5)

    def test_missing_priors_file_falls_back_to_uniform(self) -> None:
        lp, alpha, vf = load_species_priors(self.vocab, priors_path=Path("does_not_exist.json"))
        self.assertEqual(alpha, 0.0)
        self.assertAlmostEqual(vf, 0.15)
        self.assertTrue(np.allclose(lp, -math.log(len(self.vocab))))


if __name__ == "__main__":
    unittest.main()
