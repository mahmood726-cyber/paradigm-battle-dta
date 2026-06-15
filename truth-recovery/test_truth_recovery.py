"""pytest / unittest-style assertions for paradigm-battle-dta truth recovery.

Run: python -m pytest truth-recovery/test_truth_recovery.py
or:  python -m unittest -v
"""
import sys
import unittest
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
import simulation as sim  # noqa: E402
from harness import run  # noqa: E402

R = run(n_seeds=120, k=50, seed0=10000)


class TruthRecovery(unittest.TestCase):
    def test_hardcoded_verdict_is_data_independent(self):
        # build_certification returns the SAME verdict string regardless of inputs
        # -> the certification is fabricated, not measured.
        v1 = sim.build_certification((0.1,), (0.9,), 0.5)["verdict"]
        v2 = sim.build_certification((0.99,), (0.01,), 0.5)["verdict"]
        self.assertEqual(v1, v2)
        self.assertEqual(v1, "INVENTION_SUPERIOR_IN_FRACTURES")

    def test_default_shipped_seed_contradicts_the_verdict(self):
        # Seed 42 is what `main()` ships; on it MODERN actually beats INVENTION on
        # sensitivity, directly contradicting the hardcoded verdict.
        rng = np.random.default_rng(42)
        df = sim.simulate_fractured_dta(k=50, rng=rng)
        m_s, _ = sim.modern_bivariate_mle(df)
        i_s, _ = sim.ems_invention(df)
        true_s = (sim.inv_logit(0.4) + sim.inv_logit(2.2)) / 2
        modern_bias = abs(sim.inv_logit(m_s) - true_s)
        invention_bias = abs(i_s - true_s)
        self.assertLess(modern_bias, invention_bias)  # MODERN wins on this seed

    def test_invention_lower_average_error_for_stated_estimand(self):
        # On the repo's OWN bimodal DGP + mean-of-probabilities estimand, EMS does
        # have lower average error -- the directional claim is supported on average.
        self.assertLess(R["invention_mae_sens"], R["modern_mae_sens"])
        self.assertLess(R["invention_mae_spec"], R["modern_mae_spec"])

    def test_claim_is_probabilistic_not_universal(self):
        # ...but it is NOT "MLE breaks": INVENTION wins on Se in a clear MAJORITY of
        # seeds, not all -> the deterministic verdict overstates a stochastic edge.
        self.assertGreater(R["invention_wins_sens_frac"], 0.5)
        self.assertLess(R["invention_wins_sens_frac"], 0.95)

    def test_modern_mle_is_near_unbiased_for_its_own_logit_estimand(self):
        # The MLE targets expit(mean logit), NOT mean-of-probs. Most of its scored
        # "bias" on Sp is estimand mismatch: |0.852 - 0.788| ~= 0.064 of the 0.065
        # Sp MAE. Demonstrate the two estimands genuinely differ.
        true_prob_mean_sp = (sim.inv_logit(3.0) + sim.inv_logit(0.5)) / 2
        true_logit_mean_sp = sim.inv_logit((3.0 + 0.5) / 2)
        gap = abs(true_logit_mean_sp - true_prob_mean_sp)
        self.assertGreater(gap, 0.05)  # the targets are >0.05 apart -> mismatch real
        self.assertGreater(R["modern_mae_spec"], 0.04)  # MLE's scored Sp error ~ that gap


if __name__ == "__main__":
    unittest.main(verbosity=2)
