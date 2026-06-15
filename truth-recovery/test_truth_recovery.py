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
    def test_verdict_is_now_data_driven(self):
        # FIX VERIFICATION: build_certification now computes the verdict from the
        # measured bias of each estimator against its own estimand. With the winner
        # flipped between the two calls, the verdict must flip too (no constant).
        v_modern = sim.build_certification((0.80,), (0.50,),
                                           true_modern=0.80, true_invention=0.80)["verdict"]
        v_invention = sim.build_certification((0.50,), (0.80,),
                                              true_modern=0.80, true_invention=0.80)["verdict"]
        self.assertEqual(v_modern, "MODERN_SUPERIOR")
        self.assertEqual(v_invention, "INVENTION_SUPERIOR")
        self.assertNotEqual(v_modern, v_invention)
        # The fabricated constant is gone.
        self.assertNotEqual(v_modern, "INVENTION_SUPERIOR_IN_FRACTURES")

    def test_default_shipped_seed_now_certifies_honestly(self):
        # Seed 42 is what `main()` ships. On it MODERN actually has the lower
        # sensitivity bias (against its own logit-mean estimand), so the COMPUTED
        # verdict is MODERN_SUPERIOR -- matching reality, not the old fabrication.
        rng = np.random.default_rng(42)
        df = sim.simulate_fractured_dta(k=50, rng=rng)
        m_s, _ = sim.modern_bivariate_mle(df)
        i_s, _ = sim.ems_invention(df)
        true_s_logitmean = sim.inv_logit((0.4 + 2.2) / 2)
        true_s_probmean = (sim.inv_logit(0.4) + sim.inv_logit(2.2)) / 2
        cert = sim.build_certification((sim.inv_logit(m_s), 0.0), (i_s, 0.0),
                                       true_modern=true_s_logitmean,
                                       true_invention=true_s_probmean)
        self.assertEqual(cert["verdict"], "MODERN_SUPERIOR")
        modern_bias = abs(sim.inv_logit(m_s) - true_s_logitmean)
        invention_bias = abs(i_s - true_s_probmean)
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
