"""harness.py -- truth-recovery for paradigm-battle-dta.

The repo HARDCODES certification {"verdict": "INVENTION_SUPERIOR_IN_FRACTURES",
"notes": "Modern MLE breaks when Gaussian assumptions are violated by bimodal
clustering."}. That verdict does not depend on the data -- build_certification
returns the same string no matter what the numbers say. This harness measures
whether the claim is TRUE under the repo's OWN bimodal DGP and OWN estimand.

Method: import simulation.py verbatim, run a Monte Carlo over many seeds, and for
each seed compute the absolute error of MODERN (bivariate MLE) vs INVENTION (EMS
barycenter) against the repo's stated TRUE TARGET
  true_s  = mean( expit(0.4), expit(2.2) )   (arithmetic mean of cluster probs)
  true_sp = mean( expit(3.0), expit(0.5) )
We report mean |bias| and RMSE for both methods, on both Se and Sp, plus the
fraction of seeds in which INVENTION actually beats MODERN on sensitivity (the
axis the certification's robustness_premium is computed on).

TRUTH-FIRST: we report whatever the seeds say; no seed cherry-picking. Seeds are a
fixed contiguous block.
"""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import simulation as sim  # noqa: E402  -- the repo's own engine, verbatim


def stated_truth():
    true_s = (sim.inv_logit(0.4) + sim.inv_logit(2.2)) / 2
    true_sp = (sim.inv_logit(3.0) + sim.inv_logit(0.5)) / 2
    return true_s, true_sp


def own_estimands():
    """The two distinct sensitivity estimands the comparison hinges on."""
    s_probmean = (sim.inv_logit(0.4) + sim.inv_logit(2.2)) / 2  # EMS (prob scale)
    s_logitmean = sim.inv_logit((0.4 + 2.2) / 2)                # MLE (logit scale)
    return s_logitmean, s_probmean


def run(n_seeds=200, k=50, seed0=10000):
    true_s, true_sp = stated_truth()
    s_logitmean, s_probmean = own_estimands()
    mod_es, mod_esp, inv_es, inv_esp = [], [], [], []
    inv_wins_sens = 0
    n_ok = 0
    verdict_counts = {"MODERN_SUPERIOR": 0, "INVENTION_SUPERIOR": 0, "TIE": 0}
    verdicts_seen = set()
    for sd in range(seed0, seed0 + n_seeds):
        rng = np.random.default_rng(sd)
        df = sim.simulate_fractured_dta(k=k, rng=rng)
        try:
            m_s, m_sp = sim.modern_bivariate_mle(df)
            modern = (sim.inv_logit(m_s), sim.inv_logit(m_sp))
        except Exception:
            continue
        i_s, i_sp = sim.ems_invention(df)
        if not (np.isfinite(modern[0]) and np.isfinite(modern[1])):
            continue
        n_ok += 1
        em_s = abs(modern[0] - true_s)
        em_sp = abs(modern[1] - true_sp)
        ei_s = abs(i_s - true_s)
        ei_sp = abs(i_sp - true_sp)
        mod_es.append(em_s); mod_esp.append(em_sp)
        inv_es.append(ei_s); inv_esp.append(ei_sp)
        if ei_s < em_s:
            inv_wins_sens += 1
        # Data-driven verdict, each estimator graded against its OWN estimand.
        v = sim.build_certification(modern, (i_s, i_sp),
                                    true_modern=s_logitmean,
                                    true_invention=s_probmean)["verdict"]
        verdict_counts[v] += 1
        verdicts_seen.add(v)
    def rmse(e):
        return float(np.sqrt(np.mean(np.square(e))))
    return {
        "true_s": true_s, "true_sp": true_sp,
        "n_ok": n_ok,
        "modern_mae_sens": float(np.mean(mod_es)), "modern_mae_spec": float(np.mean(mod_esp)),
        "invention_mae_sens": float(np.mean(inv_es)), "invention_mae_spec": float(np.mean(inv_esp)),
        "modern_rmse_sens": rmse(mod_es), "invention_rmse_sens": rmse(inv_es),
        "modern_rmse_spec": rmse(mod_esp), "invention_rmse_spec": rmse(inv_esp),
        "invention_wins_sens_frac": inv_wins_sens / n_ok,
        # AFTER the fix: the verdict is computed per seed and is NO LONGER constant.
        "verdict_counts_own_estimand": verdict_counts,
        "verdict_is_data_driven": len(verdicts_seen) > 1,
    }


if __name__ == "__main__":
    r = run()
    print(f"stated TRUE target:  Se={r['true_s']:.3f}  Sp={r['true_sp']:.3f}   (n_ok={r['n_ok']})")
    print(f"MODERN (bivariate MLE)  MAE  Se={r['modern_mae_sens']:.4f}  Sp={r['modern_mae_spec']:.4f}"
          f"   RMSE Se={r['modern_rmse_sens']:.4f} Sp={r['modern_rmse_spec']:.4f}")
    print(f"INVENTION (EMS bary.)   MAE  Se={r['invention_mae_sens']:.4f}  Sp={r['invention_mae_spec']:.4f}"
          f"   RMSE Se={r['invention_rmse_sens']:.4f} Sp={r['invention_rmse_spec']:.4f}")
    print(f"INVENTION beats MODERN on Se in {100*r['invention_wins_sens_frac']:.1f}% of seeds")
    print(f"data-driven verdict (own-estimand grading) per seed: {r['verdict_counts_own_estimand']}")
    print(f"verdict is data-driven (not constant): {r['verdict_is_data_driven']}")
