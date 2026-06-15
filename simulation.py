import numpy as np
import pandas as pd
import json
from pathlib import Path
from scipy.optimize import minimize
from scipy.stats import multivariate_normal

PROJECT_ROOT = Path(__file__).resolve().parent
CERTIFICATION_PATH = PROJECT_ROOT / "certification.json"

def inv_logit(l): return 1 / (1 + np.exp(-l))
def logit(p): return np.log(p / (1 - p))

def simulate_fractured_dta(k=30, rng=None):
    rng = rng or np.random.default_rng()
    # Cluster A (Low Sens, High Spec)
    m1 = [0.4, 3.0] 
    # Cluster B (High Sens, Low Spec)
    m2 = [2.2, 0.5]
    results = []
    for i in range(k):
        m = m1 if rng.random() > 0.5 else m2
        n = 500
        l_s, l_sp = rng.multivariate_normal(m, [[0.1, 0], [0, 0.1]])
        s, sp = inv_logit(l_s), inv_logit(l_sp)
        tp = rng.binomial(int(n*0.2), s)
        tn = rng.binomial(int(n*0.8), sp)
        results.append({'tp':tp, 'fp':int(n*0.8)-tn, 'fn':int(n*0.2)-tp, 'tn':tn})
    return pd.DataFrame(results)

def modern_bivariate_mle(df):
    """
    MODERN: Simplified Bivariate Normal Random Effects MLE.
    Assumes fixed within-study variances (Normal Approx).
    """
    tp, fp, fn, tn = df['tp']+0.5, df['fp']+0.5, df['fn']+0.5, df['tn']+0.5
    y = np.column_stack([logit(tp/(tp+fn)), logit(tn/(tn+fp))])
    
    def neg_log_lik(params):
        mu_s, mu_sp, log_s1, log_s2, rho_logit = params
        s1, s2 = np.exp(log_s1), np.exp(log_s2)
        rho = np.tanh(rho_logit)
        cov = [[s1**2, rho*s1*s2], [rho*s1*s2, s2**2]]
        try:
            rv = multivariate_normal([mu_s, mu_sp], cov)
            return -np.sum(rv.logpdf(y))
        except: return 1e10

    res = minimize(neg_log_lik, [1, 2, 0, 0, 0])
    return res.x[0], res.x[1] # Pooled logit sens, spec

def ems_invention(df):
    # Simple weighted barycenter
    tp, fp, fn, tn = df['tp']+0.5, df['fp']+0.5, df['fn']+0.5, df['tn']+0.5
    s, sp = tp/(tp+fn), tn/(tn+fp)
    w = np.sqrt(tp+fp+fn+tn)
    return np.average(s, weights=w), np.average(sp, weights=w)


def build_certification(modern_point, invention_point, true_modern,
                        true_invention=None, tol=0.005):
    """Data-driven certification verdict.

    The verdict is COMPUTED from the measured sensitivity bias of each estimator,
    never hardcoded. To fix the estimand mismatch, each estimator is graded against
    its OWN estimand on the sensitivity axis:

      - MODERN (bivariate MLE) pools on the logit scale -> its estimand is
        expit(mean logit).  Pass this as `true_modern`.
      - INVENTION (EMS barycenter) pools on the probability scale -> its estimand
        is mean(probabilities).  Pass this as `true_invention`.

    Grading the MLE against the probability-mean target (the old behaviour) charged
    it for an estimand mismatch, not for estimator failure. If `true_invention` is
    omitted, both estimators are graded against the single common `true_modern`
    target (legacy behaviour).

    robustness_premium = |modern_bias| - |invention_bias|, so a POSITIVE value means
    INVENTION is closer to its target. The verdict is derived from its sign with a
    `tol`-wide dead-band for ties.
    """
    if true_invention is None:
        true_invention = true_modern
    modern_bias = abs(modern_point[0] - true_modern)
    invention_bias = abs(invention_point[0] - true_invention)
    premium = round(modern_bias - invention_bias, 4)
    if abs(premium) < tol:
        verdict = "TIE"
    elif premium > 0:
        verdict = "INVENTION_SUPERIOR"
    else:
        verdict = "MODERN_SUPERIOR"
    return {
        "verdict": verdict,
        "robustness_premium": premium,
        "modern_bias_vs_own_estimand": round(modern_bias, 4),
        "invention_bias_vs_own_estimand": round(invention_bias, 4),
        "modern_estimand_sens": round(true_modern, 4),
        "invention_estimand_sens": round(true_invention, 4),
        "notes": ("Verdict computed from measured sensitivity bias; each estimator "
                  "graded against its own estimand (MLE: expit(mean logit); "
                  "EMS: mean of probabilities). Not a constant."),
    }


def write_outputs(cert, project_root=PROJECT_ROOT):
    certification_path = Path(project_root) / CERTIFICATION_PATH.name
    certification_path.write_text(json.dumps(cert, indent=2, sort_keys=True), encoding="utf-8")
    return certification_path


def main(seed=42, project_root=PROJECT_ROOT):
    rng = np.random.default_rng(seed)
    df = simulate_fractured_dta(k=50, rng=rng)

    m_s, m_sp = modern_bivariate_mle(df)
    modern_pt = [inv_logit(m_s), inv_logit(m_sp)]
    
    # Run Invention (EMS Point)
    i_s, i_sp = ems_invention(df)

    # Two DISTINCT estimands -- the comparison hinges on which one you pick.
    # EMS pools on the probability scale -> targets the mean of cluster probabilities.
    true_s_probmean = (inv_logit(0.4) + inv_logit(2.2)) / 2
    true_sp_probmean = (inv_logit(3.0) + inv_logit(0.5)) / 2
    # The MLE pools on the logit scale -> targets expit(mean logit).
    true_s_logitmean = inv_logit((0.4 + 2.2) / 2)
    true_sp_logitmean = inv_logit((3.0 + 0.5) / 2)

    print(f"THE BATTLE VERDICT (Manifold Fractures):")
    print(f" - EMS estimand (prob-mean):   Se={true_s_probmean:.3f}, Sp={true_sp_probmean:.3f}")
    print(f" - MLE estimand (logit-mean):  Se={true_s_logitmean:.3f}, Sp={true_sp_logitmean:.3f}")
    print(f" - MODERN (Bivariate): {modern_pt[0]:.3f}, {modern_pt[1]:.3f} "
          f"(Se bias vs own estimand: {abs(modern_pt[0]-true_s_logitmean):.3f})")
    print(f" - INVENTION (EMS): {i_s:.3f}, {i_sp:.3f} "
          f"(Se bias vs own estimand: {abs(i_s-true_s_probmean):.3f})")

    # Grade each estimator against its OWN estimand (fixes the estimand mismatch).
    cert = build_certification(modern_pt, (i_s, i_sp),
                               true_modern=true_s_logitmean,
                               true_invention=true_s_probmean)
    print(f" - VERDICT: {cert['verdict']} (robustness_premium={cert['robustness_premium']})")
    write_outputs(cert, project_root=project_root)
    return {"dataframe": df, "certification": cert}


if __name__ == "__main__":
    main()
