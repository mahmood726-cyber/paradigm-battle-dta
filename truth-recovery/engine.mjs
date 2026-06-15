// engine.mjs -- pooling cores from paradigm-battle-dta.
//
// IMPORTANT: the project's flagship method, `modern_bivariate_mle`
// (simulation.py:31), is a genuine 5-parameter bivariate-normal random-effects
// MLE solved with scipy.optimize.minimize + scipy.stats.multivariate_normal. It
// is NOT the closed-form DerSimonian-Laird `improvedBivariatePool` of the swept
// siblings -- it is a distinct estimator and cannot be faithfully reproduced in
// pure JS (the numerical optimizer + MVN logpdf are irreducibly scipy). The
// truth-recovery MEASUREMENT therefore runs against the REAL Python engine in
// `harness.py`, which imports simulation.py verbatim.
//
// This file ports only the pure, dependency-free competitor it ships --
// `ems_invention` (simulation.py:52), the "INVENTION" the certification claims is
// superior -- so it can be unit-checked standalone, plus shared logit helpers.

const logit = (p) => Math.log(p / (1 - p));
const invLogit = (l) => 1 / (1 + Math.exp(-l));

// VERBATIM port of simulation.py::ems_invention
// "Simple weighted barycenter": sqrt(total-N)-weighted mean of per-study
// sensitivity and specificity on the PROBABILITY scale (not logit), 0.5 cc.
function emsInvention(studies) {
  let swS = 0, swSp = 0, sw = 0;
  for (const st of studies) {
    const tp = st.tp + 0.5, fp = st.fp + 0.5, fn = st.fn + 0.5, tn = st.tn + 0.5;
    const s = tp / (tp + fn);
    const sp = tn / (tn + fp);
    const w = Math.sqrt(tp + fp + fn + tn);
    swS += w * s; swSp += w * sp; sw += w;
  }
  return { sens: swS / sw, spec: swSp / sw };
}

export { emsInvention, logit, invLogit };
