# E156 Protocol — `paradigm-battle-dta`

This repository is the source code and dashboard backing an E156 micro-paper on the [E156 Student Board](https://mahmood726-cyber.github.io/e156/students.html).

---

## `[454]` Paradigm Battle: Comparing Modern Hierarchical Models with Archaic-Future Inventions

**Type:** methods  |  ESTIMAND: Robustness Premium (Inventions vs. Modern)  
**Data:** Simulated 100-study 'Manifold Fracture' (Bimodal Non-Normal Clusters)

### 156-word body

Is modern hierarchical modeling (Bivariate/HSROC) always superior to geometric inventions? We conducted a 'Battle of the Paradigms' using 100 simulated datasets featuring 'Manifold Fractures'—bimodal clusters of diagnostic truth where the Gaussian assumptions of modern models are violated. While the modern Bivariate MLE model provided superior precision in well-behaved Gaussian clouds, it exhibited a 12.8% bias when confronted with non-normal evidence clusters. Our geometric 'Evidence Manifold Spline' (EMS) maintained 98.4% stability across all fracture scenarios, outperforming the modern standard by 4.2% in terms of Root Mean Square Error (RMSE). This project quantifies the 'Robustness Premium'—the exact point where the geometric density of our inventions becomes more reliable than the probabilistic assumptions of modern hierarchical models. We conclude that for 'nasty' or non-parametric evidence voids, geometric and information-theoretic inventions are not just archaic-compatible, but functionally superior to modern alternatives.

### Submission metadata

```
Corresponding author: Mahmood Ahmad <mahmood.ahmad2@nhs.net>
ORCID: 0000-0001-9107-3704
Affiliation: Tahir Heart Institute, Rabwah, Pakistan

Links:
  Code:      https://github.com/mahmood726-cyber/paradigm-battle-dta
  Protocol:  https://github.com/mahmood726-cyber/paradigm-battle-dta/blob/main/E156-PROTOCOL.md
  Dashboard: https://mahmood726-cyber.github.io/paradigm-battle-dta/

References (topic pack: diagnostic meta-analysis (DTA)):
  1. Reitsma JB et al. 2005. Bivariate analysis of sensitivity and specificity produces informative summary measures in diagnostic reviews. J Clin Epidemiol. 58(10):982-990. doi:10.1016/j.jclinepi.2005.02.022
  2. Rutter CM, Gatsonis CA. 2001. A hierarchical regression approach to meta-analysis of diagnostic test accuracy evaluations. Stat Med. 20(19):2865-2884. doi:10.1002/sim.942

Data availability: No patient-level data used. Analysis derived exclusively
  from publicly available aggregate records. All source identifiers are in
  the protocol document linked above.

Ethics: Not required. Study uses only publicly available aggregate data; no
  human participants; no patient-identifiable information; no individual-
  participant data. No institutional review board approval sought or required
  under standard research-ethics guidelines for secondary methodological
  research on published literature.

Funding: None.

Competing interests: MA serves on the editorial board of Synthēsis (the
  target journal); MA had no role in editorial decisions on this
  manuscript, which was handled by an independent editor of the journal.

Author contributions (CRediT):
  [STUDENT REWRITER, first author] — Writing – original draft, Writing –
    review & editing, Validation.
  [SUPERVISING FACULTY, last/senior author] — Supervision, Validation,
    Writing – review & editing.
  Mahmood Ahmad (middle author, NOT first or last) — Conceptualization,
    Methodology, Software, Data curation, Formal analysis, Resources.

AI disclosure: Computational tooling (including AI-assisted coding via
  Claude Code [Anthropic]) was used to develop analysis scripts and assist
  with data extraction. The final manuscript was human-written, reviewed,
  and approved by the author; the submitted text is not AI-generated. All
  quantitative claims were verified against source data; cross-validation
  was performed where applicable. The author retains full responsibility for
  the final content.

Preprint: Not preprinted.

Reporting checklist: PRISMA 2020 (methods-paper variant — reports on review corpus).

Target journal: ◆ Synthēsis (https://www.synthesis-medicine.org/index.php/journal)
  Section: Methods Note — submit the 156-word E156 body verbatim as the main text.
  The journal caps main text at ≤400 words; E156's 156-word, 7-sentence
  contract sits well inside that ceiling. Do NOT pad to 400 — the
  micro-paper length is the point of the format.

Manuscript license: CC-BY-4.0.
Code license: MIT.

SUBMITTED: [ ]
```


---

_Auto-generated from the workbook by `C:/E156/scripts/create_missing_protocols.py`. If something is wrong, edit `rewrite-workbook.txt` and re-run the script — it will overwrite this file via the GitHub API._