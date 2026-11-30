# Second-round reviewer-requested sensitivity analysis

## Scope and interpretation

All analyses in this directory are post hoc. The original preferred 36-protein PC1 remains the reference. The direct IgY14 exclusion removes ALBU_HUMAN, APOA1_HUMAN, APOA2_HUMAN, APOB_HUMAN and TRFE_HUMAN. A separate sensitivity additionally excludes APOE_HUMAN, a potential secondary depletion target described by Zhang et al. (2020), https://doi.org/10.1021/acs.jproteome.9b00607. This does not establish that ApoE was co-depleted in these specimens or that all secondary targets are known. Residual depletion bias cannot be excluded.

The 34-protein and 33-protein variants omit LEP/LEPR and APOA5/LEP/LEPR, respectively. Protein columns are standardized with population SD; missing standardized values are replaced by zero. PCA signs are aligned to the historical preferred loadings; no outcome-dependent protein selection is used. The reference and exclusion constructions are analyzed in the same 30 participants and 150 participant-visits, using categorical week and participant random intercepts. Model coefficients use the low-BMI stratum minus the comparison stratum. Common-offset models do not include BMI-by-time interaction. Additive study-cohort adjustment and REML sensitivity are explicitly labeled. Eight within-variant paired tests are BH corrected. Conditional Spearman percentile intervals resample 30 participants with replacement, retaining all five visits, using 5,000 draws and seed 20261130. PCA is not refitted in these bootstrap replicates. These are not confidence intervals for an independently validated construct.

## Authorized inputs (not distributed)

The program is deliberately specific to the original source cohort and its frozen reference construction. Positive controls check the reference loading and score reconstruction, historical effects and alternative constructions. Do not treat it as a general-purpose analysis pipeline.

- `--baseline`: original authorized baseline metadata TSV, with participant linkage, `spsmear0.adj`, `treatcat0.adj`, `STUDY`, `BLACK`, `FEMALE` (column aliases for the participant key are supported). The original coding is retained: smear `3+`, hard-to-treat `H`, REMOxTB `REMOX`.
- `--long`: authorized long normalized log2 protein abundance TSV, participant key, visit week, protein identifier, baseline BMI group and BMI. Supported aliases are documented in `compute()`.
- `--historical-scores`: authorized historical participant-visit table with `subject_id`, `timepoint`, `three_module_core_unique_protein_pc1`, `three_module_core_score_pc1`, and `core_plus_redox_unique_protein_pc1`.
- `--public-root`: repository root. The program reads the four S13, S14, S16 and S17 tables under `results/recovery_axis/` and checks exact historical Git blob identities.

Use the original authorized analytical inputs, not synthetic examples or the raw MS files in place of processed data. Local data-access authorization and input-byte provenance must be established by the analyst. The public code checks the public table identities and numerical positive controls; it does not confer access to private files. The independent audit verifies that the exact input bytes used match the run receipt. Keep all input paths, participant-level files, and local receipts containing source fingerprints in your controlled workspace.

## Environment and invocation

The original second-round computation and independent audit used Python 3.13.2, NumPy 2.3.2, pandas 2.3.3, SciPy 1.16.1, statsmodels 0.14.6. `requirements.txt` pins these direct dependencies (not a complete environment lock). The scripts use one BLAS/OpenMP thread. Use a new result path in an existing parent directory.

```bash
python -B scripts/reviewer_revision_second_round/second_round_analysis.py \
  --baseline "$BASELINE" --long "$LONG" --historical-scores "$SCORES" \
  --public-root . --out "$NEW_RESULTS" --preflight
python -B scripts/reviewer_revision_second_round/second_round_analysis.py \
  --baseline "$BASELINE" --long "$LONG" --historical-scores "$SCORES" \
  --public-root . --out "$NEW_RESULTS" --execute
python -B scripts/reviewer_revision_second_round/second_round_independent_qa.py \
  --baseline "$BASELINE" --long "$LONG" --historical-scores "$SCORES" \
  --public-root . --results "$NEW_RESULTS" --report "$NEW_QA_JSON"
```

No network calls or changes to source inputs are required. Seven aggregate TSV tables, the exact analysis driver, a local receipt and checksum manifest are produced in the new result directory. The QA program independently uses eigendecomposition, generalized least squares with recorded fitted covariance components, paired-effect calculations, BH correction, and participant-cluster rank bootstrap. It does not independently refit the covariance parameters or fit additional models. The QA JSON must be outside the result directory. No participant-level scores or sample records are exported. Outputs must be reviewed for disclosure before redistribution; they are not automatically uploaded or added to Git.

## Historical provenance

The first-round release remains v1.1.0, commit `479918a4514a70abf8c3b159c93202dd0c45e5c3`. The second-round code is a parameterized derivative of the authenticated local P2/P3 analysis and QA. Numerical functions were preserved while local path and archival handling were replaced. Historical variable/directory names containing `recovery_axis` remain for compatibility; the manuscript uses the neutral nutritional-metabolic PC1 terminology.
