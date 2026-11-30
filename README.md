# TB Undernutrition Serum Proteomics

Computational companion for **Serum nutritional-metabolic remodeling during tuberculosis treatment across BMI-defined undernutrition strata: A longitudinal proteomic reanalysis**.

## Scientific scope

This is a hypothesis-generating secondary reanalysis of a longitudinal serum proteomics resource from 30 adults with pulmonary tuberculosis and durable cure. The exploratory 36-protein nutritional-metabolic PC1 summary represents one dimension of a multidimensional protein space, not a validated clinical recovery scale. The failure to detect robust BMI-by-time interactions does not establish equivalence. Reviewer-requested analyses are post hoc.

## Data access

Source-study mass-spectrometry data: ProteomeXchange/PRIDE **PXD040546**, MassIVE **MSV000091392**. The collaborator-supplied processed abundance data, participant-linked clinical metadata, sample-channel mappings, and participant-level derived scores are not redistributed. Access to the raw MS deposits alone is not sufficient to regenerate every reported analysis. See [DATA_ACCESS.md](DATA_ACCESS.md).

## Workflow

- `scripts/` and `resources/`: historical analytical workflow and participant-independent curated module mapping.
- `results/aggregate_module_results/` and `results/recovery_axis/`: historical sanitized aggregate results (historical directory and variable names retained for reproducibility).
- `figures/`: historical locked figure.
- `scripts/reviewer_revision/`: first-round reviewer-requested analyses; see [REVIEWER_REVISION.md](REVIEWER_REVISION.md).
- `scripts/reviewer_revision_second_round/`: second-round sensitivity analyses and independent numerical verification; see [execution contract](scripts/reviewer_revision_second_round/README.md).
- `data_templates/`: generic input templates, not participant records.
- `provenance/`: historical release provenance and the successor manifest. Historical checksum records are retained for their original scope; the successor manifest describes the new release tree.

## Release lineage

The second-round computational companion extends the immutable [v1.1.0 release](https://github.com/rmaghembe1/tb-undernutrition-proteomics/releases/tag/v1.1.0) (commit `479918a4514a70abf8c3b159c93202dd0c45e5c3`, Zenodo version DOI https://doi.org/10.5281/zenodo.24466602). The earlier v1.0.0 release remains available at https://doi.org/10.5281/zenodo.22692544.

For the exact successor release, consult the GitHub Releases page and the associated version-specific archive. Do not infer the successor archive DOI from either historical DOI. The original and first-round scripts, public aggregate tables, and archived releases remain historical records.

## Licensing and citation

Python scripts are provided under the MIT License. Original non-code repository material is under CC BY 4.0 where the contributors are authorized to grant those rights; see `LICENSE` and `LICENSES/`. This license does not confer rights to obtain or redistribute collaborator-controlled data. Cite the exact repository release and the associated research article separately; see `CITATION.cff`.
