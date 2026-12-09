# Report & Key Analysis Outputs

This folder contains the Quarto report ([Report.qmd](Report.qmd)), rendered PDF ([Report.pdf](Report.pdf)), figures ([figures/](figures/)), and copies of the primary analysis outputs ([key_outputs/](key_outputs/)) referenced in the report.

*(The full set of pipeline outputs lives in [../analysis/outputs/](../analysis/outputs/).)*

## Mapping Outputs to `Report.qmd`

| Report Section / Table | Source File in `key_outputs/` | What It Provides |
| :--------------------- | :---------------------------- | :--------------- |
| Corpus Overview (Methodology) | `corpus_summary.csv` | Subcorpus word counts, article counts, and outlet totals |
| Table 1 (`#tbl-agency`) & Overall Agency | `actor_role_summary.csv` | Actor vs. Goal counts and percentages by focal group |
| Table 2 (`#tbl-verbs`) & Transatlantic Verb Comparisons | `top_goal_verbs_comparison.csv` | Top Goal verbs, raw counts, `pmw` rates, and target breakdowns |
| SFL Process Shares (Results & Discussion) | `sfl_process_distribution.csv`, `sfl_actor_goal_summary.csv` | Material, Verbal, Mental, and Relational shares by group and role |
| Dyadic Interactions (e.g., `EU_Regulators -> Tech_Firms`) | `dyadic_interactions.csv` | Who-acts-upon-whom verb counts and `pmw` rates (e.g., *fine*) |
| Table 3 (`#tbl-protect`) | *(Derived via `analysis/cads_query.py` on `transitivity_instances.parquet`)* | Syntactic subject realization in clauses where *protect* is the Goal verb |
