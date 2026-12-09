# Local CADS & Transitivity Toolkit Reference

## Repository Layout

- `scraping/` — Media Cloud URL CSVs (`URLs/`), scraping & quality scripts, raw & filtered `.txt` corpora (`corpus_eu/`, `corpus_us/`), `corpus_log_filtered.csv`, and Sketch Engine exports (`XMLs/`).
- `analysis/` — Local CADS + semantic transitivity Python scripts and pre-computed tables (`analysis/outputs/`).
- `report/` — `Report.qmd`, rendered `Report.pdf` / `Report.tex`, and plots (`report/figures/`).

---

## 1. Terminal Queries While Writing (`analysis/cads_query.py`)

Run from the repository root:

```bash
# EU vs. US Word Sketch verb collocates (ranked by Sketch Engine's logDice)
# Actors: EU_Regulators | Tech_Firms | Citizens_Public
# Roles:  Actor | Goal
.venv/bin/python analysis/cads_query.py sketch --actor EU_Regulators --role Actor --top 15
.venv/bin/python analysis/cads_query.py sketch --actor Tech_Firms --role Goal --top 15
.venv/bin/python analysis/cads_query.py sketch --actor Citizens_Public --role Goal --top 15

# Lexical & verb keyness (Log-Likelihood G2 + Sketch Engine Simple Maths)
.venv/bin/python analysis/cads_query.py keyness --top 20
.venv/bin/python analysis/cads_query.py keyness --pos VERB --top 20

# Concordances filtered by syntax/semantics (--markdown formats quotes for Report.qmd)
.venv/bin/python analysis/cads_query.py kwic --corpus US --actor Tech_Firms --role Goal --verb force,require --markdown
.venv/bin/python analysis/cads_query.py kwic --actor Citizens_Public --role Goal --agentless --limit 10

# Actor -> Verb -> Goal dyads between two social actor groups
.venv/bin/python analysis/cads_query.py dyads --actor Tech_Firms --goal EU_Regulators --corpus US

# Raw regex KWIC search across all filtered article text files
.venv/bin/python analysis/cads_query.py raw-kwic "high-risk" --corpus EU --limit 15
```

---

## 2. Putting Tables & Figures into `report/Report.qmd`

`_environment` already adds `analysis/` to `PYTHONPATH`, so inside `report/Report.qmd` you can import `cads_query` directly or read `../analysis/outputs/*.csv`:

````markdown
```{python}
#| output: asis
from cads_query import side_by_side_sketch_table

tbl = side_by_side_sketch_table("Tech_Firms", role="Goal", top_n=10, min_freq=10)
print(tbl.to_markdown(index=False))
```
````

Or load any cached CSV in `analysis/outputs/`:

````markdown
```{python}
#| output: asis
import pandas as pd

df = pd.read_csv("../analysis/outputs/actor_role_summary.csv")
print(df[["actor_label", "corpus", "Actor_n", "Goal_n", "Actor_Goal_Ratio", "Agency_Share_Pct"]].to_markdown(index=False))
```
````

Embed any figure from `report/figures/`:

```markdown
![Caption text](figures/fig3_agency_salience.png){#fig-agency width=100%}
```

---

## 3. Re-running After Editing Wordlists or Plots

- Edit actor wordlists or SFL verb categories in `analysis/cads_config.py`, then re-run:
  ```bash
  .venv/bin/python analysis/run_cads_analysis.py
  .venv/bin/python analysis/generate_figures.py
  ```
