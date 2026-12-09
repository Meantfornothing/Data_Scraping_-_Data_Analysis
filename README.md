# Exploring Transatlantic Media Framing of the EU AI Act

A Corpus-Assisted Discourse Studies (CADS) and Systemic Functional Linguistics (SFL) transitivity analysis comparing EU and US English-language news coverage of the EU AI Act (2021–2026).

## Repository Structure

```
.
├── scraping/                  # Web scraping, filtering, and corpus logs
│   ├── URLs/                  # Media Cloud URL exports (EU & US)
│   ├── corpus_log.csv         # Raw scraping log
│   ├── corpus_log_filtered.csv# Filtered corpus metadata (status, dates, outlets, word counts)
│   ├── scrape_corpus.py
│   ├── filter_corpus.py
│   ├── flag_transcripts_liveblogs.py
│   ├── check_quality.py
│   ├── calculate_wordcount.py
│   └── export_sketch_engine_xml.py
├── analysis/                  # Dependency parsing, SFL mapping, and visualization
│   ├── cads_config.py         # Actor groups, SFL verb classifications, and modifiers
│   ├── run_cads_analysis.py   # Main spaCy-based transitivity & keyness pipeline
│   ├── cads_query.py          # Interactive KWIC / concordance query helper
│   ├── generate_figures.py    # Generates publication figures
│   ├── CADS_USAGE.md
│   └── outputs/               # Aggregated CSVs and clause-level Parquet metadata
├── report/                    # Quarto report, figures, and highlighted key outputs
│   ├── Report.qmd
│   ├── Report.pdf
│   ├── README.md              # Maps tables/sections in Report.qmd to their source CSVs
│   ├── key_outputs/           # Copies of the primary CSVs cited in Report.qmd
│   └── figures/
└── requirements.txt
```

> **Note on Copyrighted Data:** Full-text scraped news articles (`scraping/corpus_eu/`, `scraping/corpus_us/`) and Sketch Engine XML exports (`scraping/XMLs/`) are excluded from this repository. The Media Cloud URL lists (`scraping/URLs/`), corpus metadata logs (`scraping/corpus_log_filtered.csv`), and aggregated analysis outputs (`analysis/outputs/`) are included so the corpus can be re-scraped and the results reproduced.

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m spacy download en_core_web_sm
```

## Reproducing the Workflow

1. **Scrape & filter articles** (from `scraping/`):
   ```bash
   python scraping/scrape_corpus.py
   python scraping/filter_corpus.py
   ```
2. **Run CADS & SFL transitivity analysis**:
   ```bash
   python analysis/run_cads_analysis.py
   python analysis/generate_figures.py
   ```
3. **Render the Quarto report**:
   ```bash
   quarto render report/Report.qmd
   ```

## License

Code and derived analysis outputs are licensed under the [MIT License](LICENSE).
