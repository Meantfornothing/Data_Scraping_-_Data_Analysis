#!/usr/bin/env python3
"""Calculate word count statistics from corpus_log.csv."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


def summarize_wordcounts(
    log_csv: Path,
    top_n: int = 10,
    by_outlet: bool = False,
    by_year: bool = False,
) -> None:
    """Load corpus_log.csv and print word count statistics by corpus."""
    if not log_csv.exists():
        raise FileNotFoundError(f"Log file not found: {log_csv}")

    df = pd.read_csv(log_csv)
    df["word_count"] = pd.to_numeric(df["word_count"], errors="coerce").fillna(0).astype(int)

    print("=== Status Breakdown by Corpus ===")
    status_table = pd.crosstab(df["corpus"], df["status"], margins=True)
    print(status_table.to_string())
    print()

    saved = df[df["status"] == "saved"].copy()
    if saved.empty:
        print("No saved articles found in corpus_log.csv.")
        return

    print("=== Saved Articles Word Count Summary ===")
    summary = (
        saved.groupby("corpus")["word_count"]
        .agg(
            articles="count",
            total_words="sum",
            mean_words="mean",
            median_words="median",
            min_words="min",
            max_words="max",
        )
        .round(1)
    )
    overall = pd.DataFrame(
        {
            "articles": [len(saved)],
            "total_words": [int(saved["word_count"].sum())],
            "mean_words": [round(float(saved["word_count"].mean()), 1)],
            "median_words": [round(float(saved["word_count"].median()), 1)],
            "min_words": [int(saved["word_count"].min())],
            "max_words": [int(saved["word_count"].max())],
        },
        index=["TOTAL"],
    )
    print(pd.concat([summary, overall]).to_string())

    for corpus_label in ("EU", "US"):
        subset = saved[saved["corpus"] == corpus_label]
        if subset.empty:
            continue

        print(f"\n=== Top {top_n} Longest Articles ({corpus_label}) ===")
        longest = subset.nlargest(top_n, "word_count")[
            ["word_count", "publish_date", "media_name", "title", "filepath"]
        ].copy()
        longest["title"] = longest["title"].astype(str).str.slice(0, 70)
        print(longest.to_string(index=False))

        total_articles = len(subset)
        total_words = int(subset["word_count"].sum())
        dist = (
            subset.groupby("media_name")["word_count"]
            .agg(articles="count", total_words="sum", mean_words="mean")
            .sort_values("articles", ascending=False)
        )
        dist["article_pct"] = (dist["articles"] / total_articles * 100).round(1)
        dist["word_pct"] = (dist["total_words"] / total_words * 100).round(1)
        dist["mean_words"] = dist["mean_words"].round(1)
        dist = dist[["articles", "article_pct", "total_words", "word_pct", "mean_words"]]

        print(
            f"\n=== Top {top_n} News Sources ({corpus_label} — {len(dist)} unique outlets) ==="
        )
        print(dist.head(top_n).to_string())

    if by_year:
        print("\n=== Saved Articles by Year & Corpus ===")
        saved["year"] = saved["publish_date"].astype(str).str.slice(0, 4)
        year_summary = (
            saved.groupby(["year", "corpus"])["word_count"]
            .agg(articles="count", total_words="sum", mean_words="mean")
            .round(1)
        )
        print(year_summary.to_string())

    if by_outlet:
        print("\n=== Saved Articles by Outlet & Corpus ===")
        outlet_summary = (
            saved.groupby(["corpus", "media_name"])["word_count"]
            .agg(articles="count", total_words="sum", mean_words="mean")
            .sort_values(["corpus", "total_words"], ascending=[True, False])
            .round(1)
        )
        print(outlet_summary.to_string())


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Calculate word count statistics from corpus_log.csv."
    )
    parser.add_argument(
        "--log-csv",
        type=Path,
        default=Path("corpus_log.csv"),
        help="Path to corpus_log.csv (default: corpus_log.csv)",
    )
    parser.add_argument(
        "--top-n",
        type=int,
        default=10,
        help="Number of longest articles and top outlets to display per corpus (default: 10)",
    )
    parser.add_argument(
        "--by-year",
        action="store_true",
        help="Also print word counts grouped by publication year and corpus.",
    )
    parser.add_argument(
        "--by-outlet",
        action="store_true",
        help="Also print word counts grouped by media_name and corpus.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    summarize_wordcounts(
        args.log_csv,
        top_n=args.top_n,
        by_outlet=args.by_outlet,
        by_year=args.by_year,
    )


if __name__ == "__main__":
    main()
