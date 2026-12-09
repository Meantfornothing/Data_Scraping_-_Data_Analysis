#!/usr/bin/env python3
"""Quality audit for filtered corpus files: language, topic, and shortest-file check."""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import pandas as pd
from langdetect import DetectorFactory, LangDetectException, detect_langs

DetectorFactory.seed = 0

AI_TERM_RE = re.compile(
    r"(?:\bAI\b|(?<!\w)A\.I\.(?!\w)|\b(?:artificial intelligence|generative ai|chatgpt|llm)\b)",
    re.IGNORECASE,
)
EU_POLICY_TERM_RE = re.compile(
    r"(?:\bEU\b|(?<!\w)E\.U\.(?!\w)|\b(?:europe|european|brussels|ai act|ai law|ai rules)\b)",
    re.IGNORECASE,
)


def check_language(body: str, min_prob: float = 0.90) -> str | None:
    """Return a flag reason if body is not detected as English with >= min_prob."""
    try:
        langs = detect_langs(body)
    except LangDetectException:
        return "lang:detection_error"

    if not langs:
        return "lang:empty"

    en_prob = next((item.prob for item in langs if item.lang == "en"), 0.0)
    top = langs[0]
    if en_prob < min_prob:
        return f"lang:{top.lang}({top.prob:.2f}),en={en_prob:.2f}"
    return None


def check_topic(body: str) -> list[str]:
    """Return flag reasons if body lacks an AI term or an EU/policy term."""
    reasons: list[str] = []
    if not AI_TERM_RE.search(body):
        reasons.append("topic:missing_ai_term")
    if not EU_POLICY_TERM_RE.search(body):
        reasons.append("topic:missing_eu_policy_term")
    return reasons


def run_audit(log_csv: Path, apply: bool = False) -> None:
    """Audit saved articles in log_csv and print flagged files + shortest files."""
    if not log_csv.exists():
        raise FileNotFoundError(f"Log file not found: {log_csv}")

    df = pd.read_csv(log_csv)
    df["word_count"] = pd.to_numeric(df["word_count"], errors="coerce").fillna(0).astype(int)
    saved_mask = df["status"] == "saved"

    flagged_indices: list[int] = []
    flagged_rows: list[dict[str, object]] = []

    for idx, row in df[saved_mask].iterrows():
        filepath = Path(str(row.get("filepath", "")).strip())
        if not filepath.exists():
            continue

        body = filepath.read_text(encoding="utf-8")
        reasons: list[str] = []

        lang_flag = check_language(body, min_prob=0.90)
        if lang_flag:
            reasons.append(lang_flag)
        reasons.extend(check_topic(body))

        if reasons:
            flagged_indices.append(idx)
            flagged_rows.append(
                {
                    "corpus": row.get("corpus", ""),
                    "media_name": row.get("media_name", ""),
                    "word_count": int(row.get("word_count", 0)),
                    "filename": filepath.name,
                    "rules": ", ".join(reasons),
                    "title": str(row.get("title", ""))[:65],
                }
            )

    print(f"Audited {int(saved_mask.sum())} saved articles from {log_csv}.")
    print(f"Flagged {len(flagged_rows)} articles:\n")

    if flagged_rows:
        flagged_df = pd.DataFrame(flagged_rows)
        print(
            flagged_df[
                ["corpus", "media_name", "rules", "title"]
            ].to_string(index=False)
        )
        print("\nFlagged summary by corpus:", flagged_df["corpus"].value_counts().to_dict())
    else:
        print("No articles flagged.")

    print("\n=== 5 Shortest Files per Corpus ===")
    saved_df = df[saved_mask].copy()
    for corpus_label in ("EU", "US"):
        subset = saved_df[saved_df["corpus"] == corpus_label].nsmallest(5, "word_count")
        print(f"\n--- {corpus_label} (5 shortest) ---")
        for _, row in subset.iterrows():
            fp = Path(str(row.get("filepath", "")).strip())
            preview = ""
            if fp.exists():
                preview = re.sub(r"\s+", " ", fp.read_text(encoding="utf-8")).strip()[:200]
            print(f"{fp.name} | words={int(row['word_count'])} | {preview}")

    if apply and flagged_indices:
        removed = 0
        for idx in flagged_indices:
            fp = Path(str(df.at[idx, "filepath"]).strip())
            if fp.exists():
                fp.unlink()
                removed += 1
            df.at[idx, "status"] = "filtered_quality_audit"
            df.at[idx, "filepath"] = ""
        df.to_csv(log_csv, index=False, encoding="utf-8")
        print(f"\nRemoved {removed} flagged .txt files and updated {log_csv}.")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Audit saved corpus files for language, topic relevance, and shortest-file boilerplate."
    )
    parser.add_argument(
        "--log-csv",
        type=Path,
        default=Path("corpus_log_filtered.csv"),
        help="Path to corpus log CSV (default: corpus_log_filtered.csv)",
    )
    parser.add_argument(
        "--apply",
        action="store_true",
        help="Delete flagged .txt files and mark them in the filtered log CSV.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    run_audit(args.log_csv, apply=args.apply)


if __name__ == "__main__":
    main()
