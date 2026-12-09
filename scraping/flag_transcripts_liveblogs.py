#!/usr/bin/env python3
"""Dry-run detector for transcripts and live-blogs in the saved corpus."""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import pandas as pd

TITLE_URL_KEYWORDS = (
    "transcript:",
    "earnings call",
    "conference call",
    "live updates",
    "live blog",
    "live-updates",
    "live-blog",
    "as it happened",
)

SPEAKER_TURN_RE = re.compile(r"(?m)^[A-Z][A-Z\s\.-]{2,30}:")
TIMESTAMP_LINE_RE = re.compile(
    r"(?im)^\s*\d{1,2}:\d{2}\s*(?:a\.?m\.?|p\.?m\.?|GMT|UTC|EST|CET)?\s*$"
)


def detect_flags(title: str, url: str, body: str) -> list[str]:
    """Return a list of all transcript/live-blog rules triggered by this article."""
    reasons: list[str] = []
    title_url_text = f"{title}\n{url}".lower()

    for kw in TITLE_URL_KEYWORDS:
        if kw in title_url_text:
            reasons.append(f"title_url:{kw}")

    body_lower = body.lower()
    if "question-and-answer session" in body_lower:
        reasons.append("body:Question-and-Answer Session")
    if "prepared remarks" in body_lower:
        reasons.append("body:Prepared Remarks")

    speaker_turns = SPEAKER_TURN_RE.findall(body)
    if len(speaker_turns) >= 4:
        reasons.append(f"body:speaker_turns({len(speaker_turns)})")

    timestamp_lines = TIMESTAMP_LINE_RE.findall(body)
    if len(timestamp_lines) >= 5:
        reasons.append(f"body:timestamp_lines({len(timestamp_lines)})")

    return reasons


def scan_corpus(log_csv: Path, apply: bool = False) -> None:
    """Scan saved articles in log_csv, print flagged files, and optionally remove them."""
    if not log_csv.exists():
        raise FileNotFoundError(f"Log file not found: {log_csv}")

    df = pd.read_csv(log_csv)
    saved_mask = df["status"] == "saved"

    flagged_indices: list[int] = []
    flagged_rows: list[dict[str, object]] = []
    for idx, row in df[saved_mask].iterrows():
        filepath = Path(str(row.get("filepath", "")).strip())
        if not filepath.exists():
            continue

        body = filepath.read_text(encoding="utf-8")
        title = str(row.get("title", ""))
        url = str(row.get("url", ""))
        reasons = detect_flags(title, url, body)

        if reasons:
            flagged_indices.append(idx)
            flagged_rows.append(
                {
                    "corpus": row.get("corpus", ""),
                    "media_name": row.get("media_name", ""),
                    "word_count": int(row.get("word_count", 0)),
                    "title": title,
                    "rules": ", ".join(reasons),
                    "filepath": str(filepath),
                }
            )

    print(f"Scanned {int(saved_mask.sum())} saved articles from {log_csv}.")
    print(f"Flagged {len(flagged_rows)} articles:\n")

    if not flagged_rows:
        return

    flagged_df = pd.DataFrame(flagged_rows)
    print(
        flagged_df[
            ["corpus", "media_name", "word_count", "rules", "title"]
        ].to_string(index=False)
    )
    print("\nSummary by corpus:", flagged_df["corpus"].value_counts().to_dict())

    if apply:
        removed_files = 0
        for idx in flagged_indices:
            fp = Path(str(df.at[idx, "filepath"]).strip())
            if fp.exists():
                fp.unlink()
                removed_files += 1
            df.at[idx, "status"] = "filtered_transcript_or_liveblog"
            df.at[idx, "filepath"] = ""
        df.to_csv(log_csv, index=False, encoding="utf-8")
        print(
            f"\nRemoved {removed_files} filtered .txt files and updated {log_csv}."
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Dry-run scan for transcripts and live-blogs in saved corpus files."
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
    scan_corpus(args.log_csv, apply=args.apply)


if __name__ == "__main__":
    main()
