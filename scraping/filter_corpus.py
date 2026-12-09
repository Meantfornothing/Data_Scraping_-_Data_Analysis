#!/usr/bin/env python3
"""Create filtered copies of corpus_eu/ and corpus_us/ without modifying originals."""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import pandas as pd


def filter_corpus(
    log_csv: Path,
    filtered_log_csv: Path,
    eu_dir: Path,
    us_dir: Path,
    max_words: int = 5000,
    exclude_eu_media: set[str] | None = None,
) -> None:
    """Copy qualifying saved articles into <corpus_dir>/filtered/ and write filtered log."""
    if not log_csv.exists():
        raise FileNotFoundError(f"Log file not found: {log_csv}")

    exclude_eu = {m.lower() for m in (exclude_eu_media or {"ibtimes.com"})}

    df = pd.read_csv(log_csv)
    df["word_count"] = pd.to_numeric(df["word_count"], errors="coerce").fillna(0).astype(int)

    dest_dirs = {
        "EU": eu_dir / "filtered",
        "US": us_dir / "filtered",
    }
    for dest in dest_dirs.values():
        if dest.exists():
            for existing in dest.glob("*.txt"):
                existing.unlink()
        dest.mkdir(parents=True, exist_ok=True)

    counts = {
        "EU": {"kept": 0, "removed_long": 0, "removed_outlet": 0, "missing_file": 0},
        "US": {"kept": 0, "removed_long": 0, "removed_outlet": 0, "missing_file": 0},
    }

    filtered_rows = []
    for _, row in df.iterrows():
        row_dict = row.to_dict()
        corpus = str(row_dict.get("corpus", "")).strip()
        status = str(row_dict.get("status", "")).strip()
        media_name = str(row_dict.get("media_name", "")).strip().lower()
        word_count = int(row_dict.get("word_count", 0))

        if status != "saved":
            filtered_rows.append(row_dict)
            continue

        if corpus == "EU" and media_name in exclude_eu:
            row_dict["status"] = "filtered_excluded_outlet"
            row_dict["filepath"] = ""
            counts[corpus]["removed_outlet"] += 1
            filtered_rows.append(row_dict)
            continue

        if word_count > max_words:
            row_dict["status"] = "filtered_outlier_length"
            row_dict["filepath"] = ""
            counts[corpus]["removed_long"] += 1
            filtered_rows.append(row_dict)
            continue

        src_path = Path(str(row_dict.get("filepath", "")).strip())
        if not src_path.exists():
            row_dict["status"] = "missing_source_file"
            row_dict["filepath"] = ""
            counts[corpus]["missing_file"] += 1
            filtered_rows.append(row_dict)
            continue

        dest_path = dest_dirs[corpus] / src_path.name
        shutil.copy2(src_path, dest_path)
        row_dict["filepath"] = str(dest_path)
        counts[corpus]["kept"] += 1
        filtered_rows.append(row_dict)

    pd.DataFrame(filtered_rows).to_csv(filtered_log_csv, index=False, encoding="utf-8")

    print(f"Filtered log written to: {filtered_log_csv}")
    for corpus in ("EU", "US"):
        c = counts[corpus]
        print(
            f"[{corpus}] kept={c['kept']} -> {dest_dirs[corpus]}/ | "
            f"removed_>{max_words}w={c['removed_long']}, "
            f"removed_outlet={c['removed_outlet']}"
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Filter saved corpus articles by max word count and excluded outlets."
    )
    parser.add_argument("--log-csv", type=Path, default=Path("corpus_log.csv"))
    parser.add_argument(
        "--filtered-log-csv", type=Path, default=Path("corpus_log_filtered.csv")
    )
    parser.add_argument("--eu-dir", type=Path, default=Path("corpus_eu"))
    parser.add_argument("--us-dir", type=Path, default=Path("corpus_us"))
    parser.add_argument("--max-words", type=int, default=5000)
    parser.add_argument(
        "--exclude-eu-media",
        nargs="*",
        default=["ibtimes.com"],
        help="Media names to exclude from EU filtered corpus (default: ibtimes.com)",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    filter_corpus(
        log_csv=args.log_csv,
        filtered_log_csv=args.filtered_log_csv,
        eu_dir=args.eu_dir,
        us_dir=args.us_dir,
        max_words=args.max_words,
        exclude_eu_media=set(args.exclude_eu_media),
    )


if __name__ == "__main__":
    main()
