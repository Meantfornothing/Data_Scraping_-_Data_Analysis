#!/usr/bin/env python3
"""Scrape and build a comparative EU vs. US news corpus from Media Cloud CSV exports."""

from __future__ import annotations

import argparse
import csv
import hashlib
import random
import re
import time
from pathlib import Path
from urllib.parse import urlparse

import pandas as pd
import trafilatura

DEFAULT_EU_CSV = Path("URLs/mcEU-onlinenews-mediacloud-20261126142601-content.csv")
DEFAULT_US_CSV = Path("URLs/mcUS-onlinenews-mediacloud-20261126142619-content.csv")
DEFAULT_EU_DIR = Path("corpus_eu")
DEFAULT_US_DIR = Path("corpus_us")
DEFAULT_LOG_CSV = Path("corpus_log.csv")

EXCLUDED_DOMAINS = ("theguardian.com",)
MIN_WORD_COUNT = 200
MIN_DELAY_SEC = 1.5
MAX_DELAY_SEC = 3.0

LOG_COLUMNS = [
    "corpus",
    "status",
    "word_count",
    "publish_date",
    "media_name",
    "title",
    "url",
    "filepath",
]


def normalize_title(title: str) -> str:
    """Normalize a title for deduplication (case-insensitive, punctuation stripped)."""
    lowered = (title or "").lower()
    stripped = re.sub(r"[^\w\s]", "", lowered, flags=re.UNICODE)
    return re.sub(r"\s+", " ", stripped).strip()


def sanitize_filename_part(value: str, fallback: str = "unknown") -> str:
    """Sanitize a string for safe inclusion in output filenames."""
    cleaned = re.sub(r"[^a-zA-Z0-9._-]+", "_", (value or "").strip()).strip("_.-")
    return cleaned or fallback


def format_publish_date(raw_date: object) -> str:
    """Extract YYYY-MM-DD from a Media Cloud publish_date value."""
    if raw_date is None or (isinstance(raw_date, float) and pd.isna(raw_date)):
        return "unknown-date"
    text = str(raw_date).strip()
    match = re.match(r"(\d{4}-\d{2}-\d{2})", text)
    return match.group(1) if match else "unknown-date"


def is_excluded_domain(url: str, media_url: str) -> bool:
    """Return True if URL or media_url belongs to an excluded domain."""
    url_lower = (url or "").lower()
    media_lower = (media_url or "").lower()
    host = urlparse(url_lower).netloc
    return any(
        domain in url_lower or domain in media_lower or domain in host
        for domain in EXCLUDED_DOMAINS
    )


def compute_md5(text: str) -> str:
    """Compute MD5 hex digest of cleaned article text."""
    return hashlib.md5(text.strip().encode("utf-8")).hexdigest()


def load_resume_state(
    log_csv: Path,
    corpus_dirs: list[Path],
) -> tuple[set[str], set[str]]:
    """Load already-processed URLs from corpus_log.csv and MD5s from saved files."""
    processed_urls: set[str] = set()
    seen_body_md5s: set[str] = set()

    if log_csv.exists() and log_csv.stat().st_size > 0:
        with log_csv.open("r", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                url = (row.get("url") or "").strip()
                if url:
                    processed_urls.add(url)

    for directory in corpus_dirs:
        if not directory.exists():
            continue
        for txt_file in directory.glob("*.txt"):
            try:
                content = txt_file.read_text(encoding="utf-8")
                if content.strip():
                    seen_body_md5s.add(compute_md5(content))
            except OSError:
                continue

    return processed_urls, seen_body_md5s


def process_dataset(
    corpus_label: str,
    csv_path: Path,
    output_dir: Path,
    writer: csv.DictWriter,
    log_file_handle,
    processed_urls: set[str],
    seen_body_md5s: set[str],
    limit: int | None = None,
    min_delay: float = MIN_DELAY_SEC,
    max_delay: float = MAX_DELAY_SEC,
) -> dict[str, int]:
    """Process one Media Cloud CSV export, scraping and logging each row."""
    if not csv_path.exists():
        raise FileNotFoundError(f"Input CSV not found: {csv_path}")

    df = pd.read_csv(csv_path, dtype=str, keep_default_na=False)
    if limit is not None and limit > 0:
        df = df.head(limit)

    output_dir.mkdir(parents=True, exist_ok=True)

    seen_urls_in_dataset: set[str] = set()
    seen_titles_in_dataset: set[str] = set()
    stats: dict[str, int] = {}
    made_network_request = False

    def log_row(
        status: str,
        word_count: int,
        pub_date: str,
        media_name: str,
        title: str,
        url: str,
        filepath: str = "",
    ) -> None:
        writer.writerow(
            {
                "corpus": corpus_label,
                "status": status,
                "word_count": word_count,
                "publish_date": pub_date,
                "media_name": media_name,
                "title": title,
                "url": url,
                "filepath": filepath,
            }
        )
        log_file_handle.flush()
        stats[status] = stats.get(status, 0) + 1

    for _, row in df.iterrows():
        url = row.get("url", "").strip()
        media_url = row.get("media_url", "").strip()
        media_name = row.get("media_name", "").strip()
        title = row.get("title", "").strip()
        pub_date = format_publish_date(row.get("publish_date", ""))

        if not url:
            log_row("missing_url", 0, pub_date, media_name, title, url)
            continue

        # Resumability: skip URLs already recorded in corpus_log.csv
        if url in processed_urls:
            norm_t = normalize_title(title)
            if norm_t:
                seen_titles_in_dataset.add(norm_t)
            seen_urls_in_dataset.add(url)
            stats["skipped_resumed"] = stats.get("skipped_resumed", 0) + 1
            continue

        # Domain exclusion (e.g. theguardian.com)
        if is_excluded_domain(url, media_url):
            log_row("excluded_domain", 0, pub_date, media_name, title, url)
            processed_urls.add(url)
            continue

        # Pre-scrape deduplication within dataset: URL & normalized title
        if url in seen_urls_in_dataset:
            log_row("duplicate_url", 0, pub_date, media_name, title, url)
            processed_urls.add(url)
            continue
        seen_urls_in_dataset.add(url)

        norm_title = normalize_title(title)
        if norm_title and norm_title in seen_titles_in_dataset:
            log_row("duplicate_title", 0, pub_date, media_name, title, url)
            processed_urls.add(url)
            continue
        if norm_title:
            seen_titles_in_dataset.add(norm_title)

        # Polite rate-limiting between network requests
        if made_network_request and max_delay > 0:
            time.sleep(random.uniform(min_delay, max_delay))
        made_network_request = True

        downloaded = trafilatura.fetch_url(url)
        if not downloaded:
            log_row("fetch_failed", 0, pub_date, media_name, title, url)
            processed_urls.add(url)
            continue

        extracted_text = trafilatura.extract(
            downloaded,
            include_comments=False,
            include_tables=False,
        )
        if not extracted_text or not extracted_text.strip():
            log_row("extraction_failed", 0, pub_date, media_name, title, url)
            processed_urls.add(url)
            continue

        clean_text = extracted_text.strip()
        word_count = len(clean_text.split())

        if word_count < MIN_WORD_COUNT:
            log_row("too_short_paywall_stub", word_count, pub_date, media_name, title, url)
            processed_urls.add(url)
            continue

        body_md5 = compute_md5(clean_text)
        if body_md5 in seen_body_md5s:
            log_row("duplicate_body", word_count, pub_date, media_name, title, url)
            processed_urls.add(url)
            continue
        seen_body_md5s.add(body_md5)

        safe_media = sanitize_filename_part(media_name, fallback="unknown_media")
        filename = f"{corpus_label}_{pub_date}_{safe_media}_{body_md5[:8]}.txt"
        out_path = output_dir / filename
        out_path.write_text(clean_text + "\n", encoding="utf-8")

        log_row("saved", word_count, pub_date, media_name, title, url, str(out_path))
        processed_urls.add(url)

    return stats


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Scrape a comparative EU/US news corpus from Media Cloud CSV exports."
    )
    parser.add_argument("--eu-csv", type=Path, default=DEFAULT_EU_CSV)
    parser.add_argument("--us-csv", type=Path, default=DEFAULT_US_CSV)
    parser.add_argument("--eu-dir", type=Path, default=DEFAULT_EU_DIR)
    parser.add_argument("--us-dir", type=Path, default=DEFAULT_US_DIR)
    parser.add_argument("--log-csv", type=Path, default=DEFAULT_LOG_CSV)
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional max rows to process per CSV (for dry-run testing).",
    )
    parser.add_argument("--min-delay", type=float, default=MIN_DELAY_SEC)
    parser.add_argument("--max-delay", type=float, default=MAX_DELAY_SEC)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    processed_urls, seen_body_md5s = load_resume_state(
        args.log_csv, [args.eu_dir, args.us_dir]
    )

    write_header = not args.log_csv.exists() or args.log_csv.stat().st_size == 0
    with args.log_csv.open("a", encoding="utf-8", newline="") as log_fh:
        writer = csv.DictWriter(log_fh, fieldnames=LOG_COLUMNS)
        if write_header:
            writer.writeheader()
            log_fh.flush()

        for label, csv_path, out_dir in (
            ("EU", args.eu_csv, args.eu_dir),
            ("US", args.us_csv, args.us_dir),
        ):
            stats = process_dataset(
                corpus_label=label,
                csv_path=csv_path,
                output_dir=out_dir,
                writer=writer,
                log_file_handle=log_fh,
                processed_urls=processed_urls,
                seen_body_md5s=seen_body_md5s,
                limit=args.limit,
                min_delay=args.min_delay,
                max_delay=args.max_delay,
            )
            print(f"[{label}] {stats}")


if __name__ == "__main__":
    main()
