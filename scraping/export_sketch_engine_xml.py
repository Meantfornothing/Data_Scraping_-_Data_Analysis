#!/usr/bin/env python3
"""Export filtered EU and US corpora into Sketch Engine-compatible XML files."""

from __future__ import annotations

import argparse
import re
import xml.etree.ElementTree as ET
from pathlib import Path
from xml.sax.saxutils import escape, quoteattr

import pandas as pd

# Strip control characters disallowed in XML 1.0 (keep \t, \n, \r).
INVALID_XML_CHARS_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")


def clean_xml_text(value: object) -> str:
    """Convert value to a string free of invalid XML 1.0 control characters."""
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return ""
    return INVALID_XML_CHARS_RE.sub("", str(value))


def build_sketch_engine_xml(
    df: pd.DataFrame,
    corpus_label: str,
    output_xml: Path,
) -> int:
    """Write a Sketch Engine XML file for one corpus and return the document count."""
    subset = df[(df["corpus"] == corpus_label) & (df["status"] == "saved")].copy()
    doc_count = 0

    with output_xml.open("w", encoding="utf-8") as fh:
        fh.write('<?xml version="1.0" encoding="UTF-8"?>\n')
        fh.write(f'<corpus name={quoteattr(f"eu_ai_act_{corpus_label.lower()}")}>\n')

        for _, row in subset.iterrows():
            filepath = Path(str(row.get("filepath", "")).strip())
            if not filepath.exists():
                continue

            body = clean_xml_text(filepath.read_text(encoding="utf-8")).strip()
            if not body:
                continue

            pub_date = clean_xml_text(row.get("publish_date", "")).strip()
            year = pub_date[:4] if re.match(r"^\d{4}", pub_date) else "unknown"
            attrs = {
                "id": filepath.stem,
                "corpus": corpus_label,
                "publish_date": pub_date,
                "year": year,
                "media_name": clean_xml_text(row.get("media_name", "")).strip(),
                "title": clean_xml_text(row.get("title", "")).strip(),
                "url": clean_xml_text(row.get("url", "")).strip(),
                "word_count": str(int(row.get("word_count", 0))),
            }
            attr_str = " ".join(f"{k}={quoteattr(v)}" for k, v in attrs.items())
            fh.write(f"<doc {attr_str}>\n")

            paragraphs = [p.strip() for p in re.split(r"\n+", body) if p.strip()]
            for para in paragraphs:
                fh.write(f"<p>{escape(para)}</p>\n")

            fh.write("</doc>\n")
            doc_count += 1

        fh.write("</corpus>\n")

    return doc_count


def validate_xml(xml_path: Path) -> int:
    """Parse the XML file to verify well-formedness and return <doc> count."""
    tree = ET.parse(xml_path)
    root = tree.getroot()
    return len(root.findall("doc"))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Export filtered EU/US corpora to Sketch Engine XML files."
    )
    parser.add_argument(
        "--log-csv",
        type=Path,
        default=Path("corpus_log_filtered.csv"),
        help="Path to filtered corpus log CSV (default: corpus_log_filtered.csv)",
    )
    parser.add_argument(
        "--eu-xml",
        type=Path,
        default=Path("corpus_eu_filtered.xml"),
        help="Output XML path for EU corpus (default: corpus_eu_filtered.xml)",
    )
    parser.add_argument(
        "--us-xml",
        type=Path,
        default=Path("corpus_us_filtered.xml"),
        help="Output XML path for US corpus (default: corpus_us_filtered.xml)",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not args.log_csv.exists():
        raise FileNotFoundError(f"Log file not found: {args.log_csv}")

    df = pd.read_csv(args.log_csv)
    df["word_count"] = pd.to_numeric(df["word_count"], errors="coerce").fillna(0).astype(int)

    for label, out_path in (("EU", args.eu_xml), ("US", args.us_xml)):
        written = build_sketch_engine_xml(df, label, out_path)
        parsed = validate_xml(out_path)
        size_mb = out_path.stat().st_size / (1024 * 1024)
        print(
            f"[{label}] Wrote {written} <doc> elements to {out_path} "
            f"({size_mb:.2f} MB) | XML validation: {parsed} <doc> elements OK"
        )


if __name__ == "__main__":
    main()
