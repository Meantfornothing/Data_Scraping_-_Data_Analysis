#!/usr/bin/env python3
"""Unit and smoke tests for scrape_corpus.py."""

from __future__ import annotations

import json
import tempfile
import unittest
from datetime import date
from pathlib import Path
from unittest.mock import patch

import pandas as pd

import scrape_corpus


class TestRelevanceFilter(unittest.TestCase):
    def test_headline_direct_match(self) -> None:
        for headline in (
            "The EU AI Act enters into force",
            "How the European AI Act affects startups",
            "Europe's AI Act sets global precedent",
            "Europe’s AI Act faces pushback",
        ):
            ok, reason = scrape_corpus.is_relevant_article(headline, "Short body.")
            self.assertTrue(ok, f"Expected pass for {headline}: {reason}")
            self.assertEqual(reason, "headline_eu_ai_act")

    def test_body_ai_act_with_three_eu_context_mentions(self) -> None:
        body = (
            "The Artificial Intelligence Act was debated today. "
            "Lawmakers in Brussels said the EU framework will be enforced "
            "by the European Commission across the member states."
        )
        ok, reason = scrape_corpus.is_relevant_article("Tech regulation update", body)
        self.assertTrue(ok)
        self.assertTrue(reason.startswith("ai_act_with_eu_context("))

    def test_body_ai_act_with_insufficient_eu_context(self) -> None:
        body = (
            "The AI Act is being discussed by industry groups. "
            "Brussels and the EU are watching closely."
        )
        ok, reason = scrape_corpus.is_relevant_article("Tech regulation update", body)
        self.assertFalse(ok)
        self.assertEqual(reason, "insufficient_eu_context(2<3)")

    def test_no_ai_act_mention(self) -> None:
        body = "The EU, European Union, Brussels, and European Commission met today."
        ok, reason = scrape_corpus.is_relevant_article("General EU news", body)
        self.assertFalse(ok)
        self.assertEqual(reason, "missing_ai_act_mention")


class TestDateFilter(unittest.TestCase):
    def test_date_boundaries(self) -> None:
        start = date(2021, 4, 21)
        end = date(2026, 11, 30)
        self.assertTrue(scrape_corpus.is_within_date_range("2021-04-21", start, end)[0])
        self.assertFalse(scrape_corpus.is_within_date_range("2021-04-20", start, end)[0])
        self.assertTrue(scrape_corpus.is_within_date_range("2026-11-30", start, end)[0])
        self.assertFalse(scrape_corpus.is_within_date_range("2026-12-01", start, end)[0])
        self.assertTrue(scrape_corpus.is_within_date_range(None, start, end)[0])


class TestDeduplicationAndPipeline(unittest.TestCase):
    def test_process_corpus_end_to_end(self) -> None:
        base_article = (
            "The EU AI Act introduces risk-based rules for artificial intelligence systems "
            "deployed across the European Union. Regulators in Brussels and the European "
            "Commission will oversee compliance for high-risk models and general-purpose AI "
            "providers starting in phases through 2026."
        )
        syndicated_article = (
            "By Wire Staff. "
            + base_article
            + " Additional reporting from Frankfurt."
        )
        distinct_us_article = (
            "Lawmakers in Washington reacted to the European AI Act as US tech firms "
            "evaluate compliance costs for products sold in Europe. Analysts say the "
            "regulation could shape global AI governance standards."
        )

        mock_pages = {
            "https://www.reuters.com/tech/eu-ai-act-1/": {
                "title": "EU AI Act clears final hurdle",
                "text": base_article,
                "date": "2024-05-21",
                "sitename": "Reuters",
            },
            "https://www.reuters.com/tech/eu-ai-act-1?utm_source=newsletter": {
                "title": "EU AI Act clears final hurdle",
                "text": base_article,
                "date": "2024-05-21",
                "sitename": "Reuters",
            },
            "https://www.politico.eu/article/ai-act-syndicated/": {
                "title": "EU AI Act clears final hurdle",
                "text": syndicated_article,
                "date": "2024-05-21",
                "sitename": "Politico",
            },
            "https://www.nytimes.com/2024/05/22/us-reacts.html": {
                "title": "US tech firms weigh impact of European AI Act",
                "text": distinct_us_article,
                "date": "2024-05-22",
                "sitename": "NYTimes",
            },
            "https://www.wsj.com/articles/unrelated": {
                "title": "Quarterly earnings beat expectations",
                "text": "The company reported strong cloud revenue in Q2.",
                "date": "2024-06-01",
                "sitename": "WSJ",
            },
        }

        def fake_fetch(url: str) -> str | None:
            if "broken" in url:
                return None
            return f"<html>{url}</html>"

        def fake_extract(downloaded: str, **kwargs: object) -> str | None:
            url = downloaded.removeprefix("<html>").removesuffix("</html>")
            payload = mock_pages.get(url)
            return json.dumps(payload) if payload else None

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            eu_urls = root / "urls_eu.txt"
            us_urls = root / "urls_us.txt"
            eu_dir = root / "corpus_EU"
            us_dir = root / "corpus_US"
            log_csv = root / "corpus_log.csv"

            eu_urls.write_text(
                "\n".join(
                    [
                        "# EU URLs",
                        "https://www.reuters.com/tech/eu-ai-act-1/",
                        "https://www.reuters.com/tech/eu-ai-act-1?utm_source=newsletter",
                        "https://www.politico.eu/article/ai-act-syndicated/",
                        "https://example.eu/broken-link",
                    ]
                ),
                encoding="utf-8",
            )
            us_urls.write_text(
                "\n".join(
                    [
                        "https://www.nytimes.com/2024/05/22/us-reacts.html",
                        "https://www.wsj.com/articles/unrelated",
                    ]
                ),
                encoding="utf-8",
            )

            with (
                patch("scrape_corpus.trafilatura.fetch_url", side_effect=fake_fetch),
                patch("scrape_corpus.trafilatura.extract", side_effect=fake_extract),
            ):
                df = scrape_corpus.process_corpus(
                    region_inputs=[("EU", eu_urls, eu_dir), ("US", us_urls, us_dir)],
                    log_csv_path=log_csv,
                    start_date=date(2021, 4, 21),
                    end_date=date(2026, 11, 30),
                )

            self.assertTrue(log_csv.exists())
            saved_df = pd.read_csv(log_csv)
            self.assertEqual(len(saved_df), 6)
            self.assertEqual(
                saved_df["status"].value_counts().to_dict(),
                {"saved": 2, "filtered_out": 3, "failed": 1},
            )
            self.assertTrue((eu_dir / "EU_reuters_2024-05-21_001.txt").exists())
            self.assertTrue((us_dir / "US_nytimes_2024-05-22_001.txt").exists())
            self.assertGreater(int(saved_df.loc[0, "word_count"]), 30)


if __name__ == "__main__":
    unittest.main()
