#!/usr/bin/env python3
"""
Local Sketch Engine-style Query & Concordance Helper (`cads_query.py`).

Can be used both:
  1. From the terminal while writing Report.qmd:
       .venv/bin/python cads_query.py sketch --actor Tech_Firms --role Goal
       .venv/bin/python cads_query.py kwic --corpus US --actor EU_Regulators --role Actor --verb fine --markdown
       .venv/bin/python cads_query.py kwic --actor Citizens_Public --role Goal --passive --agentless
       .venv/bin/python cads_query.py dyads --actor EU_Regulators --goal Tech_Firms
       .venv/bin/python cads_query.py keyness --pos VERB --top 20
       .venv/bin/python cads_query.py raw-kwic "high-risk" --corpus EU --limit 10

  2. Imported directly inside `Report.qmd` Python chunks:
       from cads_query import load_outputs, get_sketch_comparison, query_concordances
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import pandas as pd

ANALYSIS_DIR = Path(__file__).resolve().parent
OUT_DIR = ANALYSIS_DIR / "outputs"
SCRAPING_DIR = ANALYSIS_DIR.parent / "scraping"
DEFAULT_LOG_CSV = SCRAPING_DIR / "corpus_log_filtered.csv"


def load_outputs(out_dir: Path = OUT_DIR) -> dict[str, pd.DataFrame]:
    """Load pre-computed CADS CSV and Parquet tables into a dictionary."""
    return {
        "corpus_summary": pd.read_csv(out_dir / "corpus_summary.csv"),
        "yearly": pd.read_csv(out_dir / "yearly_distribution.csv"),
        "top_outlets": pd.read_csv(out_dir / "top_outlets.csv"),
        "token_totals": pd.read_csv(out_dir / "token_totals.csv"),
        "keyness_all": pd.read_csv(out_dir / "lemma_keyness_all.csv"),
        "keyness_content": pd.read_csv(out_dir / "lemma_keyness_content.csv"),
        "verb_keyness": pd.read_csv(out_dir / "verb_keyness.csv"),
        "role_summary": pd.read_csv(out_dir / "actor_role_summary.csv"),
        "stat_tests": pd.read_csv(out_dir / "actor_statistical_tests.csv"),
        "sfl_dist": pd.read_csv(out_dir / "sfl_process_distribution.csv"),
        "mat_dist": pd.read_csv(out_dir / "material_subtype_distribution.csv"),
        "word_sketches": pd.read_csv(out_dir / "word_sketches.csv"),
        "overall_role_verbs": pd.read_csv(out_dir / "overall_role_verbs.csv"),
        "top_goal_verbs": pd.read_csv(out_dir / "top_goal_verbs_comparison.csv"),
        "top_actor_verbs": pd.read_csv(out_dir / "top_actor_verbs_comparison.csv"),
        "dyads": pd.read_csv(out_dir / "dyadic_interactions.csv"),
        "xcomp": pd.read_csv(out_dir / "induced_agency_xcomp.csv"),
    }


def load_instances(out_dir: Path = OUT_DIR) -> pd.DataFrame:
    """Load all parsed clause-participant transitivity instances."""
    return pd.read_parquet(out_dir / "transitivity_instances.parquet")


def get_sketch_comparison(
    actor_group: str,
    role: str = "Actor",
    process_type: str | None = None,
    top_n: int = 12,
    min_freq: int = 5,
    sort_by: str = "logDice",
    out_dir: Path = OUT_DIR,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return top (EU_df, US_df) Word Sketch verb collocates for an actor group and role."""
    ws = pd.read_csv(out_dir / "word_sketches.csv")
    sub = ws[
        (ws["actor_group"] == actor_group)
        & (ws["role"] == role)
        & (ws["cooc_freq"] >= min_freq)
    ].copy()
    if process_type:
        sub = sub[sub["process_type"].str.lower() == process_type.lower()]

    eu = sub[sub["corpus"] == "EU"].sort_values(sort_by, ascending=False).head(top_n).reset_index(drop=True)
    us = sub[sub["corpus"] == "US"].sort_values(sort_by, ascending=False).head(top_n).reset_index(drop=True)
    return eu, us


def side_by_side_sketch_table(
    actor_group: str,
    role: str = "Actor",
    process_type: str | None = None,
    top_n: int = 10,
    min_freq: int = 5,
    out_dir: Path = OUT_DIR,
) -> pd.DataFrame:
    """Build a compact side-by-side EU vs. US Word Sketch table ready for Markdown/PDF."""
    eu, us = get_sketch_comparison(
        actor_group=actor_group,
        role=role,
        process_type=process_type,
        top_n=top_n,
        min_freq=min_freq,
        out_dir=out_dir,
    )
    rows = []
    max_len = max(len(eu), len(us))
    for i in range(max_len):
        r: dict[str, object] = {"Rank": i + 1}
        if i < len(eu):
            r["EU Verb"] = eu.loc[i, "verb_lemma"]
            r["EU Process"] = eu.loc[i, "process_type"]
            r["EU Freq (PMW)"] = f"{int(eu.loc[i, 'cooc_freq'])} ({eu.loc[i, 'pmw']:.1f})"
            r["EU logDice"] = f"{eu.loc[i, 'logDice']:.2f}"
        else:
            r["EU Verb"], r["EU Process"], r["EU Freq (PMW)"], r["EU logDice"] = "", "", "", ""
        if i < len(us):
            r["US Verb"] = us.loc[i, "verb_lemma"]
            r["US Process"] = us.loc[i, "process_type"]
            r["US Freq (PMW)"] = f"{int(us.loc[i, 'cooc_freq'])} ({us.loc[i, 'pmw']:.1f})"
            r["US logDice"] = f"{us.loc[i, 'logDice']:.2f}"
        else:
            r["US Verb"], r["US Process"], r["US Freq (PMW)"], r["US logDice"] = "", "", "", ""
        rows.append(r)
    return pd.DataFrame(rows)


def query_concordances(
    corpus: str | None = None,
    actor_group: str | None = None,
    noun_lemma: str | None = None,
    role: str | None = None,
    verb_lemma: str | None = None,
    process_type: str | None = None,
    passive_only: bool = False,
    agentless_only: bool = False,
    counterpart_group: str | None = None,
    regex: str | None = None,
    year: str | None = None,
    max_chars: int = 340,
    limit: int = 15,
    seed: int = 42,
    sample: bool = False,
    out_dir: Path = OUT_DIR,
) -> pd.DataFrame:
    """Filter parsed clause-participant concordances with syntactic & semantic criteria."""
    df = load_instances(out_dir)
    if corpus:
        df = df[df["corpus"].str.upper() == corpus.upper()]
    if actor_group:
        df = df[df["actor_group"] == actor_group]
    if noun_lemma:
        df = df[df["noun_lemma"].str.lower() == noun_lemma.lower()]
    if role:
        df = df[df["role"].str.lower() == role.lower()]
    if verb_lemma:
        verbs = {v.strip().lower() for v in verb_lemma.split(",")}
        df = df[df["verb_lemma"].isin(verbs)]
    if process_type:
        df = df[df["process_type"].str.lower() == process_type.lower()]
    if passive_only:
        df = df[df["is_passive"]]
    if agentless_only:
        df = df[df["is_passive"] & (~df["has_by_agent"])]
    if counterpart_group:
        df = df[df["counterpart_group"] == counterpart_group]
    if year:
        df = df[df["year"] == str(year)]
    if regex:
        df = df[df["sentence_text"].str.contains(regex, case=False, regex=True, na=False)]
    if max_chars:
        df = df[df["sentence_text"].str.len().between(45, max_chars)]

    df = df.drop_duplicates(subset=["doc_id", "sentence_text", "verb_lemma", "noun_lemma"])
    if sample and len(df) > limit:
        return df.sample(n=limit, random_state=seed).reset_index(drop=True)
    return df.head(limit).reset_index(drop=True)


def highlight_concordance(sent: str, np_text: str, verb_text: str) -> str:
    """Highlight the focal noun phrase and verb in Markdown for qualitative CADS quotes."""
    out = sent
    if np_text:
        out = re.sub(rf"\b({re.escape(np_text)})\b", r"**\1**", out, count=1)
    if verb_text:
        out = re.sub(rf"\b({re.escape(verb_text)})\b", r"*\1*", out, count=1)
    return out


def raw_kwic_search(
    pattern: str,
    corpus: str | None = None,
    window: int = 55,
    limit: int = 20,
    log_csv: Path = DEFAULT_LOG_CSV,
) -> pd.DataFrame:
    """Run classic regex KWIC concordance directly over the raw filtered article files."""
    meta = pd.read_csv(log_csv)
    saved = meta[meta["status"] == "saved"]
    if corpus:
        saved = saved[saved["corpus"].str.upper() == corpus.upper()]

    rx = re.compile(pattern, re.IGNORECASE)
    hits = []
    for _, row in saved.iterrows():
        raw_fp = str(row["filepath"]).strip()
        fp = Path(raw_fp) if Path(raw_fp).exists() else (SCRAPING_DIR / raw_fp)
        if not fp.exists():
            continue
        txt = fp.read_text(encoding="utf-8").replace("\n", " ")
        for m in rx.finditer(txt):
            left = txt[max(0, m.start() - window): m.start()].rjust(window)
            node = m.group(0)
            right = txt[m.end(): m.end() + window].ljust(window)
            hits.append({
                "corpus": row["corpus"],
                "date": row["publish_date"],
                "outlet": row["media_name"],
                "left": left,
                "node": node,
                "right": right,
                "doc_id": fp.stem,
            })
            if len(hits) >= limit:
                return pd.DataFrame(hits)
    return pd.DataFrame(hits)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Local CADS & Semantic Transitivity Query Tool (Sketch Engine companion)"
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    # 1. sketch
    p_sk = sub.add_parser("sketch", help="View EU vs. US Word Sketch verb collocates (by macro --actor or single --lemma)")
    p_sk_grp = p_sk.add_mutually_exclusive_group(required=True)
    p_sk_grp.add_argument("--actor", choices=["EU_Regulators", "Tech_Firms", "Citizens_Public"], help="Macro actor group")
    p_sk_grp.add_argument("--lemma", help="Single noun lemma inside the parsed instances (e.g., commission, openai, citizen)")
    p_sk.add_argument("--role", default="Actor", choices=["Actor", "Goal"])
    p_sk.add_argument("--process", default=None, help="Filter by Material, Verbal, Mental, Relational")
    p_sk.add_argument("--top", type=int, default=12)
    p_sk.add_argument("--min-freq", type=int, default=3)

    # 1b. members
    p_mem = sub.add_parser("members", help="Show exact head noun lemmas grouped inside a macro actor label")
    p_mem.add_argument("--actor", required=True, choices=["EU_Regulators", "Tech_Firms", "Citizens_Public"])
    p_mem.add_argument("--role", default=None, choices=["Actor", "Goal"])
    p_mem.add_argument("--top", type=int, default=25)

    # 1c. top-verbs
    p_tv = sub.add_parser("top-verbs", help="View overall top Goal or Actor verbs across all focal groups")
    p_tv.add_argument("--role", default="Goal", choices=["Goal", "Actor"])
    p_tv.add_argument("--top", type=int, default=10)

    # 2. kwic
    p_kw = sub.add_parser("kwic", help="Search dependency-parsed clause concordances")
    p_kw.add_argument("--corpus", default=None, choices=["EU", "US"])
    p_kw.add_argument("--actor", default=None, choices=["EU_Regulators", "Tech_Firms", "Citizens_Public"])
    p_kw.add_argument("--lemma", default=None, help="Specific head noun lemma (e.g., commission, openai, citizen)")
    p_kw.add_argument("--role", default=None, choices=["Actor", "Goal"])
    p_kw.add_argument("--verb", default=None, help="Verb lemma(s), comma-separated (e.g., fine,ban,restrict)")
    p_kw.add_argument("--process", default=None)
    p_kw.add_argument("--passive", action="store_true", help="Only passive clauses")
    p_kw.add_argument("--agentless", action="store_true", help="Only agentless passive Goals")
    p_kw.add_argument("--counterpart", default=None)
    p_kw.add_argument("--regex", default=None)
    p_kw.add_argument("--year", default=None)
    p_kw.add_argument("--limit", type=int, default=10)
    p_kw.add_argument("--sample", action="store_true")
    p_kw.add_argument("--markdown", action="store_true", help="Format as ready-to-paste Markdown quotes")

    # 3. keyness
    p_ky = sub.add_parser("keyness", help="Inspect EU vs. US lexical keyness")
    p_ky.add_argument("--pos", default=None, choices=["NOUN", "VERB", "ADJ", "ALL"])
    p_ky.add_argument("--top", type=int, default=15)

    # 4. dyads
    p_dy = sub.add_parser("dyads", help="Inspect Actor -> Verb -> Goal clauses between focal groups")
    p_dy.add_argument("--actor", default=None, choices=["EU_Regulators", "Tech_Firms", "Citizens_Public"])
    p_dy.add_argument("--goal", default=None, choices=["EU_Regulators", "Tech_Firms", "Citizens_Public"])
    p_dy.add_argument("--corpus", default=None, choices=["EU", "US"])
    p_dy.add_argument("--verb", default=None, help="Verb lemma(s), comma-separated (e.g., lobby,fine,trust)")
    p_dy.add_argument("--limit", type=int, default=15)
    p_dy.add_argument("--markdown", action="store_true", help="Format as ready-to-paste Markdown quotes")

    # 5. raw-kwic
    p_rk = sub.add_parser("raw-kwic", help="Regex KWIC search across raw corpus text files")
    p_rk.add_argument("pattern", help="Regex pattern to search")
    p_rk.add_argument("--corpus", default=None, choices=["EU", "US"])
    p_rk.add_argument("--window", type=int, default=50)
    p_rk.add_argument("--limit", type=int, default=15)

    args = parser.parse_args()

    if args.cmd == "sketch":
        if args.actor:
            tbl = side_by_side_sketch_table(
                actor_group=args.actor,
                role=args.role,
                process_type=args.process,
                top_n=args.top,
                min_freq=args.min_freq,
            )
            print(tbl.to_markdown(index=False))
        else:
            inst = load_instances()
            sub_i = inst[(inst["noun_lemma"] == args.lemma.lower()) & (inst["role"] == args.role)]
            if args.process:
                sub_i = sub_i[sub_i["process_type"].str.lower() == args.process.lower()]
            eu_vc = sub_i[sub_i["corpus"] == "EU"]["verb_lemma"].value_counts()
            us_vc = sub_i[sub_i["corpus"] == "US"]["verb_lemma"].value_counts()
            eu_vc = eu_vc[eu_vc >= args.min_freq].head(args.top)
            us_vc = us_vc[us_vc >= args.min_freq].head(args.top)
            rows = []
            for i in range(max(len(eu_vc), len(us_vc))):
                r: dict[str, object] = {"Rank": i + 1}
                r["EU Verb"] = eu_vc.index[i] if i < len(eu_vc) else ""
                r["EU Freq"] = int(eu_vc.iloc[i]) if i < len(eu_vc) else ""
                r["US Verb"] = us_vc.index[i] if i < len(us_vc) else ""
                r["US Freq"] = int(us_vc.iloc[i]) if i < len(us_vc) else ""
                rows.append(r)
            print(pd.DataFrame(rows).to_markdown(index=False))

    elif args.cmd == "members":
        inst = load_instances()
        sub_m = inst[inst["actor_group"] == args.actor]
        if args.role:
            sub_m = sub_m[sub_m["role"] == args.role]
        piv = sub_m.pivot_table(index="noun_lemma", columns="corpus", values="doc_id", aggfunc="count", fill_value=0)
        for col in ("EU", "US"):
            if col not in piv.columns:
                piv[col] = 0
        piv["Total"] = piv["EU"] + piv["US"]
        piv = piv.sort_values("Total", ascending=False).head(args.top).reset_index()
        print(piv[["noun_lemma", "EU", "US", "Total"]].to_markdown(index=False))

    elif args.cmd == "top-verbs":
        fname = "top_goal_verbs_comparison.csv" if args.role == "Goal" else "top_actor_verbs_comparison.csv"
        tv = pd.read_csv(OUT_DIR / fname).head(args.top)
        print(tv.to_markdown(index=False))

    elif args.cmd == "kwic":
        res = query_concordances(
            corpus=args.corpus,
            actor_group=args.actor,
            noun_lemma=args.lemma,
            role=args.role,
            verb_lemma=args.verb,
            process_type=args.process,
            passive_only=args.passive,
            agentless_only=args.agentless,
            counterpart_group=args.counterpart,
            regex=args.regex,
            year=args.year,
            limit=args.limit,
            sample=args.sample,
        )
        if res.empty:
            print("No matching concordances found.")
            return
        for _, r in res.iterrows():
            hl = highlight_concordance(r["sentence_text"], r["np_text"], r["verb_text"])
            if args.markdown:
                print(
                    f"> \"{hl}\"  \n"
                    f"> — *{r['media_name']}* ({r['corpus']}, {r['publish_date']}, `{r['doc_id']}`)\n"
                )
            else:
                print(
                    f"[{r['corpus']} | {r['publish_date']} | {r['media_name']} | "
                    f"{r['actor_group']}:{r['role_subtype']} | V={r['verb_lemma']} ({r['process_type']})]\n"
                    f"  {hl}\n"
                )

    elif args.cmd == "keyness":
        df = pd.read_csv(OUT_DIR / "lemma_keyness_content.csv")
        if args.pos and args.pos != "ALL":
            df = df[df["pos"] == args.pos]
        eu_top = df[df["key_in"] == "EU"].sort_values("G2", ascending=False).head(args.top)
        us_top = df[df["key_in"] == "US"].sort_values("G2", ascending=False).head(args.top)
        cols = ["lemma", "pos", "freq_EU", "freq_US", "pmw_EU", "pmw_US", "simple_maths_EU", "simple_maths_US", "G2"]
        print("=== Top EU Keywords ===")
        print(eu_top[cols].to_markdown(index=False))
        print("\n=== Top US Keywords ===")
        print(us_top[cols].to_markdown(index=False))

    elif args.cmd == "dyads":
        dy = pd.read_parquet(OUT_DIR / "dyadic_instances.parquet")
        inst_dates = load_instances(OUT_DIR)[["doc_id", "publish_date"]].drop_duplicates("doc_id")
        dy = dy.merge(inst_dates, on="doc_id", how="left")
        if args.actor:
            dy = dy[dy["actor_group"] == args.actor]
        if args.goal:
            dy = dy[dy["goal_group"] == args.goal]
        if args.corpus:
            dy = dy[dy["corpus"] == args.corpus]
        if args.verb:
            verbs = {v.strip().lower() for v in args.verb.split(",")}
            dy = dy[dy["verb_lemma"].isin(verbs)]
        print(f"Total matching dyad instances: {len(dy)} (across {dy['sentence_text'].nunique()} unique sentences)\n")
        if not args.verb:
            print("Top verbs:", dy["verb_lemma"].value_counts().head(12).to_dict(), "\n")
        for _, r in dy.head(args.limit).iterrows():
            if args.markdown:
                print(
                    f"> \"{r['sentence_text']}\"  \n"
                    f"> — *{r['media_name']}* ({r['corpus']}, {r['publish_date']}, `{r['doc_id']}`)\n"
                )
            else:
                print(
                    f"[{r['corpus']} | {r['publish_date']} | {r['media_name']} | {r['doc_id']} | "
                    f"{r['actor_lemma']} --({r['verb_lemma']})--> {r['goal_lemma']}]\n"
                    f"  {r['sentence_text']}\n"
                )

    elif args.cmd == "raw-kwic":
        rk = raw_kwic_search(args.pattern, corpus=args.corpus, window=args.window, limit=args.limit)
        if rk.empty:
            print("No matches.")
        else:
            for _, r in rk.iterrows():
                print(f"[{r['corpus']}|{r['outlet'][:16]:16s}] ...{r['left']} [[{r['node']}]] {r['right']}...")


if __name__ == "__main__":
    main()
