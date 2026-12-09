#!/usr/bin/env python3
"""
Full Corpus-Assisted Discourse Studies (CADS) & Semantic Transitivity Pipeline
for EU vs. US Media Coverage of the EU AI Act.

Outputs cached tables and parsed clause-participant instances to `analysis_outputs/`:
  - corpus_summary.csv, yearly_distribution.csv, top_outlets.csv
  - lemma_keyness_all.csv, lemma_keyness_content.csv, verb_keyness.csv
  - transitivity_instances.parquet
  - actor_role_summary.csv, actor_statistical_tests.csv
  - sfl_process_distribution.csv, material_subtype_distribution.csv
  - word_sketches.csv
  - dyadic_interactions.csv
  - induced_agency_xcomp.csv
"""

from __future__ import annotations

import math
import re
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import spacy
from scipy.stats import chi2_contingency

from cads_config import (
    ACTOR_LABELS,
    BOILERPLATE_PARA_RE,
    BOILERPLATE_STOP_LEMMAS,
    CITIZEN_PUBLIC_HEADS,
    CIVIL_SOCIETY_MODIFIERS,
    EU_CORE_HEADS,
    EU_INSTITUTIONAL_HEADS,
    NON_EU_MODIFIERS,
    TECH_GENERIC_HEADS,
    TECH_NAMED_ENTITIES,
    VERB_LEMMA_FIXES,
    classify_process,
    unify_spelling,
)

BOILERPLATE_RX = re.compile(BOILERPLATE_PARA_RE, re.IGNORECASE)

SMART_QUOTE_MAP = str.maketrans({
    "\u2018": "'",
    "\u2019": "'",
    "\u201c": '"',
    "\u201d": '"',
    "\u2013": "-",
    "\u2014": " - ",
    "\u00a0": " ",
})

REL_PRONOUNS = {"who", "whom", "that", "which", "whose"}
TECH_GIANT_MODS = {
    "tech", "technology", "ai", "digital", "silicon", "us", "u.s.",
    "american", "internet", "social", "search", "cloud", "big",
}
TECH_MAKER_MODS = {
    "ai", "model", "chip", "software", "tech", "chatbot", "tool", "system", "device",
}
NON_TECH_INDUSTRY_MODS = {
    "music", "film", "movie", "creative", "publishing", "news", "media",
    "entertainment", "automotive", "healthcare", "banking", "farming",
}


def normalize_text(text: str) -> str:
    """Normalize smart punctuation and whitespace for clean dependency parsing."""
    text = text.translate(SMART_QUOTE_MAP)
    text = re.sub(r"[ \t]+", " ", text)
    return text.strip()


def clean_verb_lemma(tok: spacy.tokens.Token) -> str:
    """Return normalized lowercase verb lemma with fixes for en_core_web_sm quirks."""
    raw_lower = tok.text.lower()
    if raw_lower in VERB_LEMMA_FIXES:
        return unify_spelling(VERB_LEMMA_FIXES[raw_lower])
    lem = tok.lemma_.lower().strip()
    if lem == "fin" and raw_lower.startswith("fin"):
        return "fine"
    return unify_spelling(lem)


def get_np_modifiers(tok: spacy.tokens.Token) -> set[str]:
    """Collect lowercase lemmas/texts of modifiers attached to a nominal head."""
    mods: set[str] = set()
    for child in tok.children:
        if child.dep_ in ("compound", "amod", "nmod", "poss"):
            mods.add(child.lemma_.lower())
            mods.add(child.text.lower())
            for sub in child.children:
                if sub.dep_ in ("compound", "amod", "case"):
                    mods.add(sub.lemma_.lower())
                    mods.add(sub.text.lower())
        elif child.dep_ == "prep" and child.lemma_.lower() in ("of", "in", "for"):
            for pobj in child.children:
                if pobj.dep_ == "pobj":
                    mods.add(pobj.lemma_.lower())
                    mods.add(pobj.text.lower())
    return mods


def get_compact_np(tok: spacy.tokens.Token) -> str:
    """Build a readable noun phrase snippet around nominal head `tok`."""
    parts = [
        c.text for c in tok.lefts
        if c.dep_ in ("det", "amod", "compound", "nummod")
    ]
    parts.append(tok.text)
    return " ".join(parts[-4:])


def classify_actor_token(tok: spacy.tokens.Token) -> str | None:
    """
    Map a nominal argument head token to one of the three focal social actor groups:
      - 'EU_Regulators'
      - 'Tech_Firms'
      - 'Citizens_Public'
    or None if outside the three focal groups.
    """
    if tok.pos_ not in ("NOUN", "PROPN"):
        return None

    lem = tok.lemma_.lower().strip()
    txt = tok.text.lower().strip()
    if not lem or not any(ch.isalpha() for ch in lem):
        return None

    mods = get_np_modifiers(tok)

    # --- 1. Citizens, Users & Public ---
    # Check "Europeans" (plural nominal head) before EU institutional check
    if txt in ("europeans",) or (lem == "european" and tok.tag_ in ("NNS", "NNPS")):
        return "Citizens_Public"

    if lem in CITIZEN_PUBLIC_HEADS and lem != "european":
        return "Citizens_Public"

    if lem in ("group", "advocate", "activist", "organization", "organisation", "ngo", "body"):
        if mods & CIVIL_SOCIETY_MODIFIERS:
            return "Citizens_Public"

    # --- 2. Tech Industry & Firms ---
    if lem in TECH_NAMED_ENTITIES or txt in TECH_NAMED_ENTITIES:
        # Guard common noun 'apple' if lowercase
        if lem == "apple" and not tok.text[0].isupper():
            return None
        return "Tech_Firms"

    if txt in ("chipmaker", "chipmakers"):
        return "Tech_Firms"

    if lem in TECH_GENERIC_HEADS:
        if lem == "tech":
            return "Tech_Firms" if ("big" in mods or "giant" in mods or "us" in mods or "u.s." in mods) else None
        if lem == "giant":
            return "Tech_Firms" if (mods & TECH_GIANT_MODS) else None
        if lem == "maker":
            if txt in ("lawmaker", "lawmakers", "policymaker", "policymakers", "decision-maker", "decision-makers"):
                pass  # handled below if regulatory
            elif mods & TECH_MAKER_MODS:
                return "Tech_Firms"
            else:
                return None
        elif lem == "industry":
            if mods & NON_TECH_INDUSTRY_MODS:
                return None
            return "Tech_Firms"
        else:
            return "Tech_Firms"

    # --- 3. EU Regulators & Institutions ---
    if lem in EU_CORE_HEADS or txt in ("eu", "e.u.", "meps"):
        return "EU_Regulators"

    if lem == "union" and ("european" in mods or "eu" in mods):
        return "EU_Regulators"

    if lem == "state" and "member" in mods:
        return "EU_Regulators"

    if lem == "office" and ("ai" in mods and not (mods & NON_EU_MODIFIERS)):
        return "EU_Regulators"

    if lem in EU_INSTITUTIONAL_HEADS:
        if mods & NON_EU_MODIFIERS:
            return None
        return "EU_Regulators"

    return None


def expand_conj_nouns(tok: spacy.tokens.Token) -> list[spacy.tokens.Token]:
    """Return [tok] plus any coordinated noun heads (`conj`)."""
    result = [tok]
    seen = {tok.i}
    stack = [tok]
    while stack:
        cur = stack.pop()
        for child in cur.children:
            if child.dep_ == "conj" and child.pos_ in ("NOUN", "PROPN") and child.i not in seen:
                seen.add(child.i)
                result.append(child)
                stack.append(child)
    return result


def resolve_argument_token(tok: spacy.tokens.Token, verb: spacy.tokens.Token) -> list[spacy.tokens.Token]:
    """Resolve relative pronouns (`who/that/which`) to the antecedent head noun and expand `conj`."""
    if tok.lemma_.lower() in REL_PRONOUNS or tok.text.lower() in REL_PRONOUNS:
        if verb.dep_ in ("relcl", "acl") and verb.head.pos_ in ("NOUN", "PROPN"):
            return expand_conj_nouns(verb.head)
        return []
    if tok.pos_ in ("NOUN", "PROPN"):
        return expand_conj_nouns(tok)
    return []


def get_inherited_active_subjects(verb: spacy.tokens.Token) -> list[spacy.tokens.Token]:
    """Walk up verb coordination (`conj`) to inherit shared active subject."""
    cur = verb
    visited = {cur.i}
    while cur.dep_ == "conj" and cur.head.pos_ == "VERB" and cur.head.i not in visited:
        parent = cur.head
        visited.add(parent.i)
        direct_subjs = [c for c in parent.children if c.dep_ == "nsubj"]
        if direct_subjs:
            out: list[spacy.tokens.Token] = []
            for s in direct_subjs:
                out.extend(resolve_argument_token(s, parent))
            return out
        cur = parent
    return []


def log_likelihood_g2(c1: int, n1: int, c2: int, n2: int) -> float:
    """Compute Dunning's Log-Likelihood G^2 for 2x2 corpus comparison."""
    if c1 == 0 and c2 == 0:
        return 0.0
    total_c = c1 + c2
    total_n = n1 + n2
    e1 = n1 * (total_c / total_n)
    e2 = n2 * (total_c / total_n)
    g2 = 0.0
    if c1 > 0 and e1 > 0:
        g2 += c1 * math.log(c1 / e1)
    if c2 > 0 and e2 > 0:
        g2 += c2 * math.log(c2 / e2)
    return 2.0 * g2


def compute_log_dice(f_av: int, f_a: int, f_v: int) -> float:
    """Compute Sketch Engine Rychly (2008) logDice score."""
    if f_av <= 0 or (f_a + f_v) <= 0:
        return -99.0
    return 14.0 + math.log2((2.0 * f_av) / (f_a + f_v))


ANALYSIS_DIR = Path(__file__).resolve().parent
SCRAPING_DIR = ANALYSIS_DIR.parent / "scraping"


def resolve_corpus_path(raw_filepath: object) -> Path:
    """Resolve an article filepath whether run from repo root, scraping/, or analysis/."""
    s = str(raw_filepath or "").strip()
    fp = Path(s)
    if fp.exists():
        return fp
    return SCRAPING_DIR / s


def save_sfl_summary_tables(sfl_dist: pd.DataFrame, out_dir: Path) -> None:
    """Save clean Actor/Goal share and SFL process summary tables derived from sfl_dist."""
    grp_order = ["EU_Regulators", "Tech_Firms", "Citizens_Public"]
    proc_order = ["Material", "Verbal", "Relational", "Mental"]

    # 1. Aggregate count by (corpus, actor_group, role) -> actor_count, goal_count, shares
    role_agg = (
        sfl_dist.groupby(["corpus", "actor_group", "role"])["count"]
        .sum()
        .unstack("role", fill_value=0)
        .reset_index()
    )
    role_agg["actor_count"] = role_agg.get("Actor", 0).astype(int)
    role_agg["goal_count"] = role_agg.get("Goal", 0).astype(int)
    role_agg["total"] = role_agg["actor_count"] + role_agg["goal_count"]
    role_agg["actor_share"] = (role_agg["actor_count"] / role_agg["total"] * 100.0).round(1)
    role_agg["goal_share"] = (role_agg["goal_count"] / role_agg["total"] * 100.0).round(1)
    role_agg["actor_label"] = role_agg["actor_group"].map(ACTOR_LABELS)
    role_agg["actor_group"] = pd.Categorical(role_agg["actor_group"], categories=grp_order, ordered=True)
    role_agg = role_agg.sort_values(["actor_group", "corpus"]).reset_index(drop=True)
    role_agg[
        ["corpus", "actor_group", "actor_label", "actor_count", "goal_count", "total", "actor_share", "goal_share"]
    ].to_csv(out_dir / "sfl_actor_goal_summary.csv", index=False)

    # 2. Each process_type's share out of (corpus, actor_group) — tidy + wide presentation table
    proc_agg = (
        sfl_dist.groupby(["corpus", "actor_group", "process_type"])["count"]
        .sum()
        .reset_index()
    )
    proc_agg["group_total"] = proc_agg.groupby(["corpus", "actor_group"])["count"].transform("sum")
    proc_agg["process_share"] = (proc_agg["count"] / proc_agg["group_total"] * 100.0).round(1)
    proc_agg["actor_label"] = proc_agg["actor_group"].map(ACTOR_LABELS)
    proc_agg["actor_group"] = pd.Categorical(proc_agg["actor_group"], categories=grp_order, ordered=True)
    proc_agg["process_type"] = pd.Categorical(proc_agg["process_type"], categories=proc_order, ordered=True)
    proc_agg = proc_agg.sort_values(["actor_group", "corpus", "process_type"]).reset_index(drop=True)
    proc_agg[
        ["corpus", "actor_group", "actor_label", "process_type", "count", "group_total", "process_share"]
    ].to_csv(out_dir / "sfl_process_by_actor_tidy.csv", index=False)

    wide_rows: list[dict[str, object]] = []
    for grp in grp_order:
        for corp in ("EU", "US"):
            sub = proc_agg[(proc_agg["actor_group"] == grp) & (proc_agg["corpus"] == corp)].set_index("process_type")
            if sub.empty:
                continue
            tot = int(sub["group_total"].iloc[0])
            row_w: dict[str, object] = {
                "Actor Group": ACTOR_LABELS[grp],
                "Corpus": corp,
            }
            for p in proc_order:
                cnt = int(sub.loc[p, "count"]) if p in sub.index else 0
                sh = float(sub.loc[p, "process_share"]) if p in sub.index else 0.0
                row_w[f"{p} n (%)"] = f"{cnt} ({sh:.1f}%)"
            row_w["Total"] = tot
            wide_rows.append(row_w)
    pd.DataFrame(wide_rows).to_csv(out_dir / "sfl_process_by_actor_wide.csv", index=False)

    # 3. Compact 12-row wide table split by Role (Actor vs. Goal)
    role_wide_rows: list[dict[str, object]] = []
    for grp in grp_order:
        for role in ("Actor", "Goal"):
            for corp in ("EU", "US"):
                sub_r = sfl_dist[
                    (sfl_dist["actor_group"] == grp)
                    & (sfl_dist["role"] == role)
                    & (sfl_dist["corpus"] == corp)
                ].set_index("process_type")
                if sub_r.empty:
                    continue
                tot_r = int(sub_r["count"].sum())
                rw: dict[str, object] = {
                    "Actor Group": ACTOR_LABELS[grp],
                    "Role": role,
                    "Corpus": corp,
                }
                for p in proc_order:
                    cnt = int(sub_r.loc[p, "count"]) if p in sub_r.index else 0
                    sh = float(sub_r.loc[p, "pct"]) if p in sub_r.index else 0.0
                    rw[f"{p} n (%)"] = f"{cnt} ({sh:.1f}%)"
                rw["Total"] = tot_r
                role_wide_rows.append(rw)
    pd.DataFrame(role_wide_rows).to_csv(out_dir / "sfl_process_by_role_wide.csv", index=False)


def save_overall_role_verb_tables(
    trans_df: pd.DataFrame,
    n_eu: int,
    n_us: int,
    out_dir: Path,
    top_tidy: int = 30,
    top_comp: int = 20,
) -> None:
    """Build and save overall top Actor/Goal verb tables across all focal actor groups."""
    short_grp = {
        "EU_Regulators": "EU",
        "Tech_Firms": "Tech",
        "Citizens_Public": "Citizens",
    }
    tidy_rows: list[dict[str, object]] = []

    for role in ("Goal", "Actor"):
        role_sub = trans_df[trans_df["role"] == role]
        per_corpus_ranked: dict[str, list[dict[str, object]]] = {"EU": [], "US": []}

        for corpus, n_tok in (("EU", n_eu), ("US", n_us)):
            c_sub = role_sub[role_sub["corpus"] == corpus]
            vc = c_sub["verb_lemma"].value_counts().head(top_tidy)

            for rank_idx, (v_lem, tot) in enumerate(vc.items(), start=1):
                v_rows = c_sub[c_sub["verb_lemma"] == v_lem]
                grp_counts = v_rows["actor_group"].value_counts().to_dict()
                n_reg = int(grp_counts.get("EU_Regulators", 0))
                n_tech = int(grp_counts.get("Tech_Firms", 0))
                n_cit = int(grp_counts.get("Citizens_Public", 0))

                sorted_grps = sorted(
                    [("EU_Regulators", n_reg), ("Tech_Firms", n_tech), ("Citizens_Public", n_cit)],
                    key=lambda x: x[1],
                    reverse=True,
                )
                breakdown_str = ", ".join(
                    f"{short_grp[g]} ({cnt})" for g, cnt in sorted_grps if cnt > 0
                )
                top_g, top_cnt = sorted_grps[0]
                share = top_cnt / max(int(tot), 1)
                primary_str = (
                    f"{top_g} ({top_cnt})"
                    if share >= 0.60
                    else f"Mixed ({breakdown_str})"
                )

                proc_t, mat_s = classify_process(str(v_lem))
                pmw_val = round((int(tot) / n_tok) * 1_000_000, 2)

                rec = {
                    "corpus": corpus,
                    "role": role,
                    "rank": rank_idx,
                    "verb_lemma": v_lem,
                    "process_type": proc_t,
                    "material_subtype": mat_s,
                    "total_count": int(tot),
                    "pmw": pmw_val,
                    "EU_Regulators_n": n_reg,
                    "Tech_Firms_n": n_tech,
                    "Citizens_Public_n": n_cit,
                    "primary_group": primary_str,
                    "group_breakdown": breakdown_str,
                }
                tidy_rows.append(rec)
                if rank_idx <= top_comp:
                    per_corpus_ranked[corpus].append(rec)

        comp_rows: list[dict[str, object]] = []
        max_len = max(len(per_corpus_ranked["EU"]), len(per_corpus_ranked["US"]))
        role_col_label = "Target Breakdown" if role == "Goal" else "Actor Breakdown"
        for i in range(max_len):
            row_out: dict[str, object] = {"Rank": i + 1}
            for corp in ("EU", "US"):
                if i < len(per_corpus_ranked[corp]):
                    item = per_corpus_ranked[corp][i]
                    row_out[f"{corp} {role} Verb"] = item["verb_lemma"]
                    row_out[f"{corp} Process"] = item["process_type"]
                    row_out[f"{corp} Count (PMW)"] = f"{item['total_count']} ({item['pmw']:.1f})"
                    row_out[f"{corp} {role_col_label}"] = item["group_breakdown"]
                else:
                    row_out[f"{corp} {role} Verb"] = ""
                    row_out[f"{corp} Process"] = ""
                    row_out[f"{corp} Count (PMW)"] = ""
                    row_out[f"{corp} {role_col_label}"] = ""
            comp_rows.append(row_out)

        comp_fname = (
            "top_goal_verbs_comparison.csv"
            if role == "Goal"
            else "top_actor_verbs_comparison.csv"
        )
        pd.DataFrame(comp_rows).to_csv(out_dir / comp_fname, index=False)

    pd.DataFrame(tidy_rows).to_csv(out_dir / "overall_role_verbs.csv", index=False)


def run_pipeline(
    log_csv: Path = SCRAPING_DIR / "corpus_log_filtered.csv",
    out_dir: Path = ANALYSIS_DIR / "outputs",
    n_process: int = 4,
) -> None:
    t0 = time.time()
    out_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(log_csv)
    saved = df[df["status"] == "saved"].copy().reset_index(drop=True)
    saved["year"] = saved["publish_date"].astype(str).str.slice(0, 4)

    print(f"Loaded {len(saved)} saved articles ({saved['corpus'].value_counts().to_dict()}).")

    # --- Save metadata summaries ---
    corpus_summary = (
        saved.groupby("corpus")
        .agg(
            Articles=("filepath", "count"),
            Outlets=("media_name", "nunique"),
            Total_Words=("word_count", "sum"),
            Mean_Words=("word_count", "mean"),
            SD_Words=("word_count", "std"),
            Median_Words=("word_count", "median"),
            IQR_Words=("word_count", lambda s: s.quantile(0.75) - s.quantile(0.25)),
        )
        .round(1)
        .reset_index()
    )
    corpus_summary.to_csv(out_dir / "corpus_summary.csv", index=False)

    yearly = (
        saved.groupby(["year", "corpus"])
        .agg(Articles=("filepath", "count"), Total_Words=("word_count", "sum"))
        .reset_index()
    )
    yearly.to_csv(out_dir / "yearly_distribution.csv", index=False)

    top_outlets = (
        saved.groupby(["corpus", "media_name"])
        .agg(Articles=("filepath", "count"), Total_Words=("word_count", "sum"))
        .sort_values(["corpus", "Articles"], ascending=[True, False])
        .reset_index()
    )
    top_outlets.to_csv(out_dir / "top_outlets.csv", index=False)

    # --- First pass: detect outlet-repeated web-chrome paragraphs (>=5 times in same outlet) ---
    outlet_para_counts: dict[str, Counter] = defaultdict(Counter)
    raw_docs: list[tuple[pd.Series, list[str]]] = []
    for _, row in saved.iterrows():
        fp = resolve_corpus_path(row["filepath"])
        if not fp.exists():
            continue
        raw = fp.read_text(encoding="utf-8")
        paras = [normalize_text(line) for line in raw.splitlines() if normalize_text(line)]
        if not paras:
            continue
        outlet = str(row["media_name"]).strip()
        for p in set(paras):
            if len(p) >= 20:
                outlet_para_counts[outlet][p] += 1
        raw_docs.append((row, paras))

    # --- Load cleaned texts (stripping outlet boilerplate & CTA/cookie chrome) ---
    records: list[dict] = []
    texts: list[str] = []
    stripped_paras = 0
    for row, paras in raw_docs:
        outlet = str(row["media_name"]).strip()
        kept_paras: list[str] = []
        for p in paras:
            if len(p) >= 20 and outlet_para_counts[outlet][p] >= 5:
                stripped_paras += 1
                continue
            if BOILERPLATE_RX.search(p):
                stripped_paras += 1
                continue
            kept_paras.append(p)
        cleaned = "\n".join(kept_paras).strip()
        if not cleaned:
            continue
        fp = resolve_corpus_path(row["filepath"])
        records.append({
            "doc_id": fp.stem,
            "corpus": str(row["corpus"]).strip(),
            "year": str(row["year"]).strip(),
            "publish_date": str(row["publish_date"]).strip(),
            "media_name": outlet,
            "title": str(row["title"]).strip(),
            "url": str(row["url"]).strip(),
            "word_count": int(row["word_count"]),
        })
        texts.append(cleaned)

    print(
        f"Prepared {len(texts)} valid article bodies (stripped {stripped_paras:,} "
        f"outlet-chrome/boilerplate paragraphs). Running spaCy dependency parser..."
    )

    nlp = spacy.load("en_core_web_sm", disable=["ner"])

    # --- Aggregators for Keyness ---
    alpha_tokens_total: dict[str, int] = {"EU": 0, "US": 0}
    doc_counts: dict[str, int] = Counter(r["corpus"] for r in records)
    lemma_freq: dict[str, Counter] = {"EU": Counter(), "US": Counter()}
    lemma_doc_freq: dict[str, Counter] = {"EU": Counter(), "US": Counter()}
    lemma_outlets: dict[str, dict[tuple[str, str], set[str]]] = {
        "EU": defaultdict(set),
        "US": defaultdict(set),
    }

    # --- Aggregators for Word Sketch corpus-wide marginals ---
    any_actor_verb_freq: dict[str, Counter] = {"EU": Counter(), "US": Counter()}
    any_goal_verb_freq: dict[str, Counter] = {"EU": Counter(), "US": Counter()}

    # --- Instance lists ---
    transitivity_rows: list[dict] = []
    dyad_rows: list[dict] = []
    xcomp_rows: list[dict] = []

    for idx, (meta, doc) in enumerate(zip(records, nlp.pipe(texts, batch_size=32, n_process=n_process))):
        corpus = meta["corpus"]
        outlet = meta["media_name"]
        seen_in_doc: set[tuple[str, str]] = set()

        # 1. Token/Lemma tally for Keyness
        for tok in doc:
            if not tok.is_alpha:
                continue
            alpha_tokens_total[corpus] += 1
            if tok.is_stop and tok.pos_ not in ("VERB", "NOUN", "PROPN", "ADJ"):
                continue
            pos = tok.pos_
            if pos not in ("NOUN", "PROPN", "VERB", "ADJ", "ADV"):
                continue
            lem = (
                clean_verb_lemma(tok)
                if pos == "VERB"
                else unify_spelling(tok.lemma_.lower().strip())
            )
            if len(lem) < 2:
                continue
            key = (lem, pos)
            lemma_freq[corpus][key] += 1
            seen_in_doc.add(key)
            lemma_outlets[corpus][key].add(outlet)

        for key in seen_in_doc:
            lemma_doc_freq[corpus][key] += 1

        # 2. Clause-level Syntactic & Semantic Transitivity Extraction
        for v in doc:
            if v.pos_ != "VERB" or not v.is_alpha:
                continue
            v_lem = clean_verb_lemma(v)
            if len(v_lem) < 2:
                continue

            proc_type, mat_sub = classify_process(v_lem)
            is_passive = any(c.dep_ in ("auxpass", "nsubjpass") for c in v.children)
            negated = any(c.dep_ == "neg" for c in v.children)
            modals = [
                c.text.lower() for c in v.children
                if c.dep_ == "aux" and c.tag_ == "MD"
            ]
            modal_str = modals[0] if modals else ""

            # Collect active subjects
            active_subjs: list[spacy.tokens.Token] = []
            direct_nsubj = [c for c in v.children if c.dep_ == "nsubj"]
            if direct_nsubj:
                for c in direct_nsubj:
                    active_subjs.extend(resolve_argument_token(c, v))
            elif not is_passive:
                active_subjs = get_inherited_active_subjects(v)

            # Collect passive by-agents
            by_agents: list[spacy.tokens.Token] = []
            agent_preps = [c for c in v.children if c.dep_ == "agent"]
            for ag in agent_preps:
                for pobj in ag.children:
                    if pobj.dep_ == "pobj":
                        by_agents.extend(resolve_argument_token(pobj, v))
            has_by_agent = len(by_agents) > 0 or len(agent_preps) > 0

            # Collect direct & dative objects (active Goals)
            direct_objs: list[spacy.tokens.Token] = []
            dative_objs: list[spacy.tokens.Token] = []
            for c in v.children:
                if c.dep_ in ("dobj", "obj"):
                    direct_objs.extend(resolve_argument_token(c, v))
                elif c.dep_ == "dative":
                    dative_objs.extend(resolve_argument_token(c, v))

            # Collect passive subjects (passive Goals)
            passive_subjs: list[spacy.tokens.Token] = []
            for c in v.children:
                if c.dep_ == "nsubjpass":
                    passive_subjs.extend(resolve_argument_token(c, v))

            has_explicit_goal = (len(direct_objs) + len(passive_subjs)) > 0

            # Update corpus-wide verb marginals for true Sketch Engine logDice
            all_actors_in_clause = active_subjs + by_agents
            all_goals_in_clause = direct_objs + dative_objs + passive_subjs
            if all_actors_in_clause:
                any_actor_verb_freq[corpus][v_lem] += len(all_actors_in_clause)
            if all_goals_in_clause:
                any_goal_verb_freq[corpus][v_lem] += len(all_goals_in_clause)

            # Classify focal actors and goals in this clause
            focal_actors: list[tuple[spacy.tokens.Token, str, str]] = []
            for t in active_subjs:
                grp = classify_actor_token(t)
                if grp:
                    focal_actors.append((t, grp, "active_subject"))
            for t in by_agents:
                grp = classify_actor_token(t)
                if grp:
                    focal_actors.append((t, grp, "passive_by_agent"))

            focal_goals: list[tuple[spacy.tokens.Token, str, str]] = []
            for t in direct_objs:
                grp = classify_actor_token(t)
                if grp:
                    focal_goals.append((t, grp, "direct_object"))
            for t in dative_objs:
                grp = classify_actor_token(t)
                if grp:
                    focal_goals.append((t, grp, "dative_object"))
            for t in passive_subjs:
                grp = classify_actor_token(t)
                if grp:
                    focal_goals.append((t, grp, "passive_subject"))

            sent_text = v.sent.text.strip().replace("\n", " ")

            # Counterpart references for rich clause inspection
            first_goal_grp = focal_goals[0][1] if focal_goals else (
                "Other_Entity" if all_goals_in_clause else "None"
            )
            first_goal_lem = (
                focal_goals[0][0].lemma_.lower()
                if focal_goals
                else (all_goals_in_clause[0].lemma_.lower() if all_goals_in_clause else "")
            )
            first_actor_grp = focal_actors[0][1] if focal_actors else (
                "Other_Entity" if all_actors_in_clause else "Agentless"
            )
            first_actor_lem = (
                focal_actors[0][0].lemma_.lower()
                if focal_actors
                else (all_actors_in_clause[0].lemma_.lower() if all_actors_in_clause else "")
            )

            for tok_a, grp_a, sub_a in focal_actors:
                transitivity_rows.append({
                    "doc_id": meta["doc_id"],
                    "corpus": corpus,
                    "year": meta["year"],
                    "publish_date": meta["publish_date"],
                    "media_name": outlet,
                    "title": meta["title"],
                    "actor_group": grp_a,
                    "noun_text": tok_a.text,
                    "noun_lemma": tok_a.lemma_.lower(),
                    "np_text": get_compact_np(tok_a),
                    "role": "Actor",
                    "role_subtype": sub_a,
                    "is_passive": is_passive,
                    "has_by_agent": has_by_agent,
                    "is_transitive_material": (
                        proc_type == "Material" and sub_a == "active_subject" and has_explicit_goal
                    ),
                    "verb_lemma": v_lem,
                    "verb_text": v.text,
                    "process_type": proc_type,
                    "material_subtype": mat_sub,
                    "negated": negated,
                    "modal_aux": modal_str,
                    "counterpart_group": first_goal_grp,
                    "counterpart_lemma": first_goal_lem,
                    "sentence_text": sent_text,
                })

            for tok_g, grp_g, sub_g in focal_goals:
                transitivity_rows.append({
                    "doc_id": meta["doc_id"],
                    "corpus": corpus,
                    "year": meta["year"],
                    "publish_date": meta["publish_date"],
                    "media_name": outlet,
                    "title": meta["title"],
                    "actor_group": grp_g,
                    "noun_text": tok_g.text,
                    "noun_lemma": tok_g.lemma_.lower(),
                    "np_text": get_compact_np(tok_g),
                    "role": "Goal",
                    "role_subtype": sub_g,
                    "is_passive": (sub_g == "passive_subject"),
                    "has_by_agent": has_by_agent,
                    "is_transitive_material": (proc_type == "Material"),
                    "verb_lemma": v_lem,
                    "verb_text": v.text,
                    "process_type": proc_type,
                    "material_subtype": mat_sub,
                    "negated": negated,
                    "modal_aux": modal_str,
                    "counterpart_group": first_actor_grp,
                    "counterpart_lemma": first_actor_lem,
                    "sentence_text": sent_text,
                })

            # Record explicit focal Actor -> Verb -> focal Goal dyads
            if focal_actors and focal_goals:
                for tok_a, grp_a, _ in focal_actors:
                    for tok_g, grp_g, _ in focal_goals:
                        dyad_rows.append({
                            "doc_id": meta["doc_id"],
                            "corpus": corpus,
                            "year": meta["year"],
                            "media_name": outlet,
                            "actor_group": grp_a,
                            "actor_lemma": tok_a.lemma_.lower(),
                            "verb_lemma": v_lem,
                            "process_type": proc_type,
                            "material_subtype": mat_sub,
                            "goal_group": grp_g,
                            "goal_lemma": tok_g.lemma_.lower(),
                            "is_passive": is_passive,
                            "sentence_text": sent_text,
                        })

            # 3. Object-control induced/regulated agency (`xcomp`, e.g., "require companies to disclose")
            if direct_objs:
                xcomps = [
                    c for c in v.children
                    if c.dep_ == "xcomp" and c.pos_ == "VERB" and c.is_alpha
                ]
                if xcomps:
                    for xverb in xcomps:
                        x_lem = clean_verb_lemma(xverb)
                        for tok_g, grp_g, _ in [
                            (t, classify_actor_token(t), "direct_object") for t in direct_objs
                        ]:
                            if grp_g:
                                xcomp_rows.append({
                                    "doc_id": meta["doc_id"],
                                    "corpus": corpus,
                                    "year": meta["year"],
                                    "media_name": outlet,
                                    "matrix_actor_group": first_actor_grp,
                                    "matrix_actor_lemma": first_actor_lem,
                                    "matrix_verb": v_lem,
                                    "controlled_group": grp_g,
                                    "controlled_lemma": tok_g.lemma_.lower(),
                                    "infinitive_verb": x_lem,
                                    "sentence_text": sent_text,
                                })

        if (idx + 1) % 500 == 0:
            print(f"  Parsed {idx + 1}/{len(records)} articles ({time.time() - t0:.1f}s)...")

    print(f"Finished NLP parsing in {time.time() - t0:.1f}s.")
    print(f"Total alpha tokens: EU={alpha_tokens_total['EU']:,}, US={alpha_tokens_total['US']:,}")

    # =========================================================================
    # Save 1: Keyness Tables (Sketch Engine Simple Maths + Log-Likelihood + LogRatio)
    # =========================================================================
    all_keys = set(lemma_freq["EU"].keys()) | set(lemma_freq["US"].keys())
    n_eu = alpha_tokens_total["EU"]
    n_us = alpha_tokens_total["US"]
    docs_eu = doc_counts["EU"]
    docs_us = doc_counts["US"]

    keyness_records = []
    for lem, pos in all_keys:
        f_eu = lemma_freq["EU"][(lem, pos)]
        f_us = lemma_freq["US"][(lem, pos)]
        if (f_eu + f_us) < 15:
            continue
        df_eu = lemma_doc_freq["EU"][(lem, pos)]
        df_us = lemma_doc_freq["US"][(lem, pos)]
        out_eu = len(lemma_outlets["EU"][(lem, pos)])
        out_us = len(lemma_outlets["US"][(lem, pos)])

        pmw_eu = (f_eu / n_eu) * 1_000_000
        pmw_us = (f_us / n_us) * 1_000_000

        # Sketch Engine Simple Maths (N = 100 default, plus N = 10)
        sm100_eu_vs_us = (pmw_eu + 100.0) / (pmw_us + 100.0)
        sm100_us_vs_eu = (pmw_us + 100.0) / (pmw_eu + 100.0)

        # Hardie's Log Ratio (smoothed with +0.5 occurrence)
        pmw_eu_s = ((f_eu + 0.5) / n_eu) * 1_000_000
        pmw_us_s = ((f_us + 0.5) / n_us) * 1_000_000
        log_ratio = math.log2(pmw_eu_s / pmw_us_s)

        g2 = log_likelihood_g2(f_eu, n_eu, f_us, n_us)
        direction = "EU" if pmw_eu >= pmw_us else "US"
        signed_g2 = g2 if direction == "EU" else -g2

        is_boilerplate = (
            lem in BOILERPLATE_STOP_LEMMAS
            or pos == "PROPN"
            or (direction == "EU" and out_eu < 4)
            or (direction == "US" and out_us < 4)
        )

        keyness_records.append({
            "lemma": lem,
            "pos": pos,
            "freq_EU": f_eu,
            "freq_US": f_us,
            "pmw_EU": round(pmw_eu, 2),
            "pmw_US": round(pmw_us, 2),
            "doc_pct_EU": round(100.0 * df_eu / docs_eu, 1),
            "doc_pct_US": round(100.0 * df_us / docs_us, 1),
            "outlets_EU": out_eu,
            "outlets_US": out_us,
            "simple_maths_EU": round(sm100_eu_vs_us, 3),
            "simple_maths_US": round(sm100_us_vs_eu, 3),
            "log_ratio_EU_US": round(log_ratio, 3),
            "G2": round(g2, 2),
            "signed_G2": round(signed_g2, 2),
            "key_in": direction,
            "is_boilerplate_or_propn": is_boilerplate,
        })

    key_df = pd.DataFrame(keyness_records).sort_values("G2", ascending=False)
    key_df.to_csv(out_dir / "lemma_keyness_all.csv", index=False)

    content_key_df = key_df[
        (~key_df["is_boilerplate_or_propn"])
        & (key_df["pos"].isin(["NOUN", "VERB", "ADJ"]))
        & ((key_df["doc_pct_EU"] >= 2.0) | (key_df["doc_pct_US"] >= 2.0))
    ].copy()
    content_key_df.to_csv(out_dir / "lemma_keyness_content.csv", index=False)

    verb_key_df = content_key_df[content_key_df["pos"] == "VERB"].copy()
    verb_key_df.to_csv(out_dir / "verb_keyness.csv", index=False)

    # =========================================================================
    # Save 2: Full Clause-Participant Transitivity Instances (Parquet)
    # =========================================================================
    trans_df = pd.DataFrame(transitivity_rows)
    trans_df.to_parquet(out_dir / "transitivity_instances.parquet", index=False)
    print(f"Saved {len(trans_df):,} focal clause-participant instances to Parquet.")

    # =========================================================================
    # Save 3: Actor vs. Goal Summary & Statistical Tests
    # =========================================================================
    role_summary_rows = []
    for grp in ["EU_Regulators", "Tech_Firms", "Citizens_Public"]:
        for corpus, n_tok in [("EU", n_eu), ("US", n_us)]:
            sub = trans_df[(trans_df["actor_group"] == grp) & (trans_df["corpus"] == corpus)]
            actors = sub[sub["role"] == "Actor"]
            goals = sub[sub["role"] == "Goal"]
            n_act = len(actors)
            n_goal = len(goals)
            total = n_act + n_goal
            pass_goals = goals[goals["role_subtype"] == "passive_subject"]
            agentless_pass = pass_goals[~pass_goals["has_by_agent"]]
            trans_mat_act = actors[actors["is_transitive_material"]]

            role_summary_rows.append({
                "actor_group": grp,
                "actor_label": ACTOR_LABELS[grp],
                "corpus": corpus,
                "Actor_n": n_act,
                "Goal_n": n_goal,
                "Total_n": total,
                "Actor_pmw": round((n_act / n_tok) * 1_000_000, 1),
                "Goal_pmw": round((n_goal / n_tok) * 1_000_000, 1),
                "Total_pmw": round((total / n_tok) * 1_000_000, 1),
                "Actor_Goal_Ratio": round(n_act / max(n_goal, 1), 2),
                "Agency_Share_Pct": round(100.0 * n_act / max(total, 1), 1),
                "Transitive_Material_Actor_n": len(trans_mat_act),
                "Transitive_Material_Actor_Pct": round(100.0 * len(trans_mat_act) / max(n_act, 1), 1),
                "Passive_Goal_n": len(pass_goals),
                "Passive_Goal_Pct": round(100.0 * len(pass_goals) / max(n_goal, 1), 1),
                "Agentless_Passive_Pct": round(100.0 * len(agentless_pass) / max(len(pass_goals), 1), 1),
            })

    role_summary_df = pd.DataFrame(role_summary_rows)
    role_summary_df.to_csv(out_dir / "actor_role_summary.csv", index=False)

    # Chi-square tests comparing EU vs US Actor/Goal balance per social actor group
    stat_rows = []
    for grp in ["EU_Regulators", "Tech_Firms", "Citizens_Public"]:
        eu_row = role_summary_df[(role_summary_df["actor_group"] == grp) & (role_summary_df["corpus"] == "EU")].iloc[0]
        us_row = role_summary_df[(role_summary_df["actor_group"] == grp) & (role_summary_df["corpus"] == "US")].iloc[0]
        table = np.array([
            [eu_row["Actor_n"], eu_row["Goal_n"]],
            [us_row["Actor_n"], us_row["Goal_n"]],
        ])
        chi2, p_val, _, _ = chi2_contingency(table)
        n_tot = table.sum()
        cramers_v = math.sqrt(chi2 / n_tot) if n_tot > 0 else 0.0
        stat_rows.append({
            "actor_group": grp,
            "actor_label": ACTOR_LABELS[grp],
            "EU_Agency_Pct": eu_row["Agency_Share_Pct"],
            "US_Agency_Pct": us_row["Agency_Share_Pct"],
            "Diff_EU_minus_US_Pct": round(eu_row["Agency_Share_Pct"] - us_row["Agency_Share_Pct"], 2),
            "EU_AGR": eu_row["Actor_Goal_Ratio"],
            "US_AGR": us_row["Actor_Goal_Ratio"],
            "chi2": round(chi2, 2),
            "p_value": p_val,
            "cramers_v": round(cramers_v, 4),
        })
    pd.DataFrame(stat_rows).to_csv(out_dir / "actor_statistical_tests.csv", index=False)

    # =========================================================================
    # Save 4: Hallidayan SFL Process Type & Material Subtype Distributions
    # =========================================================================
    sfl_dist = (
        trans_df.groupby(["corpus", "actor_group", "role", "process_type"])
        .size()
        .reset_index(name="count")
    )
    sfl_totals = sfl_dist.groupby(["corpus", "actor_group", "role"])["count"].transform("sum")
    sfl_dist["pct"] = (100.0 * sfl_dist["count"] / sfl_totals).round(1)
    sfl_dist.to_csv(out_dir / "sfl_process_distribution.csv", index=False)
    save_sfl_summary_tables(sfl_dist, out_dir)

    mat_only = trans_df[trans_df["process_type"] == "Material"].copy()
    mat_dist = (
        mat_only.groupby(["corpus", "actor_group", "role", "material_subtype"])
        .size()
        .reset_index(name="count")
    )
    mat_totals = mat_dist.groupby(["corpus", "actor_group", "role"])["count"].transform("sum")
    mat_dist["pct"] = (100.0 * mat_dist["count"] / mat_totals).round(1)
    mat_dist.to_csv(out_dir / "material_subtype_distribution.csv", index=False)

    # =========================================================================
    # Save 5: Sketch Engine-style Word Sketches (logDice)
    # =========================================================================
    ws_rows = []
    for corpus, n_tok in [("EU", n_eu), ("US", n_us)]:
        for grp in ["EU_Regulators", "Tech_Firms", "Citizens_Public"]:
            for role in ["Actor", "Goal"]:
                sub = trans_df[
                    (trans_df["corpus"] == corpus)
                    & (trans_df["actor_group"] == grp)
                    & (trans_df["role"] == role)
                ]
                f_a = len(sub)
                if f_a == 0:
                    continue
                v_counts = sub["verb_lemma"].value_counts()
                marginal_map = any_actor_verb_freq[corpus] if role == "Actor" else any_goal_verb_freq[corpus]
                for v_lem, f_av in v_counts.items():
                    if f_av < 3:
                        continue
                    f_v = marginal_map[v_lem]
                    ld = compute_log_dice(int(f_av), int(f_a), int(f_v))
                    proc_t, mat_s = classify_process(v_lem)
                    ws_rows.append({
                        "corpus": corpus,
                        "actor_group": grp,
                        "role": role,
                        "verb_lemma": v_lem,
                        "process_type": proc_t,
                        "material_subtype": mat_s,
                        "cooc_freq": int(f_av),
                        "actor_slot_total": int(f_a),
                        "verb_slot_total": int(f_v),
                        "pct_of_actor_role": round(100.0 * f_av / f_a, 2),
                        "pmw": round((f_av / n_tok) * 1_000_000, 2),
                        "logDice": round(ld, 2),
                    })

    ws_df = pd.DataFrame(ws_rows).sort_values(
        ["corpus", "actor_group", "role", "logDice"], ascending=[True, True, True, False]
    )
    ws_df.to_csv(out_dir / "word_sketches.csv", index=False)

    # Save 5b: Overall Top Goal & Actor Verbs across all focal groups
    save_overall_role_verb_tables(trans_df, n_eu, n_us, out_dir)

    # =========================================================================
    # Save 6: Dyadic Interactions (Who Acts Upon Whom) & Induced Agency (xcomp)
    # =========================================================================
    dyad_df = pd.DataFrame(dyad_rows)
    dyad_df.to_parquet(out_dir / "dyadic_instances.parquet", index=False)

    dyad_summary = (
        dyad_df.groupby(["corpus", "actor_group", "goal_group"])
        .agg(
            count=("verb_lemma", "count"),
            top_verbs=("verb_lemma", lambda s: ", ".join(f"{k} ({v})" for k, v in s.value_counts().head(6).items())),
        )
        .reset_index()
    )
    dyad_summary["pmw"] = dyad_summary.apply(
        lambda r: round((r["count"] / (n_eu if r["corpus"] == "EU" else n_us)) * 1_000_000, 2),
        axis=1,
    )
    dyad_summary.to_csv(out_dir / "dyadic_interactions.csv", index=False)

    xcomp_df = pd.DataFrame(xcomp_rows)
    xcomp_df.to_csv(out_dir / "induced_agency_xcomp.csv", index=False)

    # Save token counts metadata for quick reference
    pd.DataFrame([
        {"corpus": "EU", "alpha_tokens": n_eu, "documents": docs_eu},
        {"corpus": "US", "alpha_tokens": n_us, "documents": docs_us},
    ]).to_csv(out_dir / "token_totals.csv", index=False)

    print(f"All CADS tables written to {out_dir.resolve()} in {time.time() - t0:.1f}s total.")


if __name__ == "__main__":
    run_pipeline()
