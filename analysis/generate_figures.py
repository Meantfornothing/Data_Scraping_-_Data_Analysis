#!/usr/bin/env python3
"""Generate publication-quality figures (PDF + PNG) for Report.qmd from cached CADS outputs."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ANALYSIS_DIR = Path(__file__).resolve().parent
OUT_DIR = ANALYSIS_DIR / "outputs"
FIG_DIR = ANALYSIS_DIR.parent / "report" / "figures"

EU_COLOR = "#1b4f72"      # Deep European slate blue
EU_LIGHT = "#5dade2"
US_COLOR = "#a93226"      # Warm terracotta crimson
US_LIGHT = "#ec7063"
NEUTRAL_GRAY = "#566573"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 300,
})


def save_both(fig: plt.Figure, stem: str) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_DIR / f"{stem}.pdf", bbox_inches="tight")
    fig.savefig(FIG_DIR / f"{stem}.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_fig1_corpus_overview() -> None:
    yearly = pd.read_csv(OUT_DIR / "yearly_distribution.csv")
    yearly = yearly[yearly["year"].isin(["2021", "2022", "2023", "2024", "2025", "2026"])].copy()
    outlets = pd.read_csv(OUT_DIR / "top_outlets.csv")

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.0), gridspec_kw={"width_ratios": [1.05, 1.25]})

    # Panel A: Yearly percentage of corpus articles
    ax = axes[0]
    years = sorted(yearly["year"].unique())
    x = np.arange(len(years))
    w = 0.36

    eu_y = yearly[yearly["corpus"] == "EU"].set_index("year").reindex(years).fillna(0)
    us_y = yearly[yearly["corpus"] == "US"].set_index("year").reindex(years).fillna(0)
    eu_pct = 100.0 * eu_y["Articles"] / eu_y["Articles"].sum()
    us_pct = 100.0 * us_y["Articles"] / us_y["Articles"].sum()

    ax.bar(x - w / 2, eu_pct, width=w, color=EU_COLOR, label="EU Corpus (n = 894)")
    ax.bar(x + w / 2, us_pct, width=w, color=US_COLOR, label="US Corpus (n = 1,517)")
    ax.set_xticks(x)
    ax.set_xticklabels(years)
    ax.set_ylabel("Share of Subcorpus Articles (%)")
    ax.set_title("A. Temporal Distribution of Coverage (2021–2026)")
    ax.legend(frameon=False, fontsize=8.5, loc="upper left")
    ax.grid(axis="y", linestyle=":", alpha=0.5)

    # Panel B: Top 8 outlets per corpus
    ax2 = axes[1]
    eu_top = outlets[outlets["corpus"] == "EU"].head(7).iloc[::-1]
    us_top = outlets[outlets["corpus"] == "US"].head(7).iloc[::-1]

    combined = pd.concat([eu_top, us_top], ignore_index=True)
    y_pos = np.arange(len(combined))
    colors = [EU_COLOR if c == "EU" else US_COLOR for c in combined["corpus"]]
    labels = [f"{r['media_name']} ({r['corpus']})" for _, r in combined.iterrows()]

    bars = ax2.barh(y_pos, combined["Articles"], color=colors, height=0.68)
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(labels, fontsize=8.3)
    ax2.set_xlabel("Number of Filtered Articles")
    ax2.set_title("B. Leading Media Outlets by Corpus")
    ax2.axhline(6.5, color="#bdc3c7", linestyle="--", linewidth=0.9)
    ax2.grid(axis="x", linestyle=":", alpha=0.5)

    for bar in bars:
        val = int(bar.get_width())
        ax2.text(val + 3, bar.get_y() + bar.get_height() / 2, str(val), va="center", fontsize=7.8)
    ax2.set_xlim(0, combined["Articles"].max() * 1.15)

    fig.tight_layout()
    save_both(fig, "fig1_corpus_overview")


def plot_fig2_keyness_diverging() -> None:
    key_df = pd.read_csv(OUT_DIR / "lemma_keyness_content.csv")
    eu_top = key_df[key_df["key_in"] == "EU"].sort_values("G2", ascending=False).head(14)
    us_top = key_df[key_df["key_in"] == "US"].sort_values("G2", ascending=False).head(14)

    plot_df = pd.concat([
        us_top.assign(signed_val=-us_top["G2"]),
        eu_top.assign(signed_val=eu_top["G2"]),
    ], ignore_index=True).sort_values("signed_val")

    fig, ax = plt.subplots(figsize=(9.2, 6.2))
    y = np.arange(len(plot_df))
    colors = [EU_COLOR if v > 0 else US_COLOR for v in plot_df["signed_val"]]

    ax.barh(y, plot_df["signed_val"], color=colors, height=0.7)
    ax.axvline(0, color="#2c3e50", linewidth=1.0)
    ax.set_yticks(y)
    ax.set_yticklabels(
        [f"{r['lemma']} ({r['pos'].lower()})" for _, r in plot_df.iterrows()],
        fontsize=8.6,
    )
    ax.set_xlabel("Signed Log-Likelihood Keyness ($G^2$; Negative = US-Key, Positive = EU-Key)")
    ax.set_title("Lexical Keyness in EU vs. US Coverage (Orthographically Unified Content Lemmas)")
    ax.grid(axis="x", linestyle=":", alpha=0.5)

    max_abs = plot_df["G2"].max()
    ax.set_xlim(-max_abs * 1.28, max_abs * 1.28)

    for idx, (_, r) in enumerate(plot_df.iterrows()):
        v = r["signed_val"]
        sm = r["simple_maths_EU"] if v > 0 else r["simple_maths_US"]
        txt = f"G²={r['G2']:.0f} (SM={sm:.1f}x)"
        if v > 0:
            ax.text(v + max_abs * 0.02, idx, txt, va="center", ha="left", fontsize=7.5, color=EU_COLOR)
        else:
            ax.text(v - max_abs * 0.02, idx, txt, va="center", ha="right", fontsize=7.5, color=US_COLOR)

    fig.tight_layout()
    save_both(fig, "fig2_keyness_diverging")


def plot_fig3_agency_salience() -> None:
    role_df = pd.read_csv(OUT_DIR / "actor_role_summary.csv")
    order = ["EU_Regulators", "Tech_Firms", "Citizens_Public"]
    short_labels = ["EU Regulators\n& Institutions", "Tech Industry\n& Firms", "Citizens, Users\n& Public"]

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.3))

    # Panel A: Normalized Salience (Actor PMW + Goal PMW stacked)
    ax = axes[0]
    x = np.arange(len(order))
    w = 0.34

    eu_sub = role_df[role_df["corpus"] == "EU"].set_index("actor_group").loc[order]
    us_sub = role_df[role_df["corpus"] == "US"].set_index("actor_group").loc[order]

    ax.bar(x - w / 2, eu_sub["Actor_pmw"], width=w, color=EU_COLOR, label="EU: Actor (Agent)")
    ax.bar(
        x - w / 2, eu_sub["Goal_pmw"], width=w, bottom=eu_sub["Actor_pmw"],
        color=EU_LIGHT, label="EU: Goal (Patient)",
    )
    ax.bar(x + w / 2, us_sub["Actor_pmw"], width=w, color=US_COLOR, label="US: Actor (Agent)")
    ax.bar(
        x + w / 2, us_sub["Goal_pmw"], width=w, bottom=us_sub["Actor_pmw"],
        color=US_LIGHT, label="US: Goal (Patient)",
    )

    ax.set_xticks(x)
    ax.set_xticklabels(short_labels, fontsize=8.8)
    ax.set_ylabel("Instances per Million Words (PMW)")
    ax.set_title("A. Discourse Salience by Syntactic Role (PMW)")
    ax.legend(frameon=False, fontsize=8.0, ncol=2, loc="upper right")
    ax.grid(axis="y", linestyle=":", alpha=0.5)
    ax.set_ylim(0, max(eu_sub["Total_pmw"].max(), us_sub["Total_pmw"].max()) * 1.22)

    # Panel B: Agency Share (%) vs Transitive Material Actor (%)
    ax2 = axes[1]
    ax2.plot(
        x - 0.08, eu_sub["Agency_Share_Pct"], "o-", color=EU_COLOR, linewidth=2,
        markersize=7, label="EU: Net Agency Share (%)",
    )
    ax2.plot(
        x + 0.08, us_sub["Agency_Share_Pct"], "s--", color=US_COLOR, linewidth=2,
        markersize=7, label="US: Net Agency Share (%)",
    )
    ax2.bar(
        x - 0.16, eu_sub["Passive_Goal_Pct"], width=0.30, alpha=0.30, color=EU_COLOR,
        label="EU: Passive Share of Goals (%)",
    )
    ax2.bar(
        x + 0.16, us_sub["Passive_Goal_Pct"], width=0.30, alpha=0.30, color=US_COLOR,
        label="US: Passive Share of Goals (%)",
    )

    for i, grp in enumerate(order):
        ax2.text(
            i - 0.08, eu_sub.loc[grp, "Agency_Share_Pct"] + 2.5,
            f"{eu_sub.loc[grp, 'Agency_Share_Pct']:.1f}%",
            ha="center", fontsize=8.0, color=EU_COLOR, fontweight="bold",
        )
        ax2.text(
            i + 0.08, us_sub.loc[grp, "Agency_Share_Pct"] - 5.5,
            f"{us_sub.loc[grp, 'Agency_Share_Pct']:.1f}%",
            ha="center", fontsize=8.0, color=US_COLOR, fontweight="bold",
        )

    ax2.axhline(50, color="#7f8c8d", linestyle=":", linewidth=1.0)
    ax2.set_xticks(x)
    ax2.set_xticklabels(short_labels, fontsize=8.8)
    ax2.set_ylabel("Percentage (%)")
    ax2.set_ylim(0, 100)
    ax2.set_title("B. Agency Hierarchy & Goal Passivization")
    ax2.legend(frameon=False, fontsize=7.8, loc="center right")
    ax2.grid(axis="y", linestyle=":", alpha=0.5)

    fig.tight_layout()
    save_both(fig, "fig3_agency_salience")


def plot_fig4_sfl_processes() -> None:
    sfl = pd.read_csv(OUT_DIR / "sfl_process_distribution.csv")
    proc_order = ["Material", "Verbal", "Relational", "Mental"]
    proc_colors = {
        "Material": "#2e86c1",
        "Verbal": "#e67e22",
        "Relational": "#8e44ad",
        "Mental": "#27ae60",
    }

    groups = [
        ("EU_Regulators", "EU Regulators"),
        ("Tech_Firms", "Tech Firms"),
        ("Citizens_Public", "Citizens & Public"),
    ]

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.3), sharey=True)

    for ax_idx, role in enumerate(["Actor", "Goal"]):
        ax = axes[ax_idx]
        bar_labels = []
        y_positions = []
        pos = 0.0
        rows_data = []
        for grp_key, grp_label in groups:
            for corpus in ["EU", "US"]:
                sub = sfl[
                    (sfl["actor_group"] == grp_key)
                    & (sfl["role"] == role)
                    & (sfl["corpus"] == corpus)
                ].set_index("process_type")
                pcts = [sub.loc[p, "pct"] if p in sub.index else 0.0 for p in proc_order]
                rows_data.append(pcts)
                bar_labels.append(f"{grp_label} ({corpus})")
                y_positions.append(pos)
                pos += 1.0
            pos += 0.5  # gap between actor groups

        y_arr = np.array(y_positions)[::-1]
        rows_arr = np.array(rows_data)[::-1]
        bar_labels_rev = bar_labels[::-1]

        left = np.zeros(len(y_arr))
        for p_i, proc in enumerate(proc_order):
            vals = rows_arr[:, p_i]
            ax.barh(y_arr, vals, left=left, height=0.72, color=proc_colors[proc], label=proc)
            for yi, v, lf in zip(y_arr, vals, left):
                if v >= 9.0:
                    ax.text(
                        lf + v / 2, yi, f"{v:.0f}%",
                        va="center", ha="center", color="white", fontsize=7.8, fontweight="bold",
                    )
            left += vals

        ax.set_yticks(y_arr)
        ax.set_yticklabels(bar_labels_rev, fontsize=8.6)
        ax.set_xlim(0, 100)
        ax.set_xlabel("Share of Clause Predicates (%)")
        ax.set_title(f"{'A' if ax_idx == 0 else 'B'}. SFL Process Profile when {role}")
        if ax_idx == 1:
            ax.legend(
                loc="upper center", bbox_to_anchor=(-0.1, -0.16),
                ncol=4, frameon=False, fontsize=8.8, title="Hallidayan Process Type",
            )

    fig.tight_layout()
    save_both(fig, "fig4_sfl_processes")


def plot_fig5_word_sketch_profiles() -> None:
    ws = pd.read_csv(OUT_DIR / "word_sketches.csv")

    specs = [
        ("EU_Regulators", "Actor", "A. EU Regulators as Actor"),
        ("Tech_Firms", "Goal", "B. Tech Firms as Goal"),
        ("Citizens_Public", "Goal", "C. Citizens & Public as Goal"),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(11.4, 4.6))

    for ax, (grp, role, title) in zip(axes, specs):
        sub = ws[(ws["actor_group"] == grp) & (ws["role"] == role) & (ws["cooc_freq"] >= 6)]
        # Exclude light relational 'have'/'be'/'do'/'include' to spotlight high-content transitivity verbs
        sub = sub[~sub["verb_lemma"].isin({"have", "be", "do", "include", "get", "make", "take"})]

        top_eu = sub[sub["corpus"] == "EU"].nlargest(8, "logDice")["verb_lemma"].tolist()
        top_us = sub[sub["corpus"] == "US"].nlargest(8, "logDice")["verb_lemma"].tolist()
        verbs = list(dict.fromkeys(top_eu + top_us))[:11]

        piv = sub[sub["verb_lemma"].isin(verbs)].pivot(
            index="verb_lemma", columns="corpus", values="logDice"
        ).fillna(6.5)
        piv["diff"] = piv.get("EU", 6.5) - piv.get("US", 6.5)
        piv = piv.sort_values("diff")

        y = np.arange(len(piv))
        eu_vals = piv["EU"] if "EU" in piv else np.full(len(piv), 6.5)
        us_vals = piv["US"] if "US" in piv else np.full(len(piv), 6.5)

        for yi, ev, uv in zip(y, eu_vals, us_vals):
            ax.plot([uv, ev], [yi, yi], color="#bdc3c7", linewidth=1.8, zorder=1)

        ax.scatter(eu_vals, y, color=EU_COLOR, s=48, zorder=3, label="EU logDice")
        ax.scatter(us_vals, y, color=US_COLOR, s=48, marker="D", zorder=3, label="US logDice")

        ax.set_yticks(y)
        ax.set_yticklabels(piv.index, fontsize=8.8)
        ax.set_xlabel("Word Sketch logDice")
        ax.set_title(title, fontsize=9.8)
        ax.grid(axis="x", linestyle=":", alpha=0.5)

        if ax is axes[0]:
            ax.legend(frameon=False, fontsize=8.0, loc="lower right")

    fig.tight_layout()
    save_both(fig, "fig5_word_sketch_profiles")


def main() -> None:
    plot_fig1_corpus_overview()
    plot_fig2_keyness_diverging()
    plot_fig3_agency_salience()
    plot_fig4_sfl_processes()
    plot_fig5_word_sketch_profiles()
    print(f"Generated 5 publication figures (PDF + PNG) in {FIG_DIR.resolve()}")


if __name__ == "__main__":
    main()
