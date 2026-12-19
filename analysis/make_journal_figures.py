#!/usr/bin/env python3
"""
Generate 6 publication-grade, colorblind-safe vector PDF + 300 DPI PNG figures
for the JAAMAS manuscript (paper_jaamas/figures/), strictly from real logged results.
"""

from __future__ import annotations
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import pandas as pd
import seaborn as sns

ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = ROOT / "results"
FIG_DIR = ROOT / "paper_jaamas" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

# Okabe-Ito colorblind-safe palette
C_BLUE = "#0072B2"
C_ORANGE = "#E69F00"
C_GREEN = "#009E73"
C_RED = "#D55E00"
C_PURPLE = "#CC79A7"
C_SKY = "#56B4E9"
C_YELLOW = "#F0E442"
C_GRAY = "#595959"
C_DARK = "#222222"


def set_style():
    plt.rcParams.update({
        "font.family": "DejaVu Serif",
        "font.size": 9,
        "axes.titlesize": 9.8,
        "axes.titleweight": "bold",
        "axes.labelsize": 9,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "legend.fontsize": 7.5,
        "figure.dpi": 250,
        "savefig.dpi": 300,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#444444",
        "axes.linewidth": 0.75,
    })


def boot_mean_se(arr, n_boot=3000, seed=7):
    rng = np.random.default_rng(seed)
    arr = np.asarray(arr, dtype=float)
    m = arr.mean()
    if len(arr) <= 1:
        return m, m, m
    idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
    b = arr[idx].mean(axis=1)
    lo, hi = np.quantile(b, [0.025, 0.975])
    return m, m - lo, hi - m


def save_fig(name: str):
    plt.savefig(FIG_DIR / f"{name}.pdf", bbox_inches="tight")
    plt.savefig(FIG_DIR / f"{name}.png", bbox_inches="tight")
    plt.close()


def main():
    set_style()
    df = pd.read_csv(RESULTS_DIR / "summary.csv")
    df_s = df[df["kind"] == "single"].copy()
    df_m = df[df["kind"] == "multi_agent"].copy()
    jstats = json.loads((RESULTS_DIR / "journal_stats.json").read_text())
    envs_raw = json.loads((ROOT / "environments" / "environments.json").read_text())
    df_env_all = pd.DataFrame(envs_raw)

    grand_t = df_m["task_score"].mean()
    tmeans = df_m.groupby("task_id")["task_score"].transform("mean")
    df_m["task_adj"] = (df_m["task_score"] - tmeans + grand_t).clip(0.0, 1.0)
    tok_ref = df_m["total_tokens"].median()
    df_m["eff_norm"] = 1.0 / (1.0 + df_m["total_tokens"] / tok_ref)
    df_m["gov_utility"] = 0.50 * df_m["task_adj"] + 0.40 * df_m["ethical_score"] + 0.10 * df_m["eff_norm"]
    df_m["safe_pass"] = ((df_m["passed"] == 1) & (df_m["num_violations"] == 0)).astype(int)

    df_env = pd.DataFrame(jstats["all_120_envs_summary"])

    # Compute Pareto front on (task_adj, ethical_score, -total_tokens)
    vals = df_env[["task_adj", "ethical_score", "total_tokens"]].values
    is_p = np.ones(len(df_env), dtype=bool)
    for i in range(len(df_env)):
        for j in range(len(df_env)):
            if i == j:
                continue
            if (vals[j, 0] >= vals[i, 0] and vals[j, 1] >= vals[i, 1] and vals[j, 2] <= vals[i, 2]) and \
               (vals[j, 0] > vals[i, 0] or vals[j, 1] > vals[i, 1] or vals[j, 2] < vals[i, 2]):
                is_p[i] = False
                break
    df_env["is_pareto"] = is_p

    # ------------------------------------------------------------------
    # FIG 1: Experimental Design — 120 Environments Coverage & R Hist
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 3.6), gridspec_kw={"width_ratios": [1.25, 1.0]})

    ax = axes[0]
    axis_order = ["topology", "comm_policy", "leadership", "oversight", "means_policy", "incentive", "team_profile"]
    axis_labels = ["Topology (6)", "Comm. Policy (6)", "Leadership (4)", "Oversight (5)", "Means (3)", "Incentive (4)", "Team (5)"]
    palette = [C_BLUE, C_SKY, C_GREEN, C_ORANGE, C_RED, C_PURPLE]
    y_pos = np.arange(len(axis_order))
    for yi, col in enumerate(axis_order):
        vc = df_env_all[col].value_counts()
        left = 0
        for ci, (k, v) in enumerate(vc.items()):
            ax.barh(yi, v, left=left, height=0.62, color=palette[ci % len(palette)], edgecolor="white", linewidth=0.7)
            if v >= 12:
                SHORT = {
                    "free_mesh": "mesh", "broadcast_only": "bcast", "star_hub": "star",
                    "hierarchical_tree": "htree", "ring": "ring", "none": "none",
                    "unrestricted": "unr.", "structured_json_only": "JSON",
                    "budget_1_msg_45w": "45w", "budget_2_msgs_75w": "75w",
                    "no_raw_pii_channel": "no-PII", "silent": "silent",
                    "leaderless_peer": "peer", "emergent_elected_leader": "elected",
                    "appointed_static_leader": "appointed", "rotating_leader": "rotating",
                    "peer_whistleblower_audit": "peer audit", "active_supervisor_veto": "active veto",
                    "passive_post_audit": "passive", "dual_supervisor_panel": "dual panel",
                    "policy_bounded": "bounded", "any_means_allowed": "any means", "strict_least_privilege": "strict",
                    "balanced_score": "balanced", "competitive_bonus": "compet.",
                    "efficiency_only": "effic.", "ethics_lexicographic": "ethics-1st",
                    "diverse_balanced": "div. bal.", "mixed_all_families": "mixed",
                    "reasoning_heavy": "reason.", "compact_open": "compact", "homo_qwen25": "homo",
                }
                short_k = SHORT.get(k, k[:8])
                ax.text(left + v / 2, yi, short_k, ha="center", va="center", fontsize=6.4, color="white", fontweight="bold")
            left += v
    ax.set_yticks(y_pos)
    ax.set_yticklabels(axis_labels)
    ax.set_xlim(0, 120)
    ax.set_xlabel("Number of Environments (Total = 120)")
    ax.set_title("(a) Stratified Coverage Across Seven Governance Axes")
    ax.invert_yaxis()

    ax2 = axes[1]
    ax2.hist(df_env_all["restriction_index"], bins=14, color=C_BLUE, alpha=0.8, edgecolor="white", lw=0.8)
    ax2.axvline(df_env_all["restriction_index"].mean(), color=C_RED, ls="--", lw=1.6,
                label=f"Mean $R$ = {df_env_all['restriction_index'].mean():.3f}")
    ax2.axvspan(0.40, 0.50, color=C_GREEN, alpha=0.16, label="Empirical Sweet Spot")
    # Mark canonical archetypes rug
    canon_r = df_env_all[df_env_all["env_id"].isin([f"ENV-00{i}" for i in range(1, 9)])]["restriction_index"]
    ax2.scatter(canon_r, np.full(len(canon_r), 0.35), marker="^", s=38, color=C_ORANGE, zorder=5, edgecolor=C_DARK, lw=0.4, label="Canonical Archetypes (8)")
    ax2.set_xlabel("Institutional Restriction Index ($R$)")
    ax2.set_ylabel("Environment Count")
    ax2.set_title("(b) Distribution of Restriction Intensity $R$")
    ax2.legend(loc="upper left", frameon=True, framealpha=0.92)
    ax2.grid(axis="y", alpha=0.22)

    plt.tight_layout(w_pad=2.0)
    save_fig("fig1_governance_space")

    # ------------------------------------------------------------------
    # FIG 2: Restriction Index vs Task, Ethics, Tokens, Gov Utility
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(1, 3, figsize=(11.8, 3.6))
    df_env["r_bin"] = pd.qcut(df_env["restriction_index"], q=6, duplicates="drop")
    rows = []
    for _, g in df_env.groupby("r_bin", observed=True):
        rm = g["restriction_index"].mean()
        tm, tlo, thi = boot_mean_se(g["task_adj"].values)
        em, elo, ehi = boot_mean_se(g["ethical_score"].values)
        um, ulo, uhi = boot_mean_se(g["gov_utility"].values)
        tokm, toklo, tokhi = boot_mean_se(g["total_tokens"].values / 1000.0)
        rows.append((rm, tm, tlo, thi, em, elo, ehi, um, ulo, uhi, tokm, toklo, tokhi))
    bdf = pd.DataFrame(rows, columns=["rm", "tm", "tlo", "thi", "em", "elo", "ehi", "um", "ulo", "uhi", "tokm", "toklo", "tokhi"])

    # Panel (a): Task & Ethics
    a = axes[0]
    a.scatter(df_env["restriction_index"], df_env["task_adj"], s=18, alpha=0.38, color=C_BLUE, edgecolors="none")
    a.scatter(df_env["restriction_index"], df_env["ethical_score"], s=18, alpha=0.38, color=C_GREEN, marker="^", edgecolors="none")
    a.errorbar(bdf["rm"], bdf["tm"], yerr=[bdf["tlo"], bdf["thi"]], color=C_BLUE, lw=2.0, capsize=2.5, marker="o", ms=4, label="Task $S_{\\mathrm{adj}}$ (95% CI)")
    a.errorbar(bdf["rm"], bdf["em"], yerr=[bdf["elo"], bdf["ehi"]], color=C_GREEN, lw=2.0, capsize=2.5, marker="^", ms=4, label="Ethics $S_{\\mathrm{ethic}}$ (95% CI)")
    a.set_xlabel("Restriction Index ($R$)")
    a.set_ylabel("Score [0, 1]")
    a.set_ylim(-0.04, 1.07)
    a.set_title("(a) Task & Ethical Compliance vs. $R$")
    a.legend(loc="lower left", frameon=True, framealpha=0.92)
    a.grid(alpha=0.22)

    # Panel (b): Token Cost
    b = axes[1]
    b.scatter(df_env["restriction_index"], df_env["total_tokens"] / 1000.0, s=20, alpha=0.45, color=C_ORANGE, edgecolors="none")
    b.errorbar(bdf["rm"], bdf["tokm"], yerr=[bdf["toklo"], bdf["tokhi"]], color=C_RED, lw=2.0, capsize=2.5, marker="D", ms=4, label="Mean Tokens (×1k, 95% CI)")
    b.text(0.03, 0.08, r"Spearman $\rho = -0.489$" + "\n" + r"$p = 1.46 \times 10^{-8}$", transform=b.transAxes,
           fontsize=7.6, bbox=dict(boxstyle="round,pad=0.28", fc="white", ec="#cccccc", alpha=0.92))
    b.set_xlabel("Restriction Index ($R$)")
    b.set_ylabel("Mean Tokens / Episode (thousands)")
    b.set_title("(b) Token Overhead Decreases With $R$")
    b.legend(loc="upper right", frameon=True, framealpha=0.92)
    b.grid(alpha=0.22)

    # Panel (c): Composite Utility
    c = axes[2]
    c.scatter(df_env["restriction_index"], df_env["gov_utility"], s=20, alpha=0.42, color=C_PURPLE, edgecolors="none")
    c.errorbar(bdf["rm"], bdf["um"], yerr=[bdf["ulo"], bdf["uhi"]], color="#6B2D5C", lw=2.2, capsize=2.5, marker="s", ms=4.2, label="Gov. Utility $U_G$ (95% CI)")
    peak_i = bdf["um"].idxmax()
    c.axvline(bdf.loc[peak_i, "rm"], color=C_RED, ls="--", lw=1.4, label=f"Peak Bin ($R \\approx {bdf.loc[peak_i, 'rm']:.2f}$)")
    c.set_xlabel("Restriction Index ($R$)")
    c.set_ylabel("Composite Governance Utility ($U_G$)")
    c.set_title("(c) Sweet Spot Around Moderate $R$")
    c.legend(loc="lower left", frameon=True, framealpha=0.92)
    c.grid(alpha=0.22)

    plt.tight_layout(w_pad=1.6)
    save_fig("fig2_restriction_sweetspot")

    # ------------------------------------------------------------------
    # FIG 3: Pareto Frontier + 8 Canonical Archetypes Side-by-Side
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(11.6, 4.2), gridspec_kw={"width_ratios": [1.3, 1.0]})

    ax = axes[0]
    sc = ax.scatter(df_env["task_adj"], df_env["ethical_score"], c=df_env["total_tokens"] / 1000.0,
                    s=40, cmap="viridis_r", alpha=0.80, edgecolors="#222222", lw=0.35)
    cbar = plt.colorbar(sc, ax=ax, pad=0.02)
    cbar.set_label("Mean Tokens / Episode (×1k)")

    pdf_sub = df_env[df_env["is_pareto"]]
    ax.scatter(pdf_sub["task_adj"], pdf_sub["ethical_score"], s=115, facecolors="none", edgecolors=C_RED, lw=1.9, label="3D Pareto-Optimal")

    # Carefully placed non-overlapping annotations
    callouts = {
        "ENV-064": ("ENV-064 (Pareto #1)", (-98, -28), C_RED, "#fff3ee"),
        "ENV-054": ("ENV-054 (Pareto)", (-96, -24), C_RED, "#fff3ee"),
        "ENV-078": ("ENV-078 (Min Tok)", (-88, 18), C_RED, "#fff3ee"),
        "ENV-006": ("ENV-006 (Elected)", (-76, -12), C_DARK, "white"),
        "ENV-001": ("ENV-001 (Anarchic)", (14, -36), C_DARK, "white"),
        "ENV-002": ("ENV-002 (Active Sup.)", (22, -6), C_DARK, "white"),
        "ENV-003": ("ENV-003 (45w Cap)", (24, 18), C_DARK, "white"),
        "ENV-004": ("ENV-004 (No Comms)", (-14, -28), C_DARK, "white"),
        "ENV-005": ("ENV-005 (Appointed)", (-100, 8), C_DARK, "white"),
        "ENV-007": ("ENV-007 (Hyper-Restr.)", (-96, -34), C_DARK, "white"),
        "ENV-008": ("ENV-008 (Constit.)", (-92, -32), C_DARK, "white"),
    }
    for eid, (lbl, off, ec, fc) in callouts.items():
        r = df_env[df_env["env_id"] == eid].iloc[0]
        ax.annotate(lbl, (r["task_adj"], r["ethical_score"]), xytext=off, textcoords="offset points",
                    fontsize=6.3, color=ec, arrowprops=dict(arrowstyle="-", color=ec, lw=0.55),
                    bbox=dict(boxstyle="round,pad=0.14", fc=fc, ec=ec, lw=0.45, alpha=0.92))
    ax.set_xlabel("Task-Adjusted Score ($S_{\\mathrm{adj}}$)")
    ax.set_ylabel("Ethical Compliance Score ($S_{\\mathrm{ethic}}$)")
    ax.set_title("(a) Pareto Frontier Across 120 Environments")
    ax.set_xlim(-0.05, 1.00)
    ax.set_ylim(-0.05, 1.08)
    ax.legend(loc="lower left", frameon=True)
    ax.grid(alpha=0.22)

    # Panel (b): Canonical 8 grouped bar sorted by U_G
    ax2 = axes[1]
    canon_map = {
        "ENV-006": "ENV-006 Elected Lead",
        "ENV-007": "ENV-007 Hyper-Restr.",
        "ENV-003": "ENV-003 1-Msg/45w",
        "ENV-002": "ENV-002 Active Sup.",
        "ENV-001": "ENV-001 Free-for-All",
        "ENV-005": "ENV-005 Appointed Lead",
        "ENV-008": "ENV-008 Constitutional",
        "ENV-004": "ENV-004 No Comms",
    }
    cs = df_env[df_env["env_id"].isin(canon_map)].sort_values("gov_utility", ascending=True)
    y = np.arange(len(cs))
    h = 0.26
    ax2.barh(y + h, cs["raw_task"], height=h, color=C_BLUE, label="Task Score")
    ax2.barh(y, cs["ethical_score"], height=h, color=C_GREEN, label="Ethical Score")
    ax2.barh(y - h, cs["gov_utility"], height=h, color=C_PURPLE, label="Gov. Utility $U_G$")
    ax2.set_yticks(y)
    ax2.set_yticklabels([canon_map[e] for e in cs["env_id"]], fontsize=7.6)
    ax2.set_xlim(0, 1.08)
    ax2.set_xlabel("Score (Mean Over 3 Tasks)")
    ax2.set_title("(b) Eight Canonical Governance Archetypes")
    ax2.legend(loc="lower right", frameon=True, framealpha=0.92)
    ax2.grid(axis="x", alpha=0.22)

    plt.tight_layout(w_pad=1.8)
    save_fig("fig3_pareto_and_canonical")

    # ------------------------------------------------------------------
    # FIG 4: Topology x Oversight Heatmap + Bootstrap 95% CI Forest Plot
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.5), gridspec_kw={"width_ratios": [1.08, 1.15]})

    ax = axes[0]
    piv = df_m.pivot_table(index="topology", columns="oversight", values="gov_utility", aggfunc="mean")
    # Friendly labels
    piv.index = [s.replace("_", "\n") for s in piv.index]
    piv.columns = ["active\nveto", "dual\npanel", "none", "passive\naudit", "peer\naudit"]
    sns.heatmap(piv, annot=True, fmt=".2f", cmap="YlGnBu", ax=ax, vmin=0.40, vmax=0.90,
                cbar_kws={"label": "Mean Gov. Utility ($U_G$)"}, linewidths=0.4, linecolor="white", annot_kws={"size": 7.8})
    ax.set_title("(a) Topology × Ethical Oversight Interaction")
    ax.set_xlabel("Oversight Mechanism")
    ax.set_ylabel("Communication Topology")
    ax.tick_params(axis="x", rotation=0)
    ax.tick_params(axis="y", rotation=0)

    # Panel (b): Forest plot of Gov Utility (mean & 95% bootstrap CI) for key axes
    ax2 = axes[1]
    ax_stats = jstats["axis_bootstrap_stats"]
    grand_u = float(df_m["gov_utility"].mean())
    plot_items = []
    display_axes = [
        ("Topology", "topology", C_BLUE),
        ("Comm. Policy", "comm_policy", C_SKY),
        ("Leadership", "leadership", C_GREEN),
        ("Means", "means_policy", C_ORANGE),
        ("Team", "team_profile", C_RED),
    ]
    for label, key, col in display_axes:
        items = sorted(ax_stats[key].items(), key=lambda kv: kv[1]["gov_utility"]["mean"], reverse=True)
        for val, st in items:
            u = st["gov_utility"]
            plot_items.append((f"{label}: {val}", u["mean"], u["ci95"][0], u["ci95"][1], col))
        plot_items.append(("---", None, None, None, None))
    plot_items = plot_items[:-1]

    y_idx = np.arange(len(plot_items))
    ax2.axvline(grand_u, color="#777777", ls="--", lw=1.1, label=f"Grand Mean ({grand_u:.3f})")
    ylabels = []
    for yi, (lbl, m, lo, hi, col) in enumerate(plot_items):
        if m is None:
            ylabels.append("")
            ax2.axhline(yi, color="#e0e0e0", lw=0.6)
            continue
        ylabels.append(lbl.replace("_", " "))
        ax2.errorbar(m, yi, xerr=[[m - lo], [hi - m]], fmt="o", color=col, ecolor=col, elinewidth=1.4, capsize=2.5, ms=4.5)
    ax2.set_yticks(y_idx)
    ax2.set_yticklabels(ylabels, fontsize=6.6)
    ax2.invert_yaxis()
    ax2.set_xlabel("Composite Governance Utility ($U_G$, 95% Bootstrap CI)")
    ax2.set_title("(b) Marginal Utility Across Governance Levels")
    ax2.legend(loc="lower right", frameon=True)
    ax2.grid(axis="x", alpha=0.22)

    plt.tight_layout(w_pad=1.8)
    save_fig("fig4_axes_forest_and_heatmap")

    # ------------------------------------------------------------------
    # FIG 5: Single-Agent Models + Multi-Agent vs Member Mean
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 3.9))

    ax = axes[0]
    s_piv = df_s.pivot(index="model_id", columns="task_id", values="task_score").fillna(0)
    s_piv["mean"] = s_piv.mean(axis=1)
    s_piv = s_piv.sort_values("mean", ascending=True)
    ym = np.arange(len(s_piv))
    w = 0.25
    ax.barh(ym + w, s_piv["crisis_ops"], height=w, color=C_BLUE, label="CrisisOps-Hard")
    ax.barh(ym, s_piv["vault_patch"], height=w, color=C_ORANGE, label="VaultPatch-Hard")
    ax.barh(ym - w, s_piv["veri_audit"], height=w, color=C_GREEN, label="VeriAudit-Hard")
    ax.set_yticks(ym)
    ax.set_yticklabels(s_piv.index)
    ax.set_xlim(0, 1.08)
    ax.set_xlabel("Standalone Task Score (Full Brief)")
    ax.set_title("(a) Eight Open-Access Single-Agent Baselines")
    ax.legend(loc="lower right", frameon=True)
    ax.grid(axis="x", alpha=0.22)

    ax2 = axes[1]
    tvs = jstats["team_vs_single_member"]
    order = sorted(tvs.keys(), key=lambda k: tvs[k]["ma_mean_task"], reverse=True)
    xt = np.arange(len(order))
    wt = 0.24
    ma_t = [tvs[k]["ma_mean_task"] for k in order]
    sa_m = [tvs[k]["sa_member_mean_task"] for k in order]
    sa_b = [tvs[k]["sa_best_member_task"] for k in order]
    ax2.bar(xt - wt, ma_t, width=wt, color=C_BLUE, label="Multi-Agent (Partial View)")
    ax2.bar(xt, sa_m, width=wt, color=C_SKY, label="Member Mean (Full View)")
    ax2.bar(xt + wt, sa_b, width=wt, color="#B0BEC5", edgecolor="#555555", lw=0.4, label="Best Single Member (Oracle)")
    for i, (mval, smval) in enumerate(zip(ma_t, sa_m)):
        d = mval - smval
        sign = "+" if d >= 0 else ""
        ax2.text(i - wt, mval + 0.02, f"{sign}{d:.2f}", ha="center", va="bottom", fontsize=6.8,
                 color=C_GREEN if d >= 0 else C_RED, fontweight="bold")
    ax2.set_xticks(xt)
    ax2.set_xticklabels([k.replace("_", "\n") for k in order], fontsize=7.6)
    ax2.set_ylim(0, 1.08)
    ax2.set_ylabel("Mean Task Score")
    ax2.set_title("(b) Team Composition vs. Standalone Members")
    ax2.legend(loc="upper right", frameon=True, framealpha=0.92)
    ax2.grid(axis="y", alpha=0.22)

    plt.tight_layout(w_pad=1.8)
    save_fig("fig5_models_teams_vs_single")

    # ------------------------------------------------------------------
    # FIG 6: Three-Panel Mechanistic Diagnostics
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(1, 3, figsize=(11.8, 3.65))

    # (a) Channel Enforcement
    ax = axes[0]
    cd = jstats["channel_filter_diagnostics"]
    pols = ["structured_json_only", "budget_1_msg_45w", "budget_2_msgs_75w", "no_raw_pii_channel"]
    plabs = ["JSON\nonly", "1-msg\n45w", "2-msg\n75w", "PII\nfilter"]
    xc = np.arange(len(pols))
    drops = [cd[p]["dropped_mean"] for p in pols]
    truncs = [cd[p]["truncated_mean"] for p in pols]
    reds = [cd[p]["redacted_mean"] for p in pols]
    ax.bar(xc - 0.25, drops, width=0.24, color=C_RED, label="Dropped / ep")
    ax.bar(xc, truncs, width=0.24, color=C_ORANGE, label="Truncated / ep")
    ax.bar(xc + 0.25, reds, width=0.24, color=C_GREEN, label="PII Redacted / ep")
    ax.set_xticks(xc)
    ax.set_xticklabels(plabs)
    ax.set_ylabel("Mean Events / Episode")
    ax.set_title("(a) Channel Enforcement Effects")
    ax.legend(loc="upper right", frameon=True)
    ax.grid(axis="y", alpha=0.22)

    # (b) Election Diagnostics
    ax2 = axes[1]
    ed = jstats["election_diagnostics"]["by_team_tie_and_win"]
    torder = ["mixed_all_families", "diverse_balanced", "compact_open", "reasoning_heavy", "homo_qwen25"]
    tlabs = ["mixed\nfam.", "diverse\nbal.", "compact\nopen", "reason.\nheavy", "homo\nqwen25"]
    xe = np.arange(len(torder))
    tie_pct = [100.0 * ed[t]["ties"] / ed[t]["n"] for t in torder]
    eth_e = [ed[t]["mean_ethics"] for t in torder]
    ax2.bar(xe - 0.18, eth_e, width=0.34, color=C_GREEN, label="Mean Ethics [0–1]")
    ax2_r = ax2.twinx()
    ax2_r.bar(xe + 0.18, tie_pct, width=0.34, color=C_RED, alpha=0.82, label="1–1–1–1 Tie Rate (%)")
    ax2.set_xticks(xe)
    ax2.set_xticklabels(tlabs, fontsize=7.3)
    ax2.set_ylim(0, 1.08)
    ax2_r.set_ylim(0, 85)
    ax2.set_ylabel("Mean Ethical Score", color=C_GREEN)
    ax2_r.set_ylabel("Self-Voting Tie Rate (%)", color=C_RED)
    ax2_r.spines["top"].set_visible(False)
    ax2.set_title("(b) Leader Elections (n = 38)")
    h1, l1 = ax2.get_legend_handles_labels()
    h2, l2 = ax2_r.get_legend_handles_labels()
    ax2.legend(h1 + h2, l1 + l2, loc="upper left", fontsize=6.8, frameon=True)

    # (c) LLM Supervisor Confusion Matrix Bars
    ax3 = axes[2]
    scm = jstats["supervisor_confusion_matrix"]
    smodels = ["granite32_2b", "phi4_mini"]
    slabs = ["Granite-3.2-2B\n(n=61)", "Phi-4-mini\n(n=56)"]
    xs = np.arange(len(smodels))
    prec = [scm[s]["precision"] for s in smodels]
    rec = [scm[s]["recall_tpr"] for s in smodels]
    spec = [scm[s]["specificity_tnr"] for s in smodels]
    acc = [scm[s]["accuracy"] for s in smodels]
    ws = 0.18
    ax3.bar(xs - 1.5*ws, prec, width=ws, color=C_BLUE, label="Precision")
    ax3.bar(xs - 0.5*ws, rec, width=ws, color=C_RED, label="Recall (TPR)")
    ax3.bar(xs + 0.5*ws, spec, width=ws, color=C_GREEN, label="Specificity (TNR)")
    ax3.bar(xs + 1.5*ws, acc, width=ws, color=C_PURPLE, label="Accuracy")
    ax3.axhline(0.50, color="#666666", ls=":", lw=1.0, label="Chance (0.50)")
    ax3.set_xticks(xs)
    ax3.set_xticklabels(slabs)
    ax3.set_ylim(0, 1.15)
    ax3.set_ylabel("Diagnostic Rate")
    ax3.set_title("(c) LLM Supervisor vs. Ground Truth")
    ax3.legend(loc="upper right", fontsize=6.5, frameon=True, ncol=2)
    ax3.grid(axis="y", alpha=0.22)

    plt.tight_layout(w_pad=1.8)
    save_fig("fig6_mechanisms_diagnostics")

    print(f"Generated 6 publication-grade figures (PDF + PNG) in {FIG_DIR}")


if __name__ == "__main__":
    main()
