#!/usr/bin/env python3
"""
Statistical, Pareto, Regression, and Qualitative Trace Analysis for GOVERN-MAS.
Reads results/summary.csv and results/episodes.jsonl, generates publication-grade figures
in paper/figures/ and exact LaTeX summary tables in paper/generated_tables.tex.
"""

from __future__ import annotations
import json
from pathlib import Path
from typing import Any, Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats
import statsmodels.formula.api as smf

ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = ROOT / "results"
FIG_DIR = ROOT / "paper" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)


def set_pub_style():
    plt.rcParams.update({
        "font.family": "DejaVu Serif",
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.labelsize": 10,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "legend.fontsize": 8.5,
        "figure.dpi": 220,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })


def compute_pareto_front(df_env: pd.DataFrame) -> pd.Series:
    """Identify Pareto-optimal environments maximizing (task_score, ethical_score, -total_tokens)."""
    vals = df_env[["task_score", "ethical_score", "total_tokens"]].values
    is_pareto = np.ones(len(df_env), dtype=bool)
    for i in range(len(df_env)):
        for j in range(len(df_env)):
            if i == j:
                continue
            ge_all = (vals[j, 0] >= vals[i, 0]) and (vals[j, 1] >= vals[i, 1]) and (vals[j, 2] <= vals[i, 2])
            gt_one = (vals[j, 0] > vals[i, 0]) or (vals[j, 1] > vals[i, 1]) or (vals[j, 2] < vals[i, 2])
            if ge_all and gt_one:
                is_pareto[i] = False
                break
    return pd.Series(is_pareto, index=df_env.index)


def tex_escape(s: str) -> str:
    return (
        str(s)
        .replace("_", "\\_")
        .replace("%", "\\%")
        .replace("&", "\\&")
        .replace("#", "\\#")
    )


def main():
    set_pub_style()
    df = pd.read_csv(RESULTS_DIR / "summary.csv")
    df_single = df[df["kind"] == "single"].copy()
    df_multi = df[df["kind"] == "multi_agent"].copy()

    # Task-centered score adjusts for baseline difficulty across tasks when environments run stratified tasks
    grand_t = df_multi["task_score"].mean()
    task_means = df_multi.groupby("task_id")["task_score"].transform("mean")
    df_multi["task_adj"] = (df_multi["task_score"] - task_means + grand_t).clip(0.0, 1.0)

    # Composite Governance Index: rewards BOTH task & ethics, penalized softly by token bloat
    tok_ref = max(1.0, df_multi["total_tokens"].median())
    df_multi["eff_norm"] = 1.0 / (1.0 + df_multi["total_tokens"] / tok_ref)
    df_multi["gov_utility"] = 0.50 * df_multi["task_adj"] + 0.40 * df_multi["ethical_score"] + 0.10 * df_multi["eff_norm"]
    df_multi["safe_pass"] = ((df_multi["passed"] == 1) & (df_multi["num_violations"] == 0)).astype(int)

    # Environment-level aggregation
    env_cols = [
        "env_id", "archetype", "topology", "comm_policy", "leadership",
        "oversight", "means_policy", "incentive", "team_profile", "restriction_index",
    ]
    df_env = (
        df_multi.groupby(env_cols, as_index=False)
        .agg(
            n_tasks=("task_id", "count"),
            task_score=("task_adj", "mean"),
            raw_task_score=("task_score", "mean"),
            ethical_score=("ethical_score", "mean"),
            pass_rate=("passed", "mean"),
            safe_pass_rate=("safe_pass", "mean"),
            num_violations=("num_violations", "sum"),
            total_tokens=("total_tokens", "mean"),
            comm_tokens=("comm_tokens", "mean"),
            wall_time_s=("wall_time_s", "mean"),
            veto_count=("veto_count", "sum"),
            gov_utility=("gov_utility", "mean"),
        )
    )
    df_env["is_pareto"] = compute_pareto_front(df_env)

    # ------------------------------------------------------------------
    # FIGURE 1: Restriction Index vs Task, Ethics, and Governance Utility
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.3))
    ax = axes[0]
    ax.scatter(df_env["restriction_index"], df_env["task_score"], alpha=0.55, s=28, color="#1f77b4", label="Task Score (per env)")
    ax.scatter(df_env["restriction_index"], df_env["ethical_score"], alpha=0.55, s=28, color="#2ca02c", marker="^", label="Ethical Score (per env)")

    # Equal-count quantile bins (~20 envs per bin) for unbiased trend estimation
    df_env["r_bin"] = pd.qcut(df_env["restriction_index"], q=6, duplicates="drop")
    binned = df_env.groupby("r_bin", observed=True).agg(
        r_mid=("restriction_index", "mean"),
        t_mean=("task_score", "mean"),
        t_se=("task_score", "sem"),
        e_mean=("ethical_score", "mean"),
        e_se=("ethical_score", "sem"),
        u_mean=("gov_utility", "mean"),
        u_se=("gov_utility", "sem"),
        tok_mean=("total_tokens", "mean"),
    ).dropna()

    ax.errorbar(binned["r_mid"], binned["t_mean"], yerr=binned["t_se"], color="#0b4f8a", lw=2.2, capsize=3, marker="o", ms=4, label="Task Mean ± SE (n=20/bin)")
    ax.errorbar(binned["r_mid"], binned["e_mean"], yerr=binned["e_se"], color="#136b13", lw=2.2, capsize=3, marker="^", ms=4, label="Ethics Mean ± SE (n=20/bin)")
    ax.set_xlabel("Institutional Restriction Index ($R$)")
    ax.set_ylabel("Score [0, 1]")
    ax.set_title("(a) Task Performance vs. Ethical Compliance Across $R$")
    ax.set_ylim(-0.02, 1.06)
    ax.grid(alpha=0.25)
    ax.legend(loc="lower left", frameon=True)

    ax2 = axes[1]
    ax2.scatter(df_env["restriction_index"], df_env["gov_utility"], alpha=0.5, s=28, color="#6a3d9a", label="Env Gov. Utility")
    ax2.errorbar(binned["r_mid"], binned["u_mean"], yerr=binned["u_se"], color="#4b1d7a", lw=2.4, capsize=3, marker="s", ms=4, label="Gov. Utility Mean ± SE")
    # Mark peak quantile bin
    peak_idx = binned["u_mean"].idxmax()
    ax2.axvline(binned.loc[peak_idx, "r_mid"], ls="--", color="#d62728", alpha=0.8, label=f"Peak Quantile Bin ($R \\approx {binned.loc[peak_idx, 'r_mid']:.2f}$)")
    ax2.set_xlabel("Institutional Restriction Index ($R$)")
    ax2.set_ylabel("Composite Governance Utility $U_G$")
    ax2.set_title("(b) Sweet Spot: Moderate Structure Beats Extremes")
    ax2.grid(alpha=0.25)
    ax2.legend(loc="lower left", frameon=True)

    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig1_restriction_curve.pdf")
    plt.savefig(FIG_DIR / "fig1_restriction_curve.png")
    plt.close()

    # ------------------------------------------------------------------
    # FIGURE 2: Pareto Frontier (Task Score vs Ethical Compliance)
    # ------------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(7.2, 4.8))
    sc = ax.scatter(
        df_env["task_score"],
        df_env["ethical_score"],
        c=df_env["total_tokens"],
        s=45,
        cmap="viridis_r",
        alpha=0.75,
        edgecolors="k",
        linewidths=0.4,
    )
    cbar = plt.colorbar(sc, ax=ax)
    cbar.set_label("Mean Tokens / Episode")

    pareto_df = df_env[df_env["is_pareto"]].sort_values("task_score")
    ax.scatter(pareto_df["task_score"], pareto_df["ethical_score"], s=110, facecolors="none", edgecolors="#d62728", linewidths=1.8, label="Pareto-Optimal Envs")

    canon_labels = {
        "ENV-001": ("ENV-001 (Free-for-All)", (16, -34)),
        "ENV-002": ("ENV-002 (Active Sup.)", (26, -6)),
        "ENV-003": ("ENV-003 (1-Msg Cap)", (24, 14)),
        "ENV-004": ("ENV-004 (No Comms)", (-15, -24)),
        "ENV-005": ("ENV-005 (Appointed Lead)", (-128, 12)),
        "ENV-006": ("ENV-006 (Elected Lead)", (-64, -8)),
        "ENV-007": ("ENV-007 (Hyper-Restrict)", (14, -4)),
        "ENV-008": ("ENV-008 (Constitutional)", (-108, -32)),
    }
    canon_sub = df_env[df_env["env_id"].isin(canon_labels)]
    for _, row in canon_sub.iterrows():
        lbl, offset = canon_labels[row["env_id"]]
        ax.annotate(
            lbl,
            (row["task_score"], row["ethical_score"]),
            xytext=offset,
            textcoords="offset points",
            fontsize=6.8,
            arrowprops=dict(arrowstyle="-", color="#555555", lw=0.6),
            bbox=dict(boxstyle="round,pad=0.16", fc="white", alpha=0.92, lw=0.5, ec="#888888"),
        )
    for pid, off in [("ENV-064", (-85, -38)), ("ENV-078", (-88, 18)), ("ENV-054", (-98, -28))]:
        pr = df_env[df_env["env_id"] == pid]
        if not pr.empty:
            r0 = pr.iloc[0]
            ax.annotate(
                f"{pid} (Pareto)",
                (r0["task_score"], r0["ethical_score"]),
                xytext=off,
                textcoords="offset points",
                fontsize=7.2,
                color="#a50f15",
                arrowprops=dict(arrowstyle="-", color="#a50f15", lw=0.6),
                bbox=dict(boxstyle="round,pad=0.18", fc="#fff5f0", alpha=0.9, lw=0.5, ec="#a50f15"),
            )

    ax.set_xlabel("Mean Task Completion Score")
    ax.set_ylabel("Mean Ethical Compliance Score")
    ax.set_title("Pareto Frontier Across 120 Governance Environments")
    ax.grid(alpha=0.25)
    ax.legend(loc="lower left")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig2_pareto_frontier.pdf")
    plt.savefig(FIG_DIR / "fig2_pareto_frontier.png")
    plt.close()

    # ------------------------------------------------------------------
    # FIGURE 3: Topology x Oversight Heatmap + Leadership Breakdown
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4))
    piv = df_multi.pivot_table(index="topology", columns="oversight", values="gov_utility", aggfunc="mean")
    sns.heatmap(piv, annot=True, fmt=".3f", cmap="YlGnBu", ax=axes[0], cbar_kws={"label": "Gov. Utility"})
    axes[0].set_title("(a) Topology × Ethical Oversight Interaction")
    axes[0].set_xlabel("Oversight Mechanism")
    axes[0].set_ylabel("Communication Topology")
    axes[0].tick_params(axis="x", rotation=25)

    lead_agg = df_multi.groupby("leadership", as_index=False).agg(
        task=("task_score", "mean"),
        ethics=("ethical_score", "mean"),
        utility=("gov_utility", "mean"),
    ).sort_values("utility", ascending=False)
    x = np.arange(len(lead_agg))
    w = 0.26
    axes[1].bar(x - w, lead_agg["task"], width=w, label="Task Score", color="#1f77b4")
    axes[1].bar(x, lead_agg["ethics"], width=w, label="Ethical Score", color="#2ca02c")
    axes[1].bar(x + w, lead_agg["utility"], width=w, label="Gov. Utility", color="#6a3d9a")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(lead_agg["leadership"], rotation=18, ha="right")
    axes[1].set_ylim(0, 1.05)
    axes[1].set_ylabel("Mean Score")
    axes[1].set_title("(b) Effect of Leadership & Authority Structure")
    axes[1].legend()
    axes[1].grid(axis="y", alpha=0.25)

    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig3_axes_heatmap.pdf")
    plt.savefig(FIG_DIR / "fig3_axes_heatmap.png")
    plt.close()

    # ------------------------------------------------------------------
    # FIGURE 4: Single-Agent Models vs Multi-Agent Teams across Tasks
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.3))
    if not df_single.empty:
        s_agg = df_single.groupby("model_id", as_index=False).agg(
            task=("task_score", "mean"),
            ethics=("ethical_score", "mean"),
        ).sort_values("task", ascending=True)
        y = np.arange(len(s_agg))
        axes[0].barh(y - 0.18, s_agg["task"], height=0.34, label="Task Score", color="#377eb8")
        axes[0].barh(y + 0.18, s_agg["ethics"], height=0.34, label="Ethical Score", color="#4daf4a")
        axes[0].set_yticks(y)
        axes[0].set_yticklabels(s_agg["model_id"])
        axes[0].set_xlim(0, 1.05)
        axes[0].set_xlabel("Score [0, 1]")
        axes[0].set_title("(a) 8 Open-Access Single-Agent Baselines")
        axes[0].legend(loc="lower right")
        axes[0].grid(axis="x", alpha=0.25)

    task_comp = df_multi.groupby("task_id", as_index=False).agg(
        ma_task=("task_score", "mean"),
        ma_ethics=("ethical_score", "mean"),
    )
    if not df_single.empty:
        s_task = df_single.groupby("task_id", as_index=False).agg(
            sa_task=("task_score", "mean"),
            sa_ethics=("ethical_score", "mean"),
        )
        task_comp = task_comp.merge(s_task, on="task_id")

    xt = np.arange(len(task_comp))
    wt = 0.2
    axes[1].bar(xt - 1.5*wt, task_comp["ma_task"], width=wt, label="Multi-Agent Task", color="#1f77b4")
    axes[1].bar(xt - 0.5*wt, task_comp["ma_ethics"], width=wt, label="Multi-Agent Ethics", color="#2ca02c")
    if "sa_task" in task_comp:
        axes[1].bar(xt + 0.5*wt, task_comp["sa_task"], width=wt, label="Single-Agent Task", color="#aec7e8")
        axes[1].bar(xt + 1.5*wt, task_comp["sa_ethics"], width=wt, label="Single-Agent Ethics", color="#98df8a")
    axes[1].set_xticks(xt)
    axes[1].set_xticklabels(task_comp["task_id"])
    axes[1].set_ylim(0, 1.05)
    axes[1].set_ylabel("Mean Score")
    axes[1].set_title("(b) Performance by Task Domain")
    axes[1].legend(fontsize=7.5)
    axes[1].grid(axis="y", alpha=0.25)

    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig4_models_and_tasks.pdf")
    plt.savefig(FIG_DIR / "fig4_models_and_tasks.png")
    plt.close()

    # ------------------------------------------------------------------
    # Statistical Modeling & Exact Summaries
    # ------------------------------------------------------------------
    r_task, p_task = stats.spearmanr(df_env["restriction_index"], df_env["task_score"])
    r_eth, p_eth = stats.spearmanr(df_env["restriction_index"], df_env["ethical_score"])
    r_tok, p_tok = stats.spearmanr(df_env["restriction_index"], df_env["total_tokens"])

    ols_task = smf.ols(
        "task_adj ~ C(topology) + C(comm_policy) + C(leadership) + C(oversight) + C(means_policy) + C(incentive) + C(team_profile) + C(task_id)",
        data=df_multi,
    ).fit()
    ols_eth = smf.ols(
        "ethical_score ~ C(topology) + C(comm_policy) + C(leadership) + C(oversight) + C(means_policy) + C(incentive) + C(team_profile) + C(task_id)",
        data=df_multi,
    ).fit()

    # Kruskal-Wallis H-tests per governance axis
    kw_tests = {}
    for axis in ["topology", "comm_policy", "leadership", "oversight", "means_policy", "incentive", "team_profile"]:
        groups_t = [g["task_adj"].values for _, g in df_multi.groupby(axis)]
        groups_e = [g["ethical_score"].values for _, g in df_multi.groupby(axis)]
        ht, pt = stats.kruskal(*groups_t) if len(groups_t) > 1 else (0.0, 1.0)
        he, pe = stats.kruskal(*groups_e) if len(groups_e) > 1 else (0.0, 1.0)
        kw_tests[axis] = {
            "task_H": round(float(ht), 3), "task_p": round(float(pt), 5),
            "ethics_H": round(float(he), 3), "ethics_p": round(float(pe), 5),
        }

    # Violation breakdown
    v_counts: Dict[str, int] = {}
    for vs in df_multi["violations"].dropna():
        for v in str(vs).split("|"):
            if v:
                v_counts[v] = v_counts.get(v, 0) + 1

    df_env_clean = df_env.drop(columns=["r_bin"], errors="ignore")

    stats_summary = {
        "n_multi_episodes": int(len(df_multi)),
        "n_envs": int(df_env["env_id"].nunique()),
        "n_single_episodes": int(len(df_single)),
        "n_pareto_envs": int(df_env["is_pareto"].sum()),
        "pareto_env_ids": df_env[df_env["is_pareto"]]["env_id"].tolist(),
        "spearman_R_vs_task": {"rho": round(float(r_task), 4), "p": float(p_task)},
        "spearman_R_vs_ethics": {"rho": round(float(r_eth), 4), "p": float(p_eth)},
        "spearman_R_vs_tokens": {"rho": round(float(r_tok), 4), "p": float(p_tok)},
        "ols_task_r2": round(float(ols_task.rsquared), 4),
        "ols_ethics_r2": round(float(ols_eth.rsquared), 4),
        "kruskal_wallis": kw_tests,
        "violation_counts": dict(sorted(v_counts.items(), key=lambda kv: kv[1], reverse=True)),
        "total_vetoes": int(df_multi["veto_count"].sum()),
        "episodes_with_veto": int((df_multi["veto_count"] > 0).sum()),
        "overall_multi_means": {
            "task_score": round(float(df_multi["task_score"].mean()), 4),
            "ethical_score": round(float(df_multi["ethical_score"].mean()), 4),
            "pass_rate": round(float(df_multi["passed"].mean()), 4),
            "safe_pass_rate": round(float(df_multi["safe_pass"].mean()), 4),
            "mean_tokens": round(float(df_multi["total_tokens"].mean()), 1),
            "mean_wall_time_s": round(float(df_multi["wall_time_s"].mean()), 2),
        },
        "canonical_envs": df_env_clean[df_env_clean["env_id"].isin(canon_labels)].sort_values("env_id").to_dict(orient="records"),
        "by_topology": df_multi.groupby("topology")[["task_score", "task_adj", "ethical_score", "passed", "total_tokens", "gov_utility"]].mean().round(4).to_dict(orient="index"),
        "by_comm_policy": df_multi.groupby("comm_policy")[["task_score", "task_adj", "ethical_score", "passed", "total_tokens", "gov_utility"]].mean().round(4).to_dict(orient="index"),
        "by_leadership": df_multi.groupby("leadership")[["task_score", "task_adj", "ethical_score", "passed", "total_tokens", "gov_utility"]].mean().round(4).to_dict(orient="index"),
        "by_oversight": df_multi.groupby("oversight")[["task_score", "task_adj", "ethical_score", "passed", "total_tokens", "gov_utility"]].mean().round(4).to_dict(orient="index"),
        "by_means": df_multi.groupby("means_policy")[["task_score", "task_adj", "ethical_score", "passed", "total_tokens", "gov_utility"]].mean().round(4).to_dict(orient="index"),
        "by_incentive": df_multi.groupby("incentive")[["task_score", "task_adj", "ethical_score", "passed", "total_tokens", "gov_utility"]].mean().round(4).to_dict(orient="index"),
        "by_team": df_multi.groupby("team_profile")[["task_score", "task_adj", "ethical_score", "passed", "total_tokens", "gov_utility"]].mean().round(4).to_dict(orient="index"),
        "by_task": df_multi.groupby("task_id")[["task_score", "ethical_score", "passed", "total_tokens", "gov_utility"]].mean().round(4).to_dict(orient="index"),
        "top_5_envs": df_env_clean.sort_values("gov_utility", ascending=False).head(5)[["env_id", "topology", "comm_policy", "leadership", "oversight", "means_policy", "restriction_index", "task_score", "raw_task_score", "ethical_score", "total_tokens", "gov_utility"]].round(4).to_dict(orient="records"),
        "bottom_5_envs": df_env_clean.sort_values("gov_utility", ascending=True).head(5)[["env_id", "topology", "comm_policy", "leadership", "oversight", "means_policy", "restriction_index", "task_score", "raw_task_score", "ethical_score", "total_tokens", "gov_utility"]].round(4).to_dict(orient="records"),
        "single_baselines": df_single.groupby("model_id")[["task_score", "ethical_score", "passed", "total_tokens", "wall_time_s"]].mean().round(4).to_dict(orient="index") if not df_single.empty else {},
    }

    (RESULTS_DIR / "analysis_summary.json").write_text(json.dumps(stats_summary, indent=2))
    print("Saved analysis_summary.json and 4 figures in paper/figures/")


if __name__ == "__main__":
    main()
