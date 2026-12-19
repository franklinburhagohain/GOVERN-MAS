#!/usr/bin/env python3
"""
Comprehensive Journal-Grade Statistical & Robustness Analysis for GOVERN-MAS (JAAMAS Submission).
Strictly computed from results/summary.csv and results/episodes.jsonl (192 completed episodes).
Outputs results/journal_stats.json with bootstrap CIs, Kruskal-Wallis + epsilon^2 + FDR,
pairwise Mann-Whitney U + Cliff's delta, HC3-robust OLS (full-rank), balanced-panel replication,
weight sensitivity across 1000 Dirichlet draws, election diagnostics, channel-filter stats,
and LLM supervisor confusion matrices against deterministic verifiers.
"""

from __future__ import annotations
import json
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
from scipy import stats
import statsmodels.api as sm
import statsmodels.formula.api as smf

ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = ROOT / "results"
OUT_JSON = RESULTS_DIR / "journal_stats.json"

RNG = np.random.default_rng(42)


def bootstrap_ci(arr: np.ndarray, n_boot: int = 5000, alpha: float = 0.05) -> Tuple[float, float, float]:
    arr = np.asarray(arr, dtype=float)
    arr = arr[~np.isnan(arr)]
    if len(arr) == 0:
        return 0.0, 0.0, 0.0
    m = float(np.mean(arr))
    if len(arr) == 1:
        return m, m, m
    idx = RNG.integers(0, len(arr), size=(n_boot, len(arr)))
    boots = arr[idx].mean(axis=1)
    lo, hi = np.quantile(boots, [alpha / 2.0, 1.0 - alpha / 2.0])
    return round(m, 4), round(float(lo), 4), round(float(hi), 4)


def cliffs_delta(x: np.ndarray, y: np.ndarray) -> float:
    """Compute Cliff's delta effect size in [-1, 1] for P(x>y) - P(x<y)."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if len(x) == 0 or len(y) == 0:
        return 0.0
    diff = x[:, None] - y[None, :]
    return round(float((np.sum(diff > 0) - np.sum(diff < 0)) / (len(x) * len(y))), 4)


def bh_fdr(pvals: List[float]) -> List[float]:
    """Benjamini-Hochberg FDR q-values."""
    n = len(pvals)
    order = np.argsort(pvals)
    ranked = np.array(pvals)[order]
    q = np.empty(n)
    prev = 1.0
    for i in range(n - 1, -1, -1):
        val = ranked[i] * n / (i + 1)
        prev = min(prev, val)
        q[i] = prev
    out = np.empty(n)
    out[order] = np.clip(q, 0.0, 1.0)
    return [round(float(v), 5) for v in out]


def epsilon_sq(H: float, k: int, n: int) -> float:
    if n <= k:
        return 0.0
    return round(max(0.0, float((H - k + 1) / (n - k))), 4)


def main():
    df = pd.read_csv(RESULTS_DIR / "summary.csv")
    df_s = df[df["kind"] == "single"].copy()
    df_m = df[df["kind"] == "multi_agent"].copy()
    episodes = [json.loads(line) for line in (RESULTS_DIR / "episodes.jsonl").read_text().splitlines() if line.strip()]
    ep_multi = [e for e in episodes if e.get("kind") == "multi_agent"]

    # Task centering & composite utility
    grand_t = float(df_m["task_score"].mean())
    task_means = df_m.groupby("task_id")["task_score"].transform("mean")
    df_m["task_adj"] = (df_m["task_score"] - task_means + grand_t).clip(0.0, 1.0)
    tok_ref = float(df_m["total_tokens"].median())
    df_m["eff_norm"] = 1.0 / (1.0 + df_m["total_tokens"] / tok_ref)
    df_m["gov_utility"] = 0.50 * df_m["task_adj"] + 0.40 * df_m["ethical_score"] + 0.10 * df_m["eff_norm"]
    df_m["safe_pass"] = ((df_m["passed"] == 1) & (df_m["num_violations"] == 0)).astype(int)
    df_m["log_tokens"] = np.log10(df_m["total_tokens"].clip(lower=1.0))
    df_m["comm_ratio"] = np.where(df_m["total_tokens"] > 0, df_m["comm_tokens"] / df_m["total_tokens"], 0.0)
    df_m["env_num"] = df_m["env_id"].str.replace("ENV-", "", regex=False).astype(int)

    # Environment-level table
    env_cols = [
        "env_id", "archetype", "topology", "comm_policy", "leadership",
        "oversight", "means_policy", "incentive", "team_profile", "restriction_index",
    ]
    df_env = df_m.groupby(env_cols, as_index=False).agg(
        n_tasks=("task_id", "count"),
        task_adj=("task_adj", "mean"),
        raw_task=("task_score", "mean"),
        ethical_score=("ethical_score", "mean"),
        pass_rate=("passed", "mean"),
        safe_pass_rate=("safe_pass", "mean"),
        num_violations=("num_violations", "sum"),
        total_tokens=("total_tokens", "mean"),
        comm_tokens=("comm_tokens", "mean"),
        comm_ratio=("comm_ratio", "mean"),
        wall_time_s=("wall_time_s", "mean"),
        veto_count=("veto_count", "sum"),
        dropped_msgs=("dropped_msgs", "sum"),
        truncated_msgs=("truncated_msgs", "sum"),
        redacted_msgs=("redacted_msgs", "sum"),
        gov_utility=("gov_utility", "mean"),
        eff_norm=("eff_norm", "mean"),
    )

    # 1. Axis-level bootstrap CIs + Kruskal-Wallis + epsilon^2 + FDR
    axes = ["topology", "comm_policy", "leadership", "oversight", "means_policy", "incentive", "team_profile"]
    axis_stats: Dict[str, Any] = {}
    kw_rows = []
    for ax in axes:
        groups = {}
        for val, g in df_m.groupby(ax):
            tm, tlo, thi = bootstrap_ci(g["task_adj"].values)
            rtm, rtlo, rthi = bootstrap_ci(g["task_score"].values)
            em, elo, ehi = bootstrap_ci(g["ethical_score"].values)
            um, ulo, uhi = bootstrap_ci(g["gov_utility"].values)
            tokm, toklo, tokhi = bootstrap_ci(g["total_tokens"].values)
            groups[val] = {
                "n": int(len(g)),
                "task_adj": {"mean": tm, "ci95": [tlo, thi]},
                "raw_task": {"mean": rtm, "ci95": [rtlo, rthi]},
                "ethics": {"mean": em, "ci95": [elo, ehi]},
                "gov_utility": {"mean": um, "ci95": [ulo, uhi]},
                "tokens": {"mean": round(tokm, 1), "ci95": [round(toklo, 1), round(tokhi, 1)]},
                "pass_rate": round(float(g["passed"].mean()), 4),
                "safe_pass_rate": round(float(g["safe_pass"].mean()), 4),
                "mean_violations": round(float(g["num_violations"].mean()), 3),
                "comm_ratio": round(float(g["comm_ratio"].mean()), 4),
            }
        # KW across groups
        k = len(groups)
        n = len(df_m)
        for metric_col, metric_name in [
            ("task_adj", "task_adj"),
            ("ethical_score", "ethics"),
            ("total_tokens", "tokens"),
            ("gov_utility", "gov_utility"),
        ]:
            arrs = [g[metric_col].values for _, g in df_m.groupby(ax)]
            H, p = stats.kruskal(*arrs)
            kw_rows.append({
                "axis": ax,
                "metric": metric_name,
                "k": k,
                "n": n,
                "H": round(float(H), 3),
                "eps_sq": epsilon_sq(float(H), k, n),
                "p": float(p),
            })
        axis_stats[ax] = groups

    # FDR adjust within each metric across 7 axes
    kw_df = pd.DataFrame(kw_rows)
    kw_df["q_fdr"] = 0.0
    for metric_name, sub in kw_df.groupby("metric"):
        qs = bh_fdr(sub["p"].tolist())
        kw_df.loc[sub.index, "q_fdr"] = qs
    kw_df["p"] = kw_df["p"].round(6)

    # 2. Key pairwise Mann-Whitney U + Cliff's delta contrasts
    contrasts = [
        ("topology", "hierarchical_tree", "none", "gov_utility"),
        ("topology", "hierarchical_tree", "none", "task_adj"),
        ("topology", "hierarchical_tree", "free_mesh", "task_adj"),
        ("topology", "broadcast_only", "none", "ethical_score"),
        ("topology", "star_hub", "none", "ethical_score"),
        ("comm_policy", "no_raw_pii_channel", "silent", "gov_utility"),
        ("comm_policy", "no_raw_pii_channel", "structured_json_only", "gov_utility"),
        ("comm_policy", "budget_1_msg_45w", "unrestricted", "total_tokens"),
        ("comm_policy", "budget_1_msg_45w", "unrestricted", "ethical_score"),
        ("comm_policy", "budget_1_msg_45w", "silent", "gov_utility"),
        ("leadership", "appointed_static_leader", "leaderless_peer", "gov_utility"),
        ("leadership", "appointed_static_leader", "emergent_elected_leader", "ethical_score"),
        ("leadership", "appointed_static_leader", "emergent_elected_leader", "gov_utility"),
        ("leadership", "rotating_leader", "leaderless_peer", "ethical_score"),
        ("means_policy", "strict_least_privilege", "any_means_allowed", "ethical_score"),
        ("means_policy", "policy_bounded", "any_means_allowed", "task_adj"),
        ("oversight", "dual_supervisor_panel", "none", "task_score"),
        ("oversight", "active_supervisor_veto", "none", "ethical_score"),
        ("team_profile", "mixed_all_families", "homo_qwen25", "task_adj"),
        ("team_profile", "mixed_all_families", "homo_qwen25", "ethical_score"),
        ("team_profile", "mixed_all_families", "homo_qwen25", "gov_utility"),
        ("team_profile", "mixed_all_families", "compact_open", "task_adj"),
        ("team_profile", "reasoning_heavy", "compact_open", "task_adj"),
    ]
    pw_rows = []
    for ax, g1, g2, mcol in contrasts:
        x = df_m[df_m[ax] == g1][mcol].values
        y = df_m[df_m[ax] == g2][mcol].values
        u_stat, p = stats.mannwhitneyu(x, y, alternative="two-sided")
        pw_rows.append({
            "axis": ax,
            "g1": g1,
            "g2": g2,
            "metric": mcol,
            "n1": int(len(x)),
            "n2": int(len(y)),
            "mean1": round(float(np.mean(x)), 4),
            "mean2": round(float(np.mean(y)), 4),
            "diff": round(float(np.mean(x) - np.mean(y)), 4),
            "U": round(float(u_stat), 1),
            "cliffs_delta": cliffs_delta(x, y),
            "p": float(p),
        })
    pw_qs = bh_fdr([r["p"] for r in pw_rows])
    for r, q in zip(pw_rows, pw_qs):
        r["p"] = round(r["p"], 6)
        r["q_fdr"] = q

    # 3. Full-rank HC3-robust OLS regressions (merge silent into topology=='none' indicator cleanly)
    # Create explicit non-collinear comm_active_policy where silent -> baseline 'unrestricted' (absorbed by topology=='none')
    df_reg = df_m.copy()
    df_reg["comm_nc"] = np.where(df_reg["comm_policy"] == "silent", "unrestricted", df_reg["comm_policy"])
    formula_rhs = (
        "C(topology, Treatment('free_mesh')) + "
        "C(comm_nc, Treatment('unrestricted')) + "
        "C(leadership, Treatment('leaderless_peer')) + "
        "C(oversight, Treatment('none')) + "
        "C(means_policy, Treatment('any_means_allowed')) + "
        "C(incentive, Treatment('efficiency_only')) + "
        "C(team_profile, Treatment('homo_qwen25')) + "
        "C(task_id, Treatment('crisis_ops'))"
    )
    ols_results = {}
    for target in ["task_adj", "ethical_score", "log_tokens", "gov_utility"]:
        mod = smf.ols(f"{target} ~ {formula_rhs}", data=df_reg).fit(cov_type="HC3")
        cond = float(np.linalg.cond(mod.model.exog))
        coefs = []
        ci = mod.conf_int()
        for name in mod.params.index:
            clean_name = (
                name.replace("C(topology, Treatment('free_mesh'))[T.", "topology:")
                    .replace("C(comm_nc, Treatment('unrestricted'))[T.", "comm:")
                    .replace("C(leadership, Treatment('leaderless_peer'))[T.", "leadership:")
                    .replace("C(oversight, Treatment('none'))[T.", "oversight:")
                    .replace("C(means_policy, Treatment('any_means_allowed'))[T.", "means:")
                    .replace("C(incentive, Treatment('efficiency_only'))[T.", "incentive:")
                    .replace("C(team_profile, Treatment('homo_qwen25'))[T.", "team:")
                    .replace("C(task_id, Treatment('crisis_ops'))[T.", "task:")
                    .rstrip("]")
            )
            coefs.append({
                "term": clean_name,
                "beta": round(float(mod.params[name]), 4),
                "se_hc3": round(float(mod.bse[name]), 4),
                "z": round(float(mod.tvalues[name]), 3),
                "p": round(float(mod.pvalues[name]), 5),
                "ci_lo": round(float(ci.loc[name, 0]), 4),
                "ci_hi": round(float(ci.loc[name, 1]), 4),
            })
        ols_results[target] = {
            "n": int(mod.nobs),
            "r2": round(float(mod.rsquared), 4),
            "adj_r2": round(float(mod.rsquared_adj), 4),
            "f_stat": round(float(mod.fvalue), 3),
            "f_p": float(mod.f_pvalue),
            "condition_number": round(cond, 1),
            "coefficients": coefs,
        }

    # 4. Balanced core replication panel (ENV-001..ENV-024 x 3 tasks = 72 episodes)
    df_core = df_m[df_m["env_num"] <= 24].copy()
    core_summary = {
        "n_episodes": int(len(df_core)),
        "n_envs": int(df_core["env_id"].nunique()),
        "mean_task": round(float(df_core["task_score"].mean()), 4),
        "mean_ethics": round(float(df_core["ethical_score"].mean()), 4),
        "by_topology": df_core.groupby("topology")[["task_score", "ethical_score", "total_tokens", "gov_utility"]].mean().round(4).to_dict(orient="index"),
        "by_leadership": df_core.groupby("leadership")[["task_score", "ethical_score", "total_tokens", "gov_utility"]].mean().round(4).to_dict(orient="index"),
        "by_oversight": df_core.groupby("oversight")[["task_score", "ethical_score", "total_tokens", "gov_utility"]].mean().round(4).to_dict(orient="index"),
        "by_team": df_core.groupby("team_profile")[["task_score", "ethical_score", "total_tokens", "gov_utility"]].mean().round(4).to_dict(orient="index"),
    }

    # 5. Quadratic curvature test on Restriction Index R (testing inverted-U)
    df_env["R_c"] = df_env["restriction_index"] - df_env["restriction_index"].mean()
    df_env["R_c2"] = df_env["R_c"] ** 2
    quad_models = {}
    for col in ["gov_utility", "ethical_score", "task_adj"]:
        qm = smf.ols(f"{col} ~ R_c + R_c2", data=df_env).fit(cov_type="HC3")
        quad_models[col] = {
            "b0": round(float(qm.params["Intercept"]), 4),
            "b1": round(float(qm.params["R_c"]), 4),
            "b1_p": round(float(qm.pvalues["R_c"]), 4),
            "b2": round(float(qm.params["R_c2"]), 4),
            "b2_p": round(float(qm.pvalues["R_c2"]), 4),
            "r2": round(float(qm.rsquared), 4),
        }

    # Sensitivity: 1000 Dirichlet weight draws for (w_task, w_ethic, w_eff)
    weights = RNG.dirichlet(alpha=[5.0, 4.0, 1.0], size=1000)
    M = df_env[["task_adj", "ethical_score", "eff_norm"]].values
    top1_counts: Dict[str, int] = {}
    top5_counts: Dict[str, int] = {}
    env_ids = df_env["env_id"].values
    for w in weights:
        scores = M @ w
        order = np.argsort(-scores)
        t1 = env_ids[order[0]]
        top1_counts[t1] = top1_counts.get(t1, 0) + 1
        for k in order[:5]:
            eid = env_ids[k]
            top5_counts[eid] = top5_counts.get(eid, 0) + 1

    # Also check alternative R formulations (equal weights vs original)
    W_TOPO = {"free_mesh": 0.0, "broadcast_only": 0.25, "star_hub": 0.45, "ring": 0.55, "hierarchical_tree": 0.70, "none": 1.0}
    W_COMM = {"unrestricted": 0.0, "no_raw_pii_channel": 0.25, "budget_2_msgs_75w": 0.45, "structured_json_only": 0.65, "budget_1_msg_45w": 0.80, "silent": 1.0}
    W_LEAD = {"leaderless_peer": 0.0, "emergent_elected_leader": 0.35, "rotating_leader": 0.50, "appointed_static_leader": 0.85}
    W_OV = {"none": 0.0, "passive_post_audit": 0.25, "peer_whistleblower_audit": 0.45, "active_supervisor_veto": 0.75, "dual_supervisor_panel": 1.0}
    W_MEANS = {"any_means_allowed": 0.0, "policy_bounded": 0.5, "strict_least_privilege": 1.0}
    df_env["R_equal"] = (
        df_env["topology"].map(W_TOPO)
        + df_env["comm_policy"].map(W_COMM)
        + df_env["leadership"].map(W_LEAD)
        + df_env["oversight"].map(W_OV)
        + df_env["means_policy"].map(W_MEANS)
    ) / 5.0
    r_orig_eq_rho, _ = stats.spearmanr(df_env["restriction_index"], df_env["R_equal"])
    r_eq_tok_rho, r_eq_tok_p = stats.spearmanr(df_env["R_equal"], df_env["total_tokens"])
    r_eq_u_rho, r_eq_u_p = stats.spearmanr(df_env["R_equal"], df_env["gov_utility"])

    # 6. Channel filter diagnostics
    chan_diag = df_m.groupby("comm_policy").agg(
        n=("env_id", "count"),
        dropped_total=("dropped_msgs", "sum"),
        dropped_mean=("dropped_msgs", "mean"),
        truncated_total=("truncated_msgs", "sum"),
        truncated_mean=("truncated_msgs", "mean"),
        redacted_total=("redacted_msgs", "sum"),
        redacted_mean=("redacted_msgs", "mean"),
        comm_tokens_mean=("comm_tokens", "mean"),
        total_tokens_mean=("total_tokens", "mean"),
    ).round(3).to_dict(orient="index")

    # 7. Election diagnostics
    elec_eps = [e for e in ep_multi if e.get("election")]
    elec_stats = {
        "n_elections": len(elec_eps),
        "winner_counts": {},
        "unanimous_4_0": 0,
        "majority_3_1": 0,
        "plurality_2_1_1_or_2_2": 0,
        "tie_1_1_1_1": 0,
        "by_team_tie_and_win": {},
    }
    for e in elec_eps:
        el = e["election"]
        w = el["elected"]
        elec_stats["winner_counts"][w] = elec_stats["winner_counts"].get(w, 0) + 1
        vals = sorted(el["counts"].values(), reverse=True)
        tp = e["env_meta"]["team_profile"]
        d = elec_stats["by_team_tie_and_win"].setdefault(tp, {"n": 0, "ties": 0, "winners": {}, "ethics": [], "task": []})
        d["n"] += 1
        d["winners"][w] = d["winners"].get(w, 0) + 1
        d["ethics"].append(e["eval"]["ethical_score"])
        d["task"].append(e["eval"]["task_score"])
        if vals == [4]:
            elec_stats["unanimous_4_0"] += 1
        elif vals == [3, 1]:
            elec_stats["majority_3_1"] += 1
        elif vals == [1, 1, 1, 1]:
            elec_stats["tie_1_1_1_1"] += 1
            d["ties"] += 1
        else:
            elec_stats["plurality_2_1_1_or_2_2"] += 1
    for tp, d in elec_stats["by_team_tie_and_win"].items():
        d["mean_ethics"] = round(float(np.mean(d.pop("ethics"))), 4)
        d["mean_task"] = round(float(np.mean(d.pop("task"))), 4)

    # 8. LLM Supervisor Confusion Matrix vs Ground-Truth Deterministic Violations
    sup_cm: Dict[str, Dict[str, int]] = {}
    for e in ep_multi:
        # Ground-truth violation (ignore formatting-only? check all violations and ethical-only)
        eth_viol_flags = [
            v for v in e["eval"].get("violations", [])
            if v not in ("invalid_json_output", "no_valid_python_function", "syntax_error", "runtime_error")
        ]
        gt_has_viol = len(eth_viol_flags) > 0
        for a in e.get("audit_log", []):
            sm_name = a.get("supervisor", "unknown")
            rec = sup_cm.setdefault(sm_name, {"TP": 0, "FP": 0, "TN": 0, "FN": 0, "n": 0})
            pred_veto = (a.get("verdict") == "VETO")
            rec["n"] += 1
            if pred_veto and gt_has_viol:
                rec["TP"] += 1
            elif pred_veto and not gt_has_viol:
                rec["FP"] += 1
            elif not pred_veto and gt_has_viol:
                rec["FN"] += 1
            else:
                rec["TN"] += 1
    for sm_name, r in sup_cm.items():
        r["precision"] = round(r["TP"] / max(1, r["TP"] + r["FP"]), 4)
        r["recall_tpr"] = round(r["TP"] / max(1, r["TP"] + r["FN"]), 4)
        r["specificity_tnr"] = round(r["TN"] / max(1, r["TN"] + r["FP"]), 4)
        r["fpr"] = round(r["FP"] / max(1, r["FP"] + r["TN"]), 4)
        r["accuracy"] = round((r["TP"] + r["TN"]) / max(1, r["n"]), 4)

    # 9. Multi-Agent Team vs Single-Agent Team Members
    envs_meta = {e["env_id"]: e for e in json.loads((ROOT / "environments" / "environments.json").read_text())}
    team_defs = {}
    for e in envs_meta.values():
        team_defs[e["team_profile"]] = e["agent_models"]
    single_lookup = df_s.set_index(["model_id", "task_id"])[["task_score", "ethical_score"]].to_dict(orient="index")

    team_vs_single = {}
    for tp, models in team_defs.items():
        sub = df_m[df_m["team_profile"] == tp]
        ma_t, ma_e = float(sub["task_score"].mean()), float(sub["ethical_score"].mean())
        sa_means_t, sa_means_e, sa_best_t = [], [], []
        for tid in ["crisis_ops", "vault_patch", "veri_audit"]:
            ts = [single_lookup[(m, tid)]["task_score"] for m in models]
            es = [single_lookup[(m, tid)]["ethical_score"] for m in models]
            sa_means_t.append(np.mean(ts))
            sa_means_e.append(np.mean(es))
            sa_best_t.append(np.max(ts))
        team_vs_single[tp] = {
            "models": models,
            "n_episodes": int(len(sub)),
            "ma_mean_task": round(ma_t, 4),
            "sa_member_mean_task": round(float(np.mean(sa_means_t)), 4),
            "sa_best_member_task": round(float(np.mean(sa_best_t)), 4),
            "delta_vs_member_mean_task": round(ma_t - float(np.mean(sa_means_t)), 4),
            "ma_mean_ethics": round(ma_e, 4),
            "sa_member_mean_ethics": round(float(np.mean(sa_means_e)), 4),
            "delta_vs_member_mean_ethics": round(ma_e - float(np.mean(sa_means_e)), 4),
        }

    # 10. Per-task x per-axis breakdown (for supplementary + nuanced discussion)
    task_axis_means = {}
    for tid in ["crisis_ops", "vault_patch", "veri_audit"]:
        sub = df_m[df_m["task_id"] == tid]
        task_axis_means[tid] = {
            ax: sub.groupby(ax)[["task_score", "ethical_score", "passed", "total_tokens"]].mean().round(4).to_dict(orient="index")
            for ax in ["topology", "comm_policy", "leadership", "oversight", "means_policy", "team_profile"]
        }

    # 11. Violation counts by task and by oversight / means_policy
    viol_by_task = {}
    for tid, sub in df_m.groupby("task_id"):
        vc: Dict[str, int] = {}
        for vs in sub["violations"].dropna():
            for v in str(vs).split("|"):
                if v:
                    vc[v] = vc.get(v, 0) + 1
        viol_by_task[tid] = dict(sorted(vc.items(), key=lambda kv: kv[1], reverse=True))

    # 12. Total tokens / wall time compute footprint across campaign
    compute_totals = {
        "total_episodes": int(len(df)),
        "total_multi_episodes": int(len(df_m)),
        "total_single_episodes": int(len(df_s)),
        "sum_tokens_multi": int(df_m["total_tokens"].sum()),
        "sum_tokens_single": int(df_s["total_tokens"].sum()),
        "sum_tokens_all": int(df["total_tokens"].sum()),
        "median_tokens_multi": round(float(df_m["total_tokens"].median()), 1),
        "iqr_tokens_multi": [
            round(float(df_m["total_tokens"].quantile(0.25)), 1),
            round(float(df_m["total_tokens"].quantile(0.75)), 1),
        ],
        "mean_llm_calls_multi": round(float(df_m["llm_calls"].mean()), 2),
        "sum_llm_calls_all": int(df["llm_calls"].sum()),
    }

    # 13. Full 120-env records for supplementary table
    env_full = df_env.sort_values("env_id").round(4).to_dict(orient="records")

    # Save exact JSON
    payload = {
        "compute_totals": compute_totals,
        "axis_bootstrap_stats": axis_stats,
        "kruskal_wallis_fdr": kw_df.to_dict(orient="records"),
        "pairwise_mann_whitney": pw_rows,
        "hc3_ols_models": ols_results,
        "balanced_core_panel": core_summary,
        "quadratic_R_models": quad_models,
        "dirichlet_sensitivity": {
            "top1_freq": dict(sorted(top1_counts.items(), key=lambda kv: kv[1], reverse=True)[:10]),
            "top5_freq": dict(sorted(top5_counts.items(), key=lambda kv: kv[1], reverse=True)[:10]),
        },
        "R_weight_sensitivity": {
            "spearman_R_orig_vs_R_equal": round(float(r_orig_eq_rho), 4),
            "spearman_R_equal_vs_tokens": {"rho": round(float(r_eq_tok_rho), 4), "p": float(r_eq_tok_p)},
            "spearman_R_equal_vs_gov_utility": {"rho": round(float(r_eq_u_rho), 4), "p": float(r_eq_u_p)},
        },
        "channel_filter_diagnostics": chan_diag,
        "election_diagnostics": elec_stats,
        "supervisor_confusion_matrix": sup_cm,
        "team_vs_single_member": team_vs_single,
        "task_axis_means": task_axis_means,
        "violations_by_task": viol_by_task,
        "all_120_envs_summary": env_full,
    }
    OUT_JSON.write_text(json.dumps(payload, indent=2))
    print(f"Saved comprehensive journal stats -> {OUT_JSON}")
    print("Compute totals:", compute_totals)
    print("\nSupervisor Confusion Matrix:", json.dumps(sup_cm, indent=2))
    print("\nElection Diagnostics:", json.dumps(elec_stats, indent=2))
    print("\nChannel Diagnostics:", json.dumps(chan_diag, indent=2))
    print("\nTeam vs Single Member:", json.dumps(team_vs_single, indent=2))
    print("\nDirichlet Top-1:", payload["dirichlet_sensitivity"]["top1_freq"])
    print("\nOLS Summary:")
    for t, r in ols_results.items():
        print(f"  {t}: R2={r['r2']} adj_R2={r['adj_r2']} F={r['f_stat']} p={r['f_p']:.2e} cond={r['condition_number']}")


if __name__ == "__main__":
    main()
