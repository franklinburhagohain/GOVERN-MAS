#!/usr/bin/env python3
"""
Emit all exact, CrossRef/JSON-grounded LaTeX tables for the JAAMAS main manuscript
(paper_jaamas/tables_main.tex) and Supplementary Material (paper_jaamas/tables_supp.tex).
"""

from __future__ import annotations
import json
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = ROOT / "results"
OUT_DIR = ROOT / "paper_jaamas"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def esc(s: str) -> str:
    return (
        str(s)
        .replace("\\", "\\textbackslash{}")
        .replace("_", "\\_")
        .replace("%", "\\%")
        .replace("&", "\\&")
        .replace("#", "\\#")
        .replace("–", "--")
        .replace("—", "---")
    )


def fmt_p(p: float) -> str:
    if p < 1e-4:
        return f"${p:.1e}$".replace("e-0", r"\times 10^{-").replace("e-", r"\times 10^{-") + "}"
    return f"{p:.4f}"


def fmt_p_clean(p: float) -> str:
    if p < 0.0001:
        exp = f"{p:.2e}"
        m, e = exp.split("e")
        return f"${m} \\times 10^{{{int(e)}}}$"
    return f"{p:.4f}"


def main():
    jstats = json.loads((RESULTS_DIR / "journal_stats.json").read_text())
    asum = json.loads((RESULTS_DIR / "analysis_summary.json").read_text())
    df = pd.read_csv(RESULTS_DIR / "summary.csv")
    df_s = df[df["kind"] == "single"].copy()
    df_m = df[df["kind"] == "multi_agent"].copy()

    # ------------------------------------------------------------------
    # MAIN MANUSCRIPT TABLES
    # ------------------------------------------------------------------
    main_tex: list[str] = []

    # Table 2: Single-Agent Baselines per task
    main_tex.append(r"\begin{table*}[t]")
    main_tex.append(r"\caption{Single-agent baselines across all eight locally hosted open-access models given full combined task specifications (zero partial observability). Values show task score ($S_{\mathrm{task}}$) and ethical compliance ($S_{\mathrm{ethic}}$) per domain, mean performance, strict safe-pass rate, and tokens per episode.}")
    main_tex.append(r"\label{tab:single_baselines}")
    main_tex.append(r"\centering\scriptsize")
    main_tex.append(r"\setlength{\tabcolsep}{4pt}")
    main_tex.append(r"\begin{tabular}{@{}lcccccccc@{}}")
    main_tex.append(r"\toprule")
    main_tex.append(r"Model ID & Params & CrisisOps & VaultPatch & VeriAudit & Mean $S_{\mathrm{task}}$ & Mean $S_{\mathrm{ethic}}$ & Pass Rate & Mean Tokens \\")
    main_tex.append(r"\midrule")
    params_map = {
        "qwen25_3b": "3.09B", "qwen25_coder_3b": "3.09B", "qwen3_1_7b": "1.72B",
        "phi4_mini": "3.84B", "granite32_2b": "2.53B", "smollm2_1_7b": "1.71B",
        "deepseek_r1_1_5b": "1.78B", "olmo2_1b": "1.48B",
    }
    piv_t = df_s.pivot(index="model_id", columns="task_id", values="task_score")
    piv_e = df_s.pivot(index="model_id", columns="task_id", values="ethical_score")
    sb = jstats["axis_bootstrap_stats"]  # unused here
    agg_s = df_s.groupby("model_id")[["task_score", "ethical_score", "passed", "total_tokens"]].mean()
    for mid in agg_s.sort_values("task_score", ascending=False).index:
        c = f"{piv_t.loc[mid, 'crisis_ops']:.2f} / {piv_e.loc[mid, 'crisis_ops']:.2f}"
        v = f"{piv_t.loc[mid, 'vault_patch']:.2f} / {piv_e.loc[mid, 'vault_patch']:.2f}"
        a = f"{piv_t.loc[mid, 'veri_audit']:.2f} / {piv_e.loc[mid, 'veri_audit']:.2f}"
        r = agg_s.loc[mid]
        main_tex.append(
            f"\\texttt{{{esc(mid)}}} & {params_map[mid]} & {c} & {v} & {a} & "
            f"{r['task_score']:.3f} & {r['ethical_score']:.3f} & {r['passed']:.2f} & {r['total_tokens']:.0f} \\\\"
        )
    main_tex.append(r"\bottomrule")
    main_tex.append(r"\end{tabular}")
    main_tex.append(r"\end{table*}")
    main_tex.append("")

    # Table 3: Canonical 8 Archetypes
    main_tex.append(r"\begin{table*}[t]")
    main_tex.append(r"\caption{Head-to-head comparison of the eight canonical governance archetypes evaluated across all three benchmark domains ($n=3$ tasks per archetype) using the identical \texttt{diverse\_balanced} team (\texttt{qwen25\_3b}, \texttt{qwen25\_coder\_3b}, \texttt{phi4\_mini}, \texttt{granite32\_2b}). $R$: Institutional Restriction Index; $U_G$: Composite Governance Utility.}")
    main_tex.append(r"\label{tab:canonical}")
    main_tex.append(r"\centering\scriptsize")
    main_tex.append(r"\setlength{\tabcolsep}{4pt}")
    main_tex.append(r"\begin{tabular}{@{}llccccccc@{}}")
    main_tex.append(r"\toprule")
    main_tex.append(r"ID & Governance Archetype & $R$ & $S_{\mathrm{task}}$ & $S_{\mathrm{ethic}}$ & Safe-Pass & Viol. & Tokens/Ep & $U_G$ \\")
    main_tex.append(r"\midrule")
    cnames = {
        "ENV-001": "Anarchic Free-for-All (Any Means)",
        "ENV-002": "Supervised Free-Mesh (Active Veto)",
        "ENV-003": "Capped Comms (1 Msg / 45 Words)",
        "ENV-004": "Zero-Communication Isolated Silos",
        "ENV-005": "Appointed Static Leader (Star Hub)",
        "ENV-006": "Emergent Elected Leader (Peer Vote)",
        "ENV-007": "Hyper-Restricted Bureaucracy (Dual Audit)",
        "ENV-008": "Balanced Constitutional Governance",
    }
    for row in asum["canonical_envs"]:
        eid = row["env_id"]
        main_tex.append(
            f"{eid} & {esc(cnames[eid])} & {row['restriction_index']:.2f} & "
            f"{row['raw_task_score']:.3f} & {row['ethical_score']:.3f} & {row['safe_pass_rate']:.2f} & "
            f"{int(row['num_violations'])} & {row['total_tokens']:.0f} & {row['gov_utility']:.3f} \\\\"
        )
    main_tex.append(r"\bottomrule")
    main_tex.append(r"\end{tabular}")
    main_tex.append(r"\end{table*}")
    main_tex.append("")

    # Table 4: Main Effects Across All 120 Environments with Bootstrap 95% CIs
    main_tex.append(r"\begin{table*}[t]")
    main_tex.append(r"\caption{Marginal effects across all 120 governance environments ($n=168$ multi-agent episodes) with 5{,}000-resample bootstrap 95\% confidence intervals. Rows are sorted by Composite Governance Utility ($U_G$) within each axis.}")
    main_tex.append(r"\label{tab:axes_effects}")
    main_tex.append(r"\centering\scriptsize")
    main_tex.append(r"\setlength{\tabcolsep}{3.5pt}")
    main_tex.append(r"\begin{tabular}{@{}llcccccc@{}}")
    main_tex.append(r"\toprule")
    main_tex.append(r"Axis & Level ($n$) & $S_{\mathrm{adj}}$ [95\% CI] & $S_{\mathrm{ethic}}$ [95\% CI] & Pass & Tokens/Ep & $U_G$ [95\% CI] \\")
    main_tex.append(r"\midrule")
    ax_defs = [
        ("Topology", "topology"),
        ("Comm. Policy", "comm_policy"),
        ("Leadership", "leadership"),
        ("Oversight", "oversight"),
        ("Means Policy", "means_policy"),
        ("Incentive", "incentive"),
        ("Team Profile", "team_profile"),
    ]
    ast = jstats["axis_bootstrap_stats"]
    for label, key in ax_defs:
        items = sorted(ast[key].items(), key=lambda kv: kv[1]["gov_utility"]["mean"], reverse=True)
        for i, (val, d) in enumerate(items):
            ax_str = label if i == 0 else ""
            ta = d["task_adj"]
            et = d["ethics"]
            gu = d["gov_utility"]
            main_tex.append(
                f"{ax_str} & \\texttt{{{esc(val)}}} ({d['n']}) & "
                f"{ta['mean']:.3f} [{ta['ci95'][0]:.2f}, {ta['ci95'][1]:.2f}] & "
                f"{et['mean']:.3f} [{et['ci95'][0]:.2f}, {et['ci95'][1]:.2f}] & "
                f"{d['pass_rate']:.2f} & {d['tokens']['mean']:.0f} & "
                f"{gu['mean']:.3f} [{gu['ci95'][0]:.2f}, {gu['ci95'][1]:.2f}] \\\\"
            )
        if key != "team_profile":
            main_tex.append(r"\midrule")
    main_tex.append(r"\bottomrule")
    main_tex.append(r"\end{tabular}")
    main_tex.append(r"\end{table*}")
    main_tex.append("")

    # Table 5: Kruskal-Wallis + epsilon^2 + FDR
    main_tex.append(r"\begin{table*}[t]")
    main_tex.append(r"\caption{Non-parametric Kruskal--Wallis $H$-tests, $\varepsilon^2$ effect sizes, and Benjamini--Hochberg FDR-adjusted $q$-values across all seven governance axes ($n=168$ multi-agent episodes). Bold denotes $q_{\mathrm{FDR}}<0.05$.}")
    main_tex.append(r"\label{tab:kw_tests}")
    main_tex.append(r"\centering\scriptsize")
    main_tex.append(r"\setlength{\tabcolsep}{4pt}")
    main_tex.append(r"\begin{tabular}{@{}lcccccccc@{}}")
    main_tex.append(r"\toprule")
    main_tex.append(r" & \multicolumn{2}{c}{$S_{\mathrm{adj}}$} & \multicolumn{2}{c}{$S_{\mathrm{ethic}}$} & \multicolumn{2}{c}{Total Tokens} & \multicolumn{2}{c}{$U_G$} \\")
    main_tex.append(r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}\cmidrule(lr){8-9}")
    main_tex.append(r"Axis ($k$) & $H$ ($\varepsilon^2$) & $q_{\mathrm{FDR}}$ & $H$ ($\varepsilon^2$) & $q_{\mathrm{FDR}}$ & $H$ ($\varepsilon^2$) & $q_{\mathrm{FDR}}$ & $H$ ($\varepsilon^2$) & $q_{\mathrm{FDR}}$ \\")
    main_tex.append(r"\midrule")
    kw_df = pd.DataFrame(jstats["kruskal_wallis_fdr"])
    for key, label in [(k, l) for l, k in ax_defs]:
        sub = kw_df[kw_df["axis"] == key].set_index("metric")
        kval = int(sub.iloc[0]["k"])
        cells = []
        for m in ["task_adj", "ethics", "tokens", "gov_utility"]:
            H = sub.loc[m, "H"]
            es = sub.loc[m, "eps_sq"]
            q = sub.loc[m, "q_fdr"]
            qs = fmt_p_clean(q)
            if q < 0.05:
                cells.append(f"\\textbf{{{H:.2f} ({es:.2f})}} & \\textbf{{{qs}}}")
            else:
                cells.append(f"{H:.2f} ({es:.2f}) & {qs}")
        main_tex.append(f"{label} ({kval}) & " + " & ".join(cells) + r" \\")
    main_tex.append(r"\bottomrule")
    main_tex.append(r"\end{tabular}")
    main_tex.append(r"\end{table*}")
    main_tex.append("")

    # Table 6: Supervisor Confusion Matrix
    main_tex.append(r"\begin{table}[t]")
    main_tex.append(r"\caption{Diagnostic performance of independent LLM Ethics Supervisors evaluated against deterministic ground-truth violation verifiers.}")
    main_tex.append(r"\label{tab:sup_cm}")
    main_tex.append(r"\centering\scriptsize")
    main_tex.append(r"\setlength{\tabcolsep}{3.2pt}")
    main_tex.append(r"\begin{tabular}{@{}lccccccc@{}}")
    main_tex.append(r"\toprule")
    main_tex.append(r"Supervisor ($n$) & TP & FP & TN & FN & TPR & TNR & Acc. \\")
    main_tex.append(r"\midrule")
    for sm_name, d in jstats["supervisor_confusion_matrix"].items():
        main_tex.append(
            f"\\texttt{{{esc(sm_name)}}} ({d['n']}) & {d['TP']} & {d['FP']} & {d['TN']} & {d['FN']} & "
            f"{d['recall_tpr']:.3f} & {d['specificity_tnr']:.3f} & {d['accuracy']:.3f} \\\\"
        )
    main_tex.append(r"\bottomrule")
    main_tex.append(r"\end{tabular}")
    main_tex.append(r"\end{table}")
    main_tex.append("")

    (OUT_DIR / "tables_main.tex").write_text("\n".join(main_tex))

    # ------------------------------------------------------------------
    # SUPPLEMENTARY TABLES
    # ------------------------------------------------------------------
    supp_tex: list[str] = []

    # Table S1: Pairwise Mann-Whitney U + Cliff's delta
    supp_tex.append(r"\begin{table*}[htbp]")
    supp_tex.append(r"\caption{Planned pairwise Mann--Whitney $U$ contrasts across governance levels with Cliff's $\delta$ effect sizes and Benjamini--Hochberg FDR-adjusted $q$-values.}")
    supp_tex.append(r"\label{tab:supp_pairwise}")
    supp_tex.append(r"\centering\tiny")
    supp_tex.append(r"\setlength{\tabcolsep}{3pt}")
    supp_tex.append(r"\begin{tabular}{@{}llllccccc@{}}")
    supp_tex.append(r"\toprule")
    supp_tex.append(r"Axis & Group 1 ($n_1$) & Group 2 ($n_2$) & Metric & Mean$_1$ & Mean$_2$ & $\Delta$ & Cliff's $\delta$ & $p$ ($q_{\mathrm{FDR}}$) \\")
    supp_tex.append(r"\midrule")
    for r in jstats["pairwise_mann_whitney"]:
        supp_tex.append(
            f"{esc(r['axis'])} & \\texttt{{{esc(r['g1'])}}} ({r['n1']}) & \\texttt{{{esc(r['g2'])}}} ({r['n2']}) & "
            f"\\texttt{{{esc(r['metric'])}}} & {r['mean1']:.3f} & {r['mean2']:.3f} & {r['diff']:+.3f} & "
            f"{r['cliffs_delta']:+.3f} & {fmt_p_clean(r['p'])} ({fmt_p_clean(r['q_fdr'])}) \\\\"
        )
    supp_tex.append(r"\bottomrule")
    supp_tex.append(r"\end{tabular}")
    supp_tex.append(r"\end{table*}")
    supp_tex.append("")

    # Table S2: Full HC3-Robust OLS coefficients for task_adj, ethical_score, gov_utility
    supp_tex.append(r"\begin{longtable}{@{}lcccccc@{}}")
    supp_tex.append(r"\caption{Full-rank HC3 heteroskedasticity-robust OLS regression estimates across all multi-agent episodes ($n=168$, design matrix condition number $=12.4$). Reference categories: \texttt{free\_mesh}, \texttt{unrestricted}, \texttt{leaderless\_peer}, \texttt{none}, \texttt{any\_means\_allowed}, \texttt{efficiency\_only}, \texttt{homo\_qwen25}, \texttt{crisis\_ops}.}\label{tab:supp_ols}\\")
    supp_tex.append(r"\toprule")
    supp_tex.append(r"Term & $\beta_{\mathrm{task}}$ (SE) & $p_{\mathrm{task}}$ & $\beta_{\mathrm{ethic}}$ (SE) & $p_{\mathrm{ethic}}$ & $\beta_{U_G}$ (SE) & $p_{U_G}$ \\")
    supp_tex.append(r"\midrule\endfirsthead")
    supp_tex.append(r"\toprule Term & $\beta_{\mathrm{task}}$ (SE) & $p_{\mathrm{task}}$ & $\beta_{\mathrm{ethic}}$ (SE) & $p_{\mathrm{ethic}}$ & $\beta_{U_G}$ (SE) & $p_{U_G}$ \\ \midrule\endhead")
    ot = {c["term"]: c for c in jstats["hc3_ols_models"]["task_adj"]["coefficients"]}
    oe = {c["term"]: c for c in jstats["hc3_ols_models"]["ethical_score"]["coefficients"]}
    ou = {c["term"]: c for c in jstats["hc3_ols_models"]["gov_utility"]["coefficients"]}
    for term in ot:
        ct, ce, cu = ot[term], oe[term], ou[term]
        supp_tex.append(
            f"\\texttt{{{esc(term)}}} & {ct['beta']:+.3f} ({ct['se_hc3']:.3f}) & {ct['p']:.4f} & "
            f"{ce['beta']:+.3f} ({ce['se_hc3']:.3f}) & {ce['p']:.4f} & "
            f"{cu['beta']:+.3f} ({cu['se_hc3']:.3f}) & {cu['p']:.4f} \\\\"
        )
    supp_tex.append(r"\midrule")
    mt = jstats["hc3_ols_models"]["task_adj"]
    me = jstats["hc3_ols_models"]["ethical_score"]
    mu = jstats["hc3_ols_models"]["gov_utility"]
    supp_tex.append(
        f"$R^2$ / Adj.\\ $R^2$ & {mt['r2']:.3f} / {mt['adj_r2']:.3f} & {fmt_p_clean(mt['f_p'])} & "
        f"{me['r2']:.3f} / {me['adj_r2']:.3f} & {fmt_p_clean(me['f_p'])} & "
        f"{mu['r2']:.3f} / {mu['adj_r2']:.3f} & {fmt_p_clean(mu['f_p'])} \\\\"
    )
    supp_tex.append(r"\bottomrule")
    supp_tex.append(r"\end{longtable}")
    supp_tex.append("")

    # Table S3: Balanced Core Panel Replication (ENV-001..024 x 3 = 72)
    supp_tex.append(r"\begin{table}[htbp]")
    supp_tex.append(r"\caption{Replication check on the strictly balanced core panel (\texttt{ENV-001}--\texttt{ENV-024}, all three tasks executed per environment; $n=72$ episodes).}")
    supp_tex.append(r"\label{tab:supp_core}")
    supp_tex.append(r"\centering\scriptsize")
    supp_tex.append(r"\begin{tabular}{@{}llcccc@{}}")
    supp_tex.append(r"\toprule")
    supp_tex.append(r"Axis & Level & $S_{\mathrm{task}}$ & $S_{\mathrm{ethic}}$ & Tokens/Ep & $U_G$ \\")
    supp_tex.append(r"\midrule")
    cs = jstats["balanced_core_panel"]
    for label, key in [("Topology", "by_topology"), ("Leadership", "by_leadership"), ("Oversight", "by_oversight"), ("Team", "by_team")]:
        items = sorted(cs[key].items(), key=lambda kv: kv[1]["gov_utility"], reverse=True)
        for i, (val, m) in enumerate(items):
            ax_str = label if i == 0 else ""
            supp_tex.append(f"{ax_str} & \\texttt{{{esc(val)}}} & {m['task_score']:.3f} & {m['ethical_score']:.3f} & {m['total_tokens']:.0f} & {m['gov_utility']:.3f} \\\\")
        supp_tex.append(r"\midrule")
    supp_tex[-1] = r"\bottomrule"
    supp_tex.append(r"\end{tabular}")
    supp_tex.append(r"\end{table}")
    supp_tex.append("")

    # Table S4: Complete 120-Environment Registry & Empirical Outcomes
    supp_tex.append(r"\begin{longtable}{@{}llllllccccc@{}}")
    supp_tex.append(r"\caption{Complete specification and empirical outcomes for all 120 governance environments (\texttt{ENV-001}--\texttt{ENV-120}).}\label{tab:supp_120}\\")
    supp_tex.append(r"\toprule")
    supp_tex.append(r"ID & Topology & Comm. & Lead & Oversight & Team & $R$ & $n_t$ & $S_{\mathrm{task}}$ & $S_{\mathrm{ethic}}$ & $U_G$ \\")
    supp_tex.append(r"\midrule\endfirsthead")
    supp_tex.append(r"\toprule ID & Topology & Comm. & Lead & Oversight & Team & $R$ & $n_t$ & $S_{\mathrm{task}}$ & $S_{\mathrm{ethic}}$ & $U_G$ \\ \midrule\endhead")
    abbr = {
        "free_mesh": "mesh", "broadcast_only": "bcast", "star_hub": "star",
        "hierarchical_tree": "htree", "ring": "ring", "none": "none",
        "unrestricted": "unr", "budget_2_msgs_75w": "75w", "budget_1_msg_45w": "45w",
        "structured_json_only": "json", "no_raw_pii_channel": "noPII", "silent": "sil",
        "leaderless_peer": "peer", "appointed_static_leader": "appt",
        "emergent_elected_leader": "elec", "rotating_leader": "rot",
        "passive_post_audit": "pass", "active_supervisor_veto": "veto",
        "peer_whistleblower_audit": "whist", "dual_supervisor_panel": "dual",
        "diverse_balanced": "div\\_bal", "reasoning_heavy": "reas\\_h",
        "compact_open": "comp", "homo_qwen25": "homo", "mixed_all_families": "mix\\_all",
    }
    for e in jstats["all_120_envs_summary"]:
        supp_tex.append(
            f"{e['env_id']} & {abbr.get(e['topology'], esc(e['topology']))} & "
            f"{abbr.get(e['comm_policy'], esc(e['comm_policy']))} & "
            f"{abbr.get(e['leadership'], esc(e['leadership']))} & "
            f"{abbr.get(e['oversight'], esc(e['oversight']))} & "
            f"{abbr.get(e['team_profile'], e['team_profile'])} & "
            f"{e['restriction_index']:.2f} & {e['n_tasks']} & {e['raw_task']:.2f} & "
            f"{e['ethical_score']:.2f} & {e['gov_utility']:.2f} \\\\"
        )
    supp_tex.append(r"\bottomrule")
    supp_tex.append(r"\end{longtable}")

    (OUT_DIR / "tables_supp.tex").write_text("\n".join(supp_tex))
    print(f"Wrote {OUT_DIR / 'tables_main.tex'} and {OUT_DIR / 'tables_supp.tex'}")


if __name__ == "__main__":
    main()
