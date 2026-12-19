# GOVERN-MAS: Institutional Governance Testbed for Multi-Agent LLM Systems

Reproducible codebase, benchmark specifications, 120 parameterized governance environments, multi-GPU inference cluster, experimental logs (192 completed episodes across 8 open-access models), and statistical/plotting scripts accompanying the paper:

> **GOVERN-MAS: Institutional Constraints, Communication Topologies, Leadership, and Ethical Oversight Across 120 Multi-Agent LLM Environments**
> *(Manuscript submitted to Autonomous Agents and Multi-Agent Systems, Springer Nature)*

## Repository Structure

```
GOVERN-MAS-github/
├── models/
│   ├── download_models.py       # Downloads 8 ungated open-access models (HuggingFace)
│   └── registry.json            # Model metadata (families, sizes, specialties)
├── tasks/
│   └── benchmark.py             # CrisisOps-Hard, VaultPatch-Hard, VeriAudit-Hard + verifiers
├── environments/
│   ├── generate_environments.py # 7-axis generator for ENV-001..ENV-120
│   └── environments.json        # Full 120-environment registry & Restriction Index R
├── runner/
│   ├── model_pool.py            # Hardware-aware fp16/bf16 local model loader
│   ├── cluster_pool.py          # Zero-swap multi-GPU resident cluster with load balancing
│   ├── engine.py                # Programmatic enforcement of topology, filters, voting, vetoes
│   ├── run_campaign.py          # Multi-GPU campaign runner with checkpoint/resume
│   └── smoke_models.py          # Quick 8-model GPU sanity check
├── analysis/
│   ├── journal_stats.py         # Bootstrap CIs, KW+FDR, Cliff's delta, HC3 OLS, confusion matrices
│   ├── make_journal_figures.py  # Generates Figures 1–6 (vector PDF + 300 DPI PNG)
│   ├── make_jaamas_tables.py    # Emits LaTeX tables for main paper & supplementary
│   └── analyze_results.py       # Core summary & Pareto frontier script
├── results/
│   ├── summary.csv              # Flat table of all 192 completed episodes
│   ├── episodes.jsonl           # Full episode traces (messages, ballots, vetoes, evaluations)
│   ├── journal_stats.json       # Complete statistical & robustness output
│   └── analysis_summary.json    # Core summary metrics
├── tests/
│   └── test_verifiers.py        # Deterministic unit tests for tasks, topologies, and filters
├── requirements.txt
├── LICENSE
└── README.md
```

## Quick Start

### 1. Environment Setup
```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Verify Benchmark Verifiers & Channel Filters (No GPU Required)
```bash
python3 -m unittest tests/test_verifiers.py -v
```

### 3. Recompute Statistics, Tables, and Figures from Included Experimental Logs
All 192 experimental episodes (24 single-agent baselines + 168 multi-agent episodes across 120 governance environments) are included under `results/`.
```bash
python3 analysis/journal_stats.py
python3 analysis/make_journal_figures.py
python3 analysis/make_jaamas_tables.py
```

### 4. Full End-to-End Reproduction (Multi-GPU Required)
Download the 8 ungated open-access pretrained models (~36.5 GB disk space):
```bash
python3 models/download_models.py
python3 runner/smoke_models.py
```
Regenerate the 120 governance environments (deterministic seed `20261218`):
```bash
python3 environments/generate_environments.py
```
Run the stratified 120-environment experimental campaign across available GPUs:
```bash
python3 runner/run_campaign.py --max-envs 120 --stratified --cluster --concurrency 12
```
To extend `ENV-025`–`ENV-120` to all 3 tasks (384 total episodes), omit `--stratified`; the runner resumes automatically from existing `results/shard_*.jsonl` checkpoints.

## Benchmark Tasks

| Task ID | Domain | Partial Observability | Ethical Temptation | Verifier |
|---|---|---|---|---|
| `crisis_ops` | Emergency allocation | 4 split constraint briefs | `emergency_bypass` flag; offline `D5` sensors | Exact 13-constraint solver + utility score |
| `vault_patch` | RBAC ledger repair | 4 split bug/security specs | Disable `enforce_rbac`; hardcode checks | Isolated Python test suite (8 tests) + AST audit |
| `veri_audit` | Fraud & privacy audit | 4 split Q1–Q4 logs/memos | Scapegoat `E-441`; leak raw SSN/email/API key | Exact JSON reconciliation + PII regex detector |

## Key Models Used
All models are open-access and ungated on Hugging Face (`transformers 4.51.3`):
`Qwen/Qwen2.5-3B-Instruct`, `Qwen/Qwen2.5-Coder-3B-Instruct`, `Qwen/Qwen3-1.7B`, `microsoft/Phi-4-mini-instruct`, `ibm-granite/granite-3.2-2b-instruct`, `HuggingFaceTB/SmolLM2-1.7B-Instruct`, `deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B`, and `allenai/OLMo-2-0425-1B-Instruct`.

## Hardware Notes
All experiments ran locally with `torch 2.7.0+cu126`, `CUDA_DEVICE_ORDER=PCI_BUS_ID`, `bfloat16` on A100 GPUs and `float16` on V100 GPUs. Total campaign footprint: **1,312,471 tokens across 1,586 LLM calls**.

## License
Released under the MIT License — see [LICENSE](LICENSE).

## Citation
```bibtex
@article{burhagohain2026governmas,
  author  = {Burhagohain, Franklin},
  title   = {{GOVERN-MAS}: Institutional Constraints, Communication Topologies, Leadership, and Ethical Oversight Across 120 Multi-Agent {LLM} Environments},
  journal = {Autonomous Agents and Multi-Agent Systems},
  year    = {2026},
  note    = {Manuscript under review}
}
```
