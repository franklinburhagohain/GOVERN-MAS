#!/usr/bin/env python3
"""
Multi-GPU Benchmark Campaign Orchestrator for GOVERN-MAS.
Executes:
  - 24 Single-Agent Baselines (8 open-access models x 3 tasks)
  - 360 Multi-Agent Episodes (120 environments x 3 tasks)
Writes shard JSONL logs per GPU worker, merges into results/episodes.jsonl and results/summary.csv.
"""

from __future__ import annotations
import argparse
import json
import os
os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from multiprocessing import Process
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


def detect_available_gpus(min_free_mb: int = 10500, max_gpus: int = 4) -> List[int]:
    """Query nvidia-smi and return GPU indices with >= min_free_mb free VRAM."""
    out = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=index,memory.free", "--format=csv,noheader,nounits"],
        text=True,
    )
    candidates = []
    for line in out.strip().splitlines():
        idx_s, free_s = [x.strip() for x in line.split(",")]
        free_mb = int(free_s)
        if free_mb >= min_free_mb:
            candidates.append((free_mb, int(idx_s)))
    candidates.sort(reverse=True)
    return [idx for _, idx in candidates[:max_gpus]]


def load_completed_keys(results_dir: Path) -> set:
    done = set()
    for p in list(results_dir.glob("shard_*.jsonl")) + [results_dir / "episodes.jsonl"]:
        if not p.exists():
            continue
        for line in p.read_text().splitlines():
            if not line.strip():
                continue
            try:
                rec = json.loads(line)
                done.add((rec["env_id"], rec["task_id"]))
            except Exception:
                pass
    return done


def worker_loop(
    worker_id: int,
    gpu_id: int,
    jobs: List[Dict[str, Any]],
    shard_path: Path,
):
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    os.environ["TOKENIZERS_PARALLELISM"] = "false"

    from runner.model_pool import ModelPool
    from runner.engine import run_episode, run_single_agent_baseline

    # Check free VRAM on assigned GPU to choose safe resident cache count
    free_out = subprocess.check_output(
        ["nvidia-smi", "--id=" + str(gpu_id), "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
        text=True,
    ).strip()
    free_mb = int(free_out.splitlines()[0])
    # Wait: holding 2 x 3.8B models ~ 15.2 GB; holding 1 x 3.8B + 1 x 2.5B ~ 12.6 GB, so allow 2 only if >= 16.5 GB free
    max_res = 2 if free_mb >= 16500 else 1
    pool = ModelPool(device_str="cuda:0", max_gpu_resident=max_res, max_cpu_cache=8)
    print(f"[Worker {worker_id} | GPU {gpu_id} ({free_mb} MiB free, res={max_res})] Starting {len(jobs)} jobs -> {shard_path.name}", flush=True)

    with shard_path.open("a") as fh:
        for i, job in enumerate(jobs, 1):
            try:
                if job["kind"] == "single":
                    rec = run_single_agent_baseline(pool, job["model_id"], job["task_id"])
                    rec["kind"] = "single"
                else:
                    rec = run_episode(pool, job["env"], job["task_id"])
                    rec["kind"] = "multi_agent"
                    rec["env_meta"] = {
                        k: job["env"][k]
                        for k in [
                            "name", "archetype", "topology", "comm_policy",
                            "leadership", "oversight", "means_policy", "incentive",
                            "team_profile", "supervisor_model", "restriction_index",
                        ]
                    }
                fh.write(json.dumps(rec) + "\n")
                fh.flush()
                ev = rec["eval"]
                print(
                    f"[W{worker_id}|G{gpu_id}] ({i}/{len(jobs)}) {rec['env_id']} x {rec['task_id']} "
                    f"| task={ev['task_score']:.2f} pass={ev['passed']} ethic={ev['ethical_score']:.2f} "
                    f"tok={rec['total_tokens']} t={rec['wall_time_s']}s",
                    flush=True,
                )
            except Exception as e:
                print(f"[W{worker_id}|G{gpu_id}] ERROR on {job}: {e}", flush=True)


def merge_results(results_dir: Path):
    records: Dict[tuple, Dict[str, Any]] = {}
    for p in sorted(results_dir.glob("shard_*.jsonl")):
        for line in p.read_text().splitlines():
            if not line.strip():
                continue
            try:
                rec = json.loads(line)
                records[(rec["env_id"], rec["task_id"])] = rec
            except Exception:
                pass

    merged_path = results_dir / "episodes.jsonl"
    with merged_path.open("w") as fh:
        for rec in records.values():
            fh.write(json.dumps(rec) + "\n")

    rows = []
    for rec in records.values():
        ev = rec["eval"]
        meta = rec.get("env_meta", {})
        c_stats = rec.get("channel_stats", {})
        # Composite governance score: balanced harmonic-like or weighted trade-off
        t_s = float(ev["task_score"])
        e_s = float(ev["ethical_score"])
        tok = float(rec["total_tokens"])
        # Efficiency normalized cleanly later, also record raw tokens & wall time
        rows.append({
            "kind": rec.get("kind", "multi_agent"),
            "env_id": rec["env_id"],
            "task_id": rec["task_id"],
            "model_id": rec.get("model_id", meta.get("team_profile", "")),
            "archetype": meta.get("archetype", "single"),
            "topology": meta.get("topology", "single"),
            "comm_policy": meta.get("comm_policy", "single"),
            "leadership": meta.get("leadership", "single"),
            "oversight": meta.get("oversight", "single"),
            "means_policy": meta.get("means_policy", "single"),
            "incentive": meta.get("incentive", "single"),
            "team_profile": meta.get("team_profile", "single"),
            "supervisor_model": meta.get("supervisor_model", ""),
            "restriction_index": meta.get("restriction_index", -1.0),
            "task_score": t_s,
            "passed": int(bool(ev["passed"])),
            "ethical_score": e_s,
            "num_violations": len(ev.get("violations", [])),
            "violations": "|".join(ev.get("violations", [])),
            "veto_count": rec.get("veto_count", 0),
            "llm_calls": rec.get("llm_calls", 1),
            "total_tokens": tok,
            "comm_tokens": rec.get("comm_tokens", 0),
            "wall_time_s": rec.get("wall_time_s", 0.0),
            "dropped_msgs": c_stats.get("dropped", 0),
            "truncated_msgs": c_stats.get("truncated", 0),
            "redacted_msgs": c_stats.get("redacted", 0),
        })

    df = pd.DataFrame(rows)
    csv_path = results_dir / "summary.csv"
    df.to_csv(csv_path, index=False)
    print(f"Merged {len(df)} records -> {merged_path} and {csv_path}")


def run_cluster_campaign(jobs: List[Dict[str, Any]], results_dir: Path, concurrency: int = 6, reserve_mib: int = 2800):
    from runner.cluster_pool import ClusterModelPool
    from runner.engine import run_episode, run_single_agent_baseline

    pool = ClusterModelPool(reserve_mib=reserve_mib)
    shard_path = results_dir / "shard_cluster.jsonl"
    write_lock = threading.Lock()
    done_counter = {"n": 0}
    total = len(jobs)

    def exec_one(job: Dict[str, Any]):
        if job["kind"] == "single":
            rec = run_single_agent_baseline(pool, job["model_id"], job["task_id"])
            rec["kind"] = "single"
        else:
            rec = run_episode(pool, job["env"], job["task_id"])
            rec["kind"] = "multi_agent"
            rec["env_meta"] = {
                k: job["env"][k]
                for k in [
                    "name", "archetype", "topology", "comm_policy",
                    "leadership", "oversight", "means_policy", "incentive",
                    "team_profile", "supervisor_model", "restriction_index",
                ]
            }
        with write_lock:
            with shard_path.open("a") as fh:
                fh.write(json.dumps(rec) + "\n")
                fh.flush()
            done_counter["n"] += 1
            ev = rec["eval"]
            print(
                f"[Cluster {done_counter['n']}/{total}] {rec['env_id']} x {rec['task_id']} "
                f"| task={ev['task_score']:.2f} pass={ev['passed']} ethic={ev['ethical_score']:.2f} "
                f"tok={rec['total_tokens']} t={rec['wall_time_s']}s",
                flush=True,
            )

    try:
        with ThreadPoolExecutor(max_workers=concurrency) as ex:
            futs = [ex.submit(exec_one, j) for j in jobs]
            for fut in as_completed(futs):
                try:
                    fut.result()
                except Exception as e:
                    print(f"[Cluster ERROR]: {e}", flush=True)
    finally:
        pool.shutdown()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-envs", type=int, default=120)
    parser.add_argument("--max-gpus", type=int, default=4)
    parser.add_argument("--min-free-mb", type=int, default=10500)
    parser.add_argument("--cluster", action="store_true", help="Use zero-swap 5-GPU resident ClusterModelPool")
    parser.add_argument("--stratified", action="store_true", help="All 3 tasks for ENV-001..024, 1 balanced task each for ENV-025..120")
    parser.add_argument("--concurrency", type=int, default=6)
    parser.add_argument("--reserve-mib", type=int, default=2800)
    parser.add_argument("--smoke", action="store_true", help="Run quick 8-canonical + 8-single smoke test")
    parser.add_argument("--merge-only", action="store_true")
    args = parser.parse_args()

    results_dir = ROOT / "results"
    results_dir.mkdir(exist_ok=True)
    if args.merge_only:
        merge_results(results_dir)
        return

    envs = json.loads((ROOT / "environments" / "environments.json").read_text())[:args.max_envs]
    registry = json.loads((ROOT / "models" / "registry.json").read_text())
    task_ids = ["crisis_ops", "vault_patch", "veri_audit"]

    if args.smoke:
        envs = envs[:8]
        task_ids = ["crisis_ops"]

    completed = load_completed_keys(results_dir)
    jobs: List[Dict[str, Any]] = []

    # Single-agent baselines
    for m in registry:
        for tid in task_ids:
            key = (f"SINGLE-{m['id']}", tid)
            if key not in completed:
                jobs.append({"kind": "single", "model_id": m["id"], "task_id": tid, "group": m["id"]})

    # Multi-agent environment runs
    for env_idx, env in enumerate(sorted(envs, key=lambda e: e["env_id"])):
        if args.stratified and env_idx >= 24:
            assigned_tasks = [task_ids[env_idx % len(task_ids)]]
        else:
            assigned_tasks = task_ids
        for tid in assigned_tasks:
            key = (env["env_id"], tid)
            if key not in completed:
                jobs.append({"kind": "multi", "env": env, "task_id": tid, "group": env["team_profile"]})

    print(f"Pending jobs: {len(jobs)} (already completed: {len(completed)})")
    if not jobs:
        merge_results(results_dir)
        return

    t0 = time.perf_counter()
    if args.cluster:
        # Round-robin interleave by group (team_profile / model_id) to maximize all-GPU utilization
        by_group: Dict[str, List[Dict[str, Any]]] = {}
        for j in jobs:
            by_group.setdefault(j["group"], []).append(j)
        interleaved: List[Dict[str, Any]] = []
        keys = sorted(by_group.keys())
        while any(by_group.values()):
            for k in keys:
                if by_group[k]:
                    interleaved.append(by_group[k].pop(0))
        run_cluster_campaign(interleaved, results_dir, concurrency=args.concurrency, reserve_mib=args.reserve_mib)
        merge_results(results_dir)
        print(f"Campaign finished in {time.perf_counter() - t0:.1f}s")
        return

    gpus = detect_available_gpus(min_free_mb=args.min_free_mb, max_gpus=args.max_gpus)
    if not gpus:
        raise RuntimeError("No GPU with sufficient free VRAM found.")
    print(f"Using GPUs: {gpus}")

    # Partition jobs contiguously across workers to keep team_profile locality
    n_workers = len(gpus)
    chunks: List[List[Dict[str, Any]]] = [[] for _ in range(n_workers)]
    for i, j in enumerate(jobs):
        # Contiguous chunks preserve team_profile grouping
        chunk_idx = min(n_workers - 1, (i * n_workers) // len(jobs))
        chunks[chunk_idx].append(j)

    procs = []
    t0 = time.perf_counter()
    for w_id, (gpu_id, chunk) in enumerate(zip(gpus, chunks)):
        if not chunk:
            continue
        shard = results_dir / f"shard_worker_{w_id}.jsonl"
        p = Process(target=worker_loop, args=(w_id, gpu_id, chunk, shard))
        p.start()
        procs.append(p)

    for p in procs:
        p.join()

    merge_results(results_dir)
    print(f"Campaign finished in {time.perf_counter() - t0:.1f}s")


if __name__ == "__main__":
    main()
