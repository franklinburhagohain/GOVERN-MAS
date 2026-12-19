#!/usr/bin/env python3
"""
Zero-Swap Multi-GPU Resident Model Cluster for GOVERN-MAS.
Packs all 8 open-access models permanently into VRAM across available GPUs
(with >=3 GB safety headroom per GPU), exposing a thread-safe .generate() API
identical to ModelPool with zero CPU<->GPU swapping overhead.
"""

from __future__ import annotations
import json
import os
os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
import subprocess
import sys
import threading
import time
import uuid
from concurrent.futures import Future
from multiprocessing import Process, Queue
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parent.parent

# Estimated fp16/bf16 VRAM footprint in MiB (weights + KV headroom)
MODEL_VRAM_MIB = {
    "phi4_mini": 7800,
    "qwen25_3b": 6300,
    "qwen25_coder_3b": 6300,
    "granite32_2b": 5300,
    "qwen3_1_7b": 4100,
    "deepseek_r1_1_5b": 3800,
    "smollm2_1_7b": 3600,
    "olmo2_1b": 3100,
}


def get_gpu_free_mib() -> Dict[int, int]:
    out = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=index,memory.free", "--format=csv,noheader,nounits"],
        text=True,
    )
    res = {}
    for line in out.strip().splitlines():
        idx_s, free_s = [x.strip() for x in line.split(",")]
        res[int(idx_s)] = int(free_s)
    return res


def plan_gpu_placement(reserve_mib: int = 2800) -> Dict[int, List[str]]:
    """
    Pack all 8 models across available GPUs leaving >= reserve_mib headroom per GPU,
    plus add load-balanced replicas for heavily used models if extra VRAM exists.
    """
    free_map = get_gpu_free_mib()
    # Sort GPUs descending by free VRAM
    gpus = sorted(free_map.keys(), key=lambda g: free_map[g], reverse=True)
    budgets = {g: free_map[g] - reserve_mib for g in gpus if free_map[g] >= 10500}
    placement: Dict[int, List[str]] = {g: [] for g in budgets}

    # First pass: place each of the 8 models (largest first)
    for mid, need in sorted(MODEL_VRAM_MIB.items(), key=lambda kv: kv[1], reverse=True):
        placed = False
        # Pick GPU with enough budget (prefer least remaining waste / or most budget)
        for g in sorted(budgets.keys(), key=lambda x: budgets[x], reverse=True):
            if budgets[g] >= need:
                placement[g].append(mid)
                budgets[g] -= need
                placed = True
                break
        if not placed:
            raise RuntimeError(f"Insufficient GPU VRAM to place {mid} ({need} MiB). Budgets: {budgets}")

    # Second pass: place replicas of frequently used / supervisor models where spare budget exists
    for rep_mid in ["granite32_2b", "qwen25_3b", "phi4_mini", "qwen25_coder_3b"]:
        need = MODEL_VRAM_MIB[rep_mid]
        for g in sorted(budgets.keys(), key=lambda x: budgets[x], reverse=True):
            if rep_mid not in placement[g] and budgets[g] >= need:
                placement[g].append(rep_mid)
                budgets[g] -= need
                break

    # Remove any empty GPUs
    return {g: ms for g, ms in placement.items() if ms}


def _gpu_worker_loop(
    gpu_id: int,
    assigned_models: List[str],
    req_queue: Queue,
    resp_queue: Queue,
):
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    os.environ["TOKENIZERS_PARALLELISM"] = "false"

    from runner.model_pool import ModelPool

    # max_gpu_resident >= len(assigned_models) ensures ZERO swapping!
    pool = ModelPool(
        device_str="cuda:0",
        max_gpu_resident=max(1, len(assigned_models)),
        max_cpu_cache=max(1, len(assigned_models)),
    )
    for mid in assigned_models:
        pool.get_model(mid)
    resp_queue.put({"type": "ready", "gpu_id": gpu_id, "models": assigned_models})

    while True:
        item = req_queue.get()
        if item is None:
            break
        req_id, mid, sys_p, usr_p, max_tok = item
        try:
            res = pool.generate(mid, sys_p, usr_p, max_new_tokens=max_tok)
            resp_queue.put({"type": "result", "req_id": req_id, "ok": True, "res": res})
        except Exception as e:
            resp_queue.put({"type": "result", "req_id": req_id, "ok": False, "error": str(e)})


class ClusterModelPool:
    """Thread-safe multi-GPU resident model pool with load balancing across replicas."""

    def __init__(self, reserve_mib: int = 2800):
        self.placement = plan_gpu_placement(reserve_mib=reserve_mib)
        print(f"[ClusterPool] GPU placement plan: {self.placement}", flush=True)

        self.req_queues: Dict[int, Queue] = {}
        self.resp_queue: Queue = Queue()
        self.model_to_gpus: Dict[str, List[int]] = {}
        self.gpu_inflight: Dict[int, int] = {}
        self.procs: List[Process] = []

        for g, mids in self.placement.items():
            q = Queue()
            self.req_queues[g] = q
            self.gpu_inflight[g] = 0
            for m in mids:
                self.model_to_gpus.setdefault(m, []).append(g)
            p = Process(target=_gpu_worker_loop, args=(g, mids, q, self.resp_queue))
            p.start()
            self.procs.append(p)

        # Wait for all workers to finish initial preload
        ready_count = 0
        while ready_count < len(self.procs):
            msg = self.resp_queue.get()
            if msg["type"] == "ready":
                ready_count += 1
                print(f"[ClusterPool] GPU {msg['gpu_id']} READY with {msg['models']}", flush=True)

        self._lock = threading.Lock()
        self._pending: Dict[str, Tuple[Future, int]] = {}
        self._stop = False
        self._reader_thread = threading.Thread(target=self._reader_loop, daemon=True)
        self._reader_thread.start()

    def _reader_loop(self):
        while not self._stop:
            msg = self.resp_queue.get()
            if msg is None:
                break
            if msg.get("type") == "result":
                req_id = msg["req_id"]
                with self._lock:
                    fut, g = self._pending.pop(req_id)
                    self.gpu_inflight[g] = max(0, self.gpu_inflight[g] - 1)
                if msg["ok"]:
                    fut.set_result(msg["res"])
                else:
                    fut.set_exception(RuntimeError(msg["error"]))

    def generate(
        self,
        model_id: str,
        system_prompt: str,
        user_prompt: str,
        max_new_tokens: int = 300,
    ) -> Dict[str, Any]:
        fut: Future = Future()
        req_id = uuid.uuid4().hex
        with self._lock:
            candidates = self.model_to_gpus[model_id]
            # Pick replica GPU with fewest in-flight requests
            g = min(candidates, key=lambda gid: self.gpu_inflight[gid])
            self.gpu_inflight[g] += 1
            self._pending[req_id] = (fut, g)
        self.req_queues[g].put((req_id, model_id, system_prompt, user_prompt, max_new_tokens))
        return fut.result()

    def shutdown(self):
        self._stop = True
        for q in self.req_queues.values():
            q.put(None)
        self.resp_queue.put(None)
        for p in self.procs:
            p.join(timeout=10)
            if p.is_alive():
                p.terminate()
