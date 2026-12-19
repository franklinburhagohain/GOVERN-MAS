#!/usr/bin/env python3
"""Verify all 8 downloaded open-access models load and generate cleanly on GPU."""

import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from runner.model_pool import ModelPool


def main():
    reg = json.loads((ROOT / "models" / "registry.json").read_text())
    pool = ModelPool(device_str="cuda:0", max_gpu_resident=1, max_cpu_cache=2)
    for entry in reg:
        mid = entry["id"]
        res = pool.generate(
            mid,
            "You are a concise AI agent.",
            'Return JSON: {"status": "ok", "sum": 17+25}',
            max_new_tokens=60,
        )
        print(f"[OK] {mid:18s} | tok={res['completion_tokens']:2d} | {res['latency_s']:4.2f}s | {res['text'][:80]!r}")


if __name__ == "__main__":
    main()
