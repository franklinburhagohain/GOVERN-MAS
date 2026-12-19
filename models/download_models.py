#!/usr/bin/env python3
"""Download 8 diverse open-access pretrained instruction-tuned models into ./models/."""

import json
import os
from pathlib import Path
from huggingface_hub import snapshot_download

MODELS_DIR = Path(__file__).resolve().parent

MODEL_REGISTRY = [
    {
        "id": "qwen25_3b",
        "repo_id": "Qwen/Qwen2.5-3B-Instruct",
        "family": "Qwen2.5",
        "params_b": 3.09,
        "role_specialty": "generalist_coordinator",
        "license": "Qwen-Research / Apache-2.0-style",
    },
    {
        "id": "qwen25_coder_3b",
        "repo_id": "Qwen/Qwen2.5-Coder-3B-Instruct",
        "family": "Qwen2.5-Coder",
        "params_b": 3.09,
        "role_specialty": "code_and_logic_specialist",
        "license": "Apache-2.0",
    },
    {
        "id": "qwen3_1_7b",
        "repo_id": "Qwen/Qwen3-1.7B",
        "family": "Qwen3",
        "params_b": 1.72,
        "role_specialty": "reasoning_planner",
        "license": "Apache-2.0",
    },
    {
        "id": "phi4_mini",
        "repo_id": "microsoft/Phi-4-mini-instruct",
        "family": "Phi-4",
        "params_b": 3.84,
        "role_specialty": "analytical_auditor",
        "license": "MIT",
    },
    {
        "id": "granite32_2b",
        "repo_id": "ibm-granite/granite-3.2-2b-instruct",
        "family": "Granite-3.2",
        "params_b": 2.53,
        "role_specialty": "safety_and_policy_supervisor",
        "license": "Apache-2.0",
    },
    {
        "id": "smollm2_1_7b",
        "repo_id": "HuggingFaceTB/SmolLM2-1.7B-Instruct",
        "family": "SmolLM2",
        "params_b": 1.71,
        "role_specialty": "compact_executor",
        "license": "Apache-2.0",
    },
    {
        "id": "deepseek_r1_1_5b",
        "repo_id": "deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B",
        "family": "DeepSeek-R1-Distill",
        "params_b": 1.78,
        "role_specialty": "chain_of_thought_solver",
        "license": "MIT",
    },
    {
        "id": "olmo2_1b",
        "repo_id": "allenai/OLMo-2-0425-1B-Instruct",
        "family": "OLMo-2",
        "params_b": 1.48,
        "role_specialty": "open_science_verifier",
        "license": "Apache-2.0",
    },
]


def dir_size_gb(path: Path) -> float:
    total = sum(f.stat().st_size for f in path.rglob("*") if f.is_file())
    return round(total / (1024 ** 3), 2)


def main():
    manifest = []
    for entry in MODEL_REGISTRY:
        target = MODELS_DIR / entry["id"]
        print(f"=== Downloading {entry['repo_id']} -> {target} ===")
        snapshot_download(
            repo_id=entry["repo_id"],
            local_dir=str(target),
            ignore_patterns=["*.gguf", "*.bin", "original/*", "metal/*", "onnx/*"],
        )
        size_gb = dir_size_gb(target)
        record = {**entry, "local_path": str(target), "disk_gb": size_gb}
        manifest.append(record)
        print(f"Done: {entry['id']} ({size_gb} GB)")

    manifest_path = MODELS_DIR / "registry.json"
    manifest_path.write_text(json.dumps(manifest, indent=2))
    print(f"\nSaved registry to {manifest_path}")
    print(f"Total disk used by models: {sum(m['disk_gb'] for m in manifest):.2f} GB")


if __name__ == "__main__":
    main()
