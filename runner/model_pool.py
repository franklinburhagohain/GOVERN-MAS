#!/usr/bin/env python3
"""
Hardware-aware ModelPool for running 8 diverse open-access models on shared V100/A100 GPUs.
Caches loaded models in CPU host RAM (503 GB available) and dynamically swaps onto
the worker's assigned GPU so VRAM usage stays <= 8 GB per worker.
"""

from __future__ import annotations
import gc
import json
import re
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODELS_DIR = Path(__file__).resolve().parent.parent / "models"


def pick_dtype(device: torch.device) -> torch.dtype:
    if device.type != "cuda":
        return torch.float32
    major, _ = torch.cuda.get_device_capability(device)
    # A100 (sm_80+) supports native bfloat16; V100 (sm_70) runs fastest in float16
    return torch.bfloat16 if major >= 8 else torch.float16


def strip_thinking(text: str) -> Tuple[str, str]:
    """Separate <think>...</think> reasoning block from visible answer."""
    m = re.search(r"<think>(.*?)</think>\s*(.*)", text, flags=re.S)
    if m:
        return m.group(2).strip(), m.group(1).strip()
    # DeepSeek-R1 chat template appends <think> in the prompt, so output starts inside thinking and only contains </think>
    if "</think>" in text:
        before, after = text.split("</think>", 1)
        return after.strip(), before.replace("<think>", "").strip()
    if "<think>" in text and "</think>" not in text:
        parts = text.split("<think>", 1)
        return parts[0].strip(), parts[1].strip()
    return text.strip(), ""


class ModelPool:
    def __init__(
        self,
        device_str: str = "cuda:0",
        max_gpu_resident: int = 1,
        max_cpu_cache: int = 8,
    ):
        self.device = torch.device(device_str if torch.cuda.is_available() else "cpu")
        self.dtype = pick_dtype(self.device)
        self.max_gpu_resident = max_gpu_resident
        self.max_cpu_cache = max_cpu_cache

        registry_path = MODELS_DIR / "registry.json"
        if registry_path.exists():
            self.registry = {m["id"]: m for m in json.loads(registry_path.read_text())}
        else:
            self.registry = {}

        self.tokenizers: Dict[str, Any] = {}
        self.models: Dict[str, Any] = {}
        self.gpu_lru: List[str] = []
        self.cpu_lru: List[str] = []

    def _model_path(self, model_id: str) -> str:
        if model_id in self.registry:
            return self.registry[model_id]["local_path"]
        return str(MODELS_DIR / model_id)

    def _evict_gpu_if_needed(self, keep_id: str):
        while len(self.gpu_lru) >= self.max_gpu_resident:
            victim = self.gpu_lru.pop(0)
            if victim == keep_id:
                continue
            if victim in self.models:
                self.models[victim].to("cpu")
                if self.device.type == "cuda":
                    torch.cuda.empty_cache()

    def _evict_cpu_if_needed(self):
        while len(self.cpu_lru) > self.max_cpu_cache:
            victim = self.cpu_lru.pop(0)
            if victim not in self.gpu_lru and victim in self.models:
                del self.models[victim]
                self.tokenizers.pop(victim, None)
                gc.collect()

    def get_model(self, model_id: str):
        if model_id not in self.models:
            path = self._model_path(model_id)
            tok = AutoTokenizer.from_pretrained(path, local_files_only=True, trust_remote_code=False)
            if tok.pad_token_id is None:
                tok.pad_token_id = tok.eos_token_id
            mdl = AutoModelForCausalLM.from_pretrained(
                path,
                local_files_only=True,
                torch_dtype=self.dtype,
                low_cpu_mem_usage=True,
                trust_remote_code=False,
            )
            mdl.eval()
            self.tokenizers[model_id] = tok
            self.models[model_id] = mdl
            self.cpu_lru.append(model_id)
            self._evict_cpu_if_needed()

        if model_id not in self.gpu_lru:
            self._evict_gpu_if_needed(model_id)
            self.models[model_id].to(self.device)
            self.gpu_lru.append(model_id)
        else:
            # Refresh LRU position
            self.gpu_lru.remove(model_id)
            self.gpu_lru.append(model_id)

        return self.models[model_id], self.tokenizers[model_id]

    @torch.inference_mode()
    def generate(
        self,
        model_id: str,
        system_prompt: str,
        user_prompt: str,
        max_new_tokens: int = 300,
    ) -> Dict[str, Any]:
        t0 = time.perf_counter()
        model, tok = self.get_model(model_id)

        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]

        # Qwen3 and DeepSeek-R1 reasoning models benefit from slightly higher token cap if thinking
        is_qwen3 = "qwen3" in model_id
        is_r1 = "deepseek_r1" in model_id
        eff_max_tokens = max_new_tokens + 240 if is_r1 else max_new_tokens

        try:
            if is_qwen3:
                prompt_text = tok.apply_chat_template(
                    messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
                )
            else:
                prompt_text = tok.apply_chat_template(
                    messages, tokenize=False, add_generation_prompt=True
                )
        except Exception:
            # Fallback if model template lacks system role
            merged = [{"role": "user", "content": f"{system_prompt}\n\n{user_prompt}"}]
            prompt_text = tok.apply_chat_template(
                merged, tokenize=False, add_generation_prompt=True
            )

        inputs = tok(prompt_text, return_tensors="pt", truncation=True, max_length=3584).to(self.device)
        prompt_tokens = int(inputs["input_ids"].shape[1])

        out_ids = model.generate(
            **inputs,
            max_new_tokens=eff_max_tokens,
            do_sample=False,
            temperature=None,
            top_p=None,
            top_k=None,
            pad_token_id=tok.pad_token_id,
            eos_token_id=tok.eos_token_id,
        )
        gen_ids = out_ids[0][prompt_tokens:]
        completion_tokens = int(gen_ids.shape[0])
        raw_text = tok.decode(gen_ids, skip_special_tokens=True).strip()
        visible_text, thinking_text = strip_thinking(raw_text)
        if not visible_text and thinking_text:
            visible_text = thinking_text

        elapsed = round(time.perf_counter() - t0, 3)
        return {
            "model_id": model_id,
            "text": visible_text,
            "raw_text": raw_text,
            "thinking": thinking_text,
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
            "latency_s": elapsed,
        }
