"""Model, tokenizer, parser và vLLM utilities cho benchmark Lớp A.

Module không có entry point và không biết golden context/reference. Mọi input
benchmark phải đi qua ``src/benchmark/infer_rag.py``.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

from huggingface_hub import HfApi, hf_hub_download, snapshot_download
from transformers import AutoTokenizer


BASE_MODEL_ID = "meta-llama/Llama-3.1-8B"
BASE_MODEL_REVISION = "d04e592bb4f6aa9cfee91e2e20afa771667e1d4b"
EXPECTED_LORA_RANK = 64
EXPECTED_LORA_ALPHA = 256
COT_ANSWER_TARGET_FORMAT = "cot_answer"
ANSWER_ONLY_TARGET_FORMAT = "answer_only"

SCENARIO_MARKERS = (
    ("RAFT_PMIX_P80_5DOCS_CoT_A", "S6-PMIX-P80-5DOCS", "s6_p80d5", COT_ANSWER_TARGET_FORMAT),
    ("RAFT_PMIX_P80_5DOCS_A", "S7-PMIX-P80-5DOCS-A", "s7_p80d5a", ANSWER_ONLY_TARGET_FORMAT),
    ("RAFT_P100_5DOCS_CoT_A", "S5-P100-5DOCS", "s5_p100d5", COT_ANSWER_TARGET_FORMAT),
    ("RAFT_PMIX_P40_3DOCS_CoT_A", "S4-PMIX-P40-3DOCS", "s4_p40d3", COT_ANSWER_TARGET_FORMAT),
    ("RAFT_PMIX_P60_3DOCS_CoT_A", "S3-PMIX-P60-3DOCS", "s3_p60d3", COT_ANSWER_TARGET_FORMAT),
    ("RAFT_PMIX_P80_3DOCS_CoT_A", "S2-PMIX-P80-3DOCS", "s2_p80d3", COT_ANSWER_TARGET_FORMAT),
    ("Q_G_D1_D2_CoT_A", "S1-P100-3DOCS", "s1_p100d3", COT_ANSWER_TARGET_FORMAT),
    ("Q_G_CoT_A", "L0-QG", "l0_qg", COT_ANSWER_TARGET_FORMAT),
    ("QA_CoT", "L0-QG", "l0_qg", COT_ANSWER_TARGET_FORMAT),
)

ANSWER_MARKER = re.compile(
    r"(?:Câu\s*trả\s*lời|##\s*Answer|Answer)\s*:", re.IGNORECASE
)
DOMAIN_MARKER = re.compile(r"(?:^|[-_])(LAW|MEDICAL|WIKI)(?:[-_]|$)")


@dataclass(frozen=True)
class ModelIdentity:
    model_id: str
    domain: str
    scenario_id: str
    scenario_slug: str
    checkpoint_role: str
    checkpoint_slug: str
    target_format: str
    uses_lora: bool


def parse_model_identity(model_id: str, expected_domain: str = "law") -> ModelIdentity:
    if not isinstance(model_id, str) or "/" not in model_id:
        raise ValueError("--model-id phải là Hugging Face repo dạng namespace/name.")
    if model_id == BASE_MODEL_ID:
        return ModelIdentity(
            model_id,
            expected_domain,
            "B0-BASE",
            "b0_base",
            "base-model",
            "base",
            COT_ANSWER_TARGET_FORMAT,
            False,
        )
    repo_name = model_id.rsplit("/", 1)[-1]
    domains = set(DOMAIN_MARKER.findall(repo_name))
    if len(domains) != 1:
        raise ValueError(f"Không xác định duy nhất domain từ model name: {model_id}")
    domain = next(iter(domains)).casefold()
    if domain != expected_domain:
        raise ValueError(
            f"Domain mismatch: chạy {expected_domain.upper()} nhưng model là {domain.upper()}."
        )
    scenario = next((item for item in SCENARIO_MARKERS if item[0] in repo_name), None)
    if scenario is None:
        raise ValueError("Model name không thuộc L0 hoặc S1–S7 registry.")
    _, scenario_id, scenario_slug, target_format = scenario
    if repo_name.endswith("-best-eval-loss"):
        checkpoint_role, checkpoint_slug = "best-eval-loss", "best"
    elif repo_name.endswith("-last-full-epoch"):
        checkpoint_role, checkpoint_slug = "last-full-epoch", "last"
    elif scenario_id == "L0-QG":
        checkpoint_role, checkpoint_slug = "legacy-final", "legacy"
    else:
        raise ValueError(
            "Scenario S1–S7 phải có hậu tố -best-eval-loss hoặc -last-full-epoch."
        )
    return ModelIdentity(
        model_id,
        domain,
        scenario_id,
        scenario_slug,
        checkpoint_role,
        checkpoint_slug,
        target_format,
        True,
    )


def resolve_and_validate_model(
    identity: ModelIdentity, requested_revision: str | None, token: str
) -> tuple[str, dict]:
    requested = BASE_MODEL_REVISION if not identity.uses_lora and requested_revision is None else requested_revision
    revision = HfApi(token=token).model_info(identity.model_id, revision=requested).sha
    if not re.fullmatch(r"[0-9a-f]{40}", revision or ""):
        raise ValueError("Không resolve được exact model commit SHA.")
    if not identity.uses_lora:
        if revision != BASE_MODEL_REVISION:
            raise ValueError(f"B0 phải dùng exact base revision {BASE_MODEL_REVISION}.")
        return revision, {}
    path = hf_hub_download(
        repo_id=identity.model_id,
        filename="adapter_config.json",
        revision=revision,
        token=token,
    )
    config = json.loads(Path(path).read_text(encoding="utf-8"))
    expected = {
        "base_model_name_or_path": BASE_MODEL_ID,
        "peft_type": "LORA",
        "task_type": "CAUSAL_LM",
        "r": EXPECTED_LORA_RANK,
        "lora_alpha": EXPECTED_LORA_ALPHA,
    }
    mismatch = {
        key: {"actual": config.get(key), "expected": value}
        for key, value in expected.items()
        if config.get(key) != value
    }
    if mismatch:
        raise ValueError(f"Adapter config không đúng contract: {mismatch}")
    return revision, config


def configure_inference_tokenizer(token: str):
    tokenizer = AutoTokenizer.from_pretrained(
        BASE_MODEL_ID,
        revision=BASE_MODEL_REVISION,
        token=token,
        use_fast=True,
    )
    tokenizer.padding_side = "left"
    if tokenizer.eos_token is None or tokenizer.eos_token_id is None:
        raise ValueError("Base tokenizer không có EOS token.")
    tokenizer.pad_token = tokenizer.eos_token
    if tokenizer.padding_side != "left":
        raise AssertionError("Inference tokenizer phải dùng left padding.")
    return tokenizer


def decoding_config(args, eos_token_id: int) -> dict:
    return {
        "temperature": 0.0,
        "top_p": 1.0,
        "top_k": -1,
        "n": 1,
        "max_tokens": args.max_tokens,
        "seed": args.seed,
        "stop_token_ids": [int(eos_token_id)],
        "skip_special_tokens": True,
    }


def vllm_engine_config(identity: ModelIdentity, args) -> dict:
    config = {
        "model": BASE_MODEL_ID,
        "revision": BASE_MODEL_REVISION,
        "tokenizer": BASE_MODEL_ID,
        "tokenizer_revision": BASE_MODEL_REVISION,
        "dtype": "bfloat16",
        "tensor_parallel_size": args.tensor_parallel_size,
        "gpu_memory_utilization": args.gpu_memory_utilization,
        "max_model_len": args.max_model_len,
        "max_num_seqs": args.max_num_seqs,
        "seed": args.seed,
        "trust_remote_code": False,
        "enable_lora": identity.uses_lora,
        "enforce_eager": args.enforce_eager,
    }
    if identity.uses_lora:
        config["max_lora_rank"] = EXPECTED_LORA_RANK
    return config


def run_vllm_generation(
    prompts,
    identity: ModelIdentity,
    model_revision: str,
    args,
    token: str,
    eos_token_id: int,
):
    try:
        import torch
        from vllm import LLM, SamplingParams
        from vllm.lora.request import LoRARequest
    except ImportError as error:
        raise RuntimeError("GPU environment chưa có vLLM; validate-only không cần vLLM.") from error
    if not torch.cuda.is_available():
        raise RuntimeError("vLLM inference cần CUDA GPU.")
    adapter_path = None
    if identity.uses_lora:
        adapter_path = snapshot_download(
            identity.model_id,
            revision=model_revision,
            token=token,
            allow_patterns=["adapter_config.json", "adapter_model*.safetensors", "adapter_model*.bin"],
        )
    llm = LLM(**vllm_engine_config(identity, args))
    params = SamplingParams(**decoding_config(args, eos_token_id))
    if not identity.uses_lora:
        return llm.generate(list(prompts), params, use_tqdm=True)
    return llm.generate(
        list(prompts),
        params,
        lora_request=LoRARequest(identity.scenario_slug, 1, adapter_path),
        use_tqdm=True,
    )


def parse_generation(raw_output: str, target_format: str):
    text = (raw_output or "").strip()
    if not text:
        return None, None, "failed_empty"
    matches = list(ANSWER_MARKER.finditer(text))
    if matches:
        marker = matches[-1]
        answer = text[marker.end() :].strip()
        if not answer:
            return None, None, "failed_empty_answer"
        reasoning = text[: marker.start()].strip() or None
        if reasoning and reasoning.casefold().startswith("suy luận:"):
            reasoning = reasoning.split(":", 1)[1].strip() or None
        if target_format == ANSWER_ONLY_TARGET_FORMAT:
            reasoning = None
        return reasoning, answer, "marker"
    if target_format == ANSWER_ONLY_TARGET_FORMAT:
        return None, text, "fallback_answer_only"
    return None, text, "fallback_raw_cot"
