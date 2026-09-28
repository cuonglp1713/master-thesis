"""Run/resume the frozen inference matrix one model/view at a time.

The child process boundary ensures vLLM releases GPU memory before the next
adapter. ``infer_rag.py`` already performs row-level idempotent resume against
the shared Hugging Face prediction warehouse.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

try:
    from .model_registry import DOMAINS, MODEL_SCOPES, models_for_scope
except ImportError:
    from model_registry import DOMAINS, MODEL_SCOPES, models_for_scope


DEFAULT_RAG_REVISION = "e4455cc49dd63eee4bcee335805ef6c9affca80b"
VIEWS = ("R3", "R5")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--domain", choices=DOMAINS, required=True)
    parser.add_argument("--subset", choices=("calibration", "final"), required=True)
    parser.add_argument("--model-scope", choices=MODEL_SCOPES, default="all")
    parser.add_argument("--rag-benchmark-revision", default=DEFAULT_RAG_REVISION)
    parser.add_argument("--gpu", default="0")
    parser.add_argument("--max-num-seqs", type=int, default=8)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.9)
    parser.add_argument("--tensor-parallel-size", type=int, default=1)
    parser.add_argument("--validate-only", action="store_true")
    parser.add_argument("--print-only", action="store_true")
    return parser.parse_args()


def build_commands(args: argparse.Namespace) -> list[list[str]]:
    script = Path(__file__).with_name("infer_rag.py")
    commands: list[list[str]] = []
    for model in models_for_scope(args.domain, args.model_scope):
        for view in VIEWS:
            command = [
                sys.executable,
                str(script),
                "--domain",
                args.domain,
                "--subset",
                args.subset,
                "--evaluation-view",
                view,
                "--rag-benchmark-revision",
                args.rag_benchmark_revision,
                "--model-id",
                model.model_id,
                "--model-revision",
                model.model_revision,
                "--max-num-seqs",
                str(args.max_num_seqs),
                "--gpu-memory-utilization",
                str(args.gpu_memory_utilization),
                "--tensor-parallel-size",
                str(args.tensor_parallel_size),
            ]
            if args.subset == "final":
                command.append("--allow-final")
            command.append("--validate-only" if args.validate_only else "--push-to-hub")
            commands.append(command)
    return commands


def shell_line(command: list[str], gpu: str) -> str:
    quoted = subprocess.list2cmdline(command)
    return quoted if "--validate-only" in command else f"CUDA_VISIBLE_DEVICES={gpu} {quoted}"


def main() -> None:
    args = parse_args()
    if "HF_TOKEN" not in os.environ:
        raise EnvironmentError("Thiếu HF_TOKEN.")
    commands = build_commands(args)
    print(
        f"Inference matrix: domain={args.domain}; subset={args.subset}; "
        f"scope={args.model_scope}; models={len(commands) // len(VIEWS)}; "
        f"runs={len(commands)}."
    )
    for index, command in enumerate(commands, start=1):
        print(f"[{index}/{len(commands)}] {shell_line(command, args.gpu)}", flush=True)
        if args.print_only:
            continue
        environment = dict(os.environ)
        if not args.validate_only:
            environment["CUDA_VISIBLE_DEVICES"] = args.gpu
        subprocess.run(command, check=True, env=environment)


if __name__ == "__main__":
    main()
