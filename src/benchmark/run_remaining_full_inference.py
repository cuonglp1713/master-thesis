"""Run the five full-inference stages remaining after LAW calibration.

The stages are deliberately sequential so only one vLLM process writes to the
prediction warehouse at a time. Each stage delegates to
``run_full_inference.py``; therefore rerunning this script after an interruption
is safe and fills only rows that are still missing.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

try:
    from .model_registry import MODEL_SCOPES
    from .run_full_inference import DEFAULT_RAG_REVISION
except ImportError:
    from model_registry import MODEL_SCOPES
    from run_full_inference import DEFAULT_RAG_REVISION


REMAINING_STAGES = (
    ("law", "final"),
    ("medical", "calibration"),
    ("medical", "final"),
    ("wiki", "calibration"),
    ("wiki", "final"),
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-scope", choices=MODEL_SCOPES, default="all")
    parser.add_argument("--rag-benchmark-revision", default=DEFAULT_RAG_REVISION)
    parser.add_argument("--gpu", default="0")
    parser.add_argument("--max-num-seqs", type=int, default=8)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.9)
    parser.add_argument("--tensor-parallel-size", type=int, default=1)
    parser.add_argument("--validate-only", action="store_true")
    parser.add_argument(
        "--print-only",
        action="store_true",
        help="Chỉ in năm stage command, không chạy inference.",
    )
    return parser.parse_args()


def build_stage_commands(args: argparse.Namespace) -> list[list[str]]:
    runner = Path(__file__).with_name("run_full_inference.py")
    commands: list[list[str]] = []
    for domain, subset in REMAINING_STAGES:
        command = [
            sys.executable,
            str(runner),
            "--domain",
            domain,
            "--subset",
            subset,
            "--model-scope",
            args.model_scope,
            "--rag-benchmark-revision",
            args.rag_benchmark_revision,
            "--gpu",
            args.gpu,
            "--max-num-seqs",
            str(args.max_num_seqs),
            "--gpu-memory-utilization",
            str(args.gpu_memory_utilization),
            "--tensor-parallel-size",
            str(args.tensor_parallel_size),
        ]
        if args.validate_only:
            command.append("--validate-only")
        commands.append(command)
    return commands


def main() -> None:
    args = parse_args()
    if "HF_TOKEN" not in os.environ:
        raise EnvironmentError("Thiếu HF_TOKEN.")
    commands = build_stage_commands(args)
    print(
        "Remaining inference plan: "
        f"stages={len(commands)}; scope={args.model_scope}; gpu={args.gpu}; "
        "order=LAW-final -> MEDICAL-calibration/final -> WIKI-calibration/final."
    )
    for index, command in enumerate(commands, start=1):
        print(
            f"[STAGE {index}/{len(commands)}] "
            f"{subprocess.list2cmdline(command)}",
            flush=True,
        )
        if args.print_only:
            continue
        subprocess.run(command, check=True, env=dict(os.environ))
    if not args.print_only:
        print("Remaining full inference stages: COMPLETE.")


if __name__ == "__main__":
    main()
