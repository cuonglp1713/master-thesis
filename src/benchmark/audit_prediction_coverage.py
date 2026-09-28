"""Audit exact full-model coverage of ``vi_raft_predictions_v2``."""

from __future__ import annotations

import argparse
import json
import os
import re
from collections import Counter, defaultdict
from pathlib import Path

from datasets import get_dataset_split_names, load_dataset
from huggingface_hub import HfApi

try:
    from .model_registry import DOMAINS, registry_index
except ImportError:
    from model_registry import DOMAINS, registry_index


DEFAULT_DATASET_ID = "strongpear/vi_raft_predictions_v2"
EXPECTED_ROWS = {"calibration": 200, "final": 800}
EXPECTED_VIEWS = {"R3", "R5"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-id", default=DEFAULT_DATASET_ID)
    parser.add_argument("--revision", default=None)
    parser.add_argument("--domains", nargs="+", choices=DOMAINS, default=list(DOMAINS))
    parser.add_argument(
        "--subsets",
        nargs="+",
        choices=tuple(EXPECTED_ROWS),
        default=list(EXPECTED_ROWS),
    )
    parser.add_argument("--output-json", default=None)
    return parser.parse_args()


def audit_split(dataset, domain: str, subset: str) -> dict:
    registry = registry_index(domain, "all")
    expected_rows = EXPECTED_ROWS[subset]
    expected_ids_by_view: dict[str, set[str]] = defaultdict(set)
    counts = Counter()
    seen_triples = set()
    for index, row in enumerate(dataset):
        if row["domain"] != domain or row["benchmark_subset"] != subset:
            raise ValueError(f"{domain}_{subset} row {index}: scope metadata sai.")
        if row["model_key"] not in registry:
            raise ValueError(f"Model key ngoài registry: {row['model_key']}.")
        if row["evaluation_view"] not in EXPECTED_VIEWS:
            raise ValueError(f"Evaluation view ngoài registry: {row['evaluation_view']}.")
        model = registry[row["model_key"]]
        actual = (
            row["model_id"],
            row["model_revision"],
            row["scenario_id"],
            row["checkpoint_role"],
        )
        wanted = (
            model.model_id,
            model.model_revision,
            model.scenario_id,
            model.checkpoint_role,
        )
        if actual != wanted:
            raise ValueError(
                f"{domain}_{subset} row {index}: registry drift; "
                f"expected={wanted}, actual={actual}."
            )
        triple = (row["benchmark_id"], row["model_key"], row["evaluation_view"])
        if triple in seen_triples:
            raise ValueError(f"Prediction triple trùng: {triple}.")
        seen_triples.add(triple)
        counts[(row["model_key"], row["evaluation_view"])] += 1
        expected_ids_by_view[row["evaluation_view"]].add(row["benchmark_id"])

    expected_pairs = {
        (model_key, view) for model_key in registry for view in EXPECTED_VIEWS
    }
    if set(counts) != expected_pairs:
        raise ValueError(
            f"{domain}_{subset}: thiếu model/view pairs: "
            f"{sorted(expected_pairs - set(counts))}."
        )
    wrong_counts = {
        f"{model}|{view}": count
        for (model, view), count in counts.items()
        if count != expected_rows
    }
    if wrong_counts:
        raise ValueError(f"{domain}_{subset}: row counts sai: {wrong_counts}.")
    if set(expected_ids_by_view) != EXPECTED_VIEWS:
        raise ValueError(f"{domain}_{subset}: thiếu evaluation view.")
    memberships = list(expected_ids_by_view.values())
    if any(len(ids) != expected_rows for ids in memberships) or memberships[0] != memberships[1]:
        raise ValueError(f"{domain}_{subset}: R3/R5 benchmark membership không khớp.")
    return {
        "status": "PASS",
        "rows": len(dataset),
        "models": len(registry),
        "views": sorted(EXPECTED_VIEWS),
        "rows_per_model_view": expected_rows,
        "expected_total_rows": len(registry) * len(EXPECTED_VIEWS) * expected_rows,
    }


def main() -> None:
    args = parse_args()
    token = os.environ.get("HF_TOKEN")
    if not token:
        raise EnvironmentError("Thiếu HF_TOKEN.")
    api = HfApi(token=token)
    revision = args.revision or api.dataset_info(args.dataset_id).sha
    if not re.fullmatch(r"[0-9a-f]{40}", revision or ""):
        raise ValueError("Không resolve được exact prediction revision.")
    available = set(
        get_dataset_split_names(args.dataset_id, revision=revision, token=token)
    )
    report = {
        "status": "PASS",
        "dataset_id": args.dataset_id,
        "revision": revision,
        "splits": {},
    }
    for domain in args.domains:
        for subset in args.subsets:
            split = f"{domain}_{subset}"
            if split not in available:
                raise ValueError(f"Prediction warehouse thiếu split {split}.")
            dataset = load_dataset(
                args.dataset_id,
                split=split,
                revision=revision,
                token=token,
            )
            report["splits"][split] = audit_split(dataset, domain, subset)
    if args.output_json:
        path = Path(args.output_json)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
