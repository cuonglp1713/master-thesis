"""Tạo EDA figures report-ready từ hard-score warehouse RAFT tiếng Việt.

Input mặc định được đọc trực tiếp từ Hugging Face:

    strongpear/vi_raft_scores_v2 / config=hard / split=<domain>_<subset>

Script chỉ aggregate score đã có, không gọi LLM judge và không chấm lại metric.
Mỗi run xuất PNG, PDF vector, CSV và manifest JSON có exact source revision.
Những figure cần scenario/view chưa có sẽ được ghi vào ``skipped_plots.json``
thay vì tạo một biểu đồ thiếu nhưng dễ bị hiểu nhầm.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import re
import tempfile
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable, Mapping, Sequence

import numpy as np
from datasets import Dataset, load_dataset
from huggingface_hub import HfApi


EDA_PROTOCOL = "vi_raft_hard_eda_rag_v2"
DEFAULT_SCORE_DATASET_ID = "strongpear/vi_raft_scores_v2"
DEFAULT_SCORE_CONFIG = "hard"
EXPECTED_ROWS_PER_MODEL = {"calibration": 200, "final": 800}

SCENARIOS: dict[str, dict[str, object]] = {
    "B0-BASE": {
        "order": 0,
        "short": "B0",
        "label": "B0 Base",
        "p_gold": None,
        "train_docs": None,
        "target": "cot_answer",
    },
    "L0-QG": {
        "order": 1,
        "short": "L0",
        "label": "L0 Q+G",
        "p_gold": None,
        "train_docs": 1,
        "target": "cot_answer",
    },
    "S1-P100-3DOCS": {
        "order": 2,
        "short": "S1",
        "label": "S1 P100-3D",
        "p_gold": 100,
        "train_docs": 3,
        "target": "cot_answer",
    },
    "S2-PMIX-P80-3DOCS": {
        "order": 3,
        "short": "S2",
        "label": "S2 P80-3D",
        "p_gold": 80,
        "train_docs": 3,
        "target": "cot_answer",
    },
    "S3-PMIX-P60-3DOCS": {
        "order": 4,
        "short": "S3",
        "label": "S3 P60-3D",
        "p_gold": 60,
        "train_docs": 3,
        "target": "cot_answer",
    },
    "S4-PMIX-P40-3DOCS": {
        "order": 5,
        "short": "S4",
        "label": "S4 P40-3D",
        "p_gold": 40,
        "train_docs": 3,
        "target": "cot_answer",
    },
    "S5-P100-5DOCS": {
        "order": 6,
        "short": "S5",
        "label": "S5 P100-5D",
        "p_gold": 100,
        "train_docs": 5,
        "target": "cot_answer",
    },
    "S6-PMIX-P80-5DOCS": {
        "order": 7,
        "short": "S6",
        "label": "S6 P80-5D",
        "p_gold": 80,
        "train_docs": 5,
        "target": "cot_answer",
    },
    "S7-PMIX-P80-5DOCS-A": {
        "order": 8,
        "short": "S7",
        "label": "S7 P80-5D-A",
        "p_gold": 80,
        "train_docs": 5,
        "target": "answer_only",
    },
}

CHECKPOINT_LABELS = {
    "base-model": "Base model",
    "legacy-final": "Legacy Q+G",
    "last-full-epoch": "Last epoch",
    "best-eval-loss": "Best eval loss",
}

CORE_METRICS = (
    ("token_f1", "Token F1"),
    ("rouge_l_f1", "ROUGE-L F1"),
    ("chrfpp_score", "chrF2++"),
)
DELTA_METRICS = (
    ("normalized_exact_match", "Normalized EM"),
    *CORE_METRICS,
)
RELIABILITY_METRICS = (
    ("strict_format_compliance", "Đúng format"),
    ("parse_marker_rate", "Parser dùng marker"),
    ("generation_success_rate", "Có câu trả lời"),
    ("completion_rate", "Không bị truncate"),
)
ALLOWED_METRIC_STATUSES = {
    "completed",
    "completed_empty_generation",
}
SPECIALIZED_METRICS = (
    ("yes_no_correct", "Yes/No accuracy", "yes_no_applicable"),
    ("numeric_f1", "Numeric F1", "numeric_applicable"),
    ("legal_citation_f1", "Legal citation F1", "legal_citation_applicable"),
)
REQUIRED_COLUMNS = {
    "hard_score_id",
    "prediction_id",
    "benchmark_id",
    "model_key",
    "domain",
    "benchmark_subset",
    "evaluation_view",
    "scenario_id",
    "checkpoint_role",
    "target_format",
    "model_id",
    "model_revision",
    "prediction_dataset_revision",
    "gold_revision",
    "hard_metric_protocol",
    "parse_status",
    "parse_success",
    "strict_format_compliance",
    "generation_truncated",
    "raw_exact_match",
    "normalized_exact_match",
    "token_precision",
    "token_recall",
    "token_f1",
    "rouge_l_precision",
    "rouge_l_recall",
    "rouge_l_f1",
    "chrfpp_score",
    "yes_no_applicable",
    "yes_no_correct",
    "numeric_applicable",
    "numeric_f1",
    "numeric_exact_match",
    "legal_citation_applicable",
    "legal_citation_f1",
    "legal_citation_exact_match",
    "candidate_token_count",
    "answer_length_ratio",
    "metric_status",
    "has_exact_gold",
    "exact_gold_rank",
    "input_document_count",
    "rag_benchmark_revision",
}

PALETTE = {
    "base": "#4C78A8",
    "legacy": "#F58518",
    "last": "#54A24B",
    "best": "#E45756",
    "gray": "#777777",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--domain", choices=["law", "medical", "wiki"], default="law")
    parser.add_argument(
        "--subset", choices=["calibration", "final"], default="calibration"
    )
    parser.add_argument("--score-dataset-id", default=DEFAULT_SCORE_DATASET_ID)
    parser.add_argument("--score-config", default=DEFAULT_SCORE_CONFIG)
    parser.add_argument(
        "--score-revision",
        help="Exact 40-character score dataset SHA. Nếu bỏ trống, resolve HEAD một lần.",
    )
    parser.add_argument(
        "--input-file",
        help="Parquet local chỉ dành cho dry-run/test; mặc định luôn đọc Hugging Face.",
    )
    parser.add_argument(
        "--output-dir",
        help="Mặc định: benchmark_artifacts/eda/hard/<domain>_<subset>_<sha12>.",
    )
    parser.add_argument(
        "--primary-checkpoint",
        choices=["last-full-epoch", "best-eval-loss"],
        default="last-full-epoch",
        help="Checkpoint dùng cho các headline plot; sensitivity plot vẫn so cả hai.",
    )
    parser.add_argument(
        "--formats",
        default="png,pdf",
        help="Danh sách định dạng cách nhau bởi dấu phẩy: png,pdf,svg.",
    )
    parser.add_argument("--dpi", type=int, default=300)
    parser.add_argument(
        "--tie-tolerance",
        type=float,
        default=1e-12,
        help="Ngưỡng |delta Token F1| được xem là hòa khi so với B0.",
    )
    parser.add_argument(
        "--allow-incomplete-models",
        action="store_true",
        help="Chỉ dùng cho EDA tạm khi một model chưa đủ mọi benchmark ID.",
    )
    return parser.parse_args()


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def scenario_meta(scenario_id: str) -> dict[str, object]:
    if scenario_id in SCENARIOS:
        return SCENARIOS[scenario_id]
    return {
        "order": 100,
        "short": scenario_id,
        "label": scenario_id,
        "p_gold": None,
        "train_docs": None,
        "target": None,
    }


def mean_not_none(values: Iterable[object]) -> tuple[float | None, int]:
    clean = [float(value) for value in values if value is not None]
    if not clean:
        return None, 0
    return sum(clean) / len(clean), len(clean)


def format_float(value: float | None, digits: int = 4) -> str:
    return "" if value is None else f"{value:.{digits}f}"


def load_scores(args: argparse.Namespace) -> tuple[Dataset, str, dict[str, object]]:
    if args.input_file:
        path = Path(args.input_file)
        if not path.is_file():
            raise FileNotFoundError(path)
        scores = Dataset.from_parquet(str(path))
        revision = f"local-{file_sha256(path)[:16]}"
        source = {
            "kind": "local_parquet",
            "path": str(path.resolve()),
            "sha256": file_sha256(path),
        }
        return scores, revision, source

    token = os.environ.get("HF_TOKEN")
    if not token:
        raise ValueError("Thiếu HF_TOKEN để đọc private score dataset từ Hugging Face.")
    api = HfApi(token=token)
    revision = args.score_revision or api.dataset_info(args.score_dataset_id).sha
    if not re.fullmatch(r"[0-9a-f]{40}", revision or ""):
        raise ValueError("--score-revision phải resolve thành exact 40-character SHA.")
    split = f"{args.domain}_{args.subset}"
    scores = load_dataset(
        args.score_dataset_id,
        args.score_config,
        split=split,
        revision=revision,
        token=token,
    )
    source = {
        "kind": "huggingface",
        "dataset_id": args.score_dataset_id,
        "config": args.score_config,
        "split": split,
        "revision": revision,
    }
    return scores, revision, source


def validate_scores(scores: Dataset, args: argparse.Namespace) -> dict[str, object]:
    missing = sorted(REQUIRED_COLUMNS - set(scores.column_names))
    if missing:
        raise ValueError("Hard-score dataset thiếu cột: " + ", ".join(missing))
    if not scores:
        raise ValueError("Hard-score split rỗng.")

    hard_ids: set[str] = set()
    prediction_ids: set[str] = set()
    pair_keys: set[tuple[str, str, str]] = set()
    membership: dict[tuple[str, str], set[str]] = defaultdict(set)
    model_metadata: dict[str, tuple[str, str, str]] = {}
    protocol_values: set[str] = set()
    prediction_revisions: set[str] = set()
    gold_revisions: set[str] = set()
    rag_benchmark_revisions: set[str] = set()

    bounded_metrics = [
        "normalized_exact_match",
        "token_f1",
        "rouge_l_f1",
        "chrfpp_score",
        "strict_format_compliance",
        "yes_no_correct",
        "numeric_f1",
        "legal_citation_f1",
    ]
    for index, row in enumerate(scores):
        label = f"row {index}"
        if row["domain"] != args.domain or row["benchmark_subset"] != args.subset:
            raise ValueError(f"{label}: domain/subset không đúng.")
        if row["metric_status"] not in ALLOWED_METRIC_STATUSES:
            raise ValueError(
                f"{label}: metric_status không hỗ trợ: {row['metric_status']}."
            )
        if row["hard_score_id"] in hard_ids:
            raise ValueError(f"hard_score_id trùng: {row['hard_score_id']}")
        if row["prediction_id"] in prediction_ids:
            raise ValueError(f"prediction_id trùng: {row['prediction_id']}")
        hard_ids.add(row["hard_score_id"])
        prediction_ids.add(row["prediction_id"])

        pair = (row["benchmark_id"], row["model_key"], row["evaluation_view"])
        if pair in pair_keys:
            raise ValueError(f"benchmark/model/view trùng: {pair}")
        pair_keys.add(pair)
        membership[(row["model_key"], row["evaluation_view"])].add(
            row["benchmark_id"]
        )

        metadata = (
            row["scenario_id"], row["checkpoint_role"], row["target_format"]
        )
        previous = model_metadata.setdefault(row["model_key"], metadata)
        if previous != metadata:
            raise ValueError(f"model_key có metadata không nhất quán: {row['model_key']}")

        expected_target = scenario_meta(row["scenario_id"])["target"]
        if expected_target and row["target_format"] != expected_target:
            raise ValueError(f"{label}: target_format không khớp scenario registry.")
        for metric in bounded_metrics:
            value = row[metric]
            if value is not None and not 0.0 <= float(value) <= 1.0:
                raise ValueError(f"{label}: {metric} ngoài [0,1].")
        protocol_values.add(row["hard_metric_protocol"])
        prediction_revisions.add(row["prediction_dataset_revision"])
        gold_revisions.add(row["gold_revision"])
        rag_benchmark_revisions.add(row["rag_benchmark_revision"])

    sizes = Counter({f"{model}@{view}": len(ids) for (model, view), ids in membership.items()})
    expected = EXPECTED_ROWS_PER_MODEL[args.subset]
    incomplete = {key: count for key, count in sizes.items() if count != expected}
    memberships = list(membership.values())
    reference_ids = memberships[0]
    unequal = {
        f"{model}@{view}": len(ids ^ reference_ids)
        for (model, view), ids in membership.items()
        if ids != reference_ids
    }
    if (incomplete or unequal) and not args.allow_incomplete_models:
        raise ValueError(
            "Model/view chưa paired đầy đủ; "
            f"row_counts={incomplete}, membership_diff={unequal}."
        )
    if len(protocol_values) != 1:
        raise ValueError(f"Có nhiều hard metric protocol: {sorted(protocol_values)}")
    if protocol_values != {"vi_hard_metrics_rag_v2"}:
        raise ValueError(
            "EDA Lớp A chỉ nhận vi_hard_metrics_rag_v2; "
            f"actual={sorted(protocol_values)}"
        )

    return {
        "rows": len(scores),
        "models": len(set(scores["model_key"])),
        "views": sorted(set(scores["evaluation_view"])),
        "rows_by_model_view": dict(sorted(sizes.items())),
        "hard_metric_protocol": sorted(protocol_values),
        "prediction_revisions": sorted(prediction_revisions),
        "gold_revisions": sorted(gold_revisions),
        "rag_benchmark_revisions": sorted(rag_benchmark_revisions),
        "metric_status_counts": dict(sorted(Counter(scores["metric_status"]).items())),
        "paired_membership": not incomplete and not unequal,
    }


def aggregate_scores(scores: Dataset) -> list[dict[str, object]]:
    grouped: dict[tuple[str, str], list[Mapping[str, object]]] = defaultdict(list)
    for row in scores:
        grouped[(row["model_key"], row["evaluation_view"])].append(row)

    output: list[dict[str, object]] = []
    metrics = (
        "raw_exact_match",
        "normalized_exact_match",
        "token_precision",
        "token_recall",
        "token_f1",
        "rouge_l_precision",
        "rouge_l_recall",
        "rouge_l_f1",
        "chrfpp_score",
        "yes_no_correct",
        "numeric_f1",
        "numeric_exact_match",
        "legal_citation_f1",
        "legal_citation_exact_match",
        "strict_format_compliance",
        "generation_truncated",
        "answer_length_ratio",
        "candidate_token_count",
    )
    for (model_key, view), rows in grouped.items():
        first = rows[0]
        meta = scenario_meta(first["scenario_id"])
        item: dict[str, object] = {
            "model_key": model_key,
            "model_id": first["model_id"],
            "model_revision": first["model_revision"],
            "scenario_id": first["scenario_id"],
            "scenario_order": meta["order"],
            "scenario_short": meta["short"],
            "scenario_label": meta["label"],
            "p_gold": meta["p_gold"],
            "train_docs": meta["train_docs"],
            "checkpoint_role": first["checkpoint_role"],
            "checkpoint_label": CHECKPOINT_LABELS.get(
                first["checkpoint_role"], first["checkpoint_role"]
            ),
            "target_format": first["target_format"],
            "evaluation_view": view,
            "rows": len(rows),
            "parse_marker_rate": sum(row["parse_status"] == "marker" for row in rows)
            / len(rows),
            "parse_success_rate": sum(bool(row["parse_success"]) for row in rows)
            / len(rows),
            "generation_success_rate": sum(
                row["metric_status"] == "completed" for row in rows
            )
            / len(rows),
            "completion_rate": 1.0
            - sum(bool(row["generation_truncated"]) for row in rows) / len(rows),
            "exact_gold_hit_rate": sum(bool(row["has_exact_gold"]) for row in rows)
            / len(rows),
        }
        for metric in metrics:
            mean, count = mean_not_none(row[metric] for row in rows)
            item[metric] = mean
            item[f"{metric}_n"] = count
        for _, _, applicable in SPECIALIZED_METRICS:
            item[f"{applicable}_n"] = sum(bool(row[applicable]) for row in rows)
        output.append(item)
    return sorted(
        output,
        key=lambda row: (
            str(row["evaluation_view"]),
            int(row["scenario_order"]),
            str(row["checkpoint_role"]),
        ),
    )


def select_primary(
    summary: Sequence[Mapping[str, object]], checkpoint: str, view: str
) -> list[Mapping[str, object]]:
    allowed_baselines = {"base-model", "legacy-final"}
    selected = [
        row
        for row in summary
        if row["evaluation_view"] == view
        and (
            row["checkpoint_role"] == checkpoint
            or row["checkpoint_role"] in allowed_baselines
        )
    ]
    return sorted(selected, key=lambda row: int(row["scenario_order"]))


def write_csv(path: Path, rows: Sequence[Mapping[str, object]]) -> None:
    if not rows:
        return
    columns: list[str] = []
    for row in rows:
        for key in row:
            if key not in columns:
                columns.append(key)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def configure_plotting():
    # Tránh warning/cache permission trên notebook server có HOME chỉ-đọc.
    mpl_config = Path(
        os.environ.setdefault(
            "MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "vi-raft-matplotlib")
        )
    )
    mpl_config.mkdir(parents=True, exist_ok=True)
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import seaborn as sns

    sns.set_theme(
        context="notebook",
        style="whitegrid",
        font="DejaVu Sans",
        rc={
            "figure.facecolor": "white",
            "axes.facecolor": "#FAFAFA",
            "axes.edgecolor": "#444444",
            "grid.alpha": 0.28,
            "axes.titleweight": "bold",
            "axes.labelsize": 10,
            "legend.frameon": True,
        },
    )
    return plt, sns


def save_figure(fig, stem: Path, formats: Sequence[str], dpi: int) -> list[Path]:
    paths = []
    for extension in formats:
        path = stem.with_suffix(f".{extension}")
        kwargs = {"bbox_inches": "tight"}
        if extension == "png":
            kwargs["dpi"] = dpi
        fig.savefig(path, **kwargs)
        paths.append(path)
    return paths


def add_calibration_note(fig, domain: str, subset: str, view: str) -> None:
    fig.text(
        0.5,
        0.005,
        f"{domain.upper()} · {subset} · {view} · hard metrics v2; "
        "calibration không phải kết quả final",
        ha="center",
        va="bottom",
        fontsize=8,
        color="#666666",
    )


def plot_primary_overview(
    rows: Sequence[Mapping[str, object]], output: Path, formats: Sequence[str], dpi: int,
    domain: str, subset: str, view: str,
) -> list[Path]:
    plt, _ = configure_plotting()
    fig, ax = plt.subplots(figsize=(11.5, 5.5))
    x = np.arange(len(rows))
    colors = ["#4C78A8", "#E45756", "#54A24B"]
    for (metric, label), color in zip(CORE_METRICS, colors):
        y = [float(row[metric]) for row in rows]
        ax.plot(x, y, marker="o", linewidth=2.2, markersize=6, label=label, color=color)
    ax.set_xticks(x, [str(row["scenario_label"]) for row in rows], rotation=25, ha="right")
    ax.set_ylim(0, 1)
    ax.set_ylabel("Điểm trung bình [0,1]")
    checkpoint_label = next(
        (
            str(row["checkpoint_label"])
            for row in rows
            if row["checkpoint_role"] not in {"base-model", "legacy-final"}
        ),
        "Primary checkpoint",
    )
    fig.suptitle(
        f"Tổng quan hard metrics theo kịch bản — {checkpoint_label}",
        y=0.98,
        fontweight="bold",
    )
    fig.legend(ncols=3, loc="upper center", bbox_to_anchor=(0.5, 0.92))
    add_calibration_note(fig, domain, subset, view)
    fig.tight_layout(rect=(0, 0.035, 1, 0.84))
    paths = save_figure(fig, output / "01_primary_hard_metrics_by_scenario", formats, dpi)
    plt.close(fig)
    return paths


def plot_p_sweep(
    summary: Sequence[Mapping[str, object]], output: Path, formats: Sequence[str], dpi: int,
    domain: str, subset: str, view: str,
) -> list[Path]:
    plt, _ = configure_plotting()
    sweep = [
        row
        for row in summary
        if row["evaluation_view"] == view
        and row["train_docs"] == 3
        and row["p_gold"] in {40, 60, 80, 100}
        and row["checkpoint_role"] in {"last-full-epoch", "best-eval-loss"}
    ]
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.8), sharex=True, sharey=True)
    line_specs = (
        ("last-full-epoch", "Last epoch", PALETTE["last"], "o"),
        ("best-eval-loss", "Best eval loss", PALETTE["best"], "s"),
    )
    baselines = {
        str(row["scenario_id"]): row
        for row in summary
        if row["evaluation_view"] == view and row["scenario_id"] in {"B0-BASE", "L0-QG"}
    }
    for ax, (metric, label) in zip(axes, CORE_METRICS):
        for checkpoint, checkpoint_label, color, marker in line_specs:
            data = sorted(
                [row for row in sweep if row["checkpoint_role"] == checkpoint],
                key=lambda row: int(row["p_gold"]),
            )
            if data:
                ax.plot(
                    [row["p_gold"] for row in data],
                    [row[metric] for row in data],
                    marker=marker,
                    linewidth=2,
                    color=color,
                    label=checkpoint_label,
                )
        if "B0-BASE" in baselines:
            ax.axhline(
                float(baselines["B0-BASE"][metric]), color=PALETTE["base"],
                linestyle="--", linewidth=1.6, label="B0 Base"
            )
        if "L0-QG" in baselines:
            ax.axhline(
                float(baselines["L0-QG"][metric]), color=PALETTE["legacy"],
                linestyle=":", linewidth=2, label="L0 Q+G"
            )
        ax.set_title(label)
        ax.set_xticks([40, 60, 80, 100])
        ax.set_xlabel("P% mẫu train có golden document")
        ax.set_ylim(0, 1)
    axes[0].set_ylabel("Điểm trung bình [0,1]")
    handles, labels = axes[-1].get_legend_handles_labels()
    fig.legend(handles, labels, ncols=4, loc="upper center", bbox_to_anchor=(0.5, 1.04))
    fig.suptitle("P-sweep với 3 documents — thiết kế tương ứng RAFT Figure 5", y=1.13)
    add_calibration_note(fig, domain, subset, view)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    paths = save_figure(fig, output / "02_p_sweep_3docs_raft_style", formats, dpi)
    plt.close(fig)
    return paths


def plot_delta_heatmap(
    rows: Sequence[Mapping[str, object]], output: Path, formats: Sequence[str], dpi: int,
    domain: str, subset: str, view: str,
) -> tuple[list[Path], list[dict[str, object]]]:
    plt, sns = configure_plotting()
    base = next((row for row in rows if row["scenario_id"] == "B0-BASE"), None)
    if base is None:
        return [], []
    matrix = np.array(
        [[100 * (float(row[m]) - float(base[m])) for m, _ in DELTA_METRICS] for row in rows]
    )
    records = []
    for row, values in zip(rows, matrix):
        records.append(
            {
                "model_key": row["model_key"],
                "scenario": row["scenario_label"],
                **{f"delta_{m}_pp": value for (m, _), value in zip(DELTA_METRICS, values)},
            }
        )
    bound = max(float(np.abs(matrix).max()), 1.0)
    fig, ax = plt.subplots(figsize=(9.2, max(4.2, len(rows) * 0.58)))
    sns.heatmap(
        matrix,
        annot=True,
        fmt="+.1f",
        cmap="RdYlGn",
        center=0,
        vmin=-bound,
        vmax=bound,
        xticklabels=[label for _, label in DELTA_METRICS],
        yticklabels=[str(row["scenario_label"]) for row in rows],
        cbar_kws={"label": "Chênh lệch so với B0 (điểm phần trăm)"},
        ax=ax,
    )
    ax.set_title("Mức cải thiện hard metrics so với pretrained base B0")
    ax.set_xlabel("")
    ax.set_ylabel("")
    add_calibration_note(fig, domain, subset, view)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    paths = save_figure(fig, output / "03_delta_vs_base_heatmap", formats, dpi)
    plt.close(fig)
    return paths, records


def plot_reliability(
    rows: Sequence[Mapping[str, object]], output: Path, formats: Sequence[str], dpi: int,
    domain: str, subset: str, view: str,
) -> list[Path]:
    plt, _ = configure_plotting()
    fig, ax = plt.subplots(figsize=(11.5, 5.5))
    x = np.arange(len(rows))
    width = 0.18
    colors = ["#4C78A8", "#72B7B2", "#E45756", "#F58518"]
    center = (len(RELIABILITY_METRICS) - 1) / 2
    for index, ((metric, label), color) in enumerate(zip(RELIABILITY_METRICS, colors)):
        values = [float(row[metric]) for row in rows]
        bars = ax.bar(
            x + (index - center) * width,
            values,
            width,
            label=label,
            color=color,
        )
        ax.bar_label(bars, labels=[f"{100*v:.0f}%" for v in values], padding=2, fontsize=7)
    ax.set_xticks(x, [str(row["scenario_label"]) for row in rows], rotation=25, ha="right")
    ax.set_ylim(0, 1.12)
    ax.set_ylabel("Tỷ lệ")
    fig.suptitle(
        "Độ tin cậy vận hành và tuân thủ output format",
        y=0.98,
        fontweight="bold",
    )
    fig.legend(ncols=4, loc="upper center", bbox_to_anchor=(0.5, 0.92))
    add_calibration_note(fig, domain, subset, view)
    fig.tight_layout(rect=(0, 0.04, 1, 0.84))
    paths = save_figure(fig, output / "04_format_and_generation_reliability", formats, dpi)
    plt.close(fig)
    return paths


def plot_specialized_metrics(
    rows: Sequence[Mapping[str, object]], output: Path, formats: Sequence[str], dpi: int,
    domain: str, subset: str, view: str,
) -> list[Path]:
    plt, _ = configure_plotting()
    fig, axes = plt.subplots(1, 3, figsize=(16, 5.2), sharey=True)
    x = np.arange(len(rows))
    colors = ["#59A14F", "#4C78A8", "#E45756"]
    for ax, (metric, label, applicable), color in zip(axes, SPECIALIZED_METRICS, colors):
        values = [float(row[metric]) if row[metric] is not None else np.nan for row in rows]
        bars = ax.bar(x, values, color=color, alpha=0.9)
        annotations = [
            f"{value:.2f}\nn={int(row[f'{applicable}_n'])}" if not math.isnan(value) else "N/A"
            for row, value in zip(rows, values)
        ]
        ax.bar_label(bars, labels=annotations, padding=3, fontsize=7)
        ax.set_title(label)
        ax.set_xticks(x, [str(row["scenario_short"]) for row in rows], rotation=25)
        ax.set_ylim(0, 1.18)
    axes[0].set_ylabel("Điểm trung bình trên các câu applicable")
    fig.suptitle("Metric chuyên biệt theo loại câu trả lời (luôn đọc kèm n)", y=1.03)
    add_calibration_note(fig, domain, subset, view)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    paths = save_figure(fig, output / "05_answer_type_metrics", formats, dpi)
    plt.close(fig)
    return paths


def compute_win_tie_loss(
    scores: Dataset, primary_rows: Sequence[Mapping[str, object]], view: str,
    tolerance: float,
) -> list[dict[str, object]]:
    allowed_models = {str(row["model_key"]) for row in primary_rows}
    per_model: dict[str, dict[str, float]] = defaultdict(dict)
    for row in scores:
        if row["evaluation_view"] == view and row["model_key"] in allowed_models:
            per_model[row["model_key"]][row["benchmark_id"]] = float(row["token_f1"])
    base_key = next(
        (str(row["model_key"]) for row in primary_rows if row["scenario_id"] == "B0-BASE"),
        None,
    )
    if base_key is None:
        return []
    labels = {str(row["model_key"]): str(row["scenario_label"]) for row in primary_rows}
    orders = {str(row["model_key"]): int(row["scenario_order"]) for row in primary_rows}
    output = []
    base = per_model[base_key]
    for model_key, values in per_model.items():
        if model_key == base_key:
            continue
        common = sorted(set(base) & set(values))
        deltas = [values[key] - base[key] for key in common]
        wins = sum(delta > tolerance for delta in deltas)
        losses = sum(delta < -tolerance for delta in deltas)
        ties = len(deltas) - wins - losses
        output.append(
            {
                "model_key": model_key,
                "scenario_label": labels[model_key],
                "scenario_order": orders[model_key],
                "paired_n": len(common),
                "win_rate": wins / len(common),
                "tie_rate": ties / len(common),
                "loss_rate": losses / len(common),
                "mean_token_f1_delta": sum(deltas) / len(deltas),
            }
        )
    return sorted(output, key=lambda row: int(row["scenario_order"]))


def plot_win_tie_loss(
    rows: Sequence[Mapping[str, object]], output: Path, formats: Sequence[str], dpi: int,
    domain: str, subset: str, view: str,
) -> list[Path]:
    plt, _ = configure_plotting()
    fig, ax = plt.subplots(figsize=(9.5, max(4.2, 0.62 * len(rows))))
    y = np.arange(len(rows))
    wins = np.array([row["win_rate"] for row in rows], dtype=float)
    ties = np.array([row["tie_rate"] for row in rows], dtype=float)
    losses = np.array([row["loss_rate"] for row in rows], dtype=float)
    ax.barh(y, wins, label="Thắng B0", color="#54A24B")
    ax.barh(y, ties, left=wins, label="Hòa B0", color="#BAB0AC")
    ax.barh(y, losses, left=wins + ties, label="Thua B0", color="#E45756")
    for index, row in enumerate(rows):
        ax.text(
            1.01, index, f"Δ={float(row['mean_token_f1_delta']):+.3f}",
            va="center", fontsize=8
        )
    ax.set_yticks(y, [str(row["scenario_label"]) for row in rows])
    ax.invert_yaxis()
    ax.set_xlim(0, 1.12)
    ax.set_xlabel("Tỷ lệ trên cùng benchmark IDs")
    fig.suptitle(
        "Win / tie / loss theo Token F1 so với pretrained base B0",
        y=0.98,
        fontweight="bold",
    )
    fig.legend(ncols=3, loc="upper center", bbox_to_anchor=(0.5, 0.91))
    add_calibration_note(fig, domain, subset, view)
    fig.tight_layout(rect=(0, 0.04, 1, 0.82))
    paths = save_figure(fig, output / "06_win_tie_loss_vs_base", formats, dpi)
    plt.close(fig)
    return paths


def plot_length_quality(
    rows: Sequence[Mapping[str, object]], output: Path, formats: Sequence[str], dpi: int,
    domain: str, subset: str, view: str,
) -> list[Path]:
    plt, _ = configure_plotting()
    fig, ax = plt.subplots(figsize=(8.5, 6))
    scenario_offsets = {
        "S1-P100-3DOCS": (6, 14),
        "S2-PMIX-P80-3DOCS": (6, 3),
        "S3-PMIX-P60-3DOCS": (6, -9),
        "S4-PMIX-P40-3DOCS": (6, -21),
        "S5-P100-5DOCS": (-26, 14),
        "S6-PMIX-P80-5DOCS": (-26, 2),
        "S7-PMIX-P80-5DOCS-A": (-26, -10),
    }
    for row in rows:
        scenario = str(row["scenario_id"])
        if scenario == "B0-BASE":
            color, marker = PALETTE["base"], "X"
        elif scenario == "L0-QG":
            color, marker = PALETTE["legacy"], "D"
        else:
            color, marker = PALETTE["last"], "o"
        ax.scatter(
            float(row["answer_length_ratio"]), float(row["token_f1"]),
            s=95, color=color, marker=marker, edgecolor="white", linewidth=0.8, zorder=3
        )
        ax.annotate(
            str(row["scenario_short"]),
            (float(row["answer_length_ratio"]), float(row["token_f1"])),
            xytext=scenario_offsets.get(scenario, (6, 5)),
            textcoords="offset points",
            fontsize=9,
        )
    ax.axvline(1.0, color="#777777", linestyle="--", linewidth=1, label="Độ dài bằng reference")
    ax.set_xlabel("Tỷ lệ độ dài answer / reference")
    ax.set_ylabel("Token F1 trung bình")
    ax.set_title("Độ dài câu trả lời và lexical quality")
    ax.legend(loc="best")
    add_calibration_note(fig, domain, subset, view)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    paths = save_figure(fig, output / "07_answer_length_vs_token_f1", formats, dpi)
    plt.close(fig)
    return paths


def plot_checkpoint_sensitivity(
    summary: Sequence[Mapping[str, object]], output: Path, formats: Sequence[str], dpi: int,
    domain: str, subset: str, view: str,
) -> tuple[list[Path], list[dict[str, object]]]:
    by_scenario: dict[str, dict[str, Mapping[str, object]]] = defaultdict(dict)
    for row in summary:
        if row["evaluation_view"] == view and row["checkpoint_role"] in {
            "best-eval-loss", "last-full-epoch"
        }:
            by_scenario[str(row["scenario_id"])][str(row["checkpoint_role"])] = row
    complete = {
        scenario: values
        for scenario, values in by_scenario.items()
        if {"best-eval-loss", "last-full-epoch"} <= set(values)
    }
    if not complete:
        return [], []
    scenarios = sorted(complete, key=lambda value: int(scenario_meta(value)["order"]))
    records = []
    for scenario in scenarios:
        best = complete[scenario]["best-eval-loss"]
        last = complete[scenario]["last-full-epoch"]
        records.append(
            {
                "scenario_id": scenario,
                "scenario_label": scenario_meta(scenario)["label"],
                **{
                    f"best_minus_last_{metric}_pp": 100 * (float(best[metric]) - float(last[metric]))
                    for metric, _ in CORE_METRICS
                },
            }
        )
    plt, _ = configure_plotting()
    fig, ax = plt.subplots(figsize=(10.5, 5.3))
    x = np.arange(len(records))
    width = 0.24
    colors = ["#4C78A8", "#E45756", "#54A24B"]
    for index, ((metric, label), color) in enumerate(zip(CORE_METRICS, colors)):
        values = [row[f"best_minus_last_{metric}_pp"] for row in records]
        ax.bar(x + (index - 1) * width, values, width, label=label, color=color)
    ax.axhline(0, color="#333333", linewidth=1)
    ax.set_xticks(x, [str(row["scenario_label"]) for row in records], rotation=20, ha="right")
    ax.set_ylabel("Best − Last (điểm phần trăm)")
    fig.suptitle(
        "Sensitivity analysis: best eval loss so với last full epoch",
        y=0.98,
        fontweight="bold",
    )
    fig.legend(ncols=3, loc="upper center", bbox_to_anchor=(0.5, 0.91))
    add_calibration_note(fig, domain, subset, view)
    fig.tight_layout(rect=(0, 0.04, 1, 0.82))
    paths = save_figure(fig, output / "08_best_vs_last_checkpoint_sensitivity", formats, dpi)
    plt.close(fig)
    return paths, records


def plot_train_document_ablation(
    summary: Sequence[Mapping[str, object]], output: Path, formats: Sequence[str], dpi: int,
    domain: str, subset: str, view: str,
) -> list[Path]:
    pairs = ((100, "S1-P100-3DOCS", "S5-P100-5DOCS"), (80, "S2-PMIX-P80-3DOCS", "S6-PMIX-P80-5DOCS"))
    available_scenarios = {str(row["scenario_id"]) for row in summary if row["evaluation_view"] == view}
    ready = [(p, s3, s5) for p, s3, s5 in pairs if {s3, s5} <= available_scenarios]
    if not ready:
        return []
    plt, _ = configure_plotting()
    fig, axes = plt.subplots(len(ready), 3, figsize=(15, 4.3 * len(ready)), squeeze=False, sharey=True)
    index = {(str(row["scenario_id"]), str(row["checkpoint_role"])): row for row in summary if row["evaluation_view"] == view}
    base = next((row for row in summary if row["evaluation_view"] == view and row["scenario_id"] == "B0-BASE"), None)
    legacy = next((row for row in summary if row["evaluation_view"] == view and row["scenario_id"] == "L0-QG"), None)
    for row_index, (p_gold, scenario_3, scenario_5) in enumerate(ready):
        for column, (metric, metric_label) in enumerate(CORE_METRICS):
            ax = axes[row_index][column]
            for checkpoint, label, color, marker in (
                ("last-full-epoch", "Last epoch", PALETTE["last"], "o"),
                ("best-eval-loss", "Best eval loss", PALETTE["best"], "s"),
            ):
                values = [index.get((scenario_3, checkpoint)), index.get((scenario_5, checkpoint))]
                if all(values):
                    ax.plot([3, 5], [item[metric] for item in values], marker=marker, linewidth=2, color=color, label=label)
            if base:
                ax.axhline(float(base[metric]), color=PALETTE["base"], linestyle="--", label="B0 Base")
            if legacy:
                ax.axhline(float(legacy[metric]), color=PALETTE["legacy"], linestyle=":", label="L0 Q+G")
            ax.set_xticks([3, 5])
            ax.set_ylim(0, 1)
            ax.set_xlabel("Số document khi train")
            ax.set_title(f"P{p_gold} · {metric_label}")
    axes[0][0].set_ylabel("Điểm trung bình [0,1]")
    handles, labels = axes[0][-1].get_legend_handles_labels()
    fig.legend(handles, labels, ncols=4, loc="upper center", bbox_to_anchor=(0.5, 1.01))
    fig.suptitle("Ablation 3 documents vs 5 documents", y=1.06)
    add_calibration_note(fig, domain, subset, view)
    fig.tight_layout(rect=(0, 0.035, 1, 0.99))
    paths = save_figure(fig, output / "09_train_document_count_ablation", formats, dpi)
    plt.close(fig)
    return paths


def plot_cot_ablation(
    summary: Sequence[Mapping[str, object]], output: Path, formats: Sequence[str], dpi: int,
    domain: str, subset: str, view: str,
) -> list[Path]:
    scenarios = ("S6-PMIX-P80-5DOCS", "S7-PMIX-P80-5DOCS-A")
    available = {str(row["scenario_id"]) for row in summary if row["evaluation_view"] == view}
    if not set(scenarios) <= available:
        return []
    plt, _ = configure_plotting()
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8), sharey=True)
    index = {(str(row["scenario_id"]), str(row["checkpoint_role"])): row for row in summary if row["evaluation_view"] == view}
    base = next((row for row in summary if row["evaluation_view"] == view and row["scenario_id"] == "B0-BASE"), None)
    legacy = next((row for row in summary if row["evaluation_view"] == view and row["scenario_id"] == "L0-QG"), None)
    labels = ["S6 CoT+A", "S7 Answer-only"]
    for ax, (metric, metric_label) in zip(axes, CORE_METRICS):
        x = np.arange(2)
        width = 0.34
        for offset, checkpoint, checkpoint_label, color in (
            (-width / 2, "last-full-epoch", "Last epoch", PALETTE["last"]),
            (width / 2, "best-eval-loss", "Best eval loss", PALETTE["best"]),
        ):
            values = [index.get((scenario, checkpoint)) for scenario in scenarios]
            if all(values):
                ax.bar(x + offset, [row[metric] for row in values], width, label=checkpoint_label, color=color)
        if base:
            ax.axhline(float(base[metric]), color=PALETTE["base"], linestyle="--", label="B0 Base")
        if legacy:
            ax.axhline(float(legacy[metric]), color=PALETTE["legacy"], linestyle=":", label="L0 Q+G")
        ax.set_xticks(x, labels, rotation=15)
        ax.set_ylim(0, 1)
        ax.set_title(metric_label)
    axes[0].set_ylabel("Điểm final-answer [0,1]")
    handles, legend_labels = axes[-1].get_legend_handles_labels()
    fig.legend(handles, legend_labels, ncols=4, loc="upper center", bbox_to_anchor=(0.5, 1.04))
    fig.suptitle("CoT ablation tại P80 / 5 documents", y=1.13)
    add_calibration_note(fig, domain, subset, view)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    paths = save_figure(fig, output / "10_cot_vs_answer_only_ablation", formats, dpi)
    plt.close(fig)
    return paths


def parse_view_top_k(view: str) -> int | None:
    match = re.fullmatch(r"[VR](\d+)(?:[-_].*)?", view, flags=re.IGNORECASE)
    return int(match.group(1)) if match else None


def plot_test_document_robustness(
    summary: Sequence[Mapping[str, object]], output: Path, formats: Sequence[str], dpi: int,
    domain: str, subset: str, checkpoint: str,
) -> list[Path]:
    top_ks = {parse_view_top_k(str(row["evaluation_view"])) for row in summary}
    top_ks.discard(None)
    if len(top_ks) < 2:
        return []
    eligible = [
        row for row in summary
        if parse_view_top_k(str(row["evaluation_view"])) is not None
        and (row["checkpoint_role"] == checkpoint or row["checkpoint_role"] in {"base-model", "legacy-final"})
    ]
    plt, _ = configure_plotting()
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.8), sharex=True, sharey=True)
    scenarios = sorted({str(row["scenario_id"]) for row in eligible}, key=lambda value: int(scenario_meta(value)["order"]))
    colors = plt.cm.tab10(np.linspace(0, 1, max(len(scenarios), 1)))
    for ax, (metric, label) in zip(axes, CORE_METRICS):
        for scenario, color in zip(scenarios, colors):
            data = sorted([row for row in eligible if row["scenario_id"] == scenario], key=lambda row: parse_view_top_k(str(row["evaluation_view"])) or 0)
            if len(data) >= 2:
                ax.plot(
                    [parse_view_top_k(str(row["evaluation_view"])) for row in data],
                    [row[metric] for row in data], marker="o", linewidth=1.8,
                    label=str(scenario_meta(scenario)["label"]), color=color
                )
        ax.set_title(label)
        ax.set_xlabel("Số test documents (Top-k)")
        ax.set_ylim(0, 1)
    axes[0].set_ylabel("Điểm trung bình [0,1]")
    handles, labels = axes[-1].get_legend_handles_labels()
    fig.legend(handles, labels, ncols=min(4, len(labels)), loc="upper center", bbox_to_anchor=(0.5, 1.08))
    fig.suptitle("Test-time document robustness — thiết kế tương ứng RAFT Figure 6", y=1.17)
    add_calibration_note(fig, domain, subset, "multiple views")
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    paths = save_figure(fig, output / "11_test_document_topk_robustness_raft_style", formats, dpi)
    plt.close(fig)
    return paths


def make_model_inventory(summary: Sequence[Mapping[str, object]]) -> list[dict[str, object]]:
    present = {(str(row["scenario_id"]), str(row["checkpoint_role"])) for row in summary}
    output = []
    for scenario, meta in sorted(SCENARIOS.items(), key=lambda item: int(item[1]["order"])):
        roles = ("base-model",) if scenario == "B0-BASE" else (("legacy-final",) if scenario == "L0-QG" else ("best-eval-loss", "last-full-epoch"))
        for role in roles:
            match = next((row for row in summary if row["scenario_id"] == scenario and row["checkpoint_role"] == role), None)
            output.append(
                {
                    "scenario_id": scenario,
                    "scenario_label": meta["label"],
                    "checkpoint_role": role,
                    "status": "available" if (scenario, role) in present else "missing",
                    "model_key": match["model_key"] if match else "",
                    "model_id": match["model_id"] if match else "",
                    "model_revision": match["model_revision"] if match else "",
                }
            )
    return output


def retrieval_conditioned_rows(
    scores: Dataset,
    summary: Sequence[Mapping[str, object]],
    checkpoint: str,
) -> list[dict[str, object]]:
    """Tách performance khi exact G có/không có trong visible R3/R5."""
    selected = {
        (str(row["model_key"]), str(row["evaluation_view"]))
        for row in summary
        if row["checkpoint_role"] == checkpoint
        or row["checkpoint_role"] in {"base-model", "legacy-final"}
    }
    grouped: dict[tuple[str, str, bool], list[Mapping[str, object]]] = defaultdict(list)
    for row in scores:
        key = (str(row["model_key"]), str(row["evaluation_view"]))
        if key in selected:
            grouped[(key[0], key[1], bool(row["has_exact_gold"]))].append(row)
    output = []
    for (model_key, view, has_gold), rows in grouped.items():
        first = rows[0]
        meta = scenario_meta(str(first["scenario_id"]))
        output.append(
            {
                "model_key": model_key,
                "scenario_id": first["scenario_id"],
                "scenario_order": meta["order"],
                "scenario_label": meta["label"],
                "evaluation_view": view,
                "retrieval_stratum": "G in visible Top-k" if has_gold else "G absent from visible Top-k",
                "has_exact_gold": has_gold,
                "n": len(rows),
                "token_f1": mean_not_none(row["token_f1"] for row in rows)[0],
                "rouge_l_f1": mean_not_none(row["rouge_l_f1"] for row in rows)[0],
                "chrfpp_score": mean_not_none(row["chrfpp_score"] for row in rows)[0],
            }
        )
    return sorted(
        output,
        key=lambda row: (
            str(row["evaluation_view"]),
            int(row["scenario_order"]),
            not bool(row["has_exact_gold"]),
        ),
    )


def plot_retrieval_conditioned(
    rows: Sequence[Mapping[str, object]],
    output: Path,
    formats: Sequence[str],
    dpi: int,
    domain: str,
    subset: str,
) -> list[Path]:
    generated: list[Path] = []
    for view in sorted({str(row["evaluation_view"]) for row in rows}):
        view_rows = [row for row in rows if row["evaluation_view"] == view]
        if {bool(row["has_exact_gold"]) for row in view_rows} != {False, True}:
            continue
        scenarios = sorted(
            {str(row["scenario_id"]) for row in view_rows},
            key=lambda value: int(scenario_meta(value)["order"]),
        )
        index = {
            (str(row["scenario_id"]), bool(row["has_exact_gold"])): row
            for row in view_rows
        }
        plt, _ = configure_plotting()
        fig, axes = plt.subplots(1, 3, figsize=(16, 5), sharey=True)
        x = np.arange(len(scenarios))
        width = 0.38
        for ax, (metric, label) in zip(axes, CORE_METRICS):
            for offset, has_gold, stratum, color in (
                (-width / 2, True, "G trong Top-k", "#4C9F70"),
                (width / 2, False, "G vắng trong Top-k", "#E07A5F"),
            ):
                values = [
                    float(index[(scenario, has_gold)][metric])
                    if (scenario, has_gold) in index
                    else np.nan
                    for scenario in scenarios
                ]
                ax.bar(x + offset, values, width, label=stratum, color=color)
            ax.set_title(label)
            ax.set_xticks(
                x,
                [str(scenario_meta(scenario)["short"]) for scenario in scenarios],
                rotation=15,
            )
            ax.set_ylim(0, 1)
        axes[0].set_ylabel("Điểm trung bình [0,1]")
        axes[-1].legend(loc="best")
        fig.suptitle(f"Hiệu năng theo exact-gold retrieval — {view}", y=1.02)
        add_calibration_note(fig, domain, subset, view)
        fig.tight_layout(rect=(0, 0.04, 1, 1))
        generated += save_figure(
            fig,
            output / f"12_retrieval_hit_conditioned_performance_{view.lower()}",
            formats,
            dpi,
        )
        plt.close(fig)
    return generated


def main() -> None:
    args = parse_args()
    formats = tuple(item.strip().lower() for item in args.formats.split(",") if item.strip())
    invalid_formats = sorted(set(formats) - {"png", "pdf", "svg"})
    if not formats or invalid_formats:
        raise ValueError(f"--formats không hợp lệ: {invalid_formats or formats}")
    if args.dpi < 72:
        raise ValueError("--dpi phải >= 72.")
    if args.tie_tolerance < 0:
        raise ValueError("--tie-tolerance không được âm.")

    scores, revision, source = load_scores(args)
    audit = validate_scores(scores, args)
    summary = aggregate_scores(scores)
    views = sorted(set(str(row["evaluation_view"]) for row in summary))
    primary_view = "R3" if "R3" in views else views[0]
    primary_rows = select_primary(summary, args.primary_checkpoint, primary_view)
    if not any(row["scenario_id"] == "B0-BASE" for row in primary_rows):
        raise ValueError("Thiếu B0-BASE: không thể tạo bộ EDA có baseline bắt buộc.")

    safe_revision = revision.replace("local-", "local_")[:12]
    output = Path(args.output_dir or f"benchmark_artifacts/eda/hard/{args.domain}_{args.subset}_{safe_revision}")
    output.mkdir(parents=True, exist_ok=True)

    write_csv(output / "model_summary.csv", summary)
    inventory = make_model_inventory(summary)
    write_csv(output / "model_inventory.csv", inventory)

    generated: list[Path] = []
    skipped: list[dict[str, str]] = []
    generated += plot_primary_overview(primary_rows, output, formats, args.dpi, args.domain, args.subset, primary_view)

    sweep_scenarios = {
        str(row["scenario_id"])
        for row in summary
        if row["evaluation_view"] == primary_view
    }
    required_sweep = {"S1-P100-3DOCS", "S2-PMIX-P80-3DOCS", "S3-PMIX-P60-3DOCS", "S4-PMIX-P40-3DOCS"}
    if required_sweep <= sweep_scenarios:
        generated += plot_p_sweep(summary, output, formats, args.dpi, args.domain, args.subset, primary_view)
    else:
        skipped.append({"plot": "02_p_sweep_3docs_raft_style", "reason": f"Thiếu scenario: {sorted(required_sweep - sweep_scenarios)}"})

    paths, delta_rows = plot_delta_heatmap(primary_rows, output, formats, args.dpi, args.domain, args.subset, primary_view)
    generated += paths
    write_csv(output / "delta_vs_base.csv", delta_rows)
    generated += plot_reliability(primary_rows, output, formats, args.dpi, args.domain, args.subset, primary_view)
    generated += plot_specialized_metrics(primary_rows, output, formats, args.dpi, args.domain, args.subset, primary_view)

    win_rows = compute_win_tie_loss(scores, primary_rows, primary_view, args.tie_tolerance)
    write_csv(output / "win_tie_loss_vs_base.csv", win_rows)
    if win_rows:
        generated += plot_win_tie_loss(win_rows, output, formats, args.dpi, args.domain, args.subset, primary_view)
    else:
        skipped.append({"plot": "06_win_tie_loss_vs_base", "reason": "Không đủ paired B0/model rows."})

    generated += plot_length_quality(primary_rows, output, formats, args.dpi, args.domain, args.subset, primary_view)
    paths, checkpoint_rows = plot_checkpoint_sensitivity(summary, output, formats, args.dpi, args.domain, args.subset, primary_view)
    if paths:
        generated += paths
        write_csv(output / "checkpoint_sensitivity.csv", checkpoint_rows)
    else:
        skipped.append({"plot": "08_best_vs_last_checkpoint_sensitivity", "reason": "Chưa có scenario đủ cả best và last."})

    paths = plot_train_document_ablation(summary, output, formats, args.dpi, args.domain, args.subset, primary_view)
    if paths:
        generated += paths
    else:
        skipped.append({"plot": "09_train_document_count_ablation", "reason": "Cần ít nhất một cặp S1-vs-S5 hoặc S2-vs-S6."})

    paths = plot_cot_ablation(summary, output, formats, args.dpi, args.domain, args.subset, primary_view)
    if paths:
        generated += paths
    else:
        skipped.append({"plot": "10_cot_vs_answer_only_ablation", "reason": "Cần đủ S6 CoT+A và S7 Answer-only."})

    paths = plot_test_document_robustness(summary, output, formats, args.dpi, args.domain, args.subset, args.primary_checkpoint)
    if paths:
        generated += paths
    else:
        skipped.append({"plot": "11_test_document_topk_robustness_raft_style", "reason": "Cần ít nhất hai evaluation_view có Top-k khác nhau; hiện chỉ có " + ", ".join(views) + "."})

    conditioned_rows = retrieval_conditioned_rows(
        scores, summary, args.primary_checkpoint
    )
    write_csv(output / "retrieval_hit_conditioned.csv", conditioned_rows)
    paths = plot_retrieval_conditioned(
        conditioned_rows,
        output,
        formats,
        args.dpi,
        args.domain,
        args.subset,
    )
    if paths:
        generated += paths
    else:
        skipped.append(
            {
                "plot": "12_retrieval_hit_conditioned_performance",
                "reason": "Cần có cả row retrieve trúng và không trúng exact G trong cùng view.",
            }
        )

    (output / "skipped_plots.json").write_text(
        json.dumps(skipped, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    manifest = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "eda_protocol": EDA_PROTOCOL,
        "scope": {"domain": args.domain, "subset": args.subset, "primary_view": primary_view},
        "source": source,
        "resolved_score_revision": revision,
        "primary_checkpoint": args.primary_checkpoint,
        "formats": list(formats),
        "dpi": args.dpi,
        "audit": audit,
        "available_scenarios": sorted(set(scores["scenario_id"]), key=lambda value: int(scenario_meta(value)["order"])),
        "generated_files": [path.name for path in generated],
        "skipped_plots": skipped,
        "interpretation_guardrails": [
            "Calibration is for protocol/EDA, not final headline conclusions.",
            "Lexical hard metrics do not replace LLM-judge or human evaluation.",
            "Answer-type metrics must always be read with their applicable n.",
            "Empty-generation rows remain in coverage and are scored as empty answers.",
            "Best-vs-last is sensitivity analysis; last-full-epoch is primary by default.",
        ],
    }
    manifest_path = output / "eda_manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")

    print(
        f"Hard-metric EDA validation: PASS; rows={len(scores)}; models={audit['models']}; "
        f"views={views}; primary_view={primary_view}; score_revision={revision}."
    )
    print(f"Generated {len(generated)} figure files in: {output}")
    print(f"Skipped {len(skipped)} conditional plots; see: {output / 'skipped_plots.json'}")
    print(f"Manifest: {manifest_path}")


if __name__ == "__main__":
    main()
