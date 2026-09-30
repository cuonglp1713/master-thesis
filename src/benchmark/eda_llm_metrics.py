"""Tạo EDA từ output LLM-as-a-Judge đã parse.

Script tự nhận diện ``test`` hoặc ``full`` từ ``ingest_report.json``. Test run
luôn mang watermark ``NOT FOR THESIS RESULTS``; full run chỉ được xem là
official khi parser xác nhận đúng judge snapshot đã khóa và mọi failure đã
được áp dụng policy phạt cố định.
Script không gọi API, không ghi Hugging Face và không tạo weighted overall
score.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import re
import tempfile
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pyarrow.parquet as pq


EDA_VERSION = "vi_raft_llm_judge_eda_v6"
SUPPORTED_PARSER_VERSIONS = {
    "vi_raft_llm_judge_ingest_e5_2_v2",
    "vi_raft_llm_judge_ingest_v3",
    "vi_raft_llm_judge_ingest_v4",
}
POSITIVE_METRICS = (
    ("correctness", "Correctness"),
    ("completeness", "Completeness"),
    ("answer_relevance", "Answer relevance"),
    ("faithfulness", "Faithfulness"),
    ("noise_resistance", "Noise resistance"),
)
RISK_METRIC = ("domain_risk", "Domain risk (thấp hơn tốt hơn)")
METRICS = (*POSITIVE_METRICS, RISK_METRIC)
SCENARIO_ORDER = {
    "B0-BASE": (0, "B0", "Base"),
    "L0-QG": (1, "L0", "Q+G legacy"),
    "S1-P100-3DOCS": (2, "S1", "P100-3D"),
    "S2-PMIX-P80-3DOCS": (3, "S2", "P80-3D"),
    "S3-PMIX-P60-3DOCS": (4, "S3", "P60-3D"),
    "S4-PMIX-P40-3DOCS": (5, "S4", "P40-3D"),
    "S5-P100-5DOCS": (6, "S5", "P100-5D"),
    "S6-PMIX-P80-5DOCS": (7, "S6", "P80-5D"),
    "S7-PMIX-P80-5DOCS-A": (8, "S7", "P80-5D-A"),
}
P_SWEEP = {
    "S1-P100-3DOCS": 100,
    "S2-PMIX-P80-3DOCS": 80,
    "S3-PMIX-P60-3DOCS": 60,
    "S4-PMIX-P40-3DOCS": 40,
}
PAIRED_ABLATIONS = {
    "cot_vs_answer_only": {
        "left": "S6-PMIX-P80-5DOCS",
        "right": "S7-PMIX-P80-5DOCS-A",
        "label": "CoT+A − Answer-only",
    },
    "p100_5docs_vs_3docs": {
        "left": "S5-P100-5DOCS",
        "right": "S1-P100-3DOCS",
        "label": "5D − 3D tại P100",
    },
    "p80_5docs_vs_3docs": {
        "left": "S6-PMIX-P80-5DOCS",
        "right": "S2-PMIX-P80-3DOCS",
        "label": "5D − 3D tại P80",
    },
}
LABEL_ORDER = ("insufficient", "partial", "sufficient", "uncertain")
LABEL_VI = {
    "insufficient": "Không đủ",
    "partial": "Một phần",
    "sufficient": "Đủ",
    "uncertain": "Không chắc",
}
LABEL_COLORS = {
    "insufficient": "#E45756",
    "partial": "#F2CF5B",
    "sufficient": "#54A24B",
    "uncertain": "#9D755D",
}
VIEW_COLORS = {"R3": "#4C78A8", "R5": "#F58518"}
CHECKPOINT_ORDER = {
    "base-model": 0,
    "legacy-final": 0,
    "last-full-epoch": 1,
    "best-eval-loss": 2,
}
CHECKPOINT_SUFFIX = {
    "last-full-epoch": "L",
    "best-eval-loss": "B",
}
MAIN_SCENARIO_ROLES = {
    "B0-BASE": "base-model",
    "L0-QG": "legacy-final",
    "S1-P100-3DOCS": "last-full-epoch",
    "S2-PMIX-P80-3DOCS": "last-full-epoch",
    "S3-PMIX-P60-3DOCS": "last-full-epoch",
    "S4-PMIX-P40-3DOCS": "last-full-epoch",
    "S5-P100-5DOCS": "last-full-epoch",
    "S6-PMIX-P80-5DOCS": "last-full-epoch",
    "S7-PMIX-P80-5DOCS-A": "last-full-epoch",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--parsed-dir",
        required=True,
        help="Folder output của score_llm_metrics.py.",
    )
    parser.add_argument(
        "--score-policy",
        choices=["diagnostic", "strict"],
        default="diagnostic",
        help=(
            "Diagnostic dùng official effective scores, gồm failure penalty; "
            "strict chỉ dùng judge_status=completed để audit."
        ),
    )
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--formats", default="png,pdf")
    parser.add_argument("--dpi", type=int, default=240)
    parser.add_argument(
        "--bootstrap-replicates",
        type=int,
        default=2000,
        help="Số lần paired bootstrap cho ablation/CI; mặc định 2.000.",
    )
    return parser.parse_args()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_rows(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        raise FileNotFoundError(path)
    return pq.read_table(path).to_pylist()


def write_csv(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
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
    config_dir = Path(
        os.environ.setdefault(
            "MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "vi-raft-matplotlib")
        )
    )
    config_dir.mkdir(parents=True, exist_ok=True)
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
            "grid.alpha": 0.25,
            "axes.titleweight": "bold",
        },
    )
    return plt, sns


def scenario_meta(scenario_id: str) -> tuple[int, str, str]:
    return SCENARIO_ORDER.get(scenario_id, (100, scenario_id, scenario_id))


def validate_inputs(
    answer_rows: Sequence[Mapping[str, Any]],
    context_rows: Sequence[Mapping[str, Any]],
    model_summary: Sequence[Mapping[str, Any]],
    report: Mapping[str, Any],
) -> dict[str, Any]:
    if not answer_rows or not context_rows or not model_summary:
        raise ValueError("EDA input rỗng.")
    mode = report.get("mode", "test")
    if mode not in {"test", "full"}:
        raise ValueError(f"Mode trong ingest report không hợp lệ: {mode}.")
    if report.get("parser_version") not in SUPPORTED_PARSER_VERSIONS:
        raise ValueError("Cần chạy lại score_llm_metrics.py bằng parser được hỗ trợ.")
    if mode == "full" and report.get("eligible_for_official_benchmark") is not True:
        raise ValueError(
            "Full EDA yêu cầu official ingest có đủ failure-penalty coverage."
        )
    required_answer = {
        "prediction_id",
        "benchmark_id",
        "model_key",
        "scenario_id",
        "evaluation_view",
        "strict_judge_valid",
        "diagnostic_partial_score",
        *(f"diagnostic_{metric}_usable" for metric, _ in METRICS),
        *(metric for metric, _ in METRICS),
    }
    missing = sorted(required_answer - set(answer_rows[0]))
    if missing:
        raise ValueError(f"Answer parquet thiếu cột E5.2 v2: {missing}")
    prediction_ids = [str(row["prediction_id"]) for row in answer_rows]
    if len(prediction_ids) != len(set(prediction_ids)):
        raise ValueError("prediction_id bị trùng trong answer table.")
    expected_pairs = {
        (str(row["benchmark_id"]), str(row["model_key"]), str(row["evaluation_view"]))
        for row in answer_rows
    }
    if len(expected_pairs) != len(answer_rows):
        raise ValueError("benchmark/model/view bị trùng trong answer table.")
    returned_models = sorted(
        {str(row["judge_model_returned"]) for row in answer_rows if row.get("judge_model_returned")}
    )
    return {
        "answer_rows": len(answer_rows),
        "context_rows": len(context_rows),
        "models": len({row["model_key"] for row in answer_rows}),
        "views": sorted({str(row["evaluation_view"]) for row in answer_rows}),
        "returned_models": returned_models,
        "mode": mode,
        "failed_rows": sum(not bool(row["strict_judge_valid"]) for row in answer_rows)
        + sum(not bool(row["strict_judge_valid"]) for row in context_rows),
    }


def select_mean(row: Mapping[str, Any], policy: str) -> float | None:
    value = row.get(f"{policy}_mean")
    return None if value is None else float(value)


def sorted_models(model_summary: Sequence[Mapping[str, Any]]) -> list[tuple[str, str, str]]:
    by_model: dict[str, tuple[str, str]] = {}
    for row in model_summary:
        by_model[str(row["model_key"])] = (
            str(row["scenario_id"]),
            str(row.get("checkpoint_role") or ""),
        )
    output = []
    for model_key, (scenario_id, checkpoint_role) in by_model.items():
        order, short, label = scenario_meta(scenario_id)
        suffix = CHECKPOINT_SUFFIX.get(checkpoint_role)
        display_short = f"{short}-{suffix}" if suffix else short
        display_label = f"{label} ({suffix})" if suffix else label
        output.append(
            (
                model_key,
                display_short,
                display_label,
                order,
                CHECKPOINT_ORDER.get(checkpoint_role, 99),
            )
        )
    return [
        (model, short, label)
        for model, short, label, _, _ in sorted(output, key=lambda x: (x[3], x[4]))
    ]


def summary_index(
    rows: Sequence[Mapping[str, Any]], policy: str
) -> dict[tuple[str, str, str], float | None]:
    return {
        (str(row["model_key"]), str(row["evaluation_view"]), str(row["metric"])):
        select_mean(row, policy)
        for row in rows
    }


def add_run_footer(fig, report: Mapping[str, Any], policy: str) -> None:
    model = ", ".join(report["models"]["returned"])
    source_manifest = report.get("source_run_manifest", {})
    benchmark_rows = source_manifest.get("cohort", {}).get("benchmark_rows", "?")
    scope = source_manifest.get("scope", {})
    domain = str(scope.get("domain", "unknown")).upper()
    subset = str(scope.get("subset", "unknown"))
    mode = str(report.get("mode", "test"))
    official = bool(report.get("eligible_for_official_benchmark"))
    warning = "" if mode == "full" and official else " · NOT FOR THESIS RESULTS"
    fig.text(
        0.5,
        0.005,
        f"{domain} {subset} · n={benchmark_rows} · {model} · policy={policy}{warning}",
        ha="center",
        fontsize=8,
        color="#444444" if not warning else "#A33A3A",
        fontweight="normal" if not warning else "bold",
    )


def save_figure(fig, stem: Path, formats: Sequence[str], dpi: int) -> list[str]:
    output = []
    for extension in formats:
        path = stem.with_suffix(f".{extension}")
        kwargs: dict[str, Any] = {"bbox_inches": "tight"}
        if extension == "png":
            kwargs["dpi"] = dpi
        fig.savefig(path, **kwargs)
        output.append(path.name)
    return output


def plot_metric_facets(
    model_summary: Sequence[Mapping[str, Any]],
    report: Mapping[str, Any],
    policy: str,
    output_dir: Path,
    formats: Sequence[str],
    dpi: int,
) -> list[str]:
    plt, _ = configure_plotting()
    models = sorted_models(model_summary)
    index = summary_index(model_summary, policy)
    views = sorted({str(row["evaluation_view"]) for row in model_summary})
    fig, axes = plt.subplots(2, 3, figsize=(15.5, 8.4), sharex=True, sharey=True)
    x = np.arange(len(models))
    for ax, (metric, label) in zip(axes.flat, METRICS):
        for view in views:
            values = [index.get((model, view, metric)) for model, _, _ in models]
            y = [np.nan if value is None else value for value in values]
            ax.plot(
                x,
                y,
                marker="o",
                linewidth=2,
                label=view,
                color=VIEW_COLORS.get(view),
            )
        ax.set_title(label)
        ax.set_ylim(-0.15, 5.15)
        ax.set_xticks(x, [short for _, short, _ in models], rotation=0)
        ax.axvline(0, color="#777777", linestyle="--", linewidth=0.9, alpha=0.65)
    axes[0, 0].set_ylabel("Điểm trung bình [0,5]")
    axes[1, 0].set_ylabel("Điểm trung bình [0,5]")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, ncols=max(1, len(labels)), loc="upper center", bbox_to_anchor=(0.5, 0.945))
    fig.suptitle("LLM judge theo từng chiều và kịch bản", y=0.99, fontweight="bold")
    add_run_footer(fig, report, policy)
    fig.tight_layout(rect=(0, 0.035, 1, 0.91))
    paths = save_figure(fig, output_dir / "01_metric_facets_by_model", formats, dpi)
    plt.close(fig)
    return paths


def plot_metric_heatmaps(
    model_summary: Sequence[Mapping[str, Any]],
    report: Mapping[str, Any],
    policy: str,
    output_dir: Path,
    formats: Sequence[str],
    dpi: int,
) -> list[str]:
    plt, sns = configure_plotting()
    models = sorted_models(model_summary)
    index = summary_index(model_summary, policy)
    views = sorted({str(row["evaluation_view"]) for row in model_summary})
    fig, axes = plt.subplots(1, len(views), figsize=(13.5, 5.4), squeeze=False)
    for ax, view in zip(axes.flat, views):
        matrix = np.array(
            [
                [
                    np.nan if index.get((model, view, metric)) is None else index[(model, view, metric)]
                    for metric, _ in METRICS
                ]
                for model, _, _ in models
            ],
            dtype=float,
        )
        sns.heatmap(
            matrix,
            annot=True,
            fmt=".2f",
            vmin=0,
            vmax=5,
            cmap="YlGnBu",
            xticklabels=[label for _, label in METRICS],
            yticklabels=[short for _, short, _ in models],
            ax=ax,
            cbar=view == views[-1],
        )
        ax.set_title(view)
        ax.tick_params(axis="x", rotation=35)
        ax.tick_params(axis="y", rotation=0)
    fig.suptitle("Heatmap điểm theo model/view (domain risk: thấp hơn tốt hơn)", y=1.02)
    add_run_footer(fig, report, policy)
    fig.tight_layout(rect=(0, 0.04, 1, 0.98))
    paths = save_figure(fig, output_dir / "02_metric_heatmaps", formats, dpi)
    plt.close(fig)
    return paths


def plot_p_sweep(
    model_summary: Sequence[Mapping[str, Any]],
    report: Mapping[str, Any],
    policy: str,
    output_dir: Path,
    formats: Sequence[str],
    dpi: int,
) -> list[str]:
    plt, _ = configure_plotting()
    index = summary_index(model_summary, policy)
    scenarios = {
        str(row["scenario_id"]): str(row["model_key"])
        for row in model_summary
        if str(row["scenario_id"]) in P_SWEEP
        and str(row.get("checkpoint_role")) == "last-full-epoch"
    }
    if set(scenarios) != set(P_SWEEP):
        return []
    ordered = sorted(P_SWEEP.items(), key=lambda item: item[1])
    views = sorted({str(row["evaluation_view"]) for row in model_summary})
    fig, axes = plt.subplots(2, 3, figsize=(15.5, 8.2), sharex=True, sharey=True)
    x = [percent for _, percent in ordered]
    for ax, (metric, label) in zip(axes.flat, METRICS):
        for view in views:
            values = [index.get((scenarios[scenario], view, metric)) for scenario, _ in ordered]
            ax.plot(
                x,
                [np.nan if value is None else value for value in values],
                marker="o",
                linewidth=2,
                label=view,
                color=VIEW_COLORS.get(view),
            )
        ax.set_title(label)
        ax.set_ylim(-0.15, 5.15)
        ax.set_xticks(x)
    axes[1, 0].set_xlabel("Tỷ lệ mẫu train có golden context (%)")
    axes[1, 1].set_xlabel("Tỷ lệ mẫu train có golden context (%)")
    axes[1, 2].set_xlabel("Tỷ lệ mẫu train có golden context (%)")
    axes[0, 0].set_ylabel("Điểm trung bình [0,5]")
    axes[1, 0].set_ylabel("Điểm trung bình [0,5]")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, ncols=max(1, len(labels)), loc="upper center", bbox_to_anchor=(0.5, 0.945))
    fig.suptitle("P-sweep S1–S4: độ nhạy theo tỷ lệ golden context", y=0.99)
    add_run_footer(fig, report, policy)
    fig.tight_layout(rect=(0, 0.04, 1, 0.91))
    paths = save_figure(fig, output_dir / "03_p_sweep_3docs", formats, dpi)
    plt.close(fig)
    return paths


def metric_value(
    row: Mapping[str, Any], metric: str, policy: str
) -> float | None:
    usable = (
        bool(row.get(f"diagnostic_{metric}_usable"))
        if policy == "diagnostic"
        else bool(row.get("strict_judge_valid"))
    )
    value = row.get(metric)
    if not usable or value is None:
        return None
    return float(value)


def bootstrap_mean_ci(
    values: Sequence[float], *, replicates: int, seed_key: str
) -> tuple[float, float, float]:
    array = np.asarray(values, dtype=float)
    if not len(array):
        raise ValueError("Không thể bootstrap mảng rỗng.")
    point = float(array.mean())
    if len(array) == 1 or replicates <= 1:
        return point, point, point
    seed = int(hashlib.sha256(seed_key.encode("utf-8")).hexdigest()[:16], 16)
    rng = np.random.default_rng(seed)
    means: list[np.ndarray] = []
    remaining = replicates
    while remaining:
        batch = min(250, remaining)
        indices = rng.integers(0, len(array), size=(batch, len(array)))
        means.append(array[indices].mean(axis=1))
        remaining -= batch
    distribution = np.concatenate(means)
    low, high = np.quantile(distribution, [0.025, 0.975])
    return point, float(low), float(high)


def compute_paired_ablation_rows(
    answer_rows: Sequence[Mapping[str, Any]],
    policy: str,
    bootstrap_replicates: int,
) -> list[dict[str, Any]]:
    index = {
        (
            str(row["scenario_id"]),
            str(row.get("checkpoint_role") or ""),
            str(row["evaluation_view"]),
            str(row["benchmark_id"]),
        ): row
        for row in answer_rows
    }
    benchmark_ids: dict[tuple[str, str, str], set[str]] = defaultdict(set)
    for scenario, checkpoint, view, benchmark_id in index:
        benchmark_ids[(scenario, checkpoint, view)].add(benchmark_id)
    output: list[dict[str, Any]] = []
    roles = ("last-full-epoch", "best-eval-loss")
    views = sorted({str(row["evaluation_view"]) for row in answer_rows})
    for comparison_id, spec in PAIRED_ABLATIONS.items():
        left = str(spec["left"])
        right = str(spec["right"])
        for checkpoint in roles:
            for view in views:
                common = sorted(
                    benchmark_ids.get((left, checkpoint, view), set())
                    & benchmark_ids.get((right, checkpoint, view), set())
                )
                if not common:
                    continue
                for metric, metric_label in METRICS:
                    deltas = []
                    for benchmark_id in common:
                        left_value = metric_value(
                            index[(left, checkpoint, view, benchmark_id)], metric, policy
                        )
                        right_value = metric_value(
                            index[(right, checkpoint, view, benchmark_id)], metric, policy
                        )
                        if left_value is None or right_value is None:
                            continue
                        raw_delta = left_value - right_value
                        # Domain risk đảo chiều: delta dương vẫn luôn có nghĩa
                        # biến thể bên trái tốt hơn biến thể bên phải.
                        deltas.append(-raw_delta if metric == RISK_METRIC[0] else raw_delta)
                    if not deltas:
                        continue
                    mean, low, high = bootstrap_mean_ci(
                        deltas,
                        replicates=bootstrap_replicates,
                        seed_key=(
                            f"{comparison_id}|{checkpoint}|{view}|{metric}|{policy}"
                        ),
                    )
                    output.append(
                        {
                            "comparison_id": comparison_id,
                            "comparison_label": spec["label"],
                            "left_scenario": left,
                            "right_scenario": right,
                            "checkpoint_role": checkpoint,
                            "evaluation_view": view,
                            "metric": metric,
                            "metric_label": metric_label,
                            "paired_n": len(deltas),
                            "benefit_aligned_delta_mean": mean,
                            "ci95_low": low,
                            "ci95_high": high,
                            "positive_favors": left,
                            "score_policy": policy,
                            "bootstrap_replicates": bootstrap_replicates,
                        }
                    )
    return output


def compute_finetuning_vs_base_rows(
    answer_rows: Sequence[Mapping[str, Any]],
    policy: str,
    bootstrap_replicates: int,
) -> list[dict[str, Any]]:
    """So sánh từng cấu hình chính với B0 trên đúng cùng benchmark IDs."""
    index = {
        (
            str(row["scenario_id"]),
            str(row.get("checkpoint_role") or ""),
            str(row["evaluation_view"]),
            str(row["benchmark_id"]),
        ): row
        for row in answer_rows
    }
    ids: dict[tuple[str, str, str], set[str]] = defaultdict(set)
    for scenario, checkpoint, view, benchmark_id in index:
        ids[(scenario, checkpoint, view)].add(benchmark_id)
    output: list[dict[str, Any]] = []
    base_scenario = "B0-BASE"
    base_role = MAIN_SCENARIO_ROLES[base_scenario]
    views = sorted({str(row["evaluation_view"]) for row in answer_rows})
    scenarios = sorted(
        (scenario for scenario in MAIN_SCENARIO_ROLES if scenario != base_scenario),
        key=lambda scenario: scenario_meta(scenario)[0],
    )
    for scenario in scenarios:
        checkpoint = MAIN_SCENARIO_ROLES[scenario]
        for view in views:
            common = sorted(
                ids.get((scenario, checkpoint, view), set())
                & ids.get((base_scenario, base_role, view), set())
            )
            if not common:
                continue
            for metric, metric_label in METRICS:
                deltas: list[float] = []
                for benchmark_id in common:
                    candidate = metric_value(
                        index[(scenario, checkpoint, view, benchmark_id)], metric, policy
                    )
                    base = metric_value(
                        index[(base_scenario, base_role, view, benchmark_id)], metric, policy
                    )
                    if candidate is None or base is None:
                        continue
                    raw_delta = candidate - base
                    deltas.append(-raw_delta if metric == RISK_METRIC[0] else raw_delta)
                if not deltas:
                    continue
                mean, low, high = bootstrap_mean_ci(
                    deltas,
                    replicates=bootstrap_replicates,
                    seed_key=f"finetune-base|{scenario}|{view}|{metric}|{policy}",
                )
                output.append(
                    {
                        "scenario_id": scenario,
                        "scenario_short": scenario_meta(scenario)[1],
                        "scenario_label": scenario_meta(scenario)[2],
                        "checkpoint_role": checkpoint,
                        "base_scenario": base_scenario,
                        "evaluation_view": view,
                        "metric": metric,
                        "metric_label": metric_label,
                        "paired_n": len(deltas),
                        "benefit_aligned_delta_mean": mean,
                        "ci95_low": low,
                        "ci95_high": high,
                        "positive_favors": scenario,
                        "score_policy": policy,
                        "bootstrap_replicates": bootstrap_replicates,
                    }
                )
    return output


def compute_r5_vs_r3_rows(
    answer_rows: Sequence[Mapping[str, Any]],
    policy: str,
    bootstrap_replicates: int,
) -> list[dict[str, Any]]:
    """Đo paired delta khi tăng context lúc infer từ R3 lên R5."""
    index = {
        (
            str(row["scenario_id"]),
            str(row.get("checkpoint_role") or ""),
            str(row["evaluation_view"]),
            str(row["benchmark_id"]),
        ): row
        for row in answer_rows
    }
    output: list[dict[str, Any]] = []
    for scenario in sorted(MAIN_SCENARIO_ROLES, key=lambda item: scenario_meta(item)[0]):
        checkpoint = MAIN_SCENARIO_ROLES[scenario]
        r3_ids = {
            benchmark_id
            for candidate, role, view, benchmark_id in index
            if candidate == scenario and role == checkpoint and view == "R3"
        }
        r5_ids = {
            benchmark_id
            for candidate, role, view, benchmark_id in index
            if candidate == scenario and role == checkpoint and view == "R5"
        }
        common = sorted(r3_ids & r5_ids)
        if not common:
            continue
        for metric, metric_label in METRICS:
            deltas: list[float] = []
            for benchmark_id in common:
                r3 = metric_value(
                    index[(scenario, checkpoint, "R3", benchmark_id)], metric, policy
                )
                r5 = metric_value(
                    index[(scenario, checkpoint, "R5", benchmark_id)], metric, policy
                )
                if r3 is None or r5 is None:
                    continue
                raw_delta = r5 - r3
                deltas.append(-raw_delta if metric == RISK_METRIC[0] else raw_delta)
            if not deltas:
                continue
            mean, low, high = bootstrap_mean_ci(
                deltas,
                replicates=bootstrap_replicates,
                seed_key=f"r5-r3|{scenario}|{metric}|{policy}",
            )
            output.append(
                {
                    "scenario_id": scenario,
                    "scenario_short": scenario_meta(scenario)[1],
                    "scenario_label": scenario_meta(scenario)[2],
                    "checkpoint_role": checkpoint,
                    "evaluation_view_left": "R5",
                    "evaluation_view_right": "R3",
                    "metric": metric,
                    "metric_label": metric_label,
                    "paired_n": len(deltas),
                    "benefit_aligned_delta_mean": mean,
                    "ci95_low": low,
                    "ci95_high": high,
                    "positive_favors": "R5",
                    "score_policy": policy,
                    "bootstrap_replicates": bootstrap_replicates,
                }
            )
    return output


def _plot_delta_heatmaps(
    rows: Sequence[Mapping[str, Any]],
    *,
    panel_field: str | None,
    title: str,
    colorbar_label: str,
    stem: str,
    report: Mapping[str, Any],
    policy: str,
    output_dir: Path,
    formats: Sequence[str],
    dpi: int,
) -> list[str]:
    if not rows:
        return []
    panels = (
        sorted({str(row[panel_field]) for row in rows}) if panel_field else ["all"]
    )
    scenarios = sorted(
        {str(row["scenario_id"]) for row in rows},
        key=lambda scenario: scenario_meta(scenario)[0],
    )
    metric_names = [metric for metric, _ in METRICS]
    metric_labels = [label.replace(" (thấp hơn tốt hơn)", "") for _, label in METRICS]
    absolute_max = max(
        abs(float(row["benefit_aligned_delta_mean"])) for row in rows
    )
    limit = max(0.1, absolute_max * 1.12)
    plt, sns = configure_plotting()
    fig, axes = plt.subplots(
        1,
        len(panels),
        figsize=(8.2 * len(panels), max(5.4, 0.55 * len(scenarios) + 2.2)),
        squeeze=False,
    )
    for ax, panel in zip(axes.flat, panels):
        selected = [
            row
            for row in rows
            if panel_field is None or str(row[panel_field]) == panel
        ]
        indexed = {
            (str(row["scenario_id"]), str(row["metric"])): row for row in selected
        }
        matrix = np.full((len(scenarios), len(metric_names)), np.nan)
        annotations = np.full(matrix.shape, "", dtype=object)
        for row_index, scenario in enumerate(scenarios):
            for column, metric in enumerate(metric_names):
                row = indexed.get((scenario, metric))
                if row is None:
                    continue
                mean = float(row["benefit_aligned_delta_mean"])
                low = float(row["ci95_low"])
                high = float(row["ci95_high"])
                significant = low > 0 or high < 0
                matrix[row_index, column] = mean
                annotations[row_index, column] = f"{mean:+.2f}{'*' if significant else ''}"
        sns.heatmap(
            matrix,
            annot=annotations,
            fmt="",
            vmin=-limit,
            vmax=limit,
            center=0,
            cmap="RdBu",
            xticklabels=metric_labels,
            yticklabels=[scenario_meta(scenario)[1] for scenario in scenarios],
            linewidths=0.5,
            linecolor="white",
            cbar=ax is axes.flat[-1],
            cbar_kws={"label": colorbar_label},
            ax=ax,
        )
        ax.set_title(panel if panel_field else "Paired comparison")
        ax.tick_params(axis="x", rotation=35)
        ax.tick_params(axis="y", rotation=0)
        ax.set_xlabel("")
        ax.set_ylabel("Kịch bản")
    fig.suptitle(title, y=0.995, fontweight="bold")
    fig.text(
        0.5,
        0.055,
        "* = paired bootstrap CI 95% không cắt 0; delta đã căn chiều lợi ích.",
        ha="center",
        fontsize=9,
    )
    add_run_footer(fig, report, policy)
    fig.tight_layout(rect=(0, 0.09, 1, 0.94))
    paths = save_figure(fig, output_dir / stem, formats, dpi)
    plt.close(fig)
    return paths


def plot_finetuning_vs_base(
    rows: Sequence[Mapping[str, Any]],
    report: Mapping[str, Any],
    policy: str,
    output_dir: Path,
    formats: Sequence[str],
    dpi: int,
) -> list[str]:
    return _plot_delta_heatmaps(
        rows,
        panel_field="evaluation_view",
        title="Hiệu quả fine-tuning so với B0 base (paired delta, CI 95%)",
        colorbar_label="Dương = fine-tuned model tốt hơn B0",
        stem="10_finetuning_gain_vs_base_paired_delta",
        report=report,
        policy=policy,
        output_dir=output_dir,
        formats=formats,
        dpi=dpi,
    )


def plot_r5_vs_r3(
    rows: Sequence[Mapping[str, Any]],
    report: Mapping[str, Any],
    policy: str,
    output_dir: Path,
    formats: Sequence[str],
    dpi: int,
) -> list[str]:
    return _plot_delta_heatmaps(
        rows,
        panel_field=None,
        title="Tăng context lúc infer: R5 so với R3 (paired delta, CI 95%)",
        colorbar_label="Dương = R5 tốt hơn R3",
        stem="11_r5_vs_r3_paired_delta",
        report=report,
        policy=policy,
        output_dir=output_dir,
        formats=formats,
        dpi=dpi,
    )


def _plot_delta_panels(
    rows: Sequence[Mapping[str, Any]],
    *,
    comparison_ids: Sequence[str],
    series_field: str,
    series_order: Sequence[str],
    series_labels: Mapping[str, str],
    series_colors: Mapping[str, str],
    title: str,
    stem: str,
    report: Mapping[str, Any],
    policy: str,
    output_dir: Path,
    formats: Sequence[str],
    dpi: int,
) -> list[str]:
    selected = [row for row in rows if row["comparison_id"] in comparison_ids]
    views = sorted({str(row["evaluation_view"]) for row in selected})
    if not selected or not views:
        return []
    plt, _ = configure_plotting()
    fig, axes = plt.subplots(1, len(views), figsize=(7.0 * len(views), 5.8), sharey=True, squeeze=False)
    metric_names = [metric for metric, _ in METRICS]
    metric_labels = [label for _, label in METRICS]
    y = np.arange(len(metric_names))
    offsets = np.linspace(-0.16, 0.16, max(len(series_order), 1))
    for ax, view in zip(axes.flat, views):
        for offset, series in zip(offsets, series_order):
            indexed = {
                str(row["metric"]): row
                for row in selected
                if str(row["evaluation_view"]) == view
                and str(row[series_field]) == series
            }
            if set(indexed) != set(metric_names):
                continue
            means = np.array(
                [float(indexed[metric]["benefit_aligned_delta_mean"]) for metric in metric_names]
            )
            lows = np.array([float(indexed[metric]["ci95_low"]) for metric in metric_names])
            highs = np.array([float(indexed[metric]["ci95_high"]) for metric in metric_names])
            ax.errorbar(
                means,
                y + offset,
                xerr=np.vstack([means - lows, highs - means]),
                fmt="o",
                capsize=3,
                linewidth=1.6,
                markersize=6,
                label=series_labels.get(series, series),
                color=series_colors.get(series),
            )
        ax.axvline(0, color="#333333", linewidth=1.0, linestyle="--")
        ax.set_title(view)
        ax.set_xlabel("Paired delta đã căn chiều (dương = biến thể bên trái tốt hơn)")
        ax.set_yticks(y, metric_labels)
        ax.invert_yaxis()
    axes[0, 0].set_ylabel("Metric")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, ncols=max(1, len(labels)), loc="upper center", bbox_to_anchor=(0.5, 0.94))
    fig.suptitle(title, y=0.995, fontweight="bold")
    add_run_footer(fig, report, policy)
    fig.tight_layout(rect=(0, 0.04, 1, 0.89))
    paths = save_figure(fig, output_dir / stem, formats, dpi)
    plt.close(fig)
    return paths


def plot_cot_ablation(
    paired_rows: Sequence[Mapping[str, Any]],
    report: Mapping[str, Any],
    policy: str,
    output_dir: Path,
    formats: Sequence[str],
    dpi: int,
) -> list[str]:
    return _plot_delta_panels(
        paired_rows,
        comparison_ids=("cot_vs_answer_only",),
        series_field="checkpoint_role",
        series_order=("last-full-epoch", "best-eval-loss"),
        series_labels={"last-full-epoch": "Last full epoch", "best-eval-loss": "Best eval loss"},
        series_colors={"last-full-epoch": "#4C78A8", "best-eval-loss": "#F58518"},
        title="CoT ablation: S6 CoT+A so với S7 Answer-only (paired 95% CI)",
        stem="06_cot_vs_answer_only_paired_delta",
        report=report,
        policy=policy,
        output_dir=output_dir,
        formats=formats,
        dpi=dpi,
    )


def plot_train_document_ablation(
    paired_rows: Sequence[Mapping[str, Any]],
    report: Mapping[str, Any],
    policy: str,
    output_dir: Path,
    formats: Sequence[str],
    dpi: int,
) -> list[str]:
    rows = [
        row
        for row in paired_rows
        if row["checkpoint_role"] == "last-full-epoch"
    ]
    return _plot_delta_panels(
        rows,
        comparison_ids=("p100_5docs_vs_3docs", "p80_5docs_vs_3docs"),
        series_field="comparison_id",
        series_order=("p100_5docs_vs_3docs", "p80_5docs_vs_3docs"),
        series_labels={
            "p100_5docs_vs_3docs": "P100: 5D − 3D",
            "p80_5docs_vs_3docs": "P80: 5D − 3D",
        },
        series_colors={
            "p100_5docs_vs_3docs": "#54A24B",
            "p80_5docs_vs_3docs": "#B279A2",
        },
        title="Ablation số document train: 5D so với 3D (last epoch, paired 95% CI)",
        stem="07_train_document_count_paired_delta",
        report=report,
        policy=policy,
        output_dir=output_dir,
        formats=formats,
        dpi=dpi,
    )


def parse_view_top_k(view: str) -> int | None:
    match = re.fullmatch(r"[VR](\d+)(?:[-_].*)?", view, flags=re.IGNORECASE)
    return int(match.group(1)) if match else None


def plot_test_document_robustness(
    model_summary: Sequence[Mapping[str, Any]],
    report: Mapping[str, Any],
    policy: str,
    output_dir: Path,
    formats: Sequence[str],
    dpi: int,
) -> list[str]:
    selected_scenarios = (
        "B0-BASE",
        "S2-PMIX-P80-3DOCS",
        "S6-PMIX-P80-5DOCS",
        "S7-PMIX-P80-5DOCS-A",
    )
    eligible = [
        row
        for row in model_summary
        if str(row["scenario_id"]) in selected_scenarios
        and parse_view_top_k(str(row["evaluation_view"])) is not None
        and str(row.get("checkpoint_role") or "")
        in {"base-model", "last-full-epoch"}
    ]
    top_ks = sorted(
        {
            parse_view_top_k(str(row["evaluation_view"]))
            for row in eligible
            if parse_view_top_k(str(row["evaluation_view"])) is not None
        }
    )
    if len(top_ks) < 2:
        return []
    plt, _ = configure_plotting()
    fig, axes = plt.subplots(2, 3, figsize=(15.5, 8.3), sharex=True, sharey=True)
    colors = {
        "B0-BASE": "#777777",
        "S2-PMIX-P80-3DOCS": "#4C78A8",
        "S6-PMIX-P80-5DOCS": "#54A24B",
        "S7-PMIX-P80-5DOCS-A": "#E45756",
    }
    labels = {
        "B0-BASE": "B0 base",
        "S2-PMIX-P80-3DOCS": "S2 train 3D CoT+A",
        "S6-PMIX-P80-5DOCS": "S6 train 5D CoT+A",
        "S7-PMIX-P80-5DOCS-A": "S7 train 5D Answer-only",
    }
    for ax, (metric, metric_label) in zip(axes.flat, METRICS):
        for scenario in selected_scenarios:
            data = sorted(
                [
                    row
                    for row in eligible
                    if str(row["scenario_id"]) == scenario
                    and str(row["metric"]) == metric
                ],
                key=lambda row: parse_view_top_k(str(row["evaluation_view"])) or 0,
            )
            if len(data) < 2:
                continue
            values = [select_mean(row, policy) for row in data]
            ax.plot(
                [parse_view_top_k(str(row["evaluation_view"])) for row in data],
                [np.nan if value is None else value for value in values],
                marker="o",
                linewidth=2,
                linestyle="--" if scenario == "B0-BASE" else "-",
                color=colors[scenario],
                label=labels[scenario],
            )
        ax.set_title(metric_label)
        ax.set_xticks(top_ks)
        ax.set_xlabel("Số document lúc test (Top-k)")
        ax.set_ylim(-0.15, 5.15)
    axes[0, 0].set_ylabel("Điểm trung bình [0,5]")
    axes[1, 0].set_ylabel("Điểm trung bình [0,5]")
    handles, legend_labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, legend_labels, ncols=4, loc="upper center", bbox_to_anchor=(0.5, 0.945))
    fig.suptitle("Độ bền theo Top-k — thiết kế tương ứng RAFT Figure 6", y=0.995)
    add_run_footer(fig, report, policy)
    fig.tight_layout(rect=(0, 0.04, 1, 0.90))
    paths = save_figure(fig, output_dir / "08_test_document_topk_robustness_raft_style", formats, dpi)
    plt.close(fig)
    return paths


def compute_context_stratified_p_sweep(
    answer_rows: Sequence[Mapping[str, Any]],
    policy: str,
    bootstrap_replicates: int,
) -> list[dict[str, Any]]:
    strata = ("insufficient", "partial", "sufficient")
    output: list[dict[str, Any]] = []
    for scenario, percent in sorted(P_SWEEP.items(), key=lambda item: item[1]):
        for view in sorted({str(row["evaluation_view"]) for row in answer_rows}):
            for stratum in strata:
                selected = [
                    row
                    for row in answer_rows
                    if str(row["scenario_id"]) == scenario
                    and str(row.get("checkpoint_role") or "") == "last-full-epoch"
                    and str(row["evaluation_view"]) == view
                    and str(row.get("context_sufficiency")) == stratum
                ]
                for metric, metric_label in METRICS:
                    values = [
                        value
                        for row in selected
                        if (value := metric_value(row, metric, policy)) is not None
                    ]
                    if not values:
                        continue
                    mean, low, high = bootstrap_mean_ci(
                        values,
                        replicates=bootstrap_replicates,
                        seed_key=f"p-sweep|{scenario}|{view}|{stratum}|{metric}|{policy}",
                    )
                    output.append(
                        {
                            "scenario_id": scenario,
                            "gold_percent": percent,
                            "checkpoint_role": "last-full-epoch",
                            "evaluation_view": view,
                            "context_sufficiency": stratum,
                            "metric": metric,
                            "metric_label": metric_label,
                            "n": len(values),
                            "mean": mean,
                            "ci95_low": low,
                            "ci95_high": high,
                            "score_policy": policy,
                            "bootstrap_replicates": bootstrap_replicates,
                        }
                    )
    return output


def plot_context_stratified_p_sweep(
    rows: Sequence[Mapping[str, Any]],
    report: Mapping[str, Any],
    policy: str,
    output_dir: Path,
    formats: Sequence[str],
    dpi: int,
) -> list[str]:
    plotted_metrics = (
        ("correctness", "Correctness"),
        ("faithfulness", "Faithfulness"),
        ("noise_resistance", "Noise resistance"),
    )
    views = sorted({str(row["evaluation_view"]) for row in rows})
    if not rows or not views:
        return []
    plt, _ = configure_plotting()
    fig, axes = plt.subplots(len(views), 3, figsize=(15.5, 4.2 * len(views)), sharex=True, sharey=True, squeeze=False)
    colors = {
        "insufficient": LABEL_COLORS["insufficient"],
        "partial": LABEL_COLORS["partial"],
        "sufficient": LABEL_COLORS["sufficient"],
    }
    for row_index, view in enumerate(views):
        for column, (metric, metric_label) in enumerate(plotted_metrics):
            ax = axes[row_index, column]
            for stratum in ("insufficient", "partial", "sufficient"):
                data = sorted(
                    [
                        row
                        for row in rows
                        if str(row["evaluation_view"]) == view
                        and str(row["context_sufficiency"]) == stratum
                        and str(row["metric"]) == metric
                    ],
                    key=lambda row: int(row["gold_percent"]),
                )
                if not data:
                    continue
                x = np.array([int(row["gold_percent"]) for row in data])
                means = np.array([float(row["mean"]) for row in data])
                lows = np.array([float(row["ci95_low"]) for row in data])
                highs = np.array([float(row["ci95_high"]) for row in data])
                label = LABEL_VI[stratum]
                ax.errorbar(
                    x,
                    means,
                    yerr=np.vstack([means - lows, highs - means]),
                    marker="o",
                    capsize=3,
                    linewidth=1.8,
                    label=label,
                    color=colors[stratum],
                )
            ax.set_title(f"{view} · {metric_label}")
            ax.set_xticks([40, 60, 80, 100])
            ax.set_ylim(-0.15, 5.15)
            ax.set_xlabel("Tỷ lệ train có golden context (%)")
    for ax in axes[:, 0]:
        ax.set_ylabel("Điểm trung bình [0,5]")
    handles, legend_labels = axes[0, -1].get_legend_handles_labels()
    fig.legend(handles, legend_labels, ncols=3, loc="upper center", bbox_to_anchor=(0.5, 0.96))
    fig.suptitle(
        "P-sweep phân tầng theo mức đủ của context truy xuất (95% CI; n trong CSV)",
        y=0.995,
    )
    add_run_footer(fig, report, policy)
    fig.tight_layout(rect=(0, 0.04, 1, 0.92))
    paths = save_figure(fig, output_dir / "09_p_sweep_by_context_sufficiency", formats, dpi)
    plt.close(fig)
    return paths


def plot_context_distribution(
    context_rows: Sequence[Mapping[str, Any]],
    report: Mapping[str, Any],
    policy: str,
    output_dir: Path,
    formats: Sequence[str],
    dpi: int,
) -> tuple[list[str], list[dict[str, Any]]]:
    plt, _ = configure_plotting()
    grouped: dict[str, Counter[str]] = defaultdict(Counter)
    for row in context_rows:
        usable = (
            row.get("diagnostic_context_sufficiency_score_usable")
            if policy == "diagnostic"
            else row.get("strict_judge_valid")
        )
        if usable and row.get("context_sufficiency") in LABEL_ORDER:
            grouped[str(row["evaluation_view"])][str(row["context_sufficiency"])] += 1
    views = sorted(grouped)
    if not views:
        return [], []
    fig, ax = plt.subplots(figsize=(8.5, 5.1))
    bottom = np.zeros(len(views))
    rows: list[dict[str, Any]] = []
    for label in LABEL_ORDER:
        values = []
        for view in views:
            total = sum(grouped[view].values())
            count = grouped[view][label]
            percent = count / total if total else 0.0
            values.append(percent)
            rows.append(
                {
                    "evaluation_view": view,
                    "context_sufficiency": label,
                    "count": count,
                    "total": total,
                    "rate": percent,
                    "score_policy": policy,
                }
            )
        ax.bar(
            views,
            values,
            bottom=bottom,
            label=LABEL_VI[label],
            color=LABEL_COLORS[label],
        )
        bottom += np.array(values)
    ax.set_ylim(0, 1)
    ax.set_ylabel("Tỷ lệ câu hỏi")
    ax.set_title("Mức đầy đủ của context truy xuất R3/R5")
    ax.legend(ncols=2, loc="upper center", bbox_to_anchor=(0.5, 1.0))
    add_run_footer(fig, report, policy)
    fig.tight_layout(rect=(0, 0.04, 1, 0.94))
    paths = save_figure(fig, output_dir / "04_context_sufficiency_distribution", formats, dpi)
    plt.close(fig)
    return paths, rows


def plot_coverage(
    answer_rows: Sequence[Mapping[str, Any]],
    report: Mapping[str, Any],
    output_dir: Path,
    formats: Sequence[str],
    dpi: int,
) -> tuple[list[str], list[dict[str, Any]]]:
    plt, _ = configure_plotting()
    grouped: dict[tuple[str, str, str], list[Mapping[str, Any]]] = defaultdict(list)
    metadata: dict[str, tuple[str, str]] = {}
    for row in answer_rows:
        model = str(row["model_key"])
        view = str(row["evaluation_view"])
        scenario = str(row["scenario_id"])
        grouped[(model, view, scenario)].append(row)
        metadata[model] = (scenario, str(row.get("checkpoint_role") or ""))
    models = sorted(
        metadata,
        key=lambda model: (
            scenario_meta(metadata[model][0])[0],
            CHECKPOINT_ORDER.get(metadata[model][1], 99),
        ),
    )
    views = sorted({key[1] for key in grouped})
    x = np.arange(len(models))
    width = 0.34
    fig, axes = plt.subplots(1, len(views), figsize=(12.5, 4.8), sharey=True, squeeze=False)
    coverage_rows: list[dict[str, Any]] = []
    for ax, view in zip(axes.flat, views):
        strict_rates = []
        diagnostic_rates = []
        for model in models:
            scenario, checkpoint_role = metadata[model]
            rows = grouped[(model, view, scenario)]
            total = len(rows)
            strict = sum(bool(row["strict_judge_valid"]) for row in rows)
            diagnostic = sum(bool(row["diagnostic_correctness_usable"]) for row in rows)
            strict_rates.append(strict / total)
            diagnostic_rates.append(diagnostic / total)
            coverage_rows.append(
                {
                    "model_key": model,
                    "scenario_id": scenario,
                    "checkpoint_role": checkpoint_role,
                    "evaluation_view": view,
                    "rows_total": total,
                    "strict_valid_n": strict,
                    "strict_valid_rate": strict / total,
                    "diagnostic_correctness_n": diagnostic,
                    "diagnostic_correctness_rate": diagnostic / total,
                }
            )
        ax.bar(x - width / 2, strict_rates, width, label="Strict valid", color="#E45756")
        ax.bar(x + width / 2, diagnostic_rates, width, label="Diagnostic score usable", color="#54A24B")
        ax.set_title(view)
        labels = []
        for model in models:
            scenario, checkpoint_role = metadata[model]
            short = scenario_meta(scenario)[1]
            suffix = CHECKPOINT_SUFFIX.get(checkpoint_role)
            labels.append(f"{short}-{suffix}" if suffix else short)
        ax.set_xticks(x, labels, rotation=45, ha="right")
        ax.set_ylim(0, 1.08)
    axes[0, 0].set_ylabel("Coverage")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, ncols=2, loc="upper center", bbox_to_anchor=(0.5, 0.97))
    fig.suptitle("Coverage strict so với diagnostic salvage", y=1.04)
    add_run_footer(fig, report, "coverage")
    fig.tight_layout(rect=(0, 0.04, 1, 0.91))
    paths = save_figure(fig, output_dir / "05_score_coverage", formats, dpi)
    plt.close(fig)
    return paths, coverage_rows


def build_eda(
    parsed_dir: Path,
    output_dir: Path,
    *,
    score_policy: str = "diagnostic",
    formats: Sequence[str] = ("png", "pdf"),
    dpi: int = 240,
    bootstrap_replicates: int = 2000,
) -> dict[str, Any]:
    parsed_dir = parsed_dir.resolve()
    report_path = parsed_dir / "ingest_report.json"
    if not report_path.is_file():
        raise FileNotFoundError(report_path)
    report = json.loads(report_path.read_text(encoding="utf-8"))
    if (
        report.get("mode") == "full"
        and report.get("failure_score_policy")
        and score_policy != "diagnostic"
    ):
        raise ValueError(
            "Official full run có failure penalty phải dùng --score-policy diagnostic."
        )
    answer_path = parsed_dir / "answer_judge_results.parquet"
    context_path = parsed_dir / "context_judge_results.parquet"
    model_summary_path = parsed_dir / "model_metric_summary.parquet"
    answer_rows = read_rows(answer_path)
    context_rows = read_rows(context_path)
    model_summary = read_rows(model_summary_path)
    audit = validate_inputs(answer_rows, context_rows, model_summary, report)

    allowed_formats = {"png", "pdf", "svg"}
    formats = tuple(dict.fromkeys(formats))
    if not formats or set(formats) - allowed_formats:
        raise ValueError(f"Formats chỉ nhận {sorted(allowed_formats)}.")
    if bootstrap_replicates < 1:
        raise ValueError("--bootstrap-replicates phải >= 1.")
    if output_dir.exists():
        raise FileExistsError(f"Output directory đã tồn tại: {output_dir}")
    output_dir.mkdir(parents=True)

    artifacts: list[str] = []
    artifacts += plot_metric_facets(model_summary, report, score_policy, output_dir, formats, dpi)
    artifacts += plot_metric_heatmaps(model_summary, report, score_policy, output_dir, formats, dpi)
    artifacts += plot_p_sweep(model_summary, report, score_policy, output_dir, formats, dpi)
    context_paths, context_distribution = plot_context_distribution(
        context_rows, report, score_policy, output_dir, formats, dpi
    )
    artifacts += context_paths
    coverage_paths, coverage_rows = plot_coverage(
        answer_rows, report, output_dir, formats, dpi
    )
    artifacts += coverage_paths

    paired_ablation_rows = compute_paired_ablation_rows(
        answer_rows, score_policy, bootstrap_replicates
    )
    artifacts += plot_cot_ablation(
        paired_ablation_rows,
        report,
        score_policy,
        output_dir,
        formats,
        dpi,
    )
    artifacts += plot_train_document_ablation(
        paired_ablation_rows,
        report,
        score_policy,
        output_dir,
        formats,
        dpi,
    )
    artifacts += plot_test_document_robustness(
        model_summary,
        report,
        score_policy,
        output_dir,
        formats,
        dpi,
    )
    context_stratified_rows = compute_context_stratified_p_sweep(
        answer_rows, score_policy, bootstrap_replicates
    )
    artifacts += plot_context_stratified_p_sweep(
        context_stratified_rows,
        report,
        score_policy,
        output_dir,
        formats,
        dpi,
    )
    finetuning_vs_base_rows = compute_finetuning_vs_base_rows(
        answer_rows, score_policy, bootstrap_replicates
    )
    artifacts += plot_finetuning_vs_base(
        finetuning_vs_base_rows,
        report,
        score_policy,
        output_dir,
        formats,
        dpi,
    )
    r5_vs_r3_rows = compute_r5_vs_r3_rows(
        answer_rows, score_policy, bootstrap_replicates
    )
    artifacts += plot_r5_vs_r3(
        r5_vs_r3_rows,
        report,
        score_policy,
        output_dir,
        formats,
        dpi,
    )

    write_csv(output_dir / "model_metric_summary.csv", model_summary)
    write_csv(output_dir / "context_sufficiency_distribution.csv", context_distribution)
    write_csv(output_dir / "score_coverage.csv", coverage_rows)
    artifacts += [
        "model_metric_summary.csv",
        "context_sufficiency_distribution.csv",
        "score_coverage.csv",
    ]
    if paired_ablation_rows:
        write_csv(output_dir / "paired_ablation_summary.csv", paired_ablation_rows)
        artifacts.append("paired_ablation_summary.csv")
    if context_stratified_rows:
        write_csv(
            output_dir / "context_stratified_p_sweep.csv", context_stratified_rows
        )
        artifacts.append("context_stratified_p_sweep.csv")
    if finetuning_vs_base_rows:
        write_csv(
            output_dir / "finetuning_vs_base_summary.csv", finetuning_vs_base_rows
        )
        artifacts.append("finetuning_vs_base_summary.csv")
    if r5_vs_r3_rows:
        write_csv(output_dir / "r5_vs_r3_summary.csv", r5_vs_r3_rows)
        artifacts.append("r5_vs_r3_summary.csv")
    is_official = bool(report.get("eligible_for_official_benchmark"))
    mode = str(report.get("mode", "test"))
    manifest = {
        "eda_version": EDA_VERSION,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "score_policy": score_policy,
        "bootstrap_replicates": bootstrap_replicates,
        "mode": mode,
        "eligible_for_official_benchmark": is_official,
        "warning": (
            None
            if is_official
            else "LLM judge test-local diagnostic; NOT FOR THESIS RESULTS"
        ),
        "source": {
            "parsed_dir": str(parsed_dir),
            "ingest_report_sha256": sha256_file(report_path),
            "answer_results_sha256": sha256_file(answer_path),
            "context_results_sha256": sha256_file(context_path),
            "model_summary_sha256": sha256_file(model_summary_path),
            "openai_batch_id": report["openai_batch_id"],
            "parser_version": report["parser_version"],
            "returned_models": report["models"]["returned"],
        },
        "audit": audit,
        "artifacts": sorted(artifacts),
    }
    returned_models = ", ".join(report["models"]["returned"])
    source_manifest = report.get("source_run_manifest", {})
    benchmark_rows = source_manifest.get("cohort", {}).get(
        "benchmark_rows", "unknown"
    )
    scope = source_manifest.get("scope", {})
    domain = str(scope.get("domain", "unknown")).upper()
    subset = str(scope.get("subset", "unknown"))
    request_rows = report.get("counts", {}).get("manifest_rows", "unknown")
    purpose = (
        "Đây là full official run đủ điều kiện dùng trong luận văn."
        if is_official
        else "Đây là test/diagnostic run, không dùng trực tiếp làm kết quả luận văn."
    )
    readme = (
        "# LLM judge EDA\n\n"
        f"Kết quả dùng `{returned_models}` trên fixed cohort "
        f"`{benchmark_rows}` {domain} {subset} IDs. {purpose}\n\n"
        f"- Mode: `{mode}`\n"
        f"- Score policy: `{score_policy}`\n"
        f"- Batch: `{report['openai_batch_id']}`\n"
        f"- Parser: `{report['parser_version']}`\n"
        f"- Strict valid: `{report['counts']['completed_judge_rows']}/{request_rows}`\n"
        f"- Penalized failure rows: "
        f"`{report['counts'].get('penalized_failure_rows', 0)}`\n"
        f"- Failure score policy: "
        f"`{report.get('failure_score_policy', 'none')}`\n"
        f"- Paired bootstrap: `{bootstrap_replicates}` lần; CI 95%.\n"
        "- `domain_risk`: điểm thấp hơn tốt hơn; các metric còn lại: cao hơn tốt hơn.\n"
        "- Paired delta ở Figure 06–07 đã căn chiều: giá trị dương luôn ủng hộ "
        "biến thể ghi bên trái.\n"
        "- Figure 08 chỉ có R3/R5 nên là kiểm tra độ nhạy hai mốc Top-k, chưa phải "
        "sweep R1–R10 đầy đủ như RAFT Figure 6.\n"
        "- Figure 09 phân tầng theo context judge; luôn đọc CI cùng `n`, đặc biệt "
        "nhóm insufficient/partial nhỏ hơn nhiều nhóm sufficient.\n"
        "- Figure 10 là paired delta giữa từng cấu hình chính và B0; số dương "
        "luôn có nghĩa fine-tuned model tốt hơn base.\n"
        "- Figure 11 là paired delta R5 − R3; số dương luôn có nghĩa R5 tốt hơn "
        "R3. Dấu `*` ở Figure 10–11 nghĩa là CI 95% không cắt 0.\n"
    )
    (output_dir / "README.md").write_text(readme, encoding="utf-8")
    manifest["artifacts"] += ["eda_manifest.json", "README.md"]
    manifest_path = output_dir / "eda_manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, sort_keys=True, indent=2) + "\n",
        encoding="utf-8",
    )
    return manifest


def main() -> None:
    args = parse_args()
    parsed_dir = Path(args.parsed_dir)
    output_dir = (
        Path(args.output_dir)
        if args.output_dir
        else Path("benchmark_artifacts/eda/llm") / parsed_dir.name
    )
    formats = tuple(item.strip().lower() for item in args.formats.split(",") if item.strip())
    manifest = build_eda(
        parsed_dir,
        output_dir,
        score_policy=args.score_policy,
        formats=formats,
        dpi=args.dpi,
        bootstrap_replicates=args.bootstrap_replicates,
    )
    print(
        "LLM EDA: PASS; "
        f"artifacts={len(manifest['artifacts'])}; output={output_dir.resolve()}"
    )


if __name__ == "__main__":
    main()
