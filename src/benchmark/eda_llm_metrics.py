"""Tạo EDA từ output LLM-as-a-Judge đã parse.

Script tự nhận diện ``test`` hoặc ``full`` từ ``ingest_report.json``. Test run
luôn mang watermark ``NOT FOR THESIS RESULTS``; full run chỉ được xem là
official khi parser xác nhận đúng judge snapshot đã khóa và không còn failure.
Script không gọi API, không ghi Hugging Face và không tạo weighted overall
score.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import tempfile
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pyarrow.parquet as pq


EDA_VERSION = "vi_raft_llm_judge_eda_v3"
SUPPORTED_PARSER_VERSIONS = {
    "vi_raft_llm_judge_ingest_e5_2_v2",
    "vi_raft_llm_judge_ingest_v3",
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
        help="Diagnostic tận dụng từng metric hợp lệ; strict chỉ dùng judge_status=completed.",
    )
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--formats", default="png,pdf")
    parser.add_argument("--dpi", type=int, default=240)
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
            "Full EDA yêu cầu official ingest không failure; hãy repair rồi parse lại."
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
) -> dict[str, Any]:
    parsed_dir = parsed_dir.resolve()
    report_path = parsed_dir / "ingest_report.json"
    if not report_path.is_file():
        raise FileNotFoundError(report_path)
    report = json.loads(report_path.read_text(encoding="utf-8"))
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

    write_csv(output_dir / "model_metric_summary.csv", model_summary)
    write_csv(output_dir / "context_sufficiency_distribution.csv", context_distribution)
    write_csv(output_dir / "score_coverage.csv", coverage_rows)
    artifacts += [
        "model_metric_summary.csv",
        "context_sufficiency_distribution.csv",
        "score_coverage.csv",
    ]
    is_official = bool(report.get("eligible_for_official_benchmark"))
    mode = str(report.get("mode", "test"))
    manifest = {
        "eda_version": EDA_VERSION,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "score_policy": score_policy,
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
        f"- Diagnostic partial rows: `{report['counts']['diagnostic_partial_rows']}`\n"
        "- `domain_risk`: điểm thấp hơn tốt hơn; các metric còn lại: cao hơn tốt hơn.\n"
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
    )
    print(
        "LLM EDA: PASS; "
        f"artifacts={len(manifest['artifacts'])}; output={output_dir.resolve()}"
    )


if __name__ == "__main__":
    main()
