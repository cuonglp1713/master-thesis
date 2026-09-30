import json
import tempfile
import unittest
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from src.benchmark.eda_llm_metrics import (
    METRICS,
    build_eda,
    compute_paired_ablation_rows,
)


class EdaLlmMetricsTest(unittest.TestCase):
    @staticmethod
    def _write_fixture(parsed: Path, *, mode: str, eligible: bool) -> None:
        answer_rows = []
        model_summary = []
        for view in ("R3", "R5"):
            answer = {
                "prediction_id": f"prediction-{view}",
                "benchmark_id": "law-case-1",
                "model_key": "b0_base:base",
                "scenario_id": "B0-BASE",
                "checkpoint_role": "base-model",
                "evaluation_view": view,
                "strict_judge_valid": True,
                "diagnostic_partial_score": False,
                "judge_model_returned": "gpt-4o-mini-2024-07-18",
            }
            for metric, _ in METRICS:
                answer[metric] = 3
                answer[f"diagnostic_{metric}_usable"] = True
                model_summary.append(
                    {
                        "model_key": "b0_base:base",
                        "scenario_id": "B0-BASE",
                        "checkpoint_role": "base-model",
                        "evaluation_view": view,
                        "metric": metric,
                        "rows_total": 1,
                        "strict_n": 1,
                        "strict_mean": 3.0,
                        "diagnostic_n": 1,
                        "diagnostic_mean": 3.0,
                        "salvaged_n": 0,
                        "excluded_or_na_n": 0,
                    }
                )
            answer_rows.append(answer)
        context_rows = [
            {
                "benchmark_id": "law-case-1",
                "evaluation_view": view,
                "context_sufficiency": "sufficient",
                "context_sufficiency_score": 5,
                "strict_judge_valid": True,
                "diagnostic_context_sufficiency_score_usable": True,
            }
            for view in ("R3", "R5")
        ]
        pq.write_table(pa.Table.from_pylist(answer_rows), parsed / "answer_judge_results.parquet")
        pq.write_table(pa.Table.from_pylist(context_rows), parsed / "context_judge_results.parquet")
        pq.write_table(pa.Table.from_pylist(model_summary), parsed / "model_metric_summary.parquet")
        report = {
            "mode": mode,
            "eligible_for_official_benchmark": eligible,
            "parser_version": "vi_raft_llm_judge_ingest_v3",
            "openai_batch_id": "batch_test",
            "models": {"returned": ["gpt-4o-mini-2024-07-18"]},
            "counts": {
                "manifest_rows": 4,
                "completed_judge_rows": 4,
                "diagnostic_partial_rows": 0,
            },
        }
        (parsed / "ingest_report.json").write_text(json.dumps(report), encoding="utf-8")

    def test_builds_diagnostic_artifacts_from_parser_v2(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            parsed = root / "parsed"
            parsed.mkdir()
            answer_rows = []
            model_summary = []
            for view in ("R3", "R5"):
                answer = {
                    "prediction_id": f"prediction-{view}",
                    "benchmark_id": "law-case-1",
                    "model_key": "b0_base:base",
                    "scenario_id": "B0-BASE",
                    "checkpoint_role": "base-model",
                    "evaluation_view": view,
                    "strict_judge_valid": True,
                    "diagnostic_partial_score": False,
                    "judge_model_returned": "gpt-4o-mini-2024-07-18",
                }
                for metric, _ in METRICS:
                    answer[metric] = 3
                    answer[f"diagnostic_{metric}_usable"] = True
                    model_summary.append(
                        {
                            "model_key": "b0_base:base",
                            "scenario_id": "B0-BASE",
                            "checkpoint_role": "base-model",
                            "evaluation_view": view,
                            "metric": metric,
                            "rows_total": 1,
                            "strict_n": 1,
                            "strict_mean": 3.0,
                            "diagnostic_n": 1,
                            "diagnostic_mean": 3.0,
                            "salvaged_n": 0,
                            "excluded_or_na_n": 0,
                        }
                    )
                answer_rows.append(answer)
            context_rows = [
                {
                    "benchmark_id": "law-case-1",
                    "evaluation_view": view,
                    "context_sufficiency": "sufficient",
                    "context_sufficiency_score": 5,
                    "strict_judge_valid": True,
                    "diagnostic_context_sufficiency_score_usable": True,
                }
                for view in ("R3", "R5")
            ]
            pq.write_table(
                pa.Table.from_pylist(answer_rows),
                parsed / "answer_judge_results.parquet",
            )
            pq.write_table(
                pa.Table.from_pylist(context_rows),
                parsed / "context_judge_results.parquet",
            )
            pq.write_table(
                pa.Table.from_pylist(model_summary),
                parsed / "model_metric_summary.parquet",
            )
            report = {
                "eligible_for_official_benchmark": False,
                "parser_version": "vi_raft_llm_judge_ingest_e5_2_v2",
                "openai_batch_id": "batch_test",
                "models": {"returned": ["gpt-4o-mini-2024-07-18"]},
                "counts": {
                    "manifest_rows": 4,
                    "completed_judge_rows": 4,
                    "diagnostic_partial_rows": 0,
                },
            }
            (parsed / "ingest_report.json").write_text(
                json.dumps(report), encoding="utf-8"
            )

            output = root / "eda"
            manifest = build_eda(
                parsed,
                output,
                score_policy="diagnostic",
                formats=("png",),
                dpi=60,
            )
            self.assertFalse(manifest["eligible_for_official_benchmark"])
            self.assertTrue((output / "01_metric_facets_by_model.png").is_file())
            self.assertTrue((output / "02_metric_heatmaps.png").is_file())
            self.assertTrue((output / "04_context_sufficiency_distribution.png").is_file())
            self.assertTrue((output / "05_score_coverage.png").is_file())
            stored = json.loads((output / "eda_manifest.json").read_text())
            self.assertIn("eda_manifest.json", stored["artifacts"])
            self.assertNotIn("03_p_sweep_3docs.png", stored["artifacts"])
            readme = (output / "README.md").read_text(encoding="utf-8")
            self.assertIn("gpt-4o-mini-2024-07-18", readme)
            self.assertNotIn("dùng GPT-4o-mini", readme)

    def test_builds_official_full_artifacts_without_test_warning(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            parsed = root / "parsed"
            parsed.mkdir()
            self._write_fixture(parsed, mode="full", eligible=True)

            output = root / "eda"
            manifest = build_eda(
                parsed,
                output,
                score_policy="strict",
                formats=("png",),
                dpi=60,
            )
            self.assertTrue(manifest["eligible_for_official_benchmark"])
            self.assertIsNone(manifest["warning"])
            readme = (output / "README.md").read_text(encoding="utf-8")
            self.assertIn("full official run", readme)
            self.assertNotIn("không dùng trực tiếp", readme)

    def test_official_failure_penalty_requires_diagnostic_policy(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            parsed = root / "parsed"
            parsed.mkdir()
            self._write_fixture(parsed, mode="full", eligible=True)
            report_path = parsed / "ingest_report.json"
            report = json.loads(report_path.read_text(encoding="utf-8"))
            report["parser_version"] = "vi_raft_llm_judge_ingest_v4"
            report["failure_score_policy"] = "zero_quality_max_risk_v1"
            report["counts"]["penalized_failure_rows"] = 1
            report_path.write_text(json.dumps(report), encoding="utf-8")

            with self.assertRaisesRegex(ValueError, "score-policy diagnostic"):
                build_eda(
                    parsed,
                    root / "eda",
                    score_policy="strict",
                    formats=("png",),
                    dpi=60,
                )

    def test_paired_ablation_aligns_domain_risk_direction(self):
        rows = []
        for scenario, score, risk in (
            ("S6-PMIX-P80-5DOCS", 4, 1),
            ("S7-PMIX-P80-5DOCS-A", 3, 2),
        ):
            row = {
                "prediction_id": f"{scenario}-prediction",
                "benchmark_id": "law-case-1",
                "model_key": scenario,
                "scenario_id": scenario,
                "checkpoint_role": "last-full-epoch",
                "evaluation_view": "R3",
                "strict_judge_valid": True,
            }
            for metric, _ in METRICS:
                row[metric] = risk if metric == "domain_risk" else score
                row[f"diagnostic_{metric}_usable"] = True
            rows.append(row)

        output = compute_paired_ablation_rows(rows, "diagnostic", 20)
        cot = [row for row in output if row["comparison_id"] == "cot_vs_answer_only"]
        self.assertEqual(len(cot), len(METRICS))
        self.assertTrue(
            all(row["benefit_aligned_delta_mean"] == 1.0 for row in cot)
        )

    def test_builds_paper_aligned_ablation_figures_when_matrix_is_complete(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            parsed = root / "parsed"
            parsed.mkdir()
            scenarios = {
                "B0-BASE": ("base-model",),
                "S1-P100-3DOCS": ("last-full-epoch", "best-eval-loss"),
                "S2-PMIX-P80-3DOCS": ("last-full-epoch", "best-eval-loss"),
                "S3-PMIX-P60-3DOCS": ("last-full-epoch", "best-eval-loss"),
                "S4-PMIX-P40-3DOCS": ("last-full-epoch", "best-eval-loss"),
                "S5-P100-5DOCS": ("last-full-epoch", "best-eval-loss"),
                "S6-PMIX-P80-5DOCS": ("last-full-epoch", "best-eval-loss"),
                "S7-PMIX-P80-5DOCS-A": ("last-full-epoch", "best-eval-loss"),
            }
            answer_rows = []
            summary_rows = []
            for scenario_index, (scenario, roles) in enumerate(scenarios.items()):
                for role in roles:
                    model_key = f"{scenario}:{role}"
                    for view in ("R3", "R5"):
                        for case_index, sufficiency in enumerate(("insufficient", "sufficient")):
                            score = 2 + (scenario_index % 3) + case_index
                            answer = {
                                "prediction_id": f"{model_key}-{view}-{case_index}",
                                "benchmark_id": f"law-case-{case_index}",
                                "model_key": model_key,
                                "scenario_id": scenario,
                                "checkpoint_role": role,
                                "evaluation_view": view,
                                "strict_judge_valid": True,
                                "diagnostic_partial_score": False,
                                "judge_model_returned": "gpt-4o-mini-2024-07-18",
                                "context_sufficiency": sufficiency,
                            }
                            for metric, _ in METRICS:
                                answer[metric] = min(score, 5)
                                answer[f"diagnostic_{metric}_usable"] = True
                            answer_rows.append(answer)
                        for metric, _ in METRICS:
                            values = [
                                row[metric]
                                for row in answer_rows
                                if row["model_key"] == model_key
                                and row["evaluation_view"] == view
                            ]
                            summary_rows.append(
                                {
                                    "model_key": model_key,
                                    "scenario_id": scenario,
                                    "checkpoint_role": role,
                                    "evaluation_view": view,
                                    "metric": metric,
                                    "rows_total": len(values),
                                    "strict_n": len(values),
                                    "strict_mean": sum(values) / len(values),
                                    "diagnostic_n": len(values),
                                    "diagnostic_mean": sum(values) / len(values),
                                    "salvaged_n": 0,
                                    "excluded_or_na_n": 0,
                                }
                            )
            context_rows = [
                {
                    "benchmark_id": f"law-case-{case_index}",
                    "evaluation_view": view,
                    "context_sufficiency": sufficiency,
                    "context_sufficiency_score": 1 if sufficiency == "insufficient" else 5,
                    "strict_judge_valid": True,
                    "diagnostic_context_sufficiency_score_usable": True,
                }
                for view in ("R3", "R5")
                for case_index, sufficiency in enumerate(("insufficient", "sufficient"))
            ]
            pq.write_table(
                pa.Table.from_pylist(answer_rows), parsed / "answer_judge_results.parquet"
            )
            pq.write_table(
                pa.Table.from_pylist(context_rows), parsed / "context_judge_results.parquet"
            )
            pq.write_table(
                pa.Table.from_pylist(summary_rows), parsed / "model_metric_summary.parquet"
            )
            report = {
                "mode": "full",
                "eligible_for_official_benchmark": True,
                "parser_version": "vi_raft_llm_judge_ingest_v3",
                "openai_batch_id": "batch_test",
                "models": {"returned": ["gpt-4o-mini-2024-07-18"]},
                "counts": {"manifest_rows": len(answer_rows), "completed_judge_rows": len(answer_rows)},
            }
            (parsed / "ingest_report.json").write_text(json.dumps(report), encoding="utf-8")

            output = root / "eda"
            manifest = build_eda(
                parsed,
                output,
                score_policy="diagnostic",
                formats=("png",),
                dpi=40,
                bootstrap_replicates=20,
            )
            for filename in (
                "06_cot_vs_answer_only_paired_delta.png",
                "07_train_document_count_paired_delta.png",
                "08_test_document_topk_robustness_raft_style.png",
                "09_p_sweep_by_context_sufficiency.png",
                "10_finetuning_gain_vs_base_paired_delta.png",
                "11_r5_vs_r3_paired_delta.png",
                "paired_ablation_summary.csv",
                "context_stratified_p_sweep.csv",
                "finetuning_vs_base_summary.csv",
                "r5_vs_r3_summary.csv",
            ):
                self.assertTrue((output / filename).is_file(), filename)
                self.assertIn(filename, manifest["artifacts"])


if __name__ == "__main__":
    unittest.main()
