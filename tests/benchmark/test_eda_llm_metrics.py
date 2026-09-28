import json
import tempfile
import unittest
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from src.benchmark.eda_llm_metrics import METRICS, build_eda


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


if __name__ == "__main__":
    unittest.main()
