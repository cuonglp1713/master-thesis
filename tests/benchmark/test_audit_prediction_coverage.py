import unittest

from datasets import Dataset

from src.benchmark.audit_prediction_coverage import audit_split
from src.benchmark.model_registry import models_for_scope


class PredictionCoverageAuditTest(unittest.TestCase):
    def test_complete_calibration_matrix_passes(self):
        rows = []
        for model in models_for_scope("law", "all"):
            for view in ("R3", "R5"):
                for index in range(200):
                    rows.append(
                        {
                            "benchmark_id": f"law-{index:04d}",
                            "domain": "law",
                            "benchmark_subset": "calibration",
                            "evaluation_view": view,
                            "model_key": model.model_key,
                            "model_id": model.model_id,
                            "model_revision": model.model_revision,
                            "scenario_id": model.scenario_id,
                            "checkpoint_role": model.checkpoint_role,
                        }
                    )
        report = audit_split(Dataset.from_list(rows), "law", "calibration")
        self.assertEqual(report["rows"], 6_400)
        self.assertEqual(report["models"], 16)

    def test_incomplete_matrix_fails(self):
        model = models_for_scope("law", "all")[0]
        dataset = Dataset.from_list(
            [
                {
                    "benchmark_id": "law-0000",
                    "domain": "law",
                    "benchmark_subset": "calibration",
                    "evaluation_view": "R3",
                    "model_key": model.model_key,
                    "model_id": model.model_id,
                    "model_revision": model.model_revision,
                    "scenario_id": model.scenario_id,
                    "checkpoint_role": model.checkpoint_role,
                }
            ]
        )
        with self.assertRaisesRegex(ValueError, "thiếu model/view pairs"):
            audit_split(dataset, "law", "calibration")


if __name__ == "__main__":
    unittest.main()
