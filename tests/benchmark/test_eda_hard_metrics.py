import unittest
from types import SimpleNamespace

from datasets import Dataset

from src.benchmark.eda_hard_metrics import (
    aggregate_scores,
    compute_win_tie_loss,
    parse_view_top_k,
    retrieval_conditioned_rows,
    select_primary,
    validate_scores,
)


def make_row(
    benchmark_id: str,
    model_key: str,
    scenario_id: str,
    checkpoint_role: str,
    token_f1: float,
    *,
    numeric_f1=None,
    truncated=False,
):
    return {
        "hard_score_id": f"hard-{model_key}-{benchmark_id}",
        "prediction_id": f"pred-{model_key}-{benchmark_id}",
        "benchmark_id": benchmark_id,
        "model_key": model_key,
        "domain": "law",
        "benchmark_subset": "calibration",
        "evaluation_view": "R3",
        "scenario_id": scenario_id,
        "checkpoint_role": checkpoint_role,
        "target_format": "cot_answer",
        "model_id": f"strongpear/{model_key}",
        "model_revision": "a" * 40,
        "prediction_dataset_revision": "b" * 40,
        "gold_revision": "c" * 40,
        "hard_metric_protocol": "vi_hard_metrics_rag_v2",
        "has_exact_gold": True,
        "exact_gold_rank": 2,
        "input_document_count": 3,
        "rag_benchmark_revision": "d" * 40,
        "parse_status": "marker",
        "parse_success": True,
        "strict_format_compliance": True,
        "generation_truncated": truncated,
        "raw_exact_match": False,
        "normalized_exact_match": False,
        "token_precision": token_f1,
        "token_recall": token_f1,
        "token_f1": token_f1,
        "rouge_l_precision": token_f1,
        "rouge_l_recall": token_f1,
        "rouge_l_f1": token_f1,
        "chrfpp_score": token_f1,
        "yes_no_applicable": False,
        "yes_no_correct": None,
        "numeric_applicable": numeric_f1 is not None,
        "numeric_f1": numeric_f1,
        "numeric_exact_match": None if numeric_f1 is None else numeric_f1 == 1,
        "legal_citation_applicable": False,
        "legal_citation_f1": None,
        "legal_citation_exact_match": None,
        "candidate_token_count": 10,
        "answer_length_ratio": 1.0,
        "metric_status": "completed",
    }


def make_scores():
    rows = []
    specs = (
        ("b0_base:base", "B0-BASE", "base-model", (0.2, 0.4)),
        ("l0_qg:legacy", "L0-QG", "legacy-final", (0.6, 0.3)),
        ("s1:last", "S1-P100-3DOCS", "last-full-epoch", (0.7, 0.5)),
        ("s1:best", "S1-P100-3DOCS", "best-eval-loss", (0.8, 0.6)),
    )
    for model, scenario, checkpoint, values in specs:
        for index, value in enumerate(values):
            rows.append(
                make_row(
                    f"law-{index}",
                    model,
                    scenario,
                    checkpoint,
                    value,
                    numeric_f1=1.0 if index == 0 else None,
                    truncated=model == "b0_base:base" and index == 0,
                )
            )
    return Dataset.from_list(rows)


class HardMetricEdaTest(unittest.TestCase):
    def setUp(self):
        self.args = SimpleNamespace(
            domain="law", subset="calibration", allow_incomplete_models=True
        )

    def test_validation_and_aggregation_preserve_na_denominator(self):
        scores = make_scores()
        audit = validate_scores(scores, self.args)
        self.assertEqual(audit["rows"], 8)
        self.assertEqual(audit["models"], 4)
        self.assertEqual(audit["gold_revisions"], ["c" * 40])
        self.assertEqual(audit["rag_benchmark_revisions"], ["d" * 40])
        summary = aggregate_scores(scores)
        base = next(row for row in summary if row["scenario_id"] == "B0-BASE")
        self.assertAlmostEqual(base["token_f1"], 0.3)
        self.assertAlmostEqual(base["completion_rate"], 0.5)
        self.assertAlmostEqual(base["generation_success_rate"], 1.0)
        self.assertEqual(base["numeric_f1_n"], 1)
        self.assertEqual(base["numeric_applicable_n"], 1)

    def test_empty_generation_status_is_valid_and_reduces_success_rate(self):
        rows = make_scores().to_list()
        rows[0].update(
            metric_status="completed_empty_generation",
            parse_status="failed_empty",
            parse_success=False,
            strict_format_compliance=False,
            candidate_token_count=0,
            answer_length_ratio=0.0,
        )
        scores = Dataset.from_list(rows)
        audit = validate_scores(scores, self.args)
        base = next(
            row
            for row in aggregate_scores(scores)
            if row["scenario_id"] == "B0-BASE"
        )

        self.assertEqual(
            audit["metric_status_counts"],
            {"completed": 7, "completed_empty_generation": 1},
        )
        self.assertAlmostEqual(base["generation_success_rate"], 0.5)

    def test_primary_uses_baselines_and_requested_checkpoint(self):
        primary = select_primary(aggregate_scores(make_scores()), "last-full-epoch", "R3")
        self.assertEqual(
            [row["model_key"] for row in primary],
            ["b0_base:base", "l0_qg:legacy", "s1:last"],
        )

    def test_win_tie_loss_is_paired_against_base(self):
        scores = make_scores()
        primary = select_primary(aggregate_scores(scores), "last-full-epoch", "R3")
        results = compute_win_tie_loss(scores, primary, "R3", 1e-12)
        legacy = next(row for row in results if row["model_key"] == "l0_qg:legacy")
        self.assertEqual(legacy["paired_n"], 2)
        self.assertAlmostEqual(legacy["win_rate"], 0.5)
        self.assertAlmostEqual(legacy["loss_rate"], 0.5)

    def test_duplicate_prediction_is_rejected(self):
        rows = make_scores().to_list()
        rows[1]["prediction_id"] = rows[0]["prediction_id"]
        with self.assertRaisesRegex(ValueError, "prediction_id trùng"):
            validate_scores(Dataset.from_list(rows), self.args)

    def test_parse_view_top_k(self):
        self.assertEqual(parse_view_top_k("V1-G"), 1)
        self.assertEqual(parse_view_top_k("V5-R"), 5)
        self.assertEqual(parse_view_top_k("R3"), 3)
        self.assertIsNone(parse_view_top_k("retrieved"))

    def test_retrieval_conditioning_keeps_hit_and_miss_separate(self):
        rows = make_scores().to_list()
        for row in rows:
            row["has_exact_gold"] = row["benchmark_id"].endswith("0")
            row["exact_gold_rank"] = 2 if row["has_exact_gold"] else 7
        scores = Dataset.from_list(rows)
        conditioned = retrieval_conditioned_rows(
            scores, aggregate_scores(scores), "last-full-epoch"
        )
        base = [row for row in conditioned if row["scenario_id"] == "B0-BASE"]
        self.assertEqual(len(base), 2)
        self.assertEqual({row["has_exact_gold"] for row in base}, {False, True})


if __name__ == "__main__":
    unittest.main()
