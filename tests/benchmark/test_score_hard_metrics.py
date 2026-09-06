import unittest
from types import SimpleNamespace

from datasets import Dataset

from src.benchmark.score_hard_metrics import (
    DEFAULT_GOLD_DATASET_ID,
    DEFAULT_GOLD_REVISION,
    DEFAULT_PREDICTION_DATASET_ID,
    HARD_SCORE_FEATURES,
    chrfpp_score,
    extract_legal_citations,
    extract_numbers,
    materialize_hard_scores,
    normalized_answer,
    optional_counter_scores,
    rouge_l_scores,
    select_predictions,
    strict_format_compliance,
    token_scores,
    validate_hard_scores,
    vietnamese_tokens,
    yes_no_label,
)


PREDICTION_REVISION = "a" * 40


def make_args():
    return SimpleNamespace(
        prediction_dataset_id=DEFAULT_PREDICTION_DATASET_ID,
        gold_dataset_id=DEFAULT_GOLD_DATASET_ID,
        gold_revision=DEFAULT_GOLD_REVISION,
    )


def make_gold(answer="Không được thực hiện hành vi này."):
    return Dataset.from_list(
        [
            {
                "benchmark_id": "law-0001",
                "reference_answer": answer,
            }
        ]
    )


def make_prediction(answer="Không được thực hiện hành vi này."):
    return Dataset.from_list(
        [
            {
                "prediction_id": "p1",
                "benchmark_id": "law-0001",
                "model_key": "s1_p100d3:last",
                "domain": "law",
                "benchmark_subset": "calibration",
                "evaluation_view": "V1-G",
                "scenario_id": "S1-P100-3DOCS",
                "checkpoint_role": "last-full-epoch",
                "target_format": "cot_answer",
                "model_id": "strongpear/test-law-model",
                "model_revision": "b" * 40,
                "protocol_version": "law_calibration_v1_g_v1",
                "parsed_answer": answer,
                "parsed_reasoning": "Đối chiếu quy định.",
                "parse_status": "marker",
                "finish_reason": "stop",
                "output_text_sha256": "c" * 64,
            }
        ]
    )


class VietnameseHardMetricTest(unittest.TestCase):
    def test_normalization_keeps_diacritics_and_negation(self):
        self.assertEqual(
            normalized_answer(" KHÔNG, được làm! "),
            "không được làm",
        )
        self.assertIn("không", vietnamese_tokens("Không được"))

    def test_token_overlap_uses_multiset_precision_recall(self):
        precision, recall, f1 = token_scores("a a b", "a b b")
        self.assertAlmostEqual(precision, 2 / 3)
        self.assertAlmostEqual(recall, 2 / 3)
        self.assertAlmostEqual(f1, 2 / 3)

    def test_rouge_l_respects_token_order(self):
        precision, recall, f1 = rouge_l_scores("a c b", "a b c")
        self.assertAlmostEqual(precision, 2 / 3)
        self.assertAlmostEqual(recall, 2 / 3)
        self.assertAlmostEqual(f1, 2 / 3)

    def test_chrfpp_identity_is_one(self):
        self.assertAlmostEqual(chrfpp_score("Điều 12 áp dụng.", "Điều 12 áp dụng."), 1.0)

    def test_numeric_scores_are_na_without_reference_number(self):
        result = optional_counter_scores(
            extract_numbers("Có 12 trường hợp"), extract_numbers("Không có số")
        )
        self.assertEqual(result, (False, None, None, None, None))

    def test_numeric_scores_penalize_extra_number(self):
        applicable, precision, recall, f1, exact = optional_counter_scores(
            extract_numbers("Điều 12 và 13"), extract_numbers("Điều 12")
        )
        self.assertTrue(applicable)
        self.assertAlmostEqual(precision, 0.5)
        self.assertAlmostEqual(recall, 1.0)
        self.assertGreater(f1, 0.0)
        self.assertFalse(exact)

    def test_extracts_vietnamese_legal_citations(self):
        citations = extract_legal_citations(
            "Theo Điều 12, khoản 2, điểm a Nghị định 15/2020/NĐ-CP."
        )
        self.assertEqual(
            set(citations), {"điều 12", "khoản 2", "điểm a", "15/2020/nđ-cp"}
        )

    def test_yes_no_label_only_uses_leading_label(self):
        self.assertEqual(yes_no_label("Có, quy định này áp dụng."), "yes")
        self.assertEqual(yes_no_label("Không được phép."), "no")
        self.assertIsNone(yes_no_label("Quy định này không áp dụng."))

    def test_strict_format_depends_on_target_contract(self):
        cot = make_prediction()[0]
        self.assertTrue(strict_format_compliance(cot))
        fallback_cot = dict(cot)
        fallback_cot["parse_status"] = "fallback_raw_cot"
        self.assertFalse(strict_format_compliance(fallback_cot))
        answer_only = dict(cot)
        answer_only.update(
            target_format="answer_only",
            parse_status="fallback_answer_only",
            parsed_reasoning=None,
        )
        self.assertTrue(strict_format_compliance(answer_only))

    def test_materializes_and_validates_one_score_per_prediction(self):
        predictions = make_prediction()
        scores = materialize_hard_scores(
            predictions, make_gold(), make_args(), PREDICTION_REVISION
        )
        audit = validate_hard_scores(scores, predictions)
        self.assertEqual(audit["rows"], 1)
        self.assertTrue(scores[0]["normalized_exact_match"])
        self.assertEqual(scores[0]["token_f1"], 1.0)
        self.assertIsNone(scores[0]["bertscore_f1"])
        self.assertNotIn("reference_answer", scores.column_names)

    def test_payload_tamper_is_detected(self):
        predictions = make_prediction()
        scores = materialize_hard_scores(
            predictions, make_gold(), make_args(), PREDICTION_REVISION
        )
        rows = scores.to_list()
        rows[0]["token_f1"] = 0.0
        tampered = Dataset.from_list(rows, features=HARD_SCORE_FEATURES)
        with self.assertRaisesRegex(AssertionError, "payload hash"):
            validate_hard_scores(tampered, predictions)

    def test_limit_selects_all_models_for_same_benchmark_ids(self):
        golden = Dataset.from_list(
            [{"benchmark_id": f"law-{index}"} for index in range(3)]
        )
        predictions = Dataset.from_list(
            [
                {
                    "prediction_id": f"{model}-{index}",
                    "benchmark_id": f"law-{index}",
                    "model_key": model,
                }
                for model in ("m1", "m2")
                for index in range(3)
            ]
        )
        selected = select_predictions(predictions, golden, 2)
        self.assertEqual(len(selected), 4)
        self.assertEqual(set(selected["model_key"]), {"m1", "m2"})


if __name__ == "__main__":
    unittest.main()
