import unittest
from types import SimpleNamespace

import numpy as np
from datasets import Dataset

from src.scripts.raft_pmix_p80_3docs_cot_a.data_processing import (
    align_to_canonical_train,
    choose_d3,
    clean_quality_rows,
    materialize_pmix,
    select_no_gold_positions,
    validate_output,
)


def make_scenario_row(index):
    return {
        "source_row_id": index,
        "question": f"Câu hỏi số {index}?",
        "golden_context": f"Golden context {index}",
        "distractor_1": f"Distractor one {index}",
        "distractor_2": f"Distractor two {index}",
        "CoT": f"Suy luận gốc {index}",
        "answer": f"Đáp án thật đủ dài số {index}",
        "distractor_1_score": 0.8,
        "distractor_2_score": 0.7,
        "distractor_1_corpus_index": 10 + index,
        "distractor_2_corpus_index": 20 + index,
        "distractor_1_retrieval_rank": 2,
        "distractor_2_retrieval_rank": 3,
    }


class RaftPmixDataProcessingTest(unittest.TestCase):
    def setUp(self):
        self.args = SimpleNamespace(
            gold_percent=80,
            embedding_model="BAAI/bge-m3",
            embedding_revision="5617a9f61b028005a4858fdac845db406aefb181",
            top_k=10,
            mix_seed=17,
            source_dataset="org/source",
            source_revision="source-sha",
            scenario_dataset="org/scenario",
            scenario_revision="scenario-sha",
            benchmark_dataset="org/benchmark",
            benchmark_revision="benchmark-sha",
        )

    def test_alignment_uses_only_canonical_train(self):
        scenario = Dataset.from_list([make_scenario_row(i) for i in range(3)])
        canonical_train = Dataset.from_list(
            [
                {
                    "source_row_id": 0,
                    "question": "Câu hỏi số 0?",
                    "context": "Golden context 0",
                },
                {
                    "source_row_id": 1,
                    "question": "Câu hỏi số 1?",
                    "context": "Golden context 1",
                },
            ]
        )
        canonical_test = Dataset.from_list(
            [
                {
                    "source_row_id": 2,
                    "question": "Câu hỏi số 2?",
                    "context": "Golden context 2",
                }
            ]
        )

        aligned = align_to_canonical_train(
            scenario, canonical_train, canonical_test
        )
        self.assertEqual(list(aligned["source_row_id"]), [0, 1])

    def test_choose_d3_skips_g_d1_d2_and_answer_leakage(self):
        row = make_scenario_row(0)
        corpus = [
            row["golden_context"],
            row["distractor_1"],
            row["distractor_2"],
            f"Đoạn này chứa {row['answer']} nên phải loại",
            "Distractor three hợp lệ",
        ]
        result = choose_d3(
            row,
            corpus,
            np.asarray([0, 1, 2, 3, 4]),
            np.asarray([0.99, 0.95, 0.90, 0.85, 0.80]),
        )

        self.assertEqual(result["text"], "Distractor three hợp lệ")
        self.assertEqual(result["retrieval_rank"], 5)

    def test_quality_cleaning_removes_empty_targets_before_retrieval(self):
        valid = make_scenario_row(0)
        empty_answer = make_scenario_row(1)
        empty_answer["answer"] = ""
        placeholder_cot = make_scenario_row(2)
        placeholder_cot["CoT"] = "."
        short_question = make_scenario_row(3)
        short_question["question"] = "Q?"

        cleaned = clean_quality_rows(
            Dataset.from_list(
                [valid, empty_answer, placeholder_cot, short_question]
            )
        )
        self.assertEqual(list(cleaned["source_row_id"]), [0])

    def test_pmix_is_exact_80_20_and_keeps_original_targets(self):
        scenario = Dataset.from_list([make_scenario_row(i) for i in range(10)])
        d3_results = [
            {
                "text": f"Distractor three {i}",
                "score": 0.6,
                "corpus_index": 30 + i,
                "retrieval_rank": 4,
            }
            for i in range(10)
        ]
        no_gold_positions = select_no_gold_positions(
            scenario, d3_results, gold_percent=80, seed=17
        )
        output = materialize_pmix(
            scenario, d3_results, no_gold_positions, self.args
        )
        validate_output(output, self.args)

        self.assertEqual(sum(output["has_gold"]), 8)
        self.assertEqual(len(output) - sum(output["has_gold"]), 2)

        for row in output:
            index = row["source_row_id"]
            self.assertEqual(row["CoT"], f"Suy luận gốc {index}")
            self.assertEqual(row["answer"], f"Đáp án thật đủ dài số {index}")
            self.assertNotIn("không đủ thông tin", row["answer"].casefold())
            if not row["has_gold"]:
                self.assertNotIn(row["golden_context"], row["context"])
                self.assertIn(row["distractor_3"], row["context"])
                self.assertTrue(row["target_may_reference_removed_gold"])


if __name__ == "__main__":
    unittest.main()
