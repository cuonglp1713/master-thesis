import sys
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from datasets import Dataset

from src.scripts.raft_pmix_p80_3docs_cot_a.training_law import (
    CONFIG as LAW_PMIX_CONFIG,
)
from src.scripts.raft_pmix_p80_3docs_cot_a.training_medical import (
    CONFIG as MEDICAL_PMIX_CONFIG,
)
from src.scripts.raft_pmix_p80_3docs_cot_a.training_wiki import (
    CONFIG as WIKI_PMIX_CONFIG,
)
from src.scripts.training_raft_common import (
    align_scenario_to_canonical_train,
    balance_pmix_pool,
    clean_and_shuffle_dataframe,
    combine_documents,
    finalize_runtime_args,
    parse_args,
    split_dataset,
    validate_training_schedule,
)


def make_row(index, has_gold):
    return {
        "source_row_id": index,
        "golden_context": f"GOLD_VISIBLE_{index}",
        "distractor_1": f"D1_{index}",
        "distractor_2": f"D2_{index}",
        "distractor_3": None if has_gold else f"D3_{index}",
        "has_gold": has_gold,
        "question": f"Đây là câu hỏi đủ dài số {index}?",
        "CoT": f"Suy luận giữ nguyên {index}",
        "answer": f"Đáp án giữ nguyên {index}",
    }


class PmixTrainingPipelineTest(unittest.TestCase):
    def setUp(self):
        self.args = SimpleNamespace(
            min_question_chars=10,
            deduplicate=True,
            shuffle_documents=False,
        )

    def test_prompt_composition_and_target_are_exact(self):
        source_rows = [make_row(index, index < 8) for index in range(10)]
        dataframe, statistics = clean_and_shuffle_dataframe(
            Dataset.from_list(source_rows), self.args, LAW_PMIX_CONFIG
        )

        self.assertEqual(statistics["mix_after_deduplication"], {
            "gold": 8,
            "no_gold": 2,
        })
        gold_row = dataframe.iloc[0]
        self.assertEqual(
            gold_row["context"],
            combine_documents(["GOLD_VISIBLE_0", "D1_0", "D2_0"]),
        )
        no_gold_row = dataframe.iloc[8]
        self.assertEqual(
            no_gold_row["context"],
            combine_documents(["D1_8", "D2_8", "D3_8"]),
        )
        self.assertNotIn("GOLD_VISIBLE_8", no_gold_row["context"])
        self.assertEqual(no_gold_row["CoT"], source_rows[8]["CoT"])
        self.assertEqual(no_gold_row["answer"], source_rows[8]["answer"])

    def test_training_split_is_stratified_to_exact_p80(self):
        source_rows = [make_row(index, index < 16) for index in range(20)]
        dataframe, _ = clean_and_shuffle_dataframe(
            Dataset.from_list(source_rows), self.args, LAW_PMIX_CONFIG
        )
        dataframe["max_length"] = 128
        splits = split_dataset(
            dataframe,
            train_size=10,
            min_eval_size=1,
            mix_gold_percent=80,
        )

        train_contexts = list(splits["train"]["context"])
        train_gold = sum("GOLD_VISIBLE" in context for context in train_contexts)
        self.assertEqual(train_gold, 8)
        self.assertEqual(len(train_contexts) - train_gold, 2)

    def test_pool_balance_keeps_train_and_eval_exact_p80(self):
        source_rows = [make_row(index, index < 18) for index in range(23)]
        dataframe, _ = clean_and_shuffle_dataframe(
            Dataset.from_list(source_rows), self.args, LAW_PMIX_CONFIG
        )
        dataframe["max_length"] = 128
        balanced, statistics = balance_pmix_pool(dataframe, 80)
        self.assertEqual(statistics["after"], {
            "gold": 16,
            "no_gold": 4,
            "total": 20,
        })

        splits = split_dataset(
            balanced,
            train_size=10,
            min_eval_size=1,
            mix_gold_percent=80,
        )
        for split_name in ("train", "test"):
            contexts = list(splits[split_name]["context"])
            gold_count = sum("GOLD_VISIBLE" in context for context in contexts)
            self.assertEqual(gold_count * 5, len(contexts) * 4)

    def test_canonical_subset_is_allowed_but_test_is_excluded(self):
        scenario = Dataset.from_list(
            [
                {
                    **make_row(0, True),
                    "question": "Q0",
                    "golden_context": "G0",
                },
                {
                    **make_row(1, True),
                    "question": "Q1",
                    "golden_context": "G1",
                },
            ]
        )
        canonical_train = Dataset.from_list(
            [
                {"source_row_id": 0, "context": "G0", "question": "Q0"},
                {"source_row_id": 1, "context": "G1", "question": "Q1"},
                {"source_row_id": 2, "context": "G2", "question": "Q2"},
            ]
        )
        canonical_test = Dataset.from_list(
            [{"source_row_id": 3, "context": "G3", "question": "Q3"}]
        )

        aligned = align_scenario_to_canonical_train(
            scenario,
            canonical_train,
            canonical_test,
            "synthetic",
            require_complete_canonical_train=False,
        )
        self.assertEqual(list(aligned["source_row_id"]), [0, 1])

    def test_no_gold_without_d3_is_removed_before_training(self):
        invalid = make_row(0, False)
        invalid["distractor_3"] = None
        valid = make_row(1, True)
        dataframe, statistics = clean_and_shuffle_dataframe(
            Dataset.from_list([invalid, valid]), self.args, LAW_PMIX_CONFIG
        )
        self.assertEqual(len(dataframe), 1)
        self.assertEqual(statistics["no_gold_records_with_missing_d3"], 1)

    def test_all_domains_use_same_three_document_batch_recipe(self):
        for config in (MEDICAL_PMIX_CONFIG, WIKI_PMIX_CONFIG):
            with patch.object(sys, "argv", ["check", "--validate-only"]):
                args = finalize_runtime_args(parse_args(config), config)
            self.assertEqual(args.train_batch_size, 2)
            self.assertEqual(args.eval_batch_size, 2)
            self.assertEqual(args.gradient_accumulation_steps, 2)
            self.assertEqual(
                args.train_batch_size * args.gradient_accumulation_steps,
                4,
            )
            expected_steps = config.train_size // 4
            self.assertEqual(
                validate_training_schedule(config.train_size, args),
                expected_steps,
            )


if __name__ == "__main__":
    unittest.main()
