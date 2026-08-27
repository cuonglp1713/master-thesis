import sys
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from datasets import Dataset

from src.scripts.raft_p100_5docs_cot_a.training_law import (
    CONFIG as LAW_S5_CONFIG,
    DATASET_REVISION,
)
from src.scripts.training_raft_common import (
    MODEL_BASE,
    MODEL_REVISION,
    clean_and_shuffle_dataframe,
    combine_documents,
    finalize_runtime_args,
    parse_args,
    validate_hub_revision_pins,
    validate_source_schema,
    validate_training_schedule,
)


def make_row(source_row_id, order=("G", "D1", "D2", "D3", "D4"), suffix=""):
    documents = {
        "G": f"Golden context{suffix}",
        "D1": f"Hard distractor one{suffix}",
        "D2": f"Hard distractor two{suffix}",
        "D3": f"Hard distractor three{suffix}",
        "D4": f"Hard distractor four{suffix}",
    }
    return {
        "source_row_id": source_row_id,
        "golden_context": documents["G"],
        "distractor_1": documents["D1"],
        "distractor_2": documents["D2"],
        "distractor_3": documents["D3"],
        "distractor_4": documents["D4"],
        "context": combine_documents([documents[label] for label in order]),
        "has_gold": True,
        "gold_percent": 100,
        "document_count": 5,
        "document_order": ",".join(order),
        "gold_position": order.index("G") + 1,
        "target_unchanged_from_source": True,
        "target_may_reference_removed_gold": False,
        "scenario": "RAFT_P100_5DOCS_CoT_A",
        "question": f"Đây là một câu hỏi pháp luật đủ dài{suffix}?",
        "CoT": f"Suy luận gốc cần được giữ nguyên{suffix}",
        "answer": f"Đáp án gốc cần được giữ nguyên{suffix}",
    }


class P100FiveDocsTrainingPipelineTest(unittest.TestCase):
    def setUp(self):
        self.clean_args = SimpleNamespace(
            min_question_chars=10,
            deduplicate=True,
            shuffle_documents=True,
        )

    def runtime_args(self):
        argv = ["check", "--validate-only", "--no-wandb", "--no-push-to-hub"]
        with patch.object(sys, "argv", argv):
            return finalize_runtime_args(parse_args(LAW_S5_CONFIG), LAW_S5_CONFIG)

    def test_exact_dataset_and_safe_five_doc_recipe_are_pinned(self):
        self.assertEqual(
            LAW_S5_CONFIG.dataset_id,
            "strongpear/law_raft_p100_5docs_cot_a_bge_m3",
        )
        self.assertEqual(DATASET_REVISION, "62978c379c309c35869598979388eb57c08ca94b")
        self.assertEqual(LAW_S5_CONFIG.document_mode, "raft_p100_5docs")
        self.assertEqual(LAW_S5_CONFIG.train_size, 89_000)
        self.assertEqual(LAW_S5_CONFIG.expected_records_after_deduplication, 92_374)
        self.assertEqual(MODEL_BASE, "meta-llama/Llama-3.1-8B")
        self.assertEqual(MODEL_REVISION, "d04e592bb4f6aa9cfee91e2e20afa771667e1d4b")

        args = self.runtime_args()
        validate_hub_revision_pins(args)
        self.assertEqual(args.train_batch_size, 1)
        self.assertEqual(args.eval_batch_size, 1)
        self.assertEqual(args.gradient_accumulation_steps, 4)
        self.assertEqual(validate_training_schedule(89_000, args), 22_250)

    def test_component_dedup_ignores_rendered_document_order(self):
        later_id = make_row(200, ("D4", "D3", "D2", "D1", "G"))
        earlier_id = make_row(100, ("G", "D1", "D2", "D3", "D4"))
        unique = make_row(300, ("D1", "G", "D2", "D4", "D3"), suffix=" unique")

        dataframe, statistics = clean_and_shuffle_dataframe(
            Dataset.from_list([later_id, unique, earlier_id]),
            self.clean_args,
            LAW_S5_CONFIG,
        )

        self.assertEqual(len(dataframe), 2)
        self.assertEqual(statistics["component_duplicates_removed"], 1)
        self.assertIn("context order", statistics["deduplication_identity"])
        # source_row_id=100 là deterministic representative dù input đến sau.
        self.assertEqual(dataframe.iloc[0]["context"], earlier_id["context"])
        self.assertEqual(dataframe.iloc[0]["CoT"], earlier_id["CoT"])
        self.assertEqual(dataframe.iloc[0]["answer"], earlier_id["answer"])

    def test_component_dedup_ignores_distractor_slot_permutation(self):
        original = make_row(10)
        permuted = make_row(20, ("D4", "D3", "G", "D2", "D1"))
        permuted["distractor_1"], permuted["distractor_4"] = (
            permuted["distractor_4"],
            permuted["distractor_1"],
        )
        documents = {
            "G": permuted["golden_context"],
            "D1": permuted["distractor_1"],
            "D2": permuted["distractor_2"],
            "D3": permuted["distractor_3"],
            "D4": permuted["distractor_4"],
        }
        order = tuple(permuted["document_order"].split(","))
        permuted["context"] = combine_documents(
            [documents[label] for label in order]
        )

        dataframe, statistics = clean_and_shuffle_dataframe(
            Dataset.from_list([original, permuted]),
            self.clean_args,
            LAW_S5_CONFIG,
        )
        self.assertEqual(len(dataframe), 1)
        self.assertEqual(statistics["component_duplicates_removed"], 1)
        self.assertIn("source roles ignored", statistics["deduplication_identity"])

    def test_component_dedup_uses_visible_set_not_hidden_gold_role(self):
        original = make_row(10)
        swapped_role = make_row(20, ("D1", "D2", "D3", "D4", "G"))
        swapped_role["golden_context"], swapped_role["distractor_1"] = (
            swapped_role["distractor_1"],
            swapped_role["golden_context"],
        )
        documents = {
            "G": swapped_role["golden_context"],
            "D1": swapped_role["distractor_1"],
            "D2": swapped_role["distractor_2"],
            "D3": swapped_role["distractor_3"],
            "D4": swapped_role["distractor_4"],
        }
        order = tuple(swapped_role["document_order"].split(","))
        swapped_role["context"] = combine_documents(
            [documents[label] for label in order]
        )
        swapped_role["gold_position"] = order.index("G") + 1

        dataframe, statistics = clean_and_shuffle_dataframe(
            Dataset.from_list([original, swapped_role]),
            self.clean_args,
            LAW_S5_CONFIG,
        )
        self.assertEqual(len(dataframe), 1)
        self.assertEqual(statistics["component_duplicates_removed"], 1)

    def test_contract_context_and_gold_position_are_validated(self):
        invalid = make_row(1, ("D1", "G", "D2", "D3", "D4"))
        invalid["context"] = combine_documents(
            [
                invalid["golden_context"],
                invalid["distractor_1"],
                invalid["distractor_2"],
                invalid["distractor_3"],
                invalid["distractor_4"],
            ]
        )
        with self.assertRaisesRegex(ValueError, "context/document_order lệch"):
            clean_and_shuffle_dataframe(
                Dataset.from_list([invalid]), self.clean_args, LAW_S5_CONFIG
            )

        invalid = make_row(2, ("D1", "G", "D2", "D3", "D4"))
        invalid["gold_position"] = 1
        with self.assertRaisesRegex(ValueError, "gold_position sai"):
            clean_and_shuffle_dataframe(
                Dataset.from_list([invalid]), self.clean_args, LAW_S5_CONFIG
            )

    def test_no_shuffle_uses_canonical_five_document_order(self):
        row = make_row(1, ("D4", "G", "D1", "D3", "D2"))
        args = SimpleNamespace(
            min_question_chars=10,
            deduplicate=True,
            shuffle_documents=False,
        )
        dataframe, statistics = clean_and_shuffle_dataframe(
            Dataset.from_list([row]), args, LAW_S5_CONFIG
        )
        expected = combine_documents(
            [
                row["golden_context"],
                row["distractor_1"],
                row["distractor_2"],
                row["distractor_3"],
                row["distractor_4"],
            ]
        )
        self.assertEqual(dataframe.iloc[0]["context"], expected)
        self.assertEqual(statistics["golden_position_counts"]["1"], 1)

    def test_schema_requires_five_doc_contract_metadata(self):
        valid = Dataset.from_list([make_row(1)])
        validate_source_schema(valid, LAW_S5_CONFIG)
        missing_order = valid.remove_columns("document_order")
        with self.assertRaisesRegex(ValueError, "document_order"):
            validate_source_schema(missing_order, LAW_S5_CONFIG)


if __name__ == "__main__":
    unittest.main()
