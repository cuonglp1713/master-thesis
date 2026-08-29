import sys
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from datasets import Dataset

from src.scripts.raft_pmix_p80_5docs_cot_a.training_law import (
    CONFIG as LAW_CONFIG,
    DATASET_REVISION as LAW_REVISION,
)
from src.scripts.raft_pmix_p80_5docs_cot_a.training_medical import (
    CONFIG as MEDICAL_CONFIG,
    DATASET_REVISION as MEDICAL_REVISION,
)
from src.scripts.raft_pmix_p80_5docs_cot_a.training_wiki import (
    CONFIG as WIKI_CONFIG,
    DATASET_REVISION as WIKI_REVISION,
)
from src.scripts.training_raft_common import (
    balance_pmix_pool,
    clean_and_shuffle_dataframe,
    combine_documents,
    create_instruction,
    finalize_runtime_args,
    parse_args,
    split_dataset,
    validate_hub_revision_pins,
    validate_source_schema,
    validate_training_schedule,
)


def make_row(source_row_id, has_gold=True, suffix="", parent_order=None):
    parent_order = parent_order or ("D3", "D2", "G", "D1", "D4")
    documents = {
        "G": f"Golden context{suffix}",
        "D1": f"Hard distractor one{suffix}",
        "D2": f"Hard distractor two{suffix}",
        "D3": f"Hard distractor three{suffix}",
        "D4": f"Hard distractor four{suffix}",
        "D5": f"Hard distractor five{suffix}",
    }
    if has_gold:
        order = parent_order
        visible = {label: documents[label] for label in ("G", "D1", "D2", "D3", "D4")}
        distractor_5 = None
        gold_position = parent_order.index("G") + 1
        replacement_position = None
    else:
        order = tuple("D5" if label == "G" else label for label in parent_order)
        visible = {label: documents[label] for label in ("D1", "D2", "D3", "D4", "D5")}
        distractor_5 = documents["D5"]
        gold_position = 0
        replacement_position = parent_order.index("G") + 1
    return {
        "source_row_id": source_row_id,
        "golden_context": documents["G"],
        "distractor_1": documents["D1"],
        "distractor_2": documents["D2"],
        "distractor_3": documents["D3"],
        "distractor_4": documents["D4"],
        "distractor_5": distractor_5,
        "context": combine_documents([visible[label] for label in order]),
        "has_gold": has_gold,
        "gold_percent": 80,
        "document_count": 5,
        "document_order": ",".join(order),
        "parent_document_order": ",".join(parent_order),
        "gold_position": gold_position,
        "replacement_position": replacement_position,
        "target_unchanged_from_source": True,
        "target_may_reference_removed_gold": not has_gold,
        "scenario": "RAFT_PMIX_P80_5DOCS_CoT_A",
        "question": f"Đây là một câu hỏi đủ dài để kiểm tra{suffix}?",
        "CoT": f"Suy luận gốc phải được giữ nguyên{suffix}",
        "answer": f"Đáp án gốc phải được giữ nguyên{suffix}",
    }


def make_valid_mix():
    return [
        make_row(1, False, " no-gold"),
        make_row(2, True, " gold-2"),
        make_row(3, True, " gold-3", ("G", "D4", "D3", "D2", "D1")),
        make_row(4, True, " gold-4", ("D1", "G", "D4", "D3", "D2")),
        make_row(5, True, " gold-5", ("D4", "D3", "D2", "D1", "G")),
    ]


class P80FiveDocsTrainingPipelineTest(unittest.TestCase):
    def setUp(self):
        self.clean_args = SimpleNamespace(
            min_question_chars=10,
            deduplicate=True,
            shuffle_documents=True,
            dataset_file="synthetic.parquet",
            limit=None,
        )

    @staticmethod
    def runtime_args(config):
        argv = ["check", "--validate-only", "--no-wandb", "--no-push-to-hub"]
        with patch.object(sys, "argv", argv):
            return finalize_runtime_args(parse_args(config), config)

    def test_all_domains_pin_exact_revisions_and_share_five_doc_recipe(self):
        expected = (
            (LAW_CONFIG, LAW_REVISION, 89_000, 92_798),
            (MEDICAL_CONFIG, MEDICAL_REVISION, 119_000, 120_673),
            (WIKI_CONFIG, WIKI_REVISION, 144_000, 145_757),
        )
        for config, revision, train_size, dedup_count in expected:
            self.assertRegex(revision, r"^[0-9a-f]{40}$")
            self.assertEqual(config.dataset_revision, revision)
            self.assertEqual(config.document_mode, "raft_pmix_5docs")
            self.assertEqual(config.scenario_name, "RAFT_PMIX_P80_5DOCS_CoT_A")
            self.assertEqual(config.mix_gold_percent, 80)
            self.assertEqual(config.train_size, train_size)
            self.assertEqual(config.expected_records_after_deduplication, dedup_count)
            args = self.runtime_args(config)
            validate_hub_revision_pins(args)
            self.assertEqual(
                (args.train_batch_size, args.eval_batch_size, args.gradient_accumulation_steps),
                (1, 1, 4),
            )
            self.assertEqual(validate_training_schedule(train_size, args), train_size // 4)

    def test_gold_and_no_gold_contract_preserve_context_and_targets(self):
        rows = make_valid_mix()
        dataframe, statistics = clean_and_shuffle_dataframe(
            Dataset.from_list(rows), self.clean_args, LAW_CONFIG
        )
        self.assertEqual(len(dataframe), 5)
        self.assertEqual(statistics["mix_after_deduplication"], {"gold": 4, "no_gold": 1})
        self.assertEqual(statistics["golden_position_counts"]["0"], 1)

        for row in rows:
            cleaned = dataframe[
                dataframe["question"].eq(row["question"])
            ].iloc[0]
            self.assertEqual(cleaned["context"], row["context"])
            self.assertEqual(cleaned["CoT"], row["CoT"])
            self.assertEqual(cleaned["answer"], row["answer"])
            prompt = create_instruction(cleaned, LAW_CONFIG)
            self.assertIn(f"Suy luận: {row['CoT']}", prompt)
            self.assertTrue(prompt.endswith(f"Câu trả lời: {row['answer']}"))

    def test_no_shuffle_uses_canonical_orders_for_each_stratum(self):
        args = SimpleNamespace(
            min_question_chars=10,
            deduplicate=True,
            shuffle_documents=False,
            dataset_file="synthetic.parquet",
            limit=None,
        )
        rows = make_valid_mix()
        dataframe, statistics = clean_and_shuffle_dataframe(
            Dataset.from_list(rows), args, LAW_CONFIG
        )
        no_gold = dataframe[dataframe["question"].eq(rows[0]["question"])].iloc[0]
        expected = combine_documents(
            [rows[0][f"distractor_{number}"] for number in range(1, 6)]
        )
        self.assertEqual(no_gold["context"], expected)
        self.assertEqual(statistics["golden_position_counts"]["0"], 1)

    def test_context_replacement_and_target_metadata_drift_fail_closed(self):
        mutations = (
            ("context", "context/document_order lệch", "broken context"),
            ("replacement_position", "replacement_position sai", 1),
            ("target_may_reference_removed_gold", "metadata contract", False),
        )
        for field, message, value in mutations:
            rows = make_valid_mix()
            rows[0][field] = value
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, message):
                clean_and_shuffle_dataframe(
                    Dataset.from_list(rows), self.clean_args, LAW_CONFIG
                )

    def test_d5_nullability_and_schema_are_enforced(self):
        valid = Dataset.from_list(make_valid_mix())
        validate_source_schema(valid, LAW_CONFIG)
        with self.assertRaisesRegex(ValueError, "distractor_5"):
            validate_source_schema(valid.remove_columns("distractor_5"), LAW_CONFIG)

        rows = make_valid_mix()
        rows[0]["distractor_5"] = None
        with self.assertRaisesRegex(ValueError, "raw mix sai"):
            clean_and_shuffle_dataframe(
                Dataset.from_list(rows), self.clean_args, LAW_CONFIG
            )

        rows = make_valid_mix()
        rows[1]["distractor_5"] = "D5 must stay hidden on gold rows"
        dataframe, statistics = clean_and_shuffle_dataframe(
            Dataset.from_list(rows), self.clean_args, LAW_CONFIG
        )
        self.assertEqual(len(dataframe), 4)
        self.assertEqual(statistics["gold_records_with_unexpected_d5"], 1)
        self.assertEqual(statistics["records_removed_by_quality_rules"], 1)

    def test_semantic_dedup_ignores_visible_order_and_keeps_lowest_source_id(self):
        rows = make_valid_mix()
        later = make_row(20, True, " duplicate")
        earlier = make_row(10, True, " duplicate", ("G", "D1", "D2", "D3", "D4"))
        rows[1] = later
        rows[2] = earlier
        dataframe, statistics = clean_and_shuffle_dataframe(
            Dataset.from_list(rows), self.clean_args, LAW_CONFIG
        )
        self.assertEqual(len(dataframe), 4)
        self.assertEqual(statistics["component_duplicates_removed"], 1)
        self.assertEqual(statistics["duplicate_gold_removed"], 1)
        duplicate_question = earlier["question"]
        kept = dataframe[dataframe["question"].eq(duplicate_question)].iloc[0]
        self.assertEqual(kept["context"], earlier["context"])

    def test_generic_pmix_balance_and_split_keep_exact_80_20(self):
        rows = []
        for index in range(80):
            rows.append(
                {
                    "context": f"g{index}",
                    "question": "q",
                    "CoT": "c",
                    "answer": "a",
                    "has_gold": True,
                    "max_length": 100,
                }
            )
        for index in range(25):
            rows.append(
                {
                    "context": f"n{index}",
                    "question": "q",
                    "CoT": "c",
                    "answer": "a",
                    "has_gold": False,
                    "max_length": 100,
                }
            )
        dataframe, stats = balance_pmix_pool(
            Dataset.from_list(rows).to_pandas(), 80
        )
        self.assertEqual(stats["after"], {"gold": 80, "no_gold": 20, "total": 100})
        splits = split_dataset(dataframe, train_size=80, mix_gold_percent=80)
        self.assertEqual(len(splits["train"]), 80)
        self.assertEqual(len(splits["test"]), 20)
        # has_gold is used only for the stratified split and intentionally
        # removed before tokenization/Trainer, like every earlier PMIX mode.
        self.assertNotIn("has_gold", splits["train"].column_names)


if __name__ == "__main__":
    unittest.main()
