import sys
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from datasets import Dataset

from src.scripts.raft_pmix_p80_5docs_a.training_law import (
    CONFIG as LAW_CONFIG,
    DATASET_REVISION as LAW_REVISION,
    PARENT_DATASET_REVISION as LAW_PARENT_REVISION,
)
from src.scripts.raft_pmix_p80_5docs_a.training_medical import (
    CONFIG as MEDICAL_CONFIG,
    DATASET_REVISION as MEDICAL_REVISION,
    PARENT_DATASET_REVISION as MEDICAL_PARENT_REVISION,
)
from src.scripts.raft_pmix_p80_5docs_a.training_wiki import (
    CONFIG as WIKI_CONFIG,
    DATASET_REVISION as WIKI_REVISION,
    PARENT_DATASET_REVISION as WIKI_PARENT_REVISION,
)
from src.scripts.training_raft_common import (
    ANSWER_ONLY_TARGET_FORMAT,
    balance_pmix_pool,
    clean_and_shuffle_dataframe,
    combine_documents,
    create_instruction,
    finalize_runtime_args,
    parse_args,
    split_dataset,
    training_columns_for_config,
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
        visible = {
            label: documents[label]
            for label in ("G", "D1", "D2", "D3", "D4")
        }
        distractor_5 = None
        gold_position = parent_order.index("G") + 1
        replacement_position = None
    else:
        order = tuple("D5" if label == "G" else label for label in parent_order)
        visible = {
            label: documents[label]
            for label in ("D1", "D2", "D3", "D4", "D5")
        }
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
        "target_unchanged_from_source": False,
        "target_may_reference_removed_gold": not has_gold,
        "scenario": "RAFT_PMIX_P80_5DOCS_A",
        "question": f"Đây là một câu hỏi đủ dài để kiểm tra{suffix}?",
        "answer": f"Đáp án gốc phải được giữ nguyên{suffix}",
        "answer_unchanged_from_source": True,
        "target_format": "answer_only",
        "cot_in_target": False,
        "cot_removed_from_parent": True,
        "target_format_changed_from_parent": True,
        "parent_scenario": "RAFT_PMIX_P80_5DOCS_CoT_A",
        "parent_dataset": LAW_CONFIG.parent_dataset_id,
        "parent_revision": LAW_PARENT_REVISION,
        "source_cot_sha256": "a" * 64,
        "parent_target_sha256": "b" * 64,
        "parent_row_sha256": "c" * 64,
    }


def make_valid_mix():
    return [
        make_row(1, False, " no-gold"),
        make_row(2, True, " gold-2"),
        make_row(3, True, " gold-3", ("G", "D4", "D3", "D2", "D1")),
        make_row(4, True, " gold-4", ("D1", "G", "D4", "D3", "D2")),
        make_row(5, True, " gold-5", ("D4", "D3", "D2", "D1", "G")),
    ]


class P80FiveDocsAnswerOnlyTrainingPipelineTest(unittest.TestCase):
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

    def test_all_domains_pin_exact_output_parent_and_dedup_contracts(self):
        expected = (
            (
                LAW_CONFIG,
                LAW_REVISION,
                LAW_PARENT_REVISION,
                89_000,
                (91_279, 72_746, 18_533),
            ),
            (
                MEDICAL_CONFIG,
                MEDICAL_REVISION,
                MEDICAL_PARENT_REVISION,
                116_000,
                (117_836, 94_013, 23_823),
            ),
            (
                WIKI_CONFIG,
                WIKI_REVISION,
                WIKI_PARENT_REVISION,
                144_000,
                (145_754, 116_603, 29_151),
            ),
        )
        for config, revision, parent_revision, train_size, dedup in expected:
            self.assertRegex(revision, r"^[0-9a-f]{40}$")
            self.assertRegex(parent_revision, r"^[0-9a-f]{40}$")
            self.assertEqual(config.dataset_revision, revision)
            self.assertEqual(config.parent_dataset_revision, parent_revision)
            self.assertEqual(config.target_format, ANSWER_ONLY_TARGET_FORMAT)
            self.assertEqual(config.scenario_name, "RAFT_PMIX_P80_5DOCS_A")
            self.assertEqual(config.document_mode, "raft_pmix_5docs")
            self.assertEqual(config.mix_gold_percent, 80)
            self.assertEqual(config.train_size, train_size)
            self.assertEqual(
                (
                    config.expected_records_after_deduplication,
                    config.expected_gold_records_after_deduplication,
                    config.expected_no_gold_records_after_deduplication,
                ),
                dedup,
            )
            args = self.runtime_args(config)
            validate_hub_revision_pins(args)
            self.assertIsNone(args.max_length)
            self.assertEqual(
                (
                    args.train_batch_size,
                    args.eval_batch_size,
                    args.gradient_accumulation_steps,
                ),
                (1, 1, 4),
            )
            self.assertEqual(
                validate_training_schedule(train_size, args), train_size // 4
            )

    def test_answer_only_schema_prompt_and_target_are_cot_free(self):
        dataset = Dataset.from_list(make_valid_mix())
        self.assertNotIn("CoT", dataset.column_names)
        validate_source_schema(dataset, LAW_CONFIG)
        dataframe, statistics = clean_and_shuffle_dataframe(
            dataset, self.clean_args, LAW_CONFIG
        )
        self.assertEqual(list(dataframe.columns), ["context", "question", "answer", "has_gold"])
        self.assertEqual(statistics["mix_after_deduplication"], {"gold": 4, "no_gold": 1})
        prompt = create_instruction(dataframe.iloc[0], LAW_CONFIG)
        self.assertNotIn("\nSuy luận:", prompt)
        self.assertNotIn("CoT", prompt)
        self.assertTrue(prompt.endswith(dataframe.iloc[0]["answer"]))
        self.assertEqual(
            training_columns_for_config(LAW_CONFIG),
            ["context", "question", "answer", "max_length"],
        )

    def test_schema_and_s7_provenance_fail_closed(self):
        valid = Dataset.from_list(make_valid_mix())
        with self.assertRaisesRegex(ValueError, "parent_row_sha256"):
            validate_source_schema(valid.remove_columns("parent_row_sha256"), LAW_CONFIG)

        with_cot = valid.add_column("CoT", ["must not be trained"] * len(valid))
        with self.assertRaisesRegex(ValueError, "không được chứa cột CoT"):
            validate_source_schema(with_cot, LAW_CONFIG)

        for field, value in (
            ("target_format", "cot_answer"),
            ("parent_revision", "0" * 40),
            ("source_cot_sha256", "not-a-sha"),
            ("cot_in_target", True),
        ):
            rows = make_valid_mix()
            rows[0][field] = value
            with self.subTest(field=field), self.assertRaisesRegex(
                ValueError, "metadata contract"
            ):
                clean_and_shuffle_dataframe(
                    Dataset.from_list(rows), self.clean_args, LAW_CONFIG
                )

    def test_answer_only_dedup_ignores_order_and_has_no_hidden_cot_identity(self):
        rows = make_valid_mix()
        later = make_row(20, True, " duplicate")
        earlier = make_row(
            10,
            True,
            " duplicate",
            ("G", "D1", "D2", "D3", "D4"),
        )
        # Provenance hashes differ, but neither may participate in target identity.
        later["source_cot_sha256"] = "d" * 64
        earlier["source_cot_sha256"] = "e" * 64
        rows[1] = later
        rows[2] = earlier
        dataframe, statistics = clean_and_shuffle_dataframe(
            Dataset.from_list(rows), self.clean_args, LAW_CONFIG
        )
        self.assertEqual(len(dataframe), 4)
        self.assertEqual(statistics["component_duplicates_removed"], 1)
        self.assertEqual(
            statistics["deduplication_identity"],
            "visible_document_set(5)+question+answer "
            "(NFC/casefold; order and source roles ignored)",
        )
        kept = dataframe[dataframe["question"].eq(earlier["question"])].iloc[0]
        self.assertEqual(kept["context"], earlier["context"])

    def test_answer_only_split_keeps_exact_p80_without_cot_column(self):
        rows = []
        for index in range(80):
            rows.append(
                {
                    "context": f"g{index}",
                    "question": "q",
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
                    "answer": "a",
                    "has_gold": False,
                    "max_length": 100,
                }
            )
        dataframe, statistics = balance_pmix_pool(
            Dataset.from_list(rows).to_pandas(), 80
        )
        self.assertEqual(
            statistics["after"], {"gold": 80, "no_gold": 20, "total": 100}
        )
        splits = split_dataset(
            dataframe,
            train_size=80,
            mix_gold_percent=80,
            training_columns=training_columns_for_config(LAW_CONFIG),
        )
        self.assertEqual(
            splits["train"].column_names,
            ["context", "question", "answer", "max_length"],
        )
        self.assertNotIn("CoT", splits["test"].column_names)


if __name__ == "__main__":
    unittest.main()
