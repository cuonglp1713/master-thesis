import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from datasets import Dataset

from src.scripts.data_processing_raft_pmix_5docs_common import (
    ANSWER_ONLY_DOMAIN_CONFIGS,
    ANSWER_ONLY_SCENARIO,
    ANSWER_ONLY_TARGET_FORMAT,
    EMBEDDING_MODEL,
    EMBEDDING_REVISION,
    SCENARIO,
    answer_only_duplicate_statistics,
    main_answer_only,
    materialize_answer_only_view,
    validate_answer_only_output,
    validate_answer_only_parent,
)
from src.scripts.raft_pmix_3docs_utils import combine_documents


LAW_BENCHMARK_REVISION = "b2455a28d66befa200ab4030440df1515d6e81e1"


def make_s6_row(index, no_gold=False):
    documents = {
        "G": f"Golden legal evidence unique row {index}",
        "D1": f"First hard distractor unique row {index}",
        "D2": f"Second hard distractor unique row {index}",
        "D3": f"Third hard distractor unique row {index}",
        "D4": f"Fourth hard distractor unique row {index}",
        "D5": f"Fifth hard distractor unique row {index}",
    }
    parent_labels = ["G", "D1", "D2", "D3", "D4"]
    shift = index % 5
    parent_order = parent_labels[shift:] + parent_labels[:shift]
    order = ["D5" if label == "G" else label for label in parent_order]
    if not no_gold:
        order = parent_order
    row = {
        "source_row_id": index,
        "question": f"Câu hỏi pháp luật đủ dài cho source row số {index}?",
        "golden_context": documents["G"],
        "distractor_1": documents["D1"],
        "distractor_2": documents["D2"],
        "distractor_3": documents["D3"],
        "distractor_4": documents["D4"],
        "distractor_5": documents["D5"] if no_gold else None,
        "context": combine_documents([documents[label] for label in order]),
        "CoT": f"Suy luận có trích dẫn chỉ dùng ở parent S6 số {index}",
        "answer": f"Đáp án pháp luật duy nhất số {index}",
        "has_gold": not no_gold,
        "gold_percent": 80,
        "document_count": 5,
        "document_order": ",".join(order),
        "parent_document_order": ",".join(parent_order),
        "gold_position": 0 if no_gold else parent_order.index("G") + 1,
        "replacement_position": parent_order.index("G") + 1 if no_gold else None,
        "target_unchanged_from_source": True,
        "target_may_reference_removed_gold": no_gold,
        "base_retrieval_model": EMBEDDING_MODEL,
        "base_retrieval_top_k": 10,
        "extension_retrieval_model": EMBEDDING_MODEL,
        "extension_retrieval_revision": EMBEDDING_REVISION,
        "extension_retrieval_top_k": 20,
        "extension_index_type": "hnsw",
        "d5_retrieval_model": EMBEDDING_MODEL,
        "d5_retrieval_revision": EMBEDDING_REVISION,
        "d5_retrieval_top_k": 20,
        "d5_index_type": "hnsw",
        "retrieval_contract_hash": f"s6-contract-{index}",
        "parent_retrieval_contract_hash": f"s5-contract-{index}",
        "document_order_seed": 29,
        "p80_3docs_d3_matches_parent_d3": False if no_gold else None,
        "scenario": SCENARIO,
        "parent_p100_5docs_dataset": "org/p100-five-docs",
        "parent_p100_5docs_revision": "1" * 40,
        "no_gold_cohort_dataset": "org/p80-three-docs",
        "no_gold_cohort_revision": "2" * 40,
        "source_corpus_dataset": "org/source",
        "source_corpus_revision": "3" * 40,
        "canonical_benchmark_dataset": "org/benchmark",
        "canonical_benchmark_revision": LAW_BENCHMARK_REVISION,
    }
    for number in range(1, 6):
        present = number < 5 or no_gold
        row[f"distractor_{number}_score"] = (
            0.95 - number * 0.05 if present else None
        )
        row[f"distractor_{number}_corpus_index"] = (
            index * 10 + number if present else None
        )
        row[f"distractor_{number}_retrieval_rank"] = (
            number + 1 if present else None
        )
    return row


def make_s6_parent(size=10):
    no_gold_count = round(size * 0.2)
    return Dataset.from_list(
        [make_s6_row(index, index < no_gold_count) for index in range(size)]
    )


def make_args(**overrides):
    config = ANSWER_ONLY_DOMAIN_CONFIGS["law"]
    values = {
        "parent_dataset": config.parent_dataset,
        "parent_revision": config.parent_revision,
        "benchmark_dataset": config.benchmark_dataset,
        "benchmark_revision": config.benchmark_revision,
        "min_question_chars": 10,
    }
    values.update(overrides)
    return SimpleNamespace(**values)


class P80FiveDocsAnswerOnlyDataProcessingTest(unittest.TestCase):
    def test_exact_answer_only_contracts_cover_all_domains(self):
        self.assertEqual(ANSWER_ONLY_SCENARIO, "RAFT_PMIX_P80_5DOCS_A")
        self.assertEqual(ANSWER_ONLY_TARGET_FORMAT, "answer_only")
        self.assertEqual(set(ANSWER_ONLY_DOMAIN_CONFIGS), {"law", "medical", "wiki"})
        for domain, config in ANSWER_ONLY_DOMAIN_CONFIGS.items():
            self.assertRegex(config.parent_revision, r"^[0-9a-f]{40}$")
            self.assertRegex(config.benchmark_revision, r"^[0-9a-f]{40}$")
            self.assertEqual(
                config.output_dataset,
                f"strongpear/{domain}_raft_pmix_p80_5docs_a_bge_m3",
            )

    def test_wrapper_rejects_mutable_or_wrong_parent_contract(self):
        with self.assertRaisesRegex(ValueError, "khóa exact"):
            main_answer_only(
                [
                    "--domain",
                    "law",
                    "--parent-revision",
                    "0" * 40,
                    "--validate-only",
                ]
            )

    def test_materialization_removes_cot_and_inherits_every_input_field(self):
        parent = make_s6_parent()
        args = make_args()
        validate_answer_only_parent(parent, args)
        output = materialize_answer_only_view(parent, args)
        statistics = validate_answer_only_output(output, parent, args)

        self.assertNotIn("CoT", output.column_names)
        self.assertEqual(sum(output["has_gold"]), 8)
        self.assertEqual(statistics["target_mismatch"], 0)
        for source, derived in zip(parent, output):
            self.assertEqual(derived["question"], source["question"])
            self.assertEqual(derived["context"], source["context"])
            self.assertEqual(derived["document_order"], source["document_order"])
            self.assertEqual(derived["answer"], source["answer"])
            self.assertEqual(derived["target_format"], "answer_only")
            self.assertFalse(derived["cot_in_target"])
            self.assertFalse(derived["target_unchanged_from_source"])

    def test_parent_and_output_fail_on_duplicate_or_scenario_drift(self):
        parent = make_s6_parent()
        args = make_args()
        duplicate_source_id = Dataset.from_list([dict(parent[0]), dict(parent[0])])
        with self.assertRaisesRegex(AssertionError, "trùng source_row_id"):
            validate_answer_only_parent(duplicate_source_id, args)

        output = materialize_answer_only_view(parent, args)
        rows = [dict(row) for row in output]
        rows[0]["scenario"] = SCENARIO
        with self.assertRaisesRegex(AssertionError, "scenario"):
            validate_answer_only_output(Dataset.from_list(rows), parent, args)

        rows = [dict(row) for row in output]
        rows[0]["context"] = "Context bị thay đổi ngoài S6 parent"
        with self.assertRaisesRegex(AssertionError, "inherited"):
            validate_answer_only_output(Dataset.from_list(rows), parent, args)

        rows = [dict(row) for row in output]
        rows[0]["CoT"] = parent[0]["CoT"]
        with self.assertRaisesRegex(AssertionError, "không được chứa cột CoT"):
            validate_answer_only_output(Dataset.from_list(rows), parent, args)

    def test_duplicate_audit_detects_new_identity_collapse_without_dropping_rows(self):
        first = make_s6_row(0, no_gold=True)
        second = dict(first)
        second["source_row_id"] = 1
        second["CoT"] = "Một chuỗi suy luận khác hoàn toàn"
        dataset = Dataset.from_list([first, second])
        statistics = answer_only_duplicate_statistics(dataset)
        self.assertEqual(statistics["semantic_duplicate_rows_with_cot"], 0)
        self.assertEqual(statistics["semantic_duplicate_rows_answer_only"], 1)
        self.assertEqual(statistics["additional_rows_collapsed_by_removing_cot"], 1)

    def test_local_full_pipeline_never_loads_retrieval_dependencies(self):
        parent = make_s6_parent()
        canonical_train = Dataset.from_list(
            [
                {
                    "source_row_id": row["source_row_id"],
                    "question": row["question"],
                    "context": row["golden_context"],
                }
                for row in parent
            ]
        )
        canonical_test = Dataset.from_list(
            [
                {
                    "source_row_id": 999,
                    "question": "Câu hỏi sealed test hoàn toàn tách biệt?",
                    "context": "Golden context sealed test hoàn toàn tách biệt",
                }
            ]
        )
        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            parent_path = directory / "parent.parquet"
            train_path = directory / "train.parquet"
            test_path = directory / "test.parquet"
            output_path = directory / "s7.parquet"
            parent.to_parquet(parent_path)
            canonical_train.to_parquet(train_path)
            canonical_test.to_parquet(test_path)
            output = main_answer_only(
                [
                    "--domain",
                    "law",
                    "--parent-file",
                    str(parent_path),
                    "--benchmark-train-file",
                    str(train_path),
                    "--benchmark-test-file",
                    str(test_path),
                    "--output-parquet",
                    str(output_path),
                ]
            )

            self.assertTrue(output_path.exists())
            self.assertEqual(len(output), len(parent))
            self.assertNotIn("CoT", output.column_names)
            self.assertEqual(set(output["target_format"]), {"answer_only"})


if __name__ == "__main__":
    unittest.main()
