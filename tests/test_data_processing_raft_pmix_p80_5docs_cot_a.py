import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from datasets import Dataset

from src.scripts.data_processing_raft_pmix_5docs_common import (
    DOMAIN_CONFIGS,
    EMBEDDING_MODEL,
    EMBEDDING_REVISION,
    SCENARIO,
    build_retrieval_contract,
    checkpoint_row,
    choose_d5,
    load_retrieval_checkpoint,
    main,
    materialize_p80_5docs,
    retrieve_d5,
    save_retrieval_checkpoint,
    validate_output,
    validate_p80_cohort,
)
from src.scripts.raft_pmix_3docs_utils import combine_documents


def make_parent_row(index):
    documents = {
        "G": f"Golden context riêng biệt số {index}",
        "D1": f"Hard distractor one riêng biệt số {index}",
        "D2": f"Hard distractor two riêng biệt số {index}",
        "D3": f"Hard distractor three riêng biệt số {index}",
        "D4": f"Hard distractor four riêng biệt số {index}",
    }
    labels = ["G", "D1", "D2", "D3", "D4"]
    shift = index % len(labels)
    order = labels[shift:] + labels[:shift]
    row = {
        "source_row_id": index,
        "question": f"Câu hỏi pháp luật đủ dài cho bản ghi số {index}?",
        "golden_context": documents["G"],
        "distractor_1": documents["D1"],
        "distractor_2": documents["D2"],
        "distractor_3": documents["D3"],
        "distractor_4": documents["D4"],
        "context": combine_documents([documents[label] for label in order]),
        "CoT": f"Chuỗi suy luận gốc cần được giữ nguyên số {index}",
        "answer": f"Đáp án chính xác duy nhất số {index}",
        "has_gold": True,
        "gold_percent": 100,
        "document_count": 5,
        "document_order": ",".join(order),
        "gold_position": order.index("G") + 1,
        "target_unchanged_from_source": True,
        "target_may_reference_removed_gold": False,
        "base_retrieval_model": EMBEDDING_MODEL,
        "base_retrieval_top_k": 10,
        "extension_retrieval_model": EMBEDDING_MODEL,
        "extension_retrieval_revision": EMBEDDING_REVISION,
        "extension_retrieval_top_k": 20,
        "extension_index_type": "hnsw",
        "retrieval_contract_hash": f"parent-contract-{index}",
        "document_order_seed": 29,
        "scenario": "RAFT_P100_5DOCS_CoT_A",
    }
    for number in range(1, 5):
        row[f"distractor_{number}_score"] = 0.9 - number * 0.1
        row[f"distractor_{number}_corpus_index"] = index * 10 + number
        row[f"distractor_{number}_retrieval_rank"] = number + 1
    return row


def make_parent(size=20):
    return Dataset.from_list([make_parent_row(index) for index in range(size)])


def make_p80_cohort(parent, no_gold_ids=None, mismatch_d3_id=None):
    if no_gold_ids is None:
        no_gold_ids = {0, 1, 2, 3}
    rows = []
    for parent_row in parent:
        key = int(parent_row["source_row_id"])
        has_gold = key not in no_gold_ids
        row = {
            "source_row_id": key,
            "question": parent_row["question"],
            "golden_context": parent_row["golden_context"],
            "distractor_1": parent_row["distractor_1"],
            "distractor_2": parent_row["distractor_2"],
            "CoT": parent_row["CoT"],
            "answer": parent_row["answer"],
            "has_gold": has_gold,
            "gold_percent": 80,
            "scenario": "RAFT_PMIX_P80_3DOCS_CoT_A",
            "distractor_3": None,
            "distractor_3_score": None,
            "distractor_3_corpus_index": None,
            "distractor_3_retrieval_rank": None,
        }
        if not has_gold:
            row["distractor_3"] = parent_row["distractor_3"]
            row["distractor_3_score"] = parent_row["distractor_3_score"]
            row["distractor_3_corpus_index"] = parent_row[
                "distractor_3_corpus_index"
            ]
            row["distractor_3_retrieval_rank"] = parent_row[
                "distractor_3_retrieval_rank"
            ]
            if key == mismatch_d3_id:
                row["distractor_3"] = f"P80 retrieval D3 khác parent số {key}"
                row["distractor_3_corpus_index"] = 9999
        rows.append(row)
    return Dataset.from_list(rows)


def make_args(**overrides):
    values = {
        "embedding_model": EMBEDDING_MODEL,
        "embedding_revision": EMBEDDING_REVISION,
        "top_k": 20,
        "batch_size": 2,
        "query_batch_size": 2,
        "checkpoint_every": 1,
        "no_retrieval_checkpoint": True,
        "retrieval_checkpoint": None,
        "index_type": "hnsw",
        "faiss_threads": 1,
        "max_seq_length": 2048,
        "p100_5docs_dataset": "org/p100-5docs",
        "p100_5docs_revision": "1" * 40,
        "p80_3docs_dataset": "org/p80-3docs",
        "p80_3docs_revision": "2" * 40,
        "source_dataset": "org/source",
        "source_revision": "3" * 40,
        "benchmark_dataset": "org/benchmark",
        "benchmark_revision": "4" * 40,
        "source_file": None,
        "p100_5docs_file": None,
        "p80_3docs_file": None,
        "benchmark_train_file": None,
        "corpus_amount": None,
    }
    values.update(overrides)
    return SimpleNamespace(**values)


def make_d5_results(parent, no_gold_ids, corpus):
    results = {}
    for offset, parent_row in enumerate(
        row for row in parent if int(row["source_row_id"]) in no_gold_ids
    ):
        corpus_index = offset
        results[str(parent_row["source_row_id"])] = {
            "source_row_id": parent_row["source_row_id"],
            "parent_row_fingerprint": "not-used-by-materializer",
            "retrieval_contract_hash": "contract",
            "distractor_5": corpus[corpus_index],
            "distractor_5_score": 0.5,
            "distractor_5_corpus_index": corpus_index,
            "distractor_5_retrieval_rank": 6,
        }
    return results


class FakeModel:
    def __init__(self, *args, **kwargs):
        self.max_seq_length = None
        self.encoded = []

    def encode(self, texts, **kwargs):
        self.encoded.extend(texts)
        return np.zeros((len(texts), 2), dtype="float32")


class FakeIndex:
    def __init__(self, corpus_size):
        self.corpus_size = corpus_size
        self.calls = 0

    def search(self, embeddings, top_k):
        self.calls += 1
        candidates = np.arange(min(top_k, self.corpus_size), dtype="int64")
        if len(candidates) < top_k:
            candidates = np.pad(
                candidates, (0, top_k - len(candidates)), constant_values=-1
            )
        indices = np.tile(candidates, (len(embeddings), 1))
        scores = np.tile(
            np.linspace(0.99, 0.20, top_k, dtype="float32"),
            (len(embeddings), 1),
        )
        return scores, indices


class P80FiveDocsDataProcessingTest(unittest.TestCase):
    def test_exact_contracts_cover_all_domains(self):
        self.assertEqual(SCENARIO, "RAFT_PMIX_P80_5DOCS_CoT_A")
        self.assertEqual(set(DOMAIN_CONFIGS), {"law", "medical", "wiki"})
        for domain, config in DOMAIN_CONFIGS.items():
            self.assertRegex(config.source_revision, r"^[0-9a-f]{40}$")
            self.assertRegex(config.p100_5docs_revision, r"^[0-9a-f]{40}$")
            self.assertRegex(config.p80_3docs_revision, r"^[0-9a-f]{40}$")
            self.assertRegex(config.benchmark_revision, r"^[0-9a-f]{40}$")
            self.assertEqual(
                config.output_dataset,
                f"strongpear/{domain}_raft_pmix_p80_5docs_cot_a_bge_m3",
            )

    def test_wrapper_rejects_contract_override_before_loading(self):
        with self.assertRaisesRegex(ValueError, "khóa exact"):
            main(
                [
                    "--domain",
                    "law",
                    "--p100-5docs-revision",
                    "0" * 40,
                    "--validate-quality-only",
                ]
            )

    def test_cohort_uses_exact_p80_membership_and_allows_d3_diagnostic_drift(self):
        parent = make_parent()
        cohort = make_p80_cohort(parent, mismatch_d3_id=0)
        no_gold_ids, d3_match_by_id, stats = validate_p80_cohort(parent, cohort)
        self.assertEqual(no_gold_ids, {"0", "1", "2", "3"})
        self.assertFalse(d3_match_by_id["0"])
        self.assertTrue(d3_match_by_id["1"])
        self.assertEqual(stats["d3_signature_mismatches"], 1)

        rows = [dict(row) for row in cohort]
        rows[5]["answer"] = "Target bị thay đổi"
        with self.assertRaisesRegex(AssertionError, "protected"):
            validate_p80_cohort(parent, Dataset.from_list(rows))

    def test_large_cohort_replacement_positions_must_be_distributed(self):
        parent = make_parent(100)
        balanced = make_p80_cohort(parent, no_gold_ids=set(range(20)))
        _, _, stats = validate_p80_cohort(parent, balanced)
        self.assertEqual(
            stats["replacement_positions"],
            {1: 4, 2: 4, 3: 4, 4: 4, 5: 4},
        )

        one_position_only = set(range(0, 100, 5))
        unbalanced = make_p80_cohort(parent, no_gold_ids=one_position_only)
        with self.assertRaisesRegex(AssertionError, "replacement position"):
            validate_p80_cohort(parent, unbalanced)

    def test_choose_d5_skips_invalid_existing_and_answer_leaking_candidates(self):
        row = make_parent_row(0)
        corpus = [
            row["golden_context"],
            row["distractor_1"],
            row["distractor_2"],
            row["distractor_3"],
            row["distractor_4"],
            f"Tài liệu này làm lộ {row['answer']}",
            "Hard distractor D5 hợp lệ và không chứa đáp án",
        ]
        selected = choose_d5(
            row,
            corpus,
            np.asarray([-1, 99, 0, 1, 2, 3, 4, 5, 6]),
            np.linspace(0.99, 0.20, 9),
        )
        self.assertEqual(
            selected["text"], "Hard distractor D5 hợp lệ và không chứa đáp án"
        )
        self.assertEqual(selected["retrieval_rank"], 9)

    def test_materialization_is_exact_80_20_and_only_replaces_g(self):
        parent = make_parent()
        cohort = make_p80_cohort(parent, mismatch_d3_id=0)
        no_gold_ids, d3_match_by_id, _ = validate_p80_cohort(parent, cohort)
        corpus = [f"D5 corpus hợp lệ số {index}" for index in range(4)]
        args = make_args()
        output = materialize_p80_5docs(
            parent,
            no_gold_ids,
            d3_match_by_id,
            make_d5_results(parent, {0, 1, 2, 3}, corpus),
            args,
            "contract",
        )
        validate_output(
            output,
            parent,
            no_gold_ids,
            d3_match_by_id,
            args,
            "contract",
            corpus,
        )

        self.assertEqual(sum(output["has_gold"]), 16)
        for row in output:
            source = parent[int(row["source_row_id"])]
            self.assertEqual(row["CoT"], source["CoT"])
            self.assertEqual(row["answer"], source["answer"])
            if row["has_gold"]:
                self.assertEqual(row["context"], source["context"])
            else:
                self.assertNotIn(source["golden_context"], row["context"])
                self.assertEqual(
                    row["replacement_position"], source["gold_position"]
                )

    def test_output_target_drift_and_d5_leakage_are_rejected(self):
        parent = make_parent()
        cohort = make_p80_cohort(parent)
        no_gold_ids, d3_match_by_id, _ = validate_p80_cohort(parent, cohort)
        corpus = [f"D5 corpus hợp lệ số {index}" for index in range(4)]
        args = make_args()
        output = materialize_p80_5docs(
            parent,
            no_gold_ids,
            d3_match_by_id,
            make_d5_results(parent, {0, 1, 2, 3}, corpus),
            args,
            "contract",
        )
        rows = [dict(row) for row in output]
        rows[0]["answer"] = "Target bị thay đổi"
        with self.assertRaisesRegex(AssertionError, "thay đổi"):
            validate_output(
                Dataset.from_list(rows),
                parent,
                no_gold_ids,
                d3_match_by_id,
                args,
                "contract",
                corpus,
            )

        rows = [dict(row) for row in output]
        rows[0]["distractor_5"] = parent[0]["golden_context"]
        rows[0]["context"] = combine_documents(
            [
                rows[0][label]
                for label in (
                    "distractor_5",
                    "distractor_1",
                    "distractor_2",
                    "distractor_3",
                    "distractor_4",
                )
            ]
        )
        with self.assertRaises(AssertionError):
            validate_output(
                Dataset.from_list(rows),
                parent,
                no_gold_ids,
                d3_match_by_id,
                args,
                "contract",
                corpus,
            )

    def test_checkpoint_resume_skips_completed_rows(self):
        parent = make_parent().select([0, 1])
        corpus = ["D5 corpus resume zero", "D5 corpus resume one"]
        args = make_args(top_k=6)
        contract, _ = build_retrieval_contract(args, corpus)
        first = checkpoint_row(
            parent[0],
            {"text": corpus[0], "score": 0.8, "corpus_index": 0, "retrieval_rank": 1},
            contract,
        )
        with tempfile.TemporaryDirectory() as directory:
            checkpoint_path = str(Path(directory) / "d5.parquet")
            save_retrieval_checkpoint(checkpoint_path, {"0": first})
            resume_args = make_args(
                top_k=6,
                no_retrieval_checkpoint=False,
                retrieval_checkpoint=checkpoint_path,
            )
            loaded = load_retrieval_checkpoint(
                checkpoint_path, parent, corpus, contract, resume_args
            )
            model = FakeModel()
            index = FakeIndex(len(corpus))
            results = retrieve_d5(
                parent,
                corpus,
                index,
                model,
                resume_args,
                contract,
                preloaded_results=loaded,
            )
            self.assertEqual(set(results), {"0", "1"})
            self.assertEqual(model.encoded, [parent[1]["question"]])
            self.assertEqual(index.calls, 1)

    def test_local_full_pipeline_writes_valid_output_without_real_model(self):
        parent = make_parent()
        cohort = make_p80_cohort(parent)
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
                    "question": "Câu hỏi sealed test hoàn toàn khác biệt?",
                    "context": "Golden sealed test hoàn toàn khác biệt",
                }
            ]
        )
        source = Dataset.from_list(
            [
                {"context": f"Nguồn corpus D5 an toàn và riêng biệt số {index}"}
                for index in range(30)
            ]
        )
        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            files = {
                "source": directory / "source.parquet",
                "parent": directory / "parent.parquet",
                "cohort": directory / "cohort.parquet",
                "train": directory / "train.parquet",
                "test": directory / "test.parquet",
                "output": directory / "output.parquet",
            }
            source.to_parquet(files["source"])
            parent.to_parquet(files["parent"])
            cohort.to_parquet(files["cohort"])
            canonical_train.to_parquet(files["train"])
            canonical_test.to_parquet(files["test"])

            fake_index = FakeIndex(len(source))
            argv = [
                "--domain",
                "law",
                "--amount",
                "10",
                "--corpus-amount",
                "30",
                "--top-k",
                "20",
                "--index-type",
                "flat",
                "--source-file",
                str(files["source"]),
                "--p100-5docs-file",
                str(files["parent"]),
                "--p80-3docs-file",
                str(files["cohort"]),
                "--benchmark-train-file",
                str(files["train"]),
                "--benchmark-test-file",
                str(files["test"]),
                "--no-corpus-cache",
                "--no-faiss-index-cache",
                "--no-retrieval-checkpoint",
                "--output-parquet",
                str(files["output"]),
            ]
            with (
                patch(
                    "src.scripts.data_processing_raft_pmix_5docs_common."
                    "SentenceTransformer",
                    FakeModel,
                ),
                patch(
                    "src.scripts.data_processing_raft_pmix_5docs_common."
                    "load_or_encode_corpus_embeddings",
                    return_value=np.zeros((len(source), 2), dtype="float32"),
                ),
                patch(
                    "src.scripts.data_processing_raft_pmix_5docs_common."
                    "load_or_build_faiss_index",
                    return_value=fake_index,
                ),
            ):
                output = main(argv)

            self.assertTrue(files["output"].exists())
            self.assertEqual(len(output), 10)
            self.assertEqual(sum(output["has_gold"]), 8)
            self.assertEqual(fake_index.calls, 1)


if __name__ == "__main__":
    unittest.main()
