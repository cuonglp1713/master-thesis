import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from datasets import Dataset

from src.scripts.data_processing_raft_p100_5docs_common import (
    DOMAIN_CONFIGS,
    SCENARIO,
    align_to_canonical_train,
    choose_extension_distractors,
    clean_quality_rows,
    load_retrieval_checkpoint,
    load_or_build_faiss_index,
    materialize_p100_5docs,
    retrieve_d3_d4,
    stable_document_order,
    validate_output,
    validate_p100_rows,
)
from src.scripts.raft_p100_5docs_cot_a.data_processing import (
    OUTPUT_DATASET,
    main as law_main,
)
from src.scripts.raft_pmix_3docs_utils import combine_documents


def make_p100_row(index):
    golden = f"Golden legal context {index}"
    d1 = f"Existing hard distractor one {index}"
    d2 = f"Existing hard distractor two {index}"
    return {
        "source_row_id": index,
        "question": f"Câu hỏi pháp luật đủ dài số {index}?",
        "golden_context": golden,
        "distractor_1": d1,
        "distractor_2": d2,
        "context": combine_documents([golden, d1, d2]),
        "CoT": f"Suy luận gốc không đổi {index}",
        "answer": f"Đáp án thật đủ dài số {index}",
        "distractor_1_score": 0.8,
        "distractor_2_score": 0.7,
        "distractor_1_corpus_index": 100 + index,
        "distractor_2_corpus_index": 200 + index,
        "distractor_1_retrieval_rank": 2,
        "distractor_2_retrieval_rank": 3,
        "retrieval_model": "BAAI/bge-m3",
        "retrieval_top_k": 10,
        "scenario": "Q_G_D1_D2_CoT_A",
    }


def make_args(checkpoint=None):
    return SimpleNamespace(
        embedding_model="BAAI/bge-m3",
        embedding_revision="4" * 40,
        top_k=8,
        batch_size=2,
        query_batch_size=2,
        checkpoint_every=1,
        no_retrieval_checkpoint=checkpoint is None,
        retrieval_checkpoint=checkpoint,
        document_order_seed=29,
        index_type="flat",
        no_faiss_index_cache=True,
        faiss_index_cache=None,
        p100_dataset="org/p100",
        p100_revision="1" * 40,
        source_dataset="org/source",
        source_revision="2" * 40,
        benchmark_dataset="org/benchmark",
        benchmark_revision="3" * 40,
    )


def make_extensions(scenario):
    return [
        {
            "source_row_id": row["source_row_id"],
            "source_row_fingerprint": "unused-by-materializer",
            "retrieval_contract_hash": "contract",
            "distractor_3": f"New hard distractor three {row['source_row_id']}",
            "distractor_3_score": 0.6,
            "distractor_3_corpus_index": 300 + row["source_row_id"],
            "distractor_3_retrieval_rank": 4,
            "distractor_4": f"New hard distractor four {row['source_row_id']}",
            "distractor_4_score": 0.5,
            "distractor_4_corpus_index": 400 + row["source_row_id"],
            "distractor_4_retrieval_rank": 5,
        }
        for row in scenario
    ]


class FakeModel:
    def __init__(self):
        self.encoded = []

    def encode(self, texts, **kwargs):
        self.encoded.extend(texts)
        return np.zeros((len(texts), 2), dtype="float32")


class FakeIndex:
    def __init__(self, indices):
        self.indices = np.asarray(indices, dtype="int64")
        self.calls = 0

    def search(self, embeddings, top_k):
        self.calls += 1
        rows = len(embeddings)
        indices = np.tile(self.indices[:top_k], (rows, 1))
        scores = np.tile(
            np.linspace(0.99, 0.2, len(indices[0]), dtype="float32"),
            (rows, 1),
        )
        return scores, indices


class FailingIndex:
    def search(self, embeddings, top_k):
        raise AssertionError("Completed retrieval checkpoint should skip search.")


class RaftP100FiveDocsDataProcessingTest(unittest.TestCase):
    def test_law_wrapper_pins_exact_inputs_and_output(self):
        config = DOMAIN_CONFIGS["law"]
        self.assertEqual(SCENARIO, "RAFT_P100_5DOCS_CoT_A")
        self.assertEqual(OUTPUT_DATASET, config.output_dataset)
        self.assertEqual(
            OUTPUT_DATASET,
            "strongpear/law_raft_p100_5docs_cot_a_bge_m3",
        )
        with self.assertRaisesRegex(ValueError, "khóa exact domain"):
            law_main(
                [
                    "--p100-revision",
                    "0" * 40,
                    "--validate-quality-only",
                ]
            )

    def test_common_has_exact_contracts_for_all_three_domains(self):
        self.assertEqual(set(DOMAIN_CONFIGS), {"law", "medical", "wiki"})
        for domain, config in DOMAIN_CONFIGS.items():
            self.assertRegex(config.source_revision, r"^[0-9a-f]{40}$")
            self.assertRegex(config.p100_revision, r"^[0-9a-f]{40}$")
            self.assertRegex(config.benchmark_revision, r"^[0-9a-f]{40}$")
            self.assertEqual(
                config.output_dataset,
                f"strongpear/{domain}_raft_p100_5docs_cot_a_bge_m3",
            )
        with self.assertRaisesRegex(ValueError, "khóa exact domain"):
            law_main(
                [
                    "--output-dataset",
                    "strongpear/wrong-output",
                    "--validate-quality-only",
                ]
            )

    def test_alignment_is_complete_and_excludes_sealed_test(self):
        p100 = Dataset.from_list([make_p100_row(index) for index in range(3)])
        canonical_train = Dataset.from_list(
            [
                {
                    "source_row_id": index,
                    "question": make_p100_row(index)["question"],
                    "context": make_p100_row(index)["golden_context"],
                }
                for index in (0, 1)
            ]
        )
        canonical_test = Dataset.from_list(
            [
                {
                    "source_row_id": 2,
                    "question": make_p100_row(2)["question"],
                    "context": make_p100_row(2)["golden_context"],
                }
            ]
        )
        aligned = align_to_canonical_train(p100, canonical_train, canonical_test)
        self.assertEqual(list(aligned["source_row_id"]), [0, 1])

        incomplete = p100.select([0, 2])
        with self.assertRaisesRegex(ValueError, "thiếu 1 canonical train"):
            align_to_canonical_train(incomplete, canonical_train, canonical_test)

    def test_quality_and_p100_contract_fail_before_retrieval(self):
        valid = make_p100_row(0)
        empty_answer = make_p100_row(1)
        empty_answer["answer"] = ""
        placeholder_cot = make_p100_row(2)
        placeholder_cot["CoT"] = "."
        cleaned = clean_quality_rows(
            Dataset.from_list([valid, empty_answer, placeholder_cot])
        )
        self.assertEqual(list(cleaned["source_row_id"]), [0])
        validate_p100_rows(cleaned)

        duplicate = make_p100_row(3)
        duplicate["distractor_2"] = duplicate["distractor_1"]
        duplicate["context"] = combine_documents(
            [
                duplicate["golden_context"],
                duplicate["distractor_1"],
                duplicate["distractor_2"],
            ]
        )
        with self.assertRaisesRegex(AssertionError, "G/D1/D2 bị trùng"):
            validate_p100_rows(Dataset.from_list([duplicate]))

    def test_choose_d3_d4_skips_existing_docs_answer_and_duplicate(self):
        row = make_p100_row(0)
        answer_leak = f"Đoạn này chứa {row['answer']} nên phải loại"
        corpus = [
            row["golden_context"],
            row["distractor_1"],
            row["distractor_2"],
            answer_leak,
            "Hard distractor candidate three",
            "Hard distractor candidate three",
            "Hard distractor candidate four",
        ]
        selected = choose_extension_distractors(
            row,
            corpus,
            np.arange(len(corpus)),
            np.linspace(0.99, 0.4, len(corpus)),
        )
        self.assertEqual(
            [item["text"] for item in selected],
            ["Hard distractor candidate three", "Hard distractor candidate four"],
        )
        self.assertEqual([item["retrieval_rank"] for item in selected], [5, 7])

    def test_materialization_keeps_targets_and_nested_d1_d2(self):
        scenario = Dataset.from_list([make_p100_row(index) for index in range(20)])
        args = make_args()
        output = materialize_p100_5docs(
            scenario, make_extensions(scenario), args, "contract"
        )
        validate_output(output, scenario, args, "contract")

        for row in output:
            source = make_p100_row(row["source_row_id"])
            self.assertEqual(row["CoT"], source["CoT"])
            self.assertEqual(row["answer"], source["answer"])
            self.assertEqual(row["distractor_1"], source["distractor_1"])
            self.assertEqual(row["distractor_2"], source["distractor_2"])
            self.assertEqual(row["document_count"], 5)
            self.assertTrue(row["has_gold"])
            self.assertEqual(
                row["document_order"].split(","),
                stable_document_order(row["source_row_id"], 29),
            )

    def test_output_target_or_source_provenance_drift_fails(self):
        scenario = Dataset.from_list([make_p100_row(0)])
        args = make_args()
        output = materialize_p100_5docs(
            scenario, make_extensions(scenario), args, "contract"
        )
        mutated = [dict(output[0])]
        mutated[0]["answer"] = "Target đã bị thay đổi"
        with self.assertRaisesRegex(AssertionError, "thay đổi G/D1/D2/target"):
            validate_output(
                Dataset.from_list(mutated), scenario, args, "contract"
            )

    def test_atomic_checkpoint_resumes_without_retrieving_completed_rows(self):
        scenario = Dataset.from_list([make_p100_row(0), make_p100_row(1)])
        # The same safe corpus candidates work for both fixture rows.
        corpus = [
            "Unrelated corpus zero",
            "Unrelated corpus one",
            "New safe D3 text",
            "New safe D4 text",
            "Unrelated corpus four",
            "Unrelated corpus five",
            "Unrelated corpus six",
            "Unrelated corpus seven",
        ]
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = str(Path(directory) / "retrieval.parquet")
            args = make_args(checkpoint)
            model = FakeModel()
            first = retrieve_d3_d4(
                scenario,
                corpus,
                FakeIndex([2, 3, 0, 1, 4, 5, 6, 7]),
                model,
                args,
                "contract",
            )
            self.assertTrue(Path(checkpoint).is_file())
            self.assertEqual(len(first), 2)
            self.assertEqual(model.encoded, list(scenario["question"]))

            second_model = FakeModel()
            second = retrieve_d3_d4(
                scenario,
                corpus,
                FailingIndex(),
                second_model,
                args,
                "contract",
            )
            self.assertEqual(first, second)
            self.assertEqual(second_model.encoded, [])

            with self.assertRaisesRegex(ValueError, "contract mismatch"):
                load_retrieval_checkpoint(
                    checkpoint,
                    scenario,
                    corpus,
                    "different-contract",
                    args,
                )

    def test_faiss_index_cache_reuses_exact_saved_index(self):
        embeddings = np.asarray(
            [[1.0, 0.0], [0.0, 1.0], [0.7, 0.7]], dtype="float32"
        )
        with tempfile.TemporaryDirectory() as directory:
            args = make_args()
            args.no_faiss_index_cache = False
            args.faiss_index_cache = str(Path(directory) / "corpus.faiss")
            first = load_or_build_faiss_index(embeddings, args, "contract")
            self.assertEqual(first.ntotal, 3)
            self.assertTrue(Path(args.faiss_index_cache).is_file())
            second = load_or_build_faiss_index(embeddings, args, "contract")
            self.assertEqual(second.ntotal, 3)
            with self.assertRaisesRegex(ValueError, "contract mismatch"):
                load_or_build_faiss_index(
                    embeddings, args, "different-contract"
                )


if __name__ == "__main__":
    unittest.main()
