import unittest
from types import SimpleNamespace

import numpy as np
from datasets import Dataset

from src.benchmark.build_rag_benchmark import (
    DOMAIN_CONFIGS,
    PROTOCOL_VERSION,
    build_unique_corpus,
    document_id,
    exact_search,
    materialize_retrieval_rows,
    validate_rag_split,
)


def make_args():
    return SimpleNamespace(
        retrieval_top_k=10,
        gold_dataset_id="strongpear/vi_raft_golden_benchmark_v1",
        gold_revision="8" * 40,
        embedding_model_id="BAAI/bge-m3",
        embedding_model_revision="5" * 40,
    )


def make_golden():
    return Dataset.from_list(
        [
            {
                "benchmark_id": "law-one",
                "domain": "law",
                "benchmark_subset": "calibration",
                "question": "Quy định nào áp dụng?",
                "golden_context": "Đây là văn bản chứa đáp án đúng.",
            },
            {
                "benchmark_id": "law-two",
                "domain": "law",
                "benchmark_subset": "calibration",
                "question": "Thời hạn là bao lâu?",
                "golden_context": "Thời hạn thực hiện là mười ngày.",
            },
        ]
    )


class BuildRagBenchmarkTest(unittest.TestCase):
    def test_unique_corpus_uses_normalized_content_hash(self):
        ids, contexts = build_unique_corpus(
            [
                {"context": "Điều 1  quy định."},
                {"context": "  ĐIỀU 1 quy định. "},
                {"context": "Điều 2 quy định."},
            ]
        )
        self.assertEqual(len(ids), 2)
        self.assertEqual(len(contexts), 2)
        self.assertEqual(ids[0], document_id(contexts[0]))

    def test_exact_search_returns_highest_cosine_first(self):
        corpus = np.asarray([[1.0, 0.0], [0.0, 1.0], [0.7, 0.7]], dtype="float32")
        query = np.asarray([[1.0, 0.0]], dtype="float32")
        scores, indices = exact_search(corpus, query, 2)
        self.assertEqual(indices[0].tolist(), [0, 2])
        self.assertGreater(scores[0][0], scores[0][1])

    def test_materialized_output_is_reference_free_and_r3_r5_audited(self):
        golden = make_golden()
        contexts = [row["golden_context"] for row in golden]
        contexts.extend(f"Tài liệu nhiễu số {index}" for index in range(8))
        doc_ids = [document_id(context) for context in contexts]
        indices = np.asarray(
            [
                list(range(10)),
                [2, 3, 4, 5, 6, 1, 7, 8, 9, 0],
            ],
            dtype="int64",
        )
        scores = np.asarray(
            [[1.0 - 0.05 * index for index in range(10)]] * 2,
            dtype="float32",
        )
        args = make_args()
        output = materialize_retrieval_rows(
            golden,
            DOMAIN_CONFIGS["law"],
            "calibration",
            doc_ids,
            contexts,
            scores,
            indices,
            args,
        )
        audit = validate_rag_split(
            output,
            golden,
            DOMAIN_CONFIGS["law"],
            "calibration",
            args,
        )
        self.assertEqual(output[0]["benchmark_version"], PROTOCOL_VERSION)
        self.assertTrue(output[0]["exact_gold_hit_at_3"])
        self.assertFalse(output[1]["exact_gold_hit_at_5"])
        self.assertTrue(output[1]["exact_gold_hit_at_10"])
        self.assertEqual(output[1]["exact_gold_rank"], 6)
        self.assertAlmostEqual(audit["exact_gold_hit_at_1"], 0.5)
        self.assertAlmostEqual(audit["exact_gold_hit_at_3"], 0.5)
        self.assertAlmostEqual(audit["exact_gold_mrr_at_10"], (1.0 + 1.0 / 6.0) / 2.0)
        self.assertGreater(audit["exact_gold_ndcg_at_10"], 0.5)
        for forbidden in ("golden_context", "reference_cot", "reference_answer", "answer"):
            self.assertNotIn(forbidden, output.column_names)


if __name__ == "__main__":
    unittest.main()
