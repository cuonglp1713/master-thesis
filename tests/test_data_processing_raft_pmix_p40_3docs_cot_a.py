import unittest
from types import SimpleNamespace

import numpy as np
from datasets import Dataset

from src.scripts.data_processing_raft_pmix_3docs_common import (
    build_parent_contract,
    build_scenario_name,
    finalize_args,
    materialize_pmix,
    parse_args,
    retrieve_no_gold_d3,
    select_no_gold_positions,
    validate_output,
    validate_parent_inheritance,
    validate_parent_source_alignment,
)
from src.scripts.raft_pmix_p40_3docs_cot_a.data_processing import (
    GOLD_PERCENT,
    OUTPUT_DATASET,
    PARENT_GOLD_PERCENT,
    PARENT_PMIX_DATASET,
    PARENT_PMIX_REVISION,
    SCENARIO,
    main as p40_main,
)


def make_scenario_row(index):
    return {
        "source_row_id": index,
        "question": f"Câu hỏi pháp luật đủ dài số {index}?",
        "golden_context": f"Golden context {index}",
        "distractor_1": f"Distractor one {index}",
        "distractor_2": f"Distractor two {index}",
        "CoT": f"Suy luận gốc {index}",
        "answer": f"Đáp án thật đủ dài số {index}",
        "distractor_1_score": 0.8,
        "distractor_2_score": 0.7,
        "distractor_1_corpus_index": 100 + index,
        "distractor_2_corpus_index": 200 + index,
        "distractor_1_retrieval_rank": 2,
        "distractor_2_retrieval_rank": 3,
    }


def make_d3_results(size, prefix="Parent"):
    return [
        {
            "text": f"{prefix} distractor three {index}",
            "score": 0.6 + index / 1_000,
            "corpus_index": 300 + index,
            "retrieval_rank": 4,
        }
        for index in range(size)
    ]


def make_args(gold_percent, with_parent=False):
    values = {
        "gold_percent": gold_percent,
        "scenario_name": build_scenario_name(gold_percent),
        "embedding_model": "BAAI/bge-m3",
        "embedding_revision": "5617a9f61b028005a4858fdac845db406aefb181",
        "top_k": 10,
        "batch_size": 4,
        "query_batch_size": 32,
        "mix_seed": 17,
        "source_dataset": "org/source",
        "source_revision": "source-sha",
        "scenario_dataset": "org/scenario",
        "scenario_revision": "scenario-sha",
        "benchmark_dataset": "org/benchmark",
        "benchmark_revision": "benchmark-sha",
        "parent_pmix_dataset": None,
        "parent_pmix_revision": None,
        "parent_gold_percent": None,
    }
    if with_parent:
        values.update(
            {
                "parent_pmix_dataset": PARENT_PMIX_DATASET,
                "parent_pmix_revision": PARENT_PMIX_REVISION,
                "parent_gold_percent": PARENT_GOLD_PERCENT,
            }
        )
    return SimpleNamespace(**values)


class FakeModel:
    def __init__(self):
        self.encoded_texts = []

    def encode(self, texts, **kwargs):
        self.encoded_texts.extend(texts)
        return np.zeros((len(texts), 2), dtype="float32")


class FakeIndex:
    def search(self, embeddings, top_k):
        rows = len(embeddings)
        indices = np.tile(np.arange(top_k, dtype="int64"), (rows, 1))
        scores = np.tile(
            np.linspace(0.9, 0.1, top_k, dtype="float32"), (rows, 1)
        )
        return scores, indices


class RaftPmixP40DataProcessingTest(unittest.TestCase):
    def setUp(self):
        self.scenario = Dataset.from_list([make_scenario_row(i) for i in range(10)])
        parent_results = make_d3_results(len(self.scenario))
        parent_positions = select_no_gold_positions(
            self.scenario,
            parent_results,
            gold_percent=PARENT_GOLD_PERCENT,
            seed=17,
        )
        self.parent = materialize_pmix(
            self.scenario,
            parent_results,
            parent_positions,
            make_args(PARENT_GOLD_PERCENT),
        )
        self.child_args = make_args(GOLD_PERCENT, with_parent=True)
        self.parent_contract = build_parent_contract(self.parent, self.child_args)

    def test_wrapper_pins_exact_repaired_p60_parent(self):
        args = finalize_args(parse_args([], default_gold_percent=GOLD_PERCENT))
        self.assertEqual(GOLD_PERCENT, 40)
        self.assertEqual(SCENARIO, "RAFT_PMIX_P40_3DOCS_CoT_A")
        self.assertEqual(args.gold_percent, 40)
        self.assertEqual(
            args.output_dataset,
            OUTPUT_DATASET,
        )
        self.assertEqual(args.parent_pmix_dataset, PARENT_PMIX_DATASET)
        self.assertEqual(args.parent_pmix_revision, PARENT_PMIX_REVISION)
        self.assertEqual(args.parent_gold_percent, 60)

    def test_medical_and_wiki_p40_fail_closed_until_p60_sha_is_supplied(self):
        for domain in ("medical", "wiki"):
            with self.assertRaisesRegex(ValueError, "cần exact P60 parent revision"):
                finalize_args(
                    parse_args(
                        ["--domain", domain],
                        default_gold_percent=GOLD_PERCENT,
                    )
                )
            args = finalize_args(
                parse_args(
                    [
                        "--domain",
                        domain,
                        "--parent-pmix-revision",
                        "a" * 40,
                    ],
                    default_gold_percent=GOLD_PERCENT,
                )
            )
            self.assertEqual(
                args.parent_pmix_dataset,
                f"strongpear/{domain}_raft_pmix_p60_3docs_cot_a_bge_m3",
            )
            self.assertEqual(args.parent_gold_percent, 60)

    def test_wrapper_rejects_wrong_p_or_parent_revision_before_loading(self):
        with self.assertRaisesRegex(ValueError, "dành cho P40"):
            p40_main(["--gold-percent", "60", "--validate-quality-only"])
        with self.assertRaisesRegex(ValueError, "khóa exact parent PMIX"):
            p40_main(
                [
                    "--parent-pmix-revision",
                    "0" * 40,
                    "--validate-quality-only",
                ]
            )
        with self.assertRaisesRegex(ValueError, "benchmark/output contract"):
            p40_main(
                [
                    "--output-dataset",
                    "strongpear/wrong_repo",
                    "--validate-quality-only",
                ]
            )

    def test_parent_d3_is_prefilled_and_only_additional_cohort_is_retrieved(self):
        validate_parent_source_alignment(self.scenario, self.parent_contract)
        parent_questions = {
            row["question"] for row in self.parent if not row["has_gold"]
        }
        model = FakeModel()
        corpus = [f"New safe corpus context {index}" for index in range(10)]
        results, no_gold_positions = retrieve_no_gold_d3(
            self.scenario,
            corpus,
            FakeIndex(),
            model,
            self.child_args,
            prefilled_d3_by_source_id=self.parent_contract["no_gold_d3"],
        )
        output = materialize_pmix(
            self.scenario,
            results,
            no_gold_positions,
            self.child_args,
        )
        validate_output(output, self.child_args)
        statistics = validate_parent_inheritance(
            output, self.parent_contract, self.child_args
        )

        self.assertEqual(statistics["parent_common_no_gold"], 4)
        self.assertEqual(statistics["additional_child_no_gold"], 2)
        self.assertEqual(statistics["child_no_gold"], 6)
        self.assertTrue(parent_questions.isdisjoint(model.encoded_texts))
        self.assertEqual(set(output["parent_pmix_revision"]), {PARENT_PMIX_REVISION})
        for parent_row in self.parent:
            if parent_row["has_gold"]:
                continue
            child_row = next(
                row
                for row in output
                if row["source_row_id"] == parent_row["source_row_id"]
            )
            for field in (
                "distractor_3",
                "distractor_3_score",
                "distractor_3_corpus_index",
                "distractor_3_retrieval_rank",
            ):
                self.assertEqual(child_row[field], parent_row[field])

    def test_rank_only_parent_drift_fails_loudly(self):
        rows = [dict(row) for row in self.parent]
        common = next(row for row in rows if not row["has_gold"])
        common["scenario"] = SCENARIO
        common["gold_percent"] = 40
        common["parent_pmix_dataset"] = PARENT_PMIX_DATASET
        common["parent_pmix_revision"] = PARENT_PMIX_REVISION
        common["parent_gold_percent"] = 60
        common["distractor_3_retrieval_rank"] += 1
        for row in rows:
            row["scenario"] = SCENARIO
            row["gold_percent"] = 40
            row["parent_pmix_dataset"] = PARENT_PMIX_DATASET
            row["parent_pmix_revision"] = PARENT_PMIX_REVISION
            row["parent_gold_percent"] = 60
        # Add two parent-gold rows to child no-gold so P40 ratio is otherwise valid.
        converted = 0
        for row in rows:
            if row["has_gold"] and converted < 2:
                row["has_gold"] = False
                row["distractor_3"] = f"Additional safe D3 {row['source_row_id']}"
                row["distractor_3_score"] = 0.5
                row["distractor_3_corpus_index"] = 900 + row["source_row_id"]
                row["distractor_3_retrieval_rank"] = 5
                row["document_order"] = "D1,D2,D3"
                row["target_may_reference_removed_gold"] = True
                row["context"] = (
                    f"[Tài liệu 1]\n{row['distractor_1']}\n\n"
                    f"[Tài liệu 2]\n{row['distractor_2']}\n\n"
                    f"[Tài liệu 3]\n{row['distractor_3']}"
                )
                converted += 1
        with self.assertRaisesRegex(AssertionError, "shared D3 mismatch"):
            validate_parent_inheritance(
                Dataset.from_list(rows), self.parent_contract, self.child_args
            )

    def test_full_law_rounding_contract(self):
        rows = 94_219
        parent_no_gold = round(rows * 0.40)
        child_no_gold = round(rows * 0.60)
        self.assertEqual(parent_no_gold, 37_688)
        self.assertEqual(child_no_gold, 56_531)
        self.assertEqual(child_no_gold - parent_no_gold, 18_843)


if __name__ == "__main__":
    unittest.main()
