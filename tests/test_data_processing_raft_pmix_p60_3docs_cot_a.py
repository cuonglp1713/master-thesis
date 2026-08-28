import unittest
from types import SimpleNamespace

from datasets import Dataset

from src.scripts.data_processing_raft_pmix_3docs_common import (
    PARENT_PMIX_CONFIGS,
    build_output_dataset,
    build_scenario_name,
    finalize_args,
    materialize_pmix,
    parse_args,
    select_no_gold_positions,
    validate_output,
)
from src.scripts.raft_pmix_p60_3docs_cot_a.data_processing import (
    GOLD_PERCENT,
    SCENARIO,
    main as p60_main,
)


def make_scenario_row(index):
    return {
        "source_row_id": index,
        "question": f"Câu hỏi pháp luật số {index}?",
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


def make_d3_results(size):
    return [
        {
            "text": f"Distractor three {index}",
            "score": 0.6,
            "corpus_index": 300 + index,
            "retrieval_rank": 4,
        }
        for index in range(size)
    ]


def make_args(gold_percent):
    return SimpleNamespace(
        gold_percent=gold_percent,
        scenario_name=build_scenario_name(gold_percent),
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


class RaftPmixP60DataProcessingTest(unittest.TestCase):
    def test_p60_wrapper_defaults_are_unambiguous(self):
        args = finalize_args(parse_args([], default_gold_percent=GOLD_PERCENT))

        self.assertEqual(GOLD_PERCENT, 60)
        self.assertEqual(SCENARIO, "RAFT_PMIX_P60_3DOCS_CoT_A")
        self.assertEqual(args.gold_percent, 60)
        self.assertEqual(args.scenario_name, SCENARIO)
        self.assertEqual(
            args.output_dataset,
            "strongpear/law_raft_pmix_p60_3docs_cot_a_bge_m3",
        )
        self.assertEqual(args.output_dataset, build_output_dataset("law", 60))
        parent = PARENT_PMIX_CONFIGS[("law", 60)]
        self.assertEqual(args.parent_pmix_dataset, parent.dataset)
        self.assertEqual(args.parent_pmix_revision, parent.revision)
        self.assertEqual(args.parent_gold_percent, 80)

    def test_all_p60_domains_pin_their_exact_p80_parent(self):
        for domain in ("law", "medical", "wiki"):
            args = finalize_args(
                parse_args(
                    ["--domain", domain],
                    default_gold_percent=GOLD_PERCENT,
                )
            )
            parent = PARENT_PMIX_CONFIGS[(domain, 60)]
            self.assertEqual(args.parent_pmix_dataset, parent.dataset)
            self.assertEqual(args.parent_pmix_revision, parent.revision)
            self.assertEqual(args.parent_gold_percent, 80)
            self.assertEqual(
                args.output_dataset,
                build_output_dataset(domain, 60),
            )

    def test_p60_wrapper_rejects_a_different_p(self):
        with self.assertRaisesRegex(ValueError, "dành cho P60"):
            p60_main(["--gold-percent", "80", "--validate-quality-only"])

    def test_p60_is_exact_60_40_and_keeps_original_targets(self):
        scenario = Dataset.from_list([make_scenario_row(i) for i in range(10)])
        d3_results = make_d3_results(len(scenario))
        args = make_args(60)
        no_gold_positions = select_no_gold_positions(
            scenario, d3_results, gold_percent=60, seed=17
        )

        output = materialize_pmix(
            scenario, d3_results, no_gold_positions, args
        )
        validate_output(output, args)

        self.assertEqual(sum(output["has_gold"]), 6)
        self.assertEqual(len(output) - sum(output["has_gold"]), 4)
        self.assertEqual(set(output["scenario"]), {SCENARIO})
        self.assertEqual(set(output["gold_percent"]), {60})
        for row in output:
            index = row["source_row_id"]
            self.assertEqual(row["CoT"], f"Suy luận gốc {index}")
            self.assertEqual(row["answer"], f"Đáp án thật đủ dài số {index}")
            if row["has_gold"]:
                self.assertIsNone(row["distractor_3"])
            else:
                self.assertNotIn(row["golden_context"], row["context"])
                self.assertIn(row["distractor_3"], row["context"])

    def test_p80_no_gold_cohort_is_subset_of_p60(self):
        scenario = Dataset.from_list([make_scenario_row(i) for i in range(100)])
        d3_results = make_d3_results(len(scenario))

        p80 = select_no_gold_positions(
            scenario, d3_results, gold_percent=80, seed=17
        )
        p60 = select_no_gold_positions(
            scenario, d3_results, gold_percent=60, seed=17
        )

        self.assertEqual(len(p80), 20)
        self.assertEqual(len(p60), 40)
        self.assertTrue(p80 < p60)


if __name__ == "__main__":
    unittest.main()
