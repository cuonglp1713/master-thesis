import re
import sys
import unittest
from unittest.mock import patch

from src.scripts.q_g_d1_d2_cot_a.training_law import CONFIG as QG_LAW
from src.scripts.q_g_d1_d2_cot_a.training_medical import CONFIG as QG_MEDICAL
from src.scripts.q_g_d1_d2_cot_a.training_wiki import CONFIG as QG_WIKI
from src.scripts.raft_p100_5docs_cot_a.training_law import CONFIG as S5_LAW
from src.scripts.raft_p100_5docs_cot_a.training_medical import CONFIG as S5_MEDICAL
from src.scripts.raft_p100_5docs_cot_a.training_wiki import CONFIG as S5_WIKI
from src.scripts.raft_pmix_p40_3docs_cot_a.training_law import CONFIG as P40_LAW
from src.scripts.raft_pmix_p40_3docs_cot_a.training_medical import (
    CONFIG as P40_MEDICAL,
)
from src.scripts.raft_pmix_p40_3docs_cot_a.training_wiki import CONFIG as P40_WIKI
from src.scripts.raft_pmix_p60_3docs_cot_a.training_law import CONFIG as P60_LAW
from src.scripts.raft_pmix_p60_3docs_cot_a.training_medical import (
    CONFIG as P60_MEDICAL,
)
from src.scripts.raft_pmix_p60_3docs_cot_a.training_wiki import CONFIG as P60_WIKI
from src.scripts.raft_pmix_p80_3docs_cot_a.training_law import CONFIG as P80_LAW
from src.scripts.raft_pmix_p80_3docs_cot_a.training_medical import (
    CONFIG as P80_MEDICAL,
)
from src.scripts.raft_pmix_p80_3docs_cot_a.training_wiki import CONFIG as P80_WIKI
from src.scripts.raft_pmix_p80_5docs_cot_a.training_law import (
    CONFIG as P80_S5_LAW,
)
from src.scripts.raft_pmix_p80_5docs_cot_a.training_medical import (
    CONFIG as P80_S5_MEDICAL,
)
from src.scripts.raft_pmix_p80_5docs_cot_a.training_wiki import (
    CONFIG as P80_S5_WIKI,
)
from src.scripts.raft_pmix_p80_5docs_a.training_law import (
    CONFIG as P80_S5_A_LAW,
)
from src.scripts.raft_pmix_p80_5docs_a.training_medical import (
    CONFIG as P80_S5_A_MEDICAL,
)
from src.scripts.raft_pmix_p80_5docs_a.training_wiki import (
    CONFIG as P80_S5_A_WIKI,
)
from src.scripts.training_raft_common import (
    ANSWER_ONLY_TARGET_FORMAT,
    COT_ANSWER_TARGET_FORMAT,
    MODEL_BASE,
    MODEL_REVISION,
    TRAINING_PADDING_SIDE,
    finalize_runtime_args,
    parse_args,
    validate_hub_revision_pins,
    validate_training_schedule,
)


CONFIG_MATRIX = {
    "p100_3docs": (QG_LAW, QG_MEDICAL, QG_WIKI),
    "pmix_p80_3docs": (P80_LAW, P80_MEDICAL, P80_WIKI),
    "pmix_p60_3docs": (P60_LAW, P60_MEDICAL, P60_WIKI),
    "pmix_p40_3docs": (P40_LAW, P40_MEDICAL, P40_WIKI),
    "p100_5docs": (S5_LAW, S5_MEDICAL, S5_WIKI),
    "pmix_p80_5docs": (P80_S5_LAW, P80_S5_MEDICAL, P80_S5_WIKI),
    "pmix_p80_5docs_answer_only": (
        P80_S5_A_LAW,
        P80_S5_A_MEDICAL,
        P80_S5_A_WIKI,
    ),
}
READY_CONFIGS = (
    QG_LAW,
    QG_MEDICAL,
    QG_WIKI,
    P80_LAW,
    P80_MEDICAL,
    P80_WIKI,
    P60_LAW,
    P60_MEDICAL,
    P60_WIKI,
    P40_LAW,
    P40_MEDICAL,
    P40_WIKI,
    S5_LAW,
    S5_MEDICAL,
    S5_WIKI,
    P80_S5_LAW,
    P80_S5_MEDICAL,
    P80_S5_WIKI,
    P80_S5_A_LAW,
    P80_S5_A_MEDICAL,
    P80_S5_A_WIKI,
)


def runtime_args(config):
    argv = ["check", "--validate-only", "--no-wandb", "--no-push-to-hub"]
    with patch.object(sys, "argv", argv):
        return finalize_runtime_args(parse_args(config), config)


class CrossDomainTrainingMatrixTest(unittest.TestCase):
    def test_matrix_contains_all_three_domains_for_every_scenario(self):
        self.assertEqual(len(CONFIG_MATRIX), 7)
        for scenario, configs in CONFIG_MATRIX.items():
            self.assertEqual(
                [config.domain for config in configs],
                ["LAW", "MEDICAL", "WIKI"],
                msg=scenario,
            )

    def test_all_datasets_are_ready_and_exactly_pinned(self):
        for config in READY_CONFIGS:
            self.assertRegex(config.dataset_revision or "", r"^[0-9a-f]{40}$")
            validate_hub_revision_pins(runtime_args(config))
        self.assertEqual(len(READY_CONFIGS), 21)

    def test_domain_contract_is_consistent_across_scenarios(self):
        expected_train_sizes = {"LAW": 89_000, "MEDICAL": 119_000, "WIKI": 144_000}
        expected_benchmarks = {
            "LAW": (
                "strongpear/law_QA_with_context_95k_samples_benchmark_split_v1",
                "b2455a28d66befa200ab4030440df1515d6e81e1",
            ),
            "MEDICAL": (
                "strongpear/medical_QA_with_context_120k_samples_benchmark_split_v1",
                "83aabb4edeab1122730579f5453597ec5bcf0bd8",
            ),
            "WIKI": (
                "strongpear/wiki_QA_with_context_150k_samples_benchmark_split_v1",
                "f360e2fd772baa64cd11415c2317caabdfb41388",
            ),
        }
        instruction_by_domain = {}
        for scenario, configs in CONFIG_MATRIX.items():
            for config in configs:
                expected_train_size = expected_train_sizes[config.domain]
                if (
                    scenario == "pmix_p80_5docs_answer_only"
                    and config.domain == "MEDICAL"
                ):
                    expected_train_size = 116_000
                self.assertEqual(config.train_size, expected_train_size)
                self.assertEqual(
                    (config.benchmark_dataset_id, config.benchmark_dataset_revision),
                    expected_benchmarks[config.domain],
                )
                previous = instruction_by_domain.setdefault(
                    config.domain, config.instruction_intro
                )
                self.assertEqual(config.instruction_intro, previous)

    def test_all_scenarios_share_base_padding_effective_batch_and_auto_length(self):
        self.assertEqual(MODEL_BASE, "meta-llama/Llama-3.1-8B")
        self.assertEqual(MODEL_REVISION, "d04e592bb4f6aa9cfee91e2e20afa771667e1d4b")
        self.assertEqual(TRAINING_PADDING_SIDE, "right")
        artifact_ids = set()
        for configs in CONFIG_MATRIX.values():
            for config in configs:
                args = runtime_args(config)
                self.assertIsNone(args.max_length)
                self.assertFalse(hasattr(args, "max_memory_mb"))
                self.assertEqual(
                    args.train_batch_size * args.gradient_accumulation_steps,
                    4,
                )
                self.assertEqual(
                    validate_training_schedule(config.train_size, args),
                    config.train_size // 4,
                )
                self.assertNotIn(args.hub_model_id, artifact_ids)
                artifact_ids.add(args.hub_model_id)
                self.assertTrue(args.hub_best_model_id.endswith("-best-eval-loss"))
                self.assertTrue(args.hub_last_model_id.endswith("-last-full-epoch"))

    def test_batch_recipe_is_identical_across_domains_within_each_scenario(self):
        for scenario, configs in CONFIG_MATRIX.items():
            recipes = {
                (
                    config.train_batch_size,
                    config.eval_batch_size,
                    config.gradient_accumulation_steps,
                )
                for config in configs
            }
            expected = (
                {(1, 1, 4)}
                if scenario
                in {
                    "p100_5docs",
                    "pmix_p80_5docs",
                    "pmix_p80_5docs_answer_only",
                }
                else {(2, 2, 2)}
            )
            self.assertEqual(recipes, expected, msg=scenario)

    def test_scenario_modes_and_gold_percent_are_not_cross_wired(self):
        expected = {
            "p100_3docs": ("q_g_d1_d2", None),
            "pmix_p80_3docs": ("raft_pmix_p80_3docs", 80),
            "pmix_p60_3docs": ("raft_pmix_3docs", 60),
            "pmix_p40_3docs": ("raft_pmix_3docs", 40),
            "p100_5docs": ("raft_p100_5docs", None),
            "pmix_p80_5docs": ("raft_pmix_5docs", 80),
            "pmix_p80_5docs_answer_only": ("raft_pmix_5docs", 80),
        }
        for scenario, configs in CONFIG_MATRIX.items():
            for config in configs:
                self.assertEqual(
                    (config.document_mode, config.mix_gold_percent),
                    expected[scenario],
                )
                expected_target_format = (
                    ANSWER_ONLY_TARGET_FORMAT
                    if scenario == "pmix_p80_5docs_answer_only"
                    else COT_ANSWER_TARGET_FORMAT
                )
                self.assertEqual(config.target_format, expected_target_format)
                if expected_target_format == ANSWER_ONLY_TARGET_FORMAT:
                    self.assertTrue(
                        re.fullmatch(r"[A-Z0-9_]+_A", config.scenario_name)
                    )
                    self.assertNotIn("_CoT_A", config.scenario_name)
                else:
                    self.assertTrue(
                        re.fullmatch(r"[A-Z0-9_]+_CoT_A", config.scenario_name)
                    )


if __name__ == "__main__":
    unittest.main()
