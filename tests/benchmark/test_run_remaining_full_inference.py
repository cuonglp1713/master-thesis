import unittest
from types import SimpleNamespace

from src.benchmark.run_remaining_full_inference import (
    REMAINING_STAGES,
    build_stage_commands,
)


class RemainingFullInferenceTest(unittest.TestCase):
    def test_builds_exact_five_remaining_stages_in_order(self):
        args = SimpleNamespace(
            model_scope="all",
            rag_benchmark_revision="e4455cc49dd63eee4bcee335805ef6c9affca80b",
            gpu="1",
            max_num_seqs=4,
            gpu_memory_utilization=0.8,
            tensor_parallel_size=1,
            validate_only=False,
        )
        commands = build_stage_commands(args)
        actual = [
            (
                command[command.index("--domain") + 1],
                command[command.index("--subset") + 1],
            )
            for command in commands
        ]
        self.assertEqual(actual, list(REMAINING_STAGES))
        self.assertEqual(len(commands), 5)
        self.assertTrue(all("--model-scope" in command for command in commands))
        self.assertTrue(all("--validate-only" not in command for command in commands))

    def test_forwards_validate_only_and_resource_settings(self):
        args = SimpleNamespace(
            model_scope="primary",
            rag_benchmark_revision="e4455cc49dd63eee4bcee335805ef6c9affca80b",
            gpu="0",
            max_num_seqs=2,
            gpu_memory_utilization=0.7,
            tensor_parallel_size=1,
            validate_only=True,
        )
        commands = build_stage_commands(args)
        self.assertTrue(all("--validate-only" in command for command in commands))
        self.assertTrue(
            all(command[command.index("--max-num-seqs") + 1] == "2" for command in commands)
        )
        self.assertTrue(
            all(
                command[command.index("--gpu-memory-utilization") + 1] == "0.7"
                for command in commands
            )
        )


if __name__ == "__main__":
    unittest.main()
