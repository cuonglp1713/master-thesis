import unittest
from types import SimpleNamespace

from src.benchmark.model_registry import load_registry, models_for_scope
from src.benchmark.run_full_inference import build_commands


class FullModelRegistryTest(unittest.TestCase):
    def test_registry_has_complete_matrix(self):
        self.assertEqual(len(load_registry()), 48)
        for domain in ("law", "medical", "wiki"):
            self.assertEqual(len(models_for_scope(domain, "all")), 16)
            self.assertEqual(len(models_for_scope(domain, "primary")), 9)
            self.assertEqual(len(models_for_scope(domain, "sensitivity")), 7)

    def test_runner_builds_exact_revision_commands_for_both_views(self):
        args = SimpleNamespace(
            domain="medical",
            subset="final",
            model_scope="all",
            rag_benchmark_revision="e4455cc49dd63eee4bcee335805ef6c9affca80b",
            max_num_seqs=8,
            gpu_memory_utilization=0.9,
            tensor_parallel_size=1,
            validate_only=False,
        )
        commands = build_commands(args)
        self.assertEqual(len(commands), 32)
        self.assertTrue(all("--model-revision" in command for command in commands))
        self.assertTrue(all("--allow-final" in command for command in commands))
        self.assertEqual(
            {command[command.index("--evaluation-view") + 1] for command in commands},
            {"R3", "R5"},
        )


if __name__ == "__main__":
    unittest.main()
