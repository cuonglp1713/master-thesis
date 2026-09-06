import unittest

from src.benchmark.backfill_l0_legacy_manifest import (
    find_manifest_path,
    patch_manifest,
    validate_l0_rows,
)
from src.benchmark.infer_law_calibration import (
    BASE_MODEL_ID,
    BASE_MODEL_REVISION,
    BENCHMARK_REVISION,
    PROTOCOL_VERSION,
)


MODEL_ID = "strongpear/Llama3.1-8B-QA_CoT-LAW-Instruct-r64"
MODEL_REVISION = "b" * 40
RUN_ID = "c" * 64


def make_rows(count=200):
    return [
        {
            "model_key": "l0_qg:legacy",
            "benchmark_id": f"law-{index:04d}",
            "scenario_id": "L0-QG",
            "checkpoint_role": "legacy-final",
            "base_model_id": BASE_MODEL_ID,
            "base_model_revision": BASE_MODEL_REVISION,
            "benchmark_revision": BENCHMARK_REVISION,
            "protocol_version": PROTOCOL_VERSION,
            "inference_run_id": RUN_ID,
            "model_id": MODEL_ID,
            "model_revision": MODEL_REVISION,
        }
        for index in range(count)
    ]


def make_manifest(uses_lora="missing"):
    model = {
        "model_id": MODEL_ID,
        "revision": MODEL_REVISION,
        "scenario_id": "L0-QG",
        "checkpoint_role": "legacy-final",
        "base_model_id": BASE_MODEL_ID,
        "base_model_revision": BASE_MODEL_REVISION,
        "adapter_rank": 64,
        "adapter_alpha": 256,
    }
    if uses_lora != "missing":
        model["uses_lora"] = uses_lora
    return {"protocol_version": PROTOCOL_VERSION, "model": model}


class BackfillL0LegacyManifestTest(unittest.TestCase):
    def test_validates_rows_and_finds_manifest(self):
        metadata = validate_l0_rows(make_rows())
        self.assertEqual(metadata["run_id"], RUN_ID)
        self.assertEqual(
            find_manifest_path(
                ["README.md", f"runs/{RUN_ID}/membership.json"], RUN_ID
            ),
            f"runs/{RUN_ID}/membership.json",
        )

    def test_adds_missing_uses_lora(self):
        metadata = validate_l0_rows(make_rows())
        patched, changed = patch_manifest(make_manifest(), metadata)
        self.assertTrue(changed)
        self.assertIs(patched["model"]["uses_lora"], True)

    def test_is_idempotent(self):
        metadata = validate_l0_rows(make_rows())
        patched, changed = patch_manifest(make_manifest(True), metadata)
        self.assertFalse(changed)
        self.assertIs(patched["model"]["uses_lora"], True)

    def test_rejects_false_uses_lora(self):
        metadata = validate_l0_rows(make_rows())
        with self.assertRaisesRegex(ValueError, "uses_lora=false"):
            patch_manifest(make_manifest(False), metadata)

    def test_rejects_incomplete_rows(self):
        with self.assertRaisesRegex(ValueError, "Cần đúng 200"):
            validate_l0_rows(make_rows(199))


if __name__ == "__main__":
    unittest.main()
