"""Backfill ``uses_lora=true`` cho manifest LAW L0 đã tạo trước schema mới.

Script chỉ cập nhật JSON manifest trong ``runs/<inference_run_id>/``. Parquet
prediction và 200 câu trả lời đã inference không bị ghi lại hoặc thay đổi.
Mặc định script chỉ preflight; thêm ``--push-to-hub`` để tạo commit trên Hub.
"""

from __future__ import annotations

import argparse
import copy
import io
import json
import os
import re
from typing import Mapping, Sequence

from datasets import load_dataset
from huggingface_hub import HfApi, hf_hub_download

try:
    from src.benchmark.infer_law_calibration import (
        BASE_MODEL_ID,
        BASE_MODEL_REVISION,
        BENCHMARK_REVISION,
        BENCHMARK_SPLIT,
        EXPECTED_CALIBRATION_ROWS,
        EXPECTED_LORA_ALPHA,
        EXPECTED_LORA_RANK,
        PREDICTION_WAREHOUSE_ID,
        PROTOCOL_VERSION,
    )
except ModuleNotFoundError:  # Chạy trực tiếp: python src/benchmark/<script>.py
    from infer_law_calibration import (
        BASE_MODEL_ID,
        BASE_MODEL_REVISION,
        BENCHMARK_REVISION,
        BENCHMARK_SPLIT,
        EXPECTED_CALIBRATION_ROWS,
        EXPECTED_LORA_ALPHA,
        EXPECTED_LORA_RANK,
        PREDICTION_WAREHOUSE_ID,
        PROTOCOL_VERSION,
    )


MODEL_KEY = "l0_qg:legacy"
SCENARIO_ID = "L0-QG"
CHECKPOINT_ROLE = "legacy-final"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-id", default=PREDICTION_WAREHOUSE_ID)
    parser.add_argument("--split", default=BENCHMARK_SPLIT)
    parser.add_argument(
        "--revision",
        help="Exact parent revision cần vá. Mặc định dùng HEAD tại lúc preflight.",
    )
    parser.add_argument("--push-to-hub", action="store_true")
    return parser.parse_args()


def unique_value(rows: Sequence[Mapping], field: str) -> str:
    values = {str(row[field]) for row in rows}
    if len(values) != 1:
        raise ValueError(f"L0 rows phải có đúng một {field}; nhận được {values}.")
    return next(iter(values))


def validate_l0_rows(rows: Sequence[Mapping]) -> dict[str, str]:
    l0_rows = [row for row in rows if row["model_key"] == MODEL_KEY]
    if len(l0_rows) != EXPECTED_CALIBRATION_ROWS:
        raise ValueError(
            f"Cần đúng {EXPECTED_CALIBRATION_ROWS} row {MODEL_KEY}; "
            f"nhận được {len(l0_rows)}."
        )
    if len({row["benchmark_id"] for row in l0_rows}) != EXPECTED_CALIBRATION_ROWS:
        raise ValueError("L0 có benchmark_id bị trùng.")

    expected = {
        "scenario_id": SCENARIO_ID,
        "checkpoint_role": CHECKPOINT_ROLE,
        "base_model_id": BASE_MODEL_ID,
        "base_model_revision": BASE_MODEL_REVISION,
        "benchmark_revision": BENCHMARK_REVISION,
        "protocol_version": PROTOCOL_VERSION,
    }
    for field, value in expected.items():
        actual = unique_value(l0_rows, field)
        if actual != value:
            raise ValueError(f"L0 {field} không đúng: {actual!r} != {value!r}.")

    return {
        "run_id": unique_value(l0_rows, "inference_run_id"),
        "model_id": unique_value(l0_rows, "model_id"),
        "model_revision": unique_value(l0_rows, "model_revision"),
    }


def find_manifest_path(repo_files: Sequence[str], run_id: str) -> str:
    prefix = f"runs/{run_id}/"
    matches = sorted(
        path for path in repo_files if path.startswith(prefix) and path.endswith(".json")
    )
    if len(matches) != 1:
        raise ValueError(
            f"Cần đúng một JSON manifest trong {prefix}; nhận được {matches}."
        )
    return matches[0]


def patch_manifest(manifest: Mapping, row_metadata: Mapping[str, str]) -> tuple[dict, bool]:
    patched = copy.deepcopy(dict(manifest))
    model = patched.get("model")
    if not isinstance(model, dict):
        raise ValueError("Manifest thiếu object model.")

    expected = {
        "model_id": row_metadata["model_id"],
        "revision": row_metadata["model_revision"],
        "scenario_id": SCENARIO_ID,
        "checkpoint_role": CHECKPOINT_ROLE,
        "base_model_id": BASE_MODEL_ID,
        "base_model_revision": BASE_MODEL_REVISION,
        "adapter_rank": EXPECTED_LORA_RANK,
        "adapter_alpha": EXPECTED_LORA_ALPHA,
    }
    for field, value in expected.items():
        if model.get(field) != value:
            raise ValueError(
                f"Manifest model.{field} không đúng: {model.get(field)!r} != {value!r}."
            )
    if patched.get("protocol_version") != PROTOCOL_VERSION:
        raise ValueError("Manifest protocol_version không đúng.")

    current = model.get("uses_lora")
    if current is False:
        raise ValueError("Manifest ghi uses_lora=false cho L0; từ chối tự động vá.")
    if current is True:
        return patched, False

    model["uses_lora"] = True
    return patched, True


def main() -> None:
    args = parse_args()
    token = os.environ.get("HF_TOKEN")
    if not token:
        raise ValueError("Thiếu HF_TOKEN trong environment.")

    api = HfApi(token=token)
    head_revision = api.dataset_info(args.dataset_id).sha
    revision = args.revision or head_revision
    if not re.fullmatch(r"[0-9a-f]{40}", revision or ""):
        raise ValueError("Dataset revision phải là exact 40-character commit SHA.")
    if args.revision and args.revision != head_revision:
        raise RuntimeError(
            "Dataset HEAD khác --revision. Không vá trên history cũ; hãy audit lại HEAD."
        )

    dataset = load_dataset(
        args.dataset_id,
        split=args.split,
        revision=revision,
        token=token,
    )
    row_metadata = validate_l0_rows(dataset)
    manifest_path = find_manifest_path(
        api.list_repo_files(args.dataset_id, repo_type="dataset", revision=revision),
        row_metadata["run_id"],
    )
    local_path = hf_hub_download(
        args.dataset_id,
        filename=manifest_path,
        repo_type="dataset",
        revision=revision,
        token=token,
    )
    with open(local_path, encoding="utf-8") as stream:
        manifest = json.load(stream)
    patched, changed = patch_manifest(manifest, row_metadata)

    print(
        f"Preflight PASS: dataset={args.dataset_id}@{revision}; split={args.split}; "
        f"model_key={MODEL_KEY}; rows={EXPECTED_CALIBRATION_ROWS}; "
        f"manifest={manifest_path}; changed={changed}."
    )
    if not args.push_to_hub:
        print("Dry-run: không ghi Hub. Thêm --push-to-hub để áp dụng bản vá.")
        return
    if not changed:
        print("Manifest đã có uses_lora=true; không tạo commit rỗng.")
        return

    latest_revision = api.dataset_info(args.dataset_id).sha
    if latest_revision != revision:
        raise RuntimeError("Dataset HEAD đã đổi sau preflight; hãy chạy lại script.")

    payload = json.dumps(patched, ensure_ascii=False, indent=2).encode("utf-8")
    api.upload_file(
        path_or_fileobj=io.BytesIO(payload),
        path_in_repo=manifest_path,
        repo_id=args.dataset_id,
        repo_type="dataset",
        commit_message="Backfill uses_lora=true for l0_qg:legacy manifest",
        token=token,
        parent_commit=revision,
    )

    new_revision = api.dataset_info(args.dataset_id).sha
    reloaded_path = hf_hub_download(
        args.dataset_id,
        filename=manifest_path,
        repo_type="dataset",
        revision=new_revision,
        token=token,
        force_download=True,
    )
    with open(reloaded_path, encoding="utf-8") as stream:
        reloaded = json.load(stream)
    _, still_changed = patch_manifest(reloaded, row_metadata)
    if still_changed:
        raise AssertionError("Post-push audit thất bại: uses_lora chưa được lưu.")
    print(
        f"Post-push audit PASS: dataset={args.dataset_id}@{new_revision}; "
        "uses_lora=true; prediction parquet không thay đổi."
    )


if __name__ == "__main__":
    main()
