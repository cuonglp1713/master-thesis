"""Ghép và audit output của nhiều OpenAI Batch shard theo request manifest.

Script không gọi OpenAI API. Mỗi input file phải chứa Batch ID thật trong tên,
ví dụ ``batch_abc123_output.jsonl``. Thứ tự file và thứ tự row không quan trọng:
mọi row được xác minh bằng ``custom_id`` rồi sắp lại theo ``request_index`` của
canonical request manifest trước khi ghi merged JSONL.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

import pyarrow as pa
import pyarrow.parquet as pq


MERGE_VERSION = "vi_raft_openai_batch_output_merge_v1"
BATCH_ID_PATTERN = re.compile(r"batch_[A-Za-z0-9]+")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True)
    parser.add_argument(
        "--batch-output-jsonl",
        nargs="+",
        required=True,
        help="Successful output JSONL của từng shard; thứ tự tùy ý.",
    )
    parser.add_argument(
        "--batch-error-jsonl",
        nargs="*",
        default=[],
        help="Error JSONL nếu OpenAI tạo error_file cho shard.",
    )
    parser.add_argument("--output-dir", default=None)
    return parser.parse_args()


def stable_json(value: Any, *, indent: int | None = None) -> str:
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":") if indent is None else None,
        indent=indent,
    )


def stable_json_hash(value: Any) -> str:
    return hashlib.sha256(stable_json(value).encode("utf-8")).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_jsonl(path: Path, label: str, *, allow_empty: bool = False) -> list[dict[str, Any]]:
    if not path.is_file():
        raise FileNotFoundError(f"Không tìm thấy {label}: {path}")
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                raise ValueError(f"{label} dòng {line_number} rỗng.")
            try:
                row = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(
                    f"{label} dòng {line_number} không phải JSON: {error}"
                ) from error
            if not isinstance(row, dict):
                raise ValueError(f"{label} dòng {line_number} không phải object.")
            rows.append(row)
    if not rows and not allow_empty:
        raise ValueError(f"{label} không có row.")
    return rows


def infer_batch_id(path: Path) -> str:
    match = BATCH_ID_PATTERN.search(path.name)
    if match is None:
        raise ValueError(
            f"Filename phải chứa Batch ID thật dạng batch_...: {path.name}"
        )
    return match.group(0)


def validate_run_bundle(run_dir: Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    run_manifest_path = run_dir / "request_manifest.json"
    request_rows_path = run_dir / "request_manifest.parquet"
    shard_manifest_path = run_dir / "batch_shard_manifest.json"
    for path in (run_manifest_path, request_rows_path, shard_manifest_path):
        if not path.is_file():
            raise FileNotFoundError(path)
    run_manifest = json.loads(run_manifest_path.read_text(encoding="utf-8"))
    shard_manifest = json.loads(shard_manifest_path.read_text(encoding="utf-8"))
    request_rows = pq.read_table(request_rows_path).to_pylist()
    if stable_json_hash(request_rows) != run_manifest["artifacts"][
        "request_manifest_rows_sha256"
    ]:
        raise ValueError("request_manifest.parquet hash không khớp run manifest.")
    expected_shard_name = run_manifest["artifacts"].get("batch_shard_manifest")
    if expected_shard_name != shard_manifest_path.name:
        raise ValueError("Run manifest không trỏ tới batch_shard_manifest.json.")
    if int(shard_manifest.get("num_shards", 0)) <= 1:
        raise ValueError("Merger chỉ dùng cho run có num_shards > 1.")
    canonical_path = run_dir / shard_manifest["canonical_request_jsonl"]
    if sha256_file(canonical_path) != shard_manifest["canonical_request_jsonl_sha256"]:
        raise ValueError("Canonical request JSONL hash không khớp shard manifest.")
    manifest_by_id = {str(row["custom_id"]): row for row in request_rows}
    if len(manifest_by_id) != len(request_rows):
        raise ValueError("Request manifest lặp custom_id.")
    expected_indices = set(range(1, int(shard_manifest["num_shards"]) + 1))
    actual_indices = {int(row["batch_shard_index"]) for row in request_rows}
    if actual_indices != expected_indices:
        raise ValueError("Request manifest không phủ đúng shard indices.")
    for summary in shard_manifest["shards"]:
        input_path = run_dir / summary["filename"]
        if sha256_file(input_path) != summary["jsonl_sha256"]:
            raise ValueError(f"Input shard hash sai: {input_path.name}")
        input_rows = read_jsonl(input_path, f"input shard {input_path.name}")
        ids = [str(row.get("custom_id") or "") for row in input_rows]
        if stable_json_hash(ids) != summary["custom_ids_sha256"]:
            raise ValueError(f"Input shard membership hash sai: {input_path.name}")
        shard_index = int(summary["shard_index"])
        if any(int(manifest_by_id[item]["batch_shard_index"]) != shard_index for item in ids):
            raise ValueError(f"Input shard mapping sai: {input_path.name}")
    return {
        "run_manifest": run_manifest,
        "shard_manifest": shard_manifest,
        "manifest_by_id": manifest_by_id,
    }, request_rows


def collect_result_files(
    paths: Sequence[Path],
    result_kind: str,
    manifest_by_id: Mapping[str, Mapping[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    records: list[dict[str, Any]] = []
    sources: list[dict[str, Any]] = []
    for path in paths:
        path = path.resolve()
        batch_id = infer_batch_id(path)
        file_sha = sha256_file(path)
        rows = read_jsonl(path, f"Batch {result_kind} {path.name}")
        custom_ids: list[str] = []
        shard_indices: set[int] = set()
        for row in rows:
            custom_id = row.get("custom_id")
            if not isinstance(custom_id, str) or not custom_id:
                raise ValueError(f"{path.name}: row thiếu custom_id.")
            if custom_id not in manifest_by_id:
                raise ValueError(f"{path.name}: unknown custom_id={custom_id}")
            custom_ids.append(custom_id)
            shard_indices.add(int(manifest_by_id[custom_id]["batch_shard_index"]))
        if len(set(custom_ids)) != len(custom_ids):
            raise ValueError(f"{path.name}: lặp custom_id trong file.")
        sorted_shard_indices = sorted(shard_indices)
        source = {
            "result_kind": result_kind,
            "source_path": str(path),
            "source_filename": path.name,
            "source_sha256": file_sha,
            "source_batch_id": batch_id,
            "batch_shard_index": (
                sorted_shard_indices[0] if len(sorted_shard_indices) == 1 else None
            ),
            "batch_shard_indices": sorted_shard_indices,
            "row_count": len(rows),
            "custom_ids_sha256": stable_json_hash(custom_ids),
        }
        sources.append(source)
        for row in rows:
            row_shard_index = int(
                manifest_by_id[str(row["custom_id"])]["batch_shard_index"]
            )
            enriched = dict(row)
            enriched["_vi_raft_merge"] = {
                "merge_version": MERGE_VERSION,
                "source_batch_id": batch_id,
                "batch_shard_index": row_shard_index,
                "result_kind": result_kind,
                "source_filename": path.name,
                "source_sha256": file_sha,
            }
            records.append(enriched)
    return records, sources


def _write_jsonl(path: Path, rows: Sequence[Mapping[str, Any]]) -> str:
    digest = hashlib.sha256()
    with path.open("wb") as handle:
        for row in rows:
            encoded = (stable_json(row) + "\n").encode("utf-8")
            handle.write(encoded)
            digest.update(encoded)
    return digest.hexdigest()


def merge_batch_outputs(
    *,
    run_dir: Path,
    batch_output_jsonls: Sequence[Path],
    batch_error_jsonls: Sequence[Path] = (),
    output_dir: Path | None = None,
) -> tuple[Path, dict[str, Any]]:
    run_dir = run_dir.resolve()
    bundle, request_rows = validate_run_bundle(run_dir)
    manifest_by_id = bundle["manifest_by_id"]
    output_rows, output_sources = collect_result_files(
        batch_output_jsonls, "output", manifest_by_id
    )
    error_rows, error_sources = collect_result_files(
        batch_error_jsonls, "error", manifest_by_id
    ) if batch_error_jsonls else ([], [])
    all_rows = output_rows + error_rows
    ids = [str(row["custom_id"]) for row in all_rows]
    duplicate_ids = sorted(
        custom_id for custom_id, count in Counter(ids).items() if count > 1
    )
    if duplicate_ids:
        raise ValueError(f"Result lặp custom_id giữa các file: {duplicate_ids[:3]}")
    expected_ids = set(manifest_by_id)
    actual_ids = set(ids)
    missing = sorted(expected_ids - actual_ids)
    unknown = sorted(actual_ids - expected_ids)
    if missing or unknown:
        raise ValueError(
            f"Result membership chưa đủ: missing={missing[:3]}, unknown={unknown[:3]}."
        )
    expected_by_shard: dict[int, set[str]] = defaultdict(set)
    actual_by_shard: dict[int, set[str]] = defaultdict(set)
    for custom_id, row in manifest_by_id.items():
        expected_by_shard[int(row["batch_shard_index"])].add(custom_id)
    for row in all_rows:
        actual_by_shard[int(row["_vi_raft_merge"]["batch_shard_index"])].add(
            str(row["custom_id"])
        )
    shard_mismatches = {
        shard_index: {
            "missing": sorted(expected_by_shard[shard_index] - actual_by_shard[shard_index])[:3],
            "unexpected": sorted(actual_by_shard[shard_index] - expected_by_shard[shard_index])[:3],
        }
        for shard_index in expected_by_shard
        if expected_by_shard[shard_index] != actual_by_shard[shard_index]
    }
    if shard_mismatches:
        raise ValueError(f"Result/shard membership sai: {shard_mismatches}")
    request_index = {
        custom_id: int(row["request_index"]) for custom_id, row in manifest_by_id.items()
    }
    output_rows.sort(key=lambda row: request_index[str(row["custom_id"])])
    error_rows.sort(key=lambda row: request_index[str(row["custom_id"])])
    source_rows = output_sources + error_sources
    source_batch_ids = sorted({row["source_batch_id"] for row in source_rows})
    # Repair Batch có thể gom request lỗi từ nhiều shard gốc, vì vậy số Batch
    # ID thực tế không bắt buộc bằng num_shards. Membership vẫn được khóa theo
    # custom_id và batch_shard_index của canonical request manifest.
    logical_hash = stable_json_hash(
        {
            "merge_version": MERGE_VERSION,
            "run_id": bundle["run_manifest"]["run_id"],
            "source_files": [
                (row["result_kind"], row["source_sha256"])
                for row in sorted(
                    source_rows,
                    key=lambda row: (
                        min(row["batch_shard_indices"]),
                        row["result_kind"],
                        row["source_filename"],
                    ),
                )
            ],
        }
    )
    logical_batch_id = f"batch_merged{logical_hash[:24]}"
    if output_dir is None:
        output_dir = run_dir / f"merged_{logical_batch_id}"
    output_dir = output_dir.resolve()
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(exist_ok=False)
    merged_output_path = output_dir / f"{logical_batch_id}_output.jsonl"
    merged_output_sha = _write_jsonl(merged_output_path, output_rows)
    merged_error_path: Path | None = None
    merged_error_sha: str | None = None
    if error_rows:
        merged_error_path = output_dir / f"{logical_batch_id}_errors.jsonl"
        merged_error_sha = _write_jsonl(merged_error_path, error_rows)
    provenance_rows = [
        {
            "request_index": request_index[str(row["custom_id"])],
            "custom_id": str(row["custom_id"]),
            **dict(row["_vi_raft_merge"]),
        }
        for row in sorted(all_rows, key=lambda row: request_index[str(row["custom_id"])])
    ]
    provenance_path = output_dir / "merged_row_provenance.parquet"
    pq.write_table(pa.Table.from_pylist(provenance_rows), provenance_path)
    manifest = {
        "status": "PASS",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "merge_version": MERGE_VERSION,
        "logical_batch_id": logical_batch_id,
        "run_dir": str(run_dir),
        "run_id": bundle["run_manifest"]["run_id"],
        "num_shards": bundle["shard_manifest"]["num_shards"],
        "source_openai_batch_ids": source_batch_ids,
        "counts": {
            "expected_rows": len(request_rows),
            "merged_output_rows": len(output_rows),
            "merged_error_rows": len(error_rows),
            "unique_custom_ids": len(actual_ids),
        },
        "source_files": sorted(
            source_rows,
            key=lambda row: (
                min(row["batch_shard_indices"]),
                row["result_kind"],
                row["source_filename"],
            ),
        ),
        "artifacts": {
            "merged_output_jsonl": merged_output_path.name,
            "merged_output_jsonl_sha256": merged_output_sha,
            "merged_error_jsonl": merged_error_path.name if merged_error_path else None,
            "merged_error_jsonl_sha256": merged_error_sha,
            "merged_row_provenance": provenance_path.name,
            "merged_row_provenance_sha256": sha256_file(provenance_path),
        },
        "request_order_sha256": stable_json_hash(
            [row["custom_id"] for row in sorted(request_rows, key=lambda row: row["request_index"])]
        ),
        "merged_membership_sha256": stable_json_hash(
            [row["custom_id"] for row in sorted(all_rows, key=lambda row: request_index[str(row["custom_id"])])]
        ),
    }
    manifest_path = output_dir / "batch_merge_manifest.json"
    manifest_path.write_text(stable_json(manifest, indent=2) + "\n", encoding="utf-8")
    if len(read_jsonl(merged_output_path, "merged output")) != len(output_rows):
        raise AssertionError("Merged output reload row count sai.")
    if merged_error_path and len(read_jsonl(merged_error_path, "merged error")) != len(error_rows):
        raise AssertionError("Merged error reload row count sai.")
    return output_dir, manifest


def main() -> None:
    args = parse_args()
    output_dir, manifest = merge_batch_outputs(
        run_dir=Path(args.run_dir),
        batch_output_jsonls=[Path(path) for path in args.batch_output_jsonl],
        batch_error_jsonls=[Path(path) for path in args.batch_error_jsonl],
        output_dir=Path(args.output_dir) if args.output_dir else None,
    )
    print(
        "Batch shard merge: PASS; "
        f"logical_batch_id={manifest['logical_batch_id']}; "
        f"source_batches={len(manifest['source_openai_batch_ids'])}; "
        f"rows={manifest['counts']['unique_custom_ids']}."
    )
    print(f"Artifacts: {output_dir}")


if __name__ == "__main__":
    main()
