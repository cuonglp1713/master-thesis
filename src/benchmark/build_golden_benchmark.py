"""Tạo golden benchmark thống nhất cho ba domain RAFT tiếng Việt.

Script chỉ đọc split ``test`` của ba canonical benchmark đã được khóa từ
trước. Mỗi domain có đúng 1.000 row và được chia ổn định thành:

* ``<domain>_calibration``: 200 row để phát triển parser/rubric/judge;
* ``<domain>_final``: 800 row sealed để báo cáo kết quả cuối.

Không có retrieval context, distractor hoặc prediction trong artifact này.
Các view retrieval và prediction ở phase sau phải join bằng ``benchmark_id``.

Kiểm tra mà không ghi output::

    HF_TOKEN=... uv run --frozen python \
      src/benchmark/build_golden_benchmark.py

Lưu local và đẩy một DatasetDict private lên Hugging Face::

    HF_TOKEN=... uv run --frozen python \
      src/benchmark/build_golden_benchmark.py \
      --output-dir benchmark_artifacts/golden_benchmark_v1 \
      --push-to-hub
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import tempfile
import unicodedata
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Mapping

from datasets import Dataset, DatasetDict, load_dataset
from huggingface_hub import HfApi


BENCHMARK_VERSION = "vi_raft_golden_benchmark_v1"
CANONICAL_SPLIT_VERSION = "benchmark_split_v1"
DEFAULT_OUTPUT_DATASET_ID = "strongpear/vi_raft_golden_benchmark_v1"
DEFAULT_CALIBRATION_SIZE = 200
DEFAULT_FINAL_SIZE = 800
DEFAULT_SEED = 20_260_905

CANONICAL_REQUIRED_COLUMNS = {
    "benchmark_id",
    "source_row_id",
    "domain",
    "question",
    "context",
    "CoT",
    "answer",
    "qg_identity_sha256",
    "qa_fingerprint_sha256",
    "split_version",
}

OUTPUT_COLUMNS = {
    "benchmark_id",
    "source_row_id",
    "domain",
    "benchmark_subset",
    "question",
    "golden_context",
    "reference_cot",
    "reference_answer",
    "qg_identity_sha256",
    "qa_fingerprint_sha256",
    "canonical_split_version",
    "benchmark_version",
    "split_seed",
    "split_priority_sha256",
    "canonical_dataset_id",
    "canonical_revision",
    "canonical_source_split",
}


@dataclass(frozen=True)
class CanonicalSource:
    domain: str
    dataset_id: str
    revision: str


CANONICAL_SOURCES = {
    "law": CanonicalSource(
        domain="law",
        dataset_id=(
            "strongpear/law_QA_with_context_95k_samples_benchmark_split_v1"
        ),
        revision="b2455a28d66befa200ab4030440df1515d6e81e1",
    ),
    "medical": CanonicalSource(
        domain="medical",
        dataset_id=(
            "strongpear/medical_QA_with_context_120k_samples_benchmark_split_v1"
        ),
        revision="83aabb4edeab1122730579f5453597ec5bcf0bd8",
    ),
    "wiki": CanonicalSource(
        domain="wiki",
        dataset_id=(
            "strongpear/wiki_QA_with_context_150k_samples_benchmark_split_v1"
        ),
        revision="f360e2fd772baa64cd11415c2317caabdfb41388",
    ),
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Chia deterministic ba canonical test set thành một golden "
            "benchmark calibration/final dùng chung cho mọi scenario."
        )
    )
    parser.add_argument(
        "--calibration-size", type=int, default=DEFAULT_CALIBRATION_SIZE
    )
    parser.add_argument("--final-size", type=int, default=DEFAULT_FINAL_SIZE)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument(
        "--output-dir",
        default=None,
        help="Nếu có, lưu DatasetDict và manifest vào thư mục mới này.",
    )
    parser.add_argument(
        "--output-dataset-id",
        default=DEFAULT_OUTPUT_DATASET_ID,
        help="Repo DatasetDict thống nhất trên Hugging Face.",
    )
    parser.add_argument(
        "--push-to-hub",
        action="store_true",
        help="Đẩy output lên Hugging Face; mặc định repo private.",
    )
    parser.add_argument(
        "--public",
        action="store_true",
        help="Tạo output repo public. Mặc định private để bảo vệ final set.",
    )
    parser.add_argument("--max-shard-size", default="500MB")
    return parser.parse_args()


def normalize_text(value: object) -> str:
    text = unicodedata.normalize("NFC", str(value or ""))
    return " ".join(text.split()).strip().casefold()


def hash_values(*values: object) -> str:
    payload = json.dumps(
        [normalize_text(value) for value in values],
        ensure_ascii=False,
        separators=(",", ":"),
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def qg_identity(domain: str, context: str, question: str) -> str:
    return hash_values(domain, context, question)


def qa_fingerprint(
    domain: str,
    context: str,
    question: str,
    cot: str,
    answer: str,
) -> str:
    return hash_values(domain, context, question, cot, answer)


def split_priority(seed: int, benchmark_id: str) -> str:
    payload = f"{BENCHMARK_VERSION}:{seed}:{benchmark_id}"
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def split_name(domain: str, subset: str) -> str:
    return f"{domain}_{subset}"


def _require_nonempty_text(row: Mapping, field: str, label: str) -> str:
    value = row[field]
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{label}: field {field!r} rỗng hoặc không phải text.")
    return value


def validate_canonical_source(
    dataset: Dataset,
    source: CanonicalSource,
    expected_size: int,
) -> dict[str, dict]:
    missing = sorted(CANONICAL_REQUIRED_COLUMNS - set(dataset.column_names))
    if missing:
        raise ValueError(
            f"{source.domain} canonical test thiếu cột: {', '.join(missing)}"
        )
    if len(dataset) != expected_size:
        raise ValueError(
            f"{source.domain} canonical test phải có đúng {expected_size:,} "
            f"row, thực tế {len(dataset):,}. Từ chối tự co giãn final set."
        )

    rows_by_id: dict[str, dict] = {}
    source_row_ids: set[int] = set()
    for index, row in enumerate(dataset):
        label = f"{source.domain} canonical row {index}"
        benchmark_id = _require_nonempty_text(row, "benchmark_id", label)
        question = _require_nonempty_text(row, "question", label)
        context = _require_nonempty_text(row, "context", label)
        cot = _require_nonempty_text(row, "CoT", label)
        answer = _require_nonempty_text(row, "answer", label)
        qg_hash = _require_nonempty_text(row, "qg_identity_sha256", label)
        qa_hash = _require_nonempty_text(row, "qa_fingerprint_sha256", label)

        if row["domain"] != source.domain:
            raise ValueError(
                f"{label}: domain={row['domain']!r}, expected={source.domain!r}."
            )
        if row["split_version"] != CANONICAL_SPLIT_VERSION:
            raise ValueError(
                f"{label}: split_version không phải "
                f"{CANONICAL_SPLIT_VERSION!r}."
            )
        expected_qg = qg_identity(source.domain, context, question)
        expected_qa = qa_fingerprint(
            source.domain, context, question, cot, answer
        )
        if qg_hash != expected_qg:
            raise ValueError(f"{label}: qg_identity_sha256 không khớp nội dung.")
        if qa_hash != expected_qa:
            raise ValueError(
                f"{label}: qa_fingerprint_sha256 không khớp nội dung."
            )
        if benchmark_id != f"{source.domain}-{expected_qa[:20]}":
            raise ValueError(f"{label}: benchmark_id không khớp fingerprint.")
        if benchmark_id in rows_by_id:
            raise ValueError(
                f"{source.domain}: benchmark_id bị trùng: {benchmark_id}"
            )
        source_row_id = int(row["source_row_id"])
        if source_row_id in source_row_ids:
            raise ValueError(
                f"{source.domain}: source_row_id bị trùng: {source_row_id}"
            )
        source_row_ids.add(source_row_id)
        rows_by_id[benchmark_id] = dict(row)
    return rows_by_id


def make_output_row(
    row: Mapping,
    source: CanonicalSource,
    subset: str,
    seed: int,
) -> dict:
    return {
        "benchmark_id": row["benchmark_id"],
        "source_row_id": int(row["source_row_id"]),
        "domain": source.domain,
        "benchmark_subset": subset,
        "question": row["question"],
        "golden_context": row["context"],
        "reference_cot": row["CoT"],
        "reference_answer": row["answer"],
        "qg_identity_sha256": row["qg_identity_sha256"],
        "qa_fingerprint_sha256": row["qa_fingerprint_sha256"],
        "canonical_split_version": row["split_version"],
        "benchmark_version": BENCHMARK_VERSION,
        "split_seed": seed,
        "split_priority_sha256": split_priority(seed, row["benchmark_id"]),
        "canonical_dataset_id": source.dataset_id,
        "canonical_revision": source.revision,
        "canonical_source_split": "test",
    }


def build_unified_benchmark(
    canonical_tests: Mapping[str, Dataset],
    calibration_size: int = DEFAULT_CALIBRATION_SIZE,
    final_size: int = DEFAULT_FINAL_SIZE,
    seed: int = DEFAULT_SEED,
) -> DatasetDict:
    if calibration_size <= 0 or final_size <= 0:
        raise ValueError("calibration-size và final-size phải lớn hơn 0.")
    expected_domains = set(CANONICAL_SOURCES)
    if set(canonical_tests) != expected_domains:
        raise ValueError(
            "canonical_tests phải chứa đúng ba domain: "
            + ", ".join(sorted(expected_domains))
        )

    expected_size = calibration_size + final_size
    output = DatasetDict()
    for domain in CANONICAL_SOURCES:
        source = CANONICAL_SOURCES[domain]
        rows_by_id = validate_canonical_source(
            canonical_tests[domain], source, expected_size
        )
        ordered = sorted(
            rows_by_id.values(),
            key=lambda row: (split_priority(seed, row["benchmark_id"]), row["benchmark_id"]),
        )
        calibration_rows = ordered[:calibration_size]
        final_rows = ordered[calibration_size:]
        output[split_name(domain, "calibration")] = Dataset.from_list(
            [
                make_output_row(row, source, "calibration", seed)
                for row in calibration_rows
            ]
        )
        output[split_name(domain, "final")] = Dataset.from_list(
            [make_output_row(row, source, "final", seed) for row in final_rows]
        )
    validate_unified_benchmark(
        output,
        canonical_tests,
        calibration_size=calibration_size,
        final_size=final_size,
        seed=seed,
    )
    return output


def validate_unified_benchmark(
    benchmark: DatasetDict,
    canonical_tests: Mapping[str, Dataset],
    calibration_size: int,
    final_size: int,
    seed: int,
) -> dict:
    expected_splits = {
        split_name(domain, subset)
        for domain in CANONICAL_SOURCES
        for subset in ("calibration", "final")
    }
    if set(benchmark) != expected_splits:
        raise AssertionError(
            f"Sai split: actual={sorted(benchmark)}, expected={sorted(expected_splits)}"
        )

    audit = {"total_rows": 0, "domains": {}}
    global_ids: set[str] = set()
    for domain, source in CANONICAL_SOURCES.items():
        canonical_by_id = validate_canonical_source(
            canonical_tests[domain], source, calibration_size + final_size
        )
        domain_ids: set[str] = set()
        subset_audit = {}
        for subset, expected_count in (
            ("calibration", calibration_size),
            ("final", final_size),
        ):
            name = split_name(domain, subset)
            dataset = benchmark[name]
            missing = sorted(OUTPUT_COLUMNS - set(dataset.column_names))
            if missing:
                raise AssertionError(f"{name} thiếu cột: {', '.join(missing)}")
            if len(dataset) != expected_count:
                raise AssertionError(
                    f"{name}: expected {expected_count:,}, actual {len(dataset):,}."
                )

            ordered_ids = []
            previous_priority = None
            for index, row in enumerate(dataset):
                label = f"{name} row {index}"
                benchmark_id = row["benchmark_id"]
                if benchmark_id in global_ids:
                    raise AssertionError(
                        f"benchmark_id xuất hiện ở nhiều split: {benchmark_id}"
                    )
                if benchmark_id not in canonical_by_id:
                    raise AssertionError(f"{label}: không thuộc canonical test.")
                canonical = canonical_by_id[benchmark_id]
                expected_priority = split_priority(seed, benchmark_id)
                if row["split_priority_sha256"] != expected_priority:
                    raise AssertionError(f"{label}: split priority sai.")
                if previous_priority is not None and expected_priority < previous_priority:
                    raise AssertionError(f"{name}: row order không theo hash priority.")
                previous_priority = expected_priority

                expected = make_output_row(canonical, source, subset, seed)
                for field, expected_value in expected.items():
                    if row[field] != expected_value:
                        raise AssertionError(
                            f"{label}: field {field!r} lệch canonical/provenance."
                        )
                global_ids.add(benchmark_id)
                domain_ids.add(benchmark_id)
                ordered_ids.append(benchmark_id)

            subset_audit[subset] = {
                "rows": len(dataset),
                "membership_sha256": hashlib.sha256(
                    "\n".join(ordered_ids).encode("utf-8")
                ).hexdigest(),
            }

        if domain_ids != set(canonical_by_id):
            missing = set(canonical_by_id) - domain_ids
            extra = domain_ids - set(canonical_by_id)
            raise AssertionError(
                f"{domain}: calibration+final không bằng canonical test; "
                f"missing={len(missing)}, extra={len(extra)}."
            )
        audit["domains"][domain] = subset_audit
        audit["total_rows"] += len(domain_ids)
    return audit


def load_canonical_tests(token: str) -> dict[str, Dataset]:
    datasets = {}
    for domain, source in CANONICAL_SOURCES.items():
        print(
            f"Loading {domain} canonical test: "
            f"{source.dataset_id}@{source.revision}"
        )
        datasets[domain] = load_dataset(
            source.dataset_id,
            split="test",
            revision=source.revision,
            token=token,
        )
    return datasets


def build_manifest(
    benchmark: DatasetDict,
    audit: dict,
    output_dataset_id: str,
    calibration_size: int,
    final_size: int,
    seed: int,
) -> dict:
    return {
        "benchmark_version": BENCHMARK_VERSION,
        "created_by": "src/benchmark/build_golden_benchmark.py",
        "output_dataset_id": output_dataset_id,
        "seed": seed,
        "split_policy": {
            "method": "ascending SHA-256 priority of benchmark_id",
            "priority_payload": (
                f"{BENCHMARK_VERSION}:<seed>:<benchmark_id>"
            ),
            "calibration_rows_per_domain": calibration_size,
            "final_rows_per_domain": final_size,
            "calibration_usage": (
                "parser, rubric, judge calibration and threshold development"
            ),
            "final_usage": "sealed headline evaluation only",
        },
        "scenario_independent": True,
        "contains_predictions": False,
        "contains_retrieved_contexts": False,
        "join_key_for_later_phases": "benchmark_id",
        "canonical_sources": {
            domain: asdict(source)
            | {"source_split": "test", "expected_rows": calibration_size + final_size}
            for domain, source in CANONICAL_SOURCES.items()
        },
        "output_splits": sorted(benchmark),
        "audit": audit,
    }


def save_local(benchmark: DatasetDict, manifest: dict, output_dir: str) -> None:
    destination = Path(output_dir)
    if destination.exists():
        raise FileExistsError(
            f"Output local đã tồn tại: {destination}. Từ chối ghi đè."
        )
    destination.parent.mkdir(parents=True, exist_ok=True)
    benchmark.save_to_disk(destination / "dataset")
    manifest_path = destination / "golden_benchmark_manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"Saved DatasetDict: {destination / 'dataset'}")
    print(f"Saved manifest: {manifest_path}")


def push_to_hub(
    benchmark: DatasetDict,
    manifest: dict,
    args: argparse.Namespace,
    token: str,
    api: HfApi,
    canonical_tests: Mapping[str, Dataset],
) -> str:
    if api.repo_exists(repo_id=args.output_dataset_id, repo_type="dataset"):
        raise FileExistsError(
            f"Dataset repo đã tồn tại: {args.output_dataset_id}. Từ chối ghi đè."
        )
    benchmark.push_to_hub(
        args.output_dataset_id,
        private=not args.public,
        token=token,
        max_shard_size=args.max_shard_size,
        commit_message=f"Create immutable {BENCHMARK_VERSION}",
    )
    with tempfile.TemporaryDirectory(prefix="golden-benchmark-manifest-") as temp_dir:
        manifest_path = Path(temp_dir) / "golden_benchmark_manifest.json"
        manifest_path.write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        api.upload_file(
            path_or_fileobj=manifest_path,
            path_in_repo=manifest_path.name,
            repo_id=args.output_dataset_id,
            repo_type="dataset",
            commit_message="Add golden benchmark provenance manifest",
        )

    output_revision = api.dataset_info(repo_id=args.output_dataset_id).sha
    reloaded = load_dataset(
        args.output_dataset_id,
        revision=output_revision,
        token=token,
    )
    validate_unified_benchmark(
        reloaded,
        canonical_tests,
        calibration_size=args.calibration_size,
        final_size=args.final_size,
        seed=args.seed,
    )
    print(
        "Post-push exact-revision reload audit: PASS; "
        f"dataset={args.output_dataset_id}@{output_revision}."
    )
    return output_revision


def main() -> None:
    args = parse_args()
    if args.calibration_size <= 0 or args.final_size <= 0:
        raise ValueError("--calibration-size và --final-size phải lớn hơn 0.")
    if args.calibration_size + args.final_size != 1_000:
        raise ValueError(
            "Benchmark v1 phải dùng toàn bộ canonical test: "
            "--calibration-size + --final-size phải bằng 1.000."
        )
    token = os.environ.get("HF_TOKEN") or os.environ.get(
        "HUGGING_FACE_HUB_TOKEN"
    )
    if not token:
        raise ValueError("Cần HF_TOKEN để đọc ba canonical dataset private.")

    canonical_tests = load_canonical_tests(token)
    benchmark = build_unified_benchmark(
        canonical_tests,
        calibration_size=args.calibration_size,
        final_size=args.final_size,
        seed=args.seed,
    )
    audit = validate_unified_benchmark(
        benchmark,
        canonical_tests,
        calibration_size=args.calibration_size,
        final_size=args.final_size,
        seed=args.seed,
    )
    manifest = build_manifest(
        benchmark,
        audit,
        output_dataset_id=args.output_dataset_id,
        calibration_size=args.calibration_size,
        final_size=args.final_size,
        seed=args.seed,
    )

    print("Golden benchmark validation: PASS")
    for domain in CANONICAL_SOURCES:
        domain_audit = audit["domains"][domain]
        print(
            f"{domain.upper()}: "
            f"calibration={domain_audit['calibration']['rows']:,}; "
            f"final={domain_audit['final']['rows']:,}."
        )
    print(f"Total rows: {audit['total_rows']:,}; splits: {sorted(benchmark)}")

    if args.output_dir:
        save_local(benchmark, manifest, args.output_dir)
    if args.push_to_hub:
        api = HfApi(token=token)
        push_to_hub(benchmark, manifest, args, token, api, canonical_tests)
    if not args.output_dir and not args.push_to_hub:
        print("Validation only; không ghi local và không push Hugging Face.")


if __name__ == "__main__":
    main()
