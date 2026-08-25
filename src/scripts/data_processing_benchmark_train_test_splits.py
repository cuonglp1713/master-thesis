"""Tạo canonical train/test split không leakage cho benchmark RAFT tiếng Việt.

Output chỉ gồm Q + golden context + CoT + answer cùng ID/provenance. Đây là
base split dùng xuyên suốt mọi scenario; D1/D2 hay retrieved top-k phải được
dựng thành evaluation view riêng bằng cách join ``source_row_id``.

Script đọc ba dataset Q + G + D1 + D2 đã materialize chỉ vì chúng có
``source_row_id`` và Q/G/CoT/A đã chuẩn hóa. D1/D2 không được ghi vào output.
Candidate test lấy từ split test của các dataset ``golden_*`` đã dùng khi
train baseline Q + G.

Mặc định mỗi domain tạo một DatasetDict mới gồm:
    train: dữ liệu còn lại để fine-tune các model tiếp theo
    test : 1.000 cặp Q+G thuộc baseline holdout, không có trong baseline train

Baseline cũ split theo row nên cùng question/context có thể tồn tại ở QA khác.
Primary protocol vì vậy split theo cặp Q+G để so sánh công bằng.

Chạy dry-run một domain:
    HF_TOKEN=... python \
        src/scripts/data_processing_benchmark_train_test_splits.py \
        --domains law --test-size 1000

Tạo cả ba domain và đẩy private lên Hugging Face:
    HF_TOKEN=... python \
        src/scripts/data_processing_benchmark_train_test_splits.py \
        --push-to-hub
"""

import argparse
import hashlib
import json
import os
import tempfile
import unicodedata
from dataclasses import dataclass
from pathlib import Path

from datasets import Dataset, DatasetDict, load_dataset
from huggingface_hub import HfApi


SPLIT_VERSION = "benchmark_split_v1"
DEFAULT_TEST_SIZE = 1_000
DEFAULT_SEED = 20_260_825

PROCESSED_REQUIRED_COLUMNS = {
    "source_row_id",
    "question",
    "golden_context",
    "CoT",
    "answer",
}
CANONICAL_COLUMNS = {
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
BASELINE_TRAIN_REQUIRED_COLUMNS = {"context", "question"}
BASELINE_TEST_REQUIRED_COLUMNS = {"context", "question", "CoT", "answer"}


@dataclass(frozen=True)
class DomainSplitConfig:
    domain: str
    processed_dataset_id: str
    baseline_dataset_id: str
    output_dataset_id: str


DOMAIN_CONFIGS = {
    "law": DomainSplitConfig(
        domain="law",
        processed_dataset_id="strongpear/law_q_g_d1_d2_cot_a_bge_m3",
        baseline_dataset_id="strongpear/golden_law_QA_with_context_95k_samples",
        output_dataset_id=(
            "strongpear/law_QA_with_context_95k_samples_benchmark_split_v1"
        ),
    ),
    "medical": DomainSplitConfig(
        domain="medical",
        processed_dataset_id="strongpear/medical_q_g_d1_d2_cot_a_bge_m3",
        baseline_dataset_id=(
            "strongpear/golden_medical_QA_with_context_120k_samples"
        ),
        output_dataset_id=(
            "strongpear/medical_QA_with_context_120k_samples_benchmark_split_v1"
        ),
    ),
    "wiki": DomainSplitConfig(
        domain="wiki",
        processed_dataset_id="strongpear/wiki_q_g_d1_d2_cot_a_bge_m3",
        baseline_dataset_id="strongpear/golden_wiki_QA_with_context_150k_samples",
        output_dataset_id=(
            "strongpear/wiki_QA_with_context_150k_samples_benchmark_split_v1"
        ),
    ),
}


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Tạo canonical Q+G/CoT/A train-test split dùng chung cho mọi "
            "scenario và Q+G-disjoint với baseline cũ."
        )
    )
    parser.add_argument(
        "--domains",
        nargs="+",
        choices=sorted(DOMAIN_CONFIGS),
        default=sorted(DOMAIN_CONFIGS),
    )
    parser.add_argument("--test-size", type=int, default=DEFAULT_TEST_SIZE)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument(
        "--output-root",
        default=None,
        help="Nếu có, save_to_disk từng DatasetDict và manifest tại đây.",
    )
    parser.add_argument(
        "--push-to-hub",
        action="store_true",
        help="Đẩy ba DatasetDict và manifest lên các repo output mới.",
    )
    parser.add_argument(
        "--public",
        action="store_true",
        help="Mặc định output repo private để bảo vệ benchmark test.",
    )
    parser.add_argument(
        "--max-shard-size",
        default="500MB",
        help="Kích thước shard khi push; mặc định 500MB.",
    )
    return parser.parse_args()


def normalize_text(value):
    text = unicodedata.normalize("NFC", str(value or ""))
    return " ".join(text.split()).strip().casefold()


def hash_values(*values):
    payload = json.dumps(
        [normalize_text(value) for value in values],
        ensure_ascii=False,
        separators=(",", ":"),
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def context_hash(context):
    return hash_values(context)


def question_hash(question):
    return hash_values(question)


def qa_fingerprint(domain, context, question, cot, answer):
    return hash_values(domain, context, question, cot, answer)


def qg_identity(domain, context, question):
    """Khóa sample ổn định khi CoT/answer được chuẩn hóa lại giữa revisions."""
    return hash_values(domain, context, question)


def selection_priority(seed, fingerprint):
    return hashlib.sha256(f"{seed}:{fingerprint}".encode()).hexdigest()


def validate_columns(dataset, required_columns, dataset_label):
    missing = sorted(required_columns - set(dataset.column_names))
    if missing:
        raise ValueError(
            f"{dataset_label} thiếu cột bắt buộc: {', '.join(missing)}"
        )


def resolve_revision(api, dataset_id):
    return api.dataset_info(repo_id=dataset_id).sha


def load_domain_datasets(config, token, api):
    processed_revision = resolve_revision(api, config.processed_dataset_id)
    baseline_revision = resolve_revision(api, config.baseline_dataset_id)

    processed = load_dataset(
        config.processed_dataset_id,
        split="train",
        revision=processed_revision,
        token=token,
        streaming=True,
    )
    baseline = load_dataset(
        config.baseline_dataset_id,
        revision=baseline_revision,
        token=token,
        streaming=True,
    )
    if "train" not in baseline or "test" not in baseline:
        raise ValueError(
            f"{config.baseline_dataset_id} phải có cả train và test split."
        )
    return (
        processed,
        baseline["train"],
        baseline["test"],
        processed_revision,
        baseline_revision,
    )


def collect_baseline_holdout(baseline_train, baseline_test, domain):
    validate_columns(
        baseline_train,
        BASELINE_TRAIN_REQUIRED_COLUMNS,
        f"{domain} baseline train",
    )
    validate_columns(
        baseline_test,
        BASELINE_TEST_REQUIRED_COLUMNS,
        f"{domain} baseline test",
    )

    train_qg_identities = set()
    print("Scanning baseline train Q+G identities...")
    for row in baseline_train.select_columns(["context", "question"]):
        train_qg_identities.add(
            qg_identity(domain, row["context"], row["question"])
        )

    test_qg_identities = set()
    print("Scanning baseline test Q+G identities...")
    for row in baseline_test.select_columns(["context", "question"]):
        test_qg_identities.add(
            qg_identity(domain, row["context"], row["question"])
        )
    return train_qg_identities, test_qg_identities


def index_processed_dataset(processed, domain):
    validate_columns(
        processed,
        PROCESSED_REQUIRED_COLUMNS,
        f"{domain} processed dataset",
    )
    fingerprints = []
    qg_identities = []
    golden_context_hashes = []
    question_hashes = []
    source_row_ids = set()
    ordered_source_row_ids = []

    print("Indexing processed source IDs and fingerprints...")
    columns = [
        "source_row_id",
        "question",
        "golden_context",
        "CoT",
        "answer",
    ]
    for row in processed.select_columns(columns):
        source_row_id = int(row["source_row_id"])
        if source_row_id in source_row_ids:
            raise ValueError(
                f"{domain}: source_row_id bị trùng: {source_row_id}"
            )
        source_row_ids.add(source_row_id)
        ordered_source_row_ids.append(source_row_id)

        golden_hash = context_hash(row["golden_context"])
        fingerprint = qa_fingerprint(
            domain,
            row["golden_context"],
            row["question"],
            row["CoT"],
            row["answer"],
        )
        fingerprints.append(fingerprint)
        qg_identities.append(
            qg_identity(domain, row["golden_context"], row["question"])
        )
        golden_context_hashes.append(golden_hash)
        question_hashes.append(question_hash(row["question"]))

    return {
        "fingerprints": fingerprints,
        "qg_identities": qg_identities,
        "golden_context_hashes": golden_context_hashes,
        "question_hashes": question_hashes,
        "source_row_ids": ordered_source_row_ids,
    }


def select_test_indices(
    processed_index,
    baseline_train_qg_identities,
    baseline_test_qg_identities,
    test_size,
    seed,
):
    eligible_candidates = []
    seen_fingerprints = set()

    for row_index, fingerprint in enumerate(processed_index["fingerprints"]):
        golden_hash = processed_index["golden_context_hashes"][row_index]
        qg_hash = processed_index["qg_identities"][row_index]
        if qg_hash not in baseline_test_qg_identities:
            continue
        if qg_hash in baseline_train_qg_identities:
            continue
        if fingerprint in seen_fingerprints:
            continue
        seen_fingerprints.add(fingerprint)
        eligible_candidates.append(
            (
                selection_priority(seed, fingerprint),
                fingerprint,
                golden_hash,
                row_index,
            )
        )

    eligible_candidates.sort()
    selected = []
    selected_contexts = set()
    for candidate in eligible_candidates:
        golden_hash = candidate[2]
        if golden_hash in selected_contexts:
            continue
        selected_contexts.add(golden_hash)
        selected.append(candidate)
        if len(selected) == test_size:
            break

    if len(selected) < test_size:
        raise ValueError(
            f"Chỉ chọn được {len(selected):,} golden context khác nhau từ "
            f"{len(eligible_candidates):,} Q+G candidate, không đủ "
            f"test_size={test_size:,}."
        )
    # Materialized test giữ source order; selection vẫn do hash priority quyết định.
    return (
        sorted(item[3] for item in selected),
        len(eligible_candidates),
        len(selected_contexts),
    )


def build_train_selection(
    processed_index,
    test_indices,
):
    test_index_set = set(test_indices)
    selected_qg_identities = {
        processed_index["qg_identities"][index] for index in test_indices
    }
    excluded_from_train = set()
    selected_test_rows = 0
    duplicate_qg_rows = 0

    for row_index, sample_qg_identity in enumerate(
        processed_index["qg_identities"]
    ):
        if row_index in test_index_set:
            excluded_from_train.add(row_index)
            selected_test_rows += 1
            continue
        if sample_qg_identity in selected_qg_identities:
            excluded_from_train.add(row_index)
            duplicate_qg_rows += 1

    return excluded_from_train, {
        "selected_test_rows": selected_test_rows,
        "test_qg_pair_in_other_row": duplicate_qg_rows,
    }


def canonicalize_row(row, domain):
    context = row["golden_context"]
    fingerprint = qa_fingerprint(
        domain,
        context,
        row["question"],
        row["CoT"],
        row["answer"],
    )
    return {
        "benchmark_id": f"{domain}-{fingerprint[:20]}",
        "source_row_id": int(row["source_row_id"]),
        "domain": domain,
        "question": row["question"],
        "context": context,
        "CoT": row["CoT"],
        "answer": row["answer"],
        "qg_identity_sha256": qg_identity(
            domain, context, row["question"]
        ),
        "qa_fingerprint_sha256": fingerprint,
        "split_version": SPLIT_VERSION,
    }


def stream_canonical_rows(
    dataset_id,
    revision,
    domain,
    selected_indices=None,
    excluded_indices=None,
):
    selected = set(selected_indices) if selected_indices is not None else None
    excluded = set(excluded_indices or [])
    source = load_dataset(
        dataset_id,
        split="train",
        revision=revision,
        token=True,
        streaming=True,
    )
    for row_index, row in enumerate(source):
        if row_index in excluded:
            continue
        if selected is not None and row_index not in selected:
            continue
        yield canonicalize_row(row, domain)


def materialize_split_dataset(
    config,
    processed_revision,
    excluded_from_train,
    test_indices,
):
    print("Materializing canonical Q+G/CoT/A train split...")
    train = Dataset.from_generator(
        stream_canonical_rows,
        gen_kwargs={
            "dataset_id": config.processed_dataset_id,
            "revision": processed_revision,
            "domain": config.domain,
            # `datasets` xem mọi list trong gen_kwargs là danh sách shard và
            # gọi generator một lần cho mỗi phần tử. Dùng tuple cho collection
            # tham số thông thường để source chỉ được scan đúng một lần.
            "excluded_indices": tuple(sorted(excluded_from_train)),
        },
    )
    print("Materializing canonical Q+G/CoT/A test split...")
    test = Dataset.from_generator(
        stream_canonical_rows,
        gen_kwargs={
            "dataset_id": config.processed_dataset_id,
            "revision": processed_revision,
            "domain": config.domain,
            "selected_indices": tuple(test_indices),
        },
    )
    return DatasetDict({"train": train, "test": test})


def validate_split_integrity(
    split_dataset,
    domain,
    baseline_test_qg_identities,
):
    train = split_dataset["train"]
    test = split_dataset["test"]
    test_fingerprints = set()
    test_qg_identities = set()
    validate_columns(train, CANONICAL_COLUMNS, f"{domain} canonical train")
    validate_columns(test, CANONICAL_COLUMNS, f"{domain} canonical test")

    for row in test:
        fingerprint = qa_fingerprint(
            domain,
            row["context"],
            row["question"],
            row["CoT"],
            row["answer"],
        )
        sample_qg_identity = qg_identity(
            domain, row["context"], row["question"]
        )
        if sample_qg_identity not in baseline_test_qg_identities:
            raise AssertionError("Test row không thuộc baseline holdout.")
        if fingerprint in test_fingerprints:
            raise AssertionError("Benchmark test có exact duplicate QA.")
        test_fingerprints.add(fingerprint)
        test_qg_identities.add(sample_qg_identity)
        if row["qg_identity_sha256"] != sample_qg_identity:
            raise AssertionError("qg_identity_sha256 không khớp nội dung test.")
        if row["qa_fingerprint_sha256"] != fingerprint:
            raise AssertionError("qa_fingerprint_sha256 không khớp nội dung test.")

    for row in train:
        if (
            qg_identity(domain, row["context"], row["question"])
            in test_qg_identities
        ):
            raise AssertionError("Q+G pair leakage giữa train và test.")


def build_manifest(
    config,
    test_indices,
    output_train_count,
    processed_index,
    processed_revision,
    baseline_revision,
    candidate_count,
    distinct_candidate_contexts,
    removal_counts,
    args,
):
    test_rows = []
    ordered_test_fingerprints = []
    for index in test_indices:
        fingerprint = processed_index["fingerprints"][index]
        ordered_test_fingerprints.append(fingerprint)
        test_rows.append(
            {
                "benchmark_id": f"{config.domain}-{fingerprint[:20]}",
                "source_row_id": processed_index["source_row_ids"][index],
                "qa_fingerprint_sha256": fingerprint,
                "golden_context_sha256": processed_index[
                    "golden_context_hashes"
                ][index],
                "question_sha256": processed_index["question_hashes"][index],
            }
        )

    return {
        "split_version": SPLIT_VERSION,
        "domain": config.domain,
        "seed": args.seed,
        "requested_test_size": args.test_size,
        "processed_source": {
            "dataset_id": config.processed_dataset_id,
            "revision": processed_revision,
        },
        "baseline_holdout_source": {
            "dataset_id": config.baseline_dataset_id,
            "revision": baseline_revision,
            "candidate_split": "test",
        },
        "output_dataset_id": config.output_dataset_id,
        "test_set_fingerprint_sha256": hashlib.sha256(
            "\n".join(ordered_test_fingerprints).encode("utf-8")
        ).hexdigest(),
        "selection_rules": {
            "canonical_test_shared_across_scenarios": True,
            "canonical_schema": "Q + golden context + CoT + answer",
            "scenario_views_join_keys": ["benchmark_id", "source_row_id"],
            "qg_pair_must_exist_in_baseline_test": True,
            "qg_pair_disjoint_from_baseline_train": True,
            "one_selected_sample_per_golden_context": True,
            "legacy_baseline_document_disjoint": False,
            "new_training_qg_pair_disjoint": True,
        },
        "counts": {
            "qg_holdout_candidates": candidate_count,
            "selected_distinct_golden_contexts": distinct_candidate_contexts,
            "output_train": output_train_count,
            "output_test": len(test_indices),
            "removed_from_train": dict(sorted(removal_counts.items())),
        },
        "test_rows": test_rows,
    }


def save_local(split_dataset, manifest, output_root, domain):
    domain_dir = Path(output_root) / domain
    if domain_dir.exists():
        raise FileExistsError(
            f"Output local đã tồn tại: {domain_dir}. Hãy chọn output-root khác."
        )
    domain_dir.parent.mkdir(parents=True, exist_ok=True)
    split_dataset.save_to_disk(domain_dir / "dataset")
    manifest_path = domain_dir / "benchmark_split_manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"Saved local DatasetDict: {domain_dir / 'dataset'}")
    print(f"Saved local manifest: {manifest_path}")


def push_to_hub(split_dataset, manifest, config, args, token, api):
    split_dataset.push_to_hub(
        config.output_dataset_id,
        private=not args.public,
        token=token,
        max_shard_size=args.max_shard_size,
        commit_message=f"Create immutable {SPLIT_VERSION} train/test splits",
    )
    with tempfile.TemporaryDirectory(prefix="benchmark-split-manifest-") as temp_dir:
        manifest_path = Path(temp_dir) / "benchmark_split_manifest.json"
        manifest_path.write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        api.upload_file(
            path_or_fileobj=manifest_path,
            path_in_repo=manifest_path.name,
            repo_id=config.output_dataset_id,
            repo_type="dataset",
            commit_message="Add benchmark split provenance manifest",
        )
    print(f"Pushed dataset: https://huggingface.co/datasets/{config.output_dataset_id}")


def process_domain(config, args, token, api):
    print(f"\n=== {config.domain.upper()} ===")
    print(f"Processed source: {config.processed_dataset_id}")
    print(f"Baseline holdout: {config.baseline_dataset_id}[test]")
    (
        processed,
        baseline_train,
        baseline_test,
        processed_revision,
        baseline_revision,
    ) = load_domain_datasets(config, token, api)

    baseline_train_qg, baseline_test_qg = collect_baseline_holdout(
        baseline_train, baseline_test, config.domain
    )
    processed_index = index_processed_dataset(processed, config.domain)
    test_indices, candidate_count, distinct_candidate_contexts = select_test_indices(
        processed_index,
        baseline_train_qg,
        baseline_test_qg,
        args.test_size,
        args.seed,
    )
    excluded_from_train, removal_counts = build_train_selection(
        processed_index,
        test_indices,
    )
    output_train_count = len(processed_index["fingerprints"]) - len(
        excluded_from_train
    )
    manifest = build_manifest(
        config,
        test_indices,
        output_train_count,
        processed_index,
        processed_revision,
        baseline_revision,
        candidate_count,
        distinct_candidate_contexts,
        removal_counts,
        args,
    )

    print(f"Q+G holdout candidates: {candidate_count:,}")
    print(f"Selected distinct golden contexts: {distinct_candidate_contexts:,}")
    print(f"Output train/test: {output_train_count:,}/{len(test_indices):,}")
    print(f"Removed from train: {dict(sorted(removal_counts.items()))}")
    print("Leakage validation: PASS")

    should_materialize = args.output_root or args.push_to_hub
    if not should_materialize:
        print("Dry run only; không ghi local và không push Hub.")
        return

    split_dataset = materialize_split_dataset(
        config,
        processed_revision,
        excluded_from_train,
        test_indices,
    )
    actual_train_count = len(split_dataset["train"])
    actual_test_count = len(split_dataset["test"])
    if (
        actual_train_count != output_train_count
        or actual_test_count != len(test_indices)
    ):
        raise AssertionError(
            "Materialized split sai số lượng; từ chối save/push: "
            f"expected={output_train_count:,}/{len(test_indices):,}, "
            f"actual={actual_train_count:,}/{actual_test_count:,}."
        )
    validate_split_integrity(
        split_dataset,
        config.domain,
        baseline_test_qg,
    )
    print("Materialized DatasetDict validation: PASS")
    if args.output_root:
        save_local(split_dataset, manifest, args.output_root, config.domain)
    if args.push_to_hub:
        push_to_hub(split_dataset, manifest, config, args, token, api)


def main():
    args = parse_args()
    if not 500 <= args.test_size <= 1_000:
        raise ValueError("--test-size phải nằm trong khoảng 500..1000.")
    token = os.environ.get("HF_TOKEN") or os.environ.get(
        "HUGGING_FACE_HUB_TOKEN"
    )
    if not token:
        raise ValueError("Cần HF_TOKEN để đọc baseline dataset private.")

    api = HfApi(token=token)
    if args.push_to_hub:
        existing_outputs = [
            DOMAIN_CONFIGS[domain].output_dataset_id
            for domain in args.domains
            if api.repo_exists(
                repo_id=DOMAIN_CONFIGS[domain].output_dataset_id,
                repo_type="dataset",
            )
        ]
        if existing_outputs:
            raise FileExistsError(
                "Không ghi đè benchmark repo đã tồn tại: "
                + ", ".join(existing_outputs)
                + ". Hãy đổi SPLIT_VERSION/output ID hoặc chỉ chạy domain còn thiếu."
            )
    for domain in args.domains:
        process_domain(DOMAIN_CONFIGS[domain], args, token, api)


if __name__ == "__main__":
    main()
