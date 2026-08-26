"""Audit ba dataset RAFT PMIX P80 trước khi training.

Kiểm tra full dataset theo batch để tránh chuyển WIKI/MEDICAL sang Pandas:
- exact 80/20 và ba document slots;
- context khớp G+D1+D2 hoặc D1+D2+D3;
- target CoT/answer giữ nguyên từ scenario P100;
- D3/metadata chỉ có ở no-gold rows;
- canonical train membership và sealed-test leakage;
- duplicate, answer leakage rõ ràng và provenance revisions.
"""

import argparse
import hashlib

from datasets import load_dataset

try:
    from .data_processing import (
        DOMAIN_CONFIGS,
        SCENARIO,
        combine_documents,
        contains_answer,
        normalize_text,
        qa_fingerprint,
    )
except ImportError:
    from data_processing import (
        DOMAIN_CONFIGS,
        SCENARIO,
        combine_documents,
        contains_answer,
        normalize_text,
        qa_fingerprint,
    )


OUTPUT_REVISIONS = {
    "law": "8dfb7ac428ebbf1c64efa41e740b76c1eabc2d8c",
    "medical": "4e8120a1d20ef76dab9d7855418ee5a9227dc1be",
    "wiki": "241a6a34b1ad79389f234d6cee29c8e94abaf2af",
}


REQUIRED_COLUMNS = {
    "source_row_id",
    "question",
    "golden_context",
    "distractor_1",
    "distractor_2",
    "distractor_3",
    "context",
    "CoT",
    "answer",
    "has_gold",
    "gold_percent",
    "document_count",
    "document_order",
    "target_unchanged_from_source",
    "target_may_reference_removed_gold",
    "distractor_3_score",
    "distractor_3_corpus_index",
    "distractor_3_retrieval_rank",
    "retrieval_model",
    "retrieval_top_k",
    "mix_seed",
    "scenario",
    "source_scenario_revision",
    "source_corpus_revision",
    "canonical_benchmark_revision",
}


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--domains",
        nargs="+",
        choices=sorted(DOMAIN_CONFIGS),
        default=sorted(DOMAIN_CONFIGS),
    )
    parser.add_argument("--batch-size", type=int, default=2048)
    parser.add_argument(
        "--streaming",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Mặc định stream từ Hub để tránh vượt disk cache với WIKI.",
    )
    return parser.parse_args()


def target_hash(cot, answer):
    payload = f"{str(cot)}\0{str(answer)}".encode("utf-8")
    return hashlib.sha256(payload).digest()


def training_identity_hash(documents, question, cot, answer):
    digest = hashlib.sha256()
    for value in [*documents, question, cot, answer]:
        digest.update(normalize_text(value).encode("utf-8"))
        digest.update(b"\0")
    return digest.digest()


def build_source_target_map(dataset, batch_size):
    mapping = {}
    columns = ["source_row_id", "CoT", "answer"]
    for batch in dataset.select_columns(columns).iter(batch_size=batch_size):
        for source_row_id, cot, answer in zip(
            batch["source_row_id"], batch["CoT"], batch["answer"]
        ):
            source_row_id = int(source_row_id)
            if source_row_id in mapping:
                raise AssertionError(f"P100 source_row_id trùng: {source_row_id}")
            mapping[source_row_id] = target_hash(cot, answer)
    return mapping


def build_canonical_map(dataset, batch_size):
    mapping = {}
    columns = ["source_row_id", "question", "context"]
    for batch in dataset.select_columns(columns).iter(batch_size=batch_size):
        for source_row_id, question, context in zip(
            batch["source_row_id"], batch["question"], batch["context"]
        ):
            source_row_id = int(source_row_id)
            if source_row_id in mapping:
                raise AssertionError(f"Canonical source_row_id trùng: {source_row_id}")
            mapping[source_row_id] = qa_fingerprint(question, context)
    return mapping


def validate_domain(domain, token, batch_size, streaming=False):
    config = DOMAIN_CONFIGS[domain]
    output_revision = OUTPUT_REVISIONS[domain]
    print(f"\n=== {domain.upper()} ===")
    print(f"Dataset: {config.output_dataset}@{output_revision}")

    output = load_dataset(
        config.output_dataset,
        split="train",
        revision=output_revision,
        token=token,
        streaming=streaming,
    )
    missing = sorted(REQUIRED_COLUMNS - set(output.column_names))
    if missing:
        raise AssertionError(f"Output thiếu columns: {missing}")

    source = load_dataset(
        config.scenario_dataset,
        split="train",
        revision=config.scenario_revision,
        token=token,
        streaming=streaming,
    )
    canonical_train = load_dataset(
        config.benchmark_dataset,
        split="train",
        revision=config.benchmark_revision,
        token=token,
        streaming=streaming,
    )
    canonical_test = load_dataset(
        config.benchmark_dataset,
        split="test",
        revision=config.benchmark_revision,
        token=token,
        streaming=streaming,
    )

    source_targets = build_source_target_map(source, batch_size)
    canonical_train_map = build_canonical_map(canonical_train, batch_size)
    canonical_test_map = build_canonical_map(canonical_test, batch_size)
    test_ids = set(canonical_test_map)
    test_qg = set(canonical_test_map.values())

    counters = {
        "gold": 0,
        "no_gold": 0,
        "target_mismatch": 0,
        "canonical_mismatch": 0,
        "test_leakage": 0,
        "invalid_context": 0,
        "invalid_documents": 0,
        "invalid_d3_metadata": 0,
        "answer_leakage": 0,
        "invalid_provenance": 0,
    }
    seen_ids = set()
    training_identities = set()
    normalized_duplicates = 0
    output_rows = 0

    for batch in output.iter(batch_size=batch_size):
        row_count = len(batch["source_row_id"])
        output_rows += row_count
        for offset in range(row_count):
            row = {column: batch[column][offset] for column in batch}
            source_row_id = int(row["source_row_id"])
            if source_row_id in seen_ids:
                raise AssertionError(f"Output source_row_id trùng: {source_row_id}")
            seen_ids.add(source_row_id)

            has_gold = bool(row["has_gold"])
            counters["gold" if has_gold else "no_gold"] += 1
            if has_gold:
                documents = [
                    row["golden_context"],
                    row["distractor_1"],
                    row["distractor_2"],
                ]
                expected_order = "G,D1,D2"
                d3_values = [
                    row["distractor_3"],
                    row["distractor_3_score"],
                    row["distractor_3_corpus_index"],
                    row["distractor_3_retrieval_rank"],
                ]
                if any(value is not None for value in d3_values):
                    counters["invalid_d3_metadata"] += 1
            else:
                documents = [
                    row["distractor_1"],
                    row["distractor_2"],
                    row["distractor_3"],
                ]
                expected_order = "D1,D2,D3"
                d3_values = [
                    row["distractor_3"],
                    row["distractor_3_score"],
                    row["distractor_3_corpus_index"],
                    row["distractor_3_retrieval_rank"],
                ]
                if any(value is None for value in d3_values):
                    counters["invalid_d3_metadata"] += 1

            normalized_documents = [normalize_text(value) for value in documents]
            if any(not value for value in normalized_documents) or len(
                set(normalized_documents)
            ) != 3:
                counters["invalid_documents"] += 1
            if row["context"] != combine_documents(documents):
                counters["invalid_context"] += 1
            if row["document_order"] != expected_order:
                counters["invalid_context"] += 1
            if any(contains_answer(document, row["answer"]) for document in documents[1 if has_gold else 0 :]):
                counters["answer_leakage"] += 1

            expected_target = source_targets.get(source_row_id)
            if expected_target != target_hash(row["CoT"], row["answer"]):
                counters["target_mismatch"] += 1

            qg = qa_fingerprint(row["question"], row["golden_context"])
            if canonical_train_map.get(source_row_id) != qg:
                counters["canonical_mismatch"] += 1
            if source_row_id in test_ids or qg in test_qg:
                counters["test_leakage"] += 1

            provenance_ok = (
                row["scenario"] == SCENARIO
                and int(row["gold_percent"]) == 80
                and int(row["document_count"]) == 3
                and bool(row["target_unchanged_from_source"])
                and bool(row["target_may_reference_removed_gold"]) == (not has_gold)
                and row["retrieval_model"] == "BAAI/bge-m3"
                and int(row["retrieval_top_k"]) == 10
                and int(row["mix_seed"]) == 17
                and row["source_scenario_revision"] == config.scenario_revision
                and row["source_corpus_revision"] == config.source_revision
                and row["canonical_benchmark_revision"] == config.benchmark_revision
            )
            if not provenance_ok:
                counters["invalid_provenance"] += 1

            identity = training_identity_hash(
                documents, row["question"], row["CoT"], row["answer"]
            )
            if identity in training_identities:
                normalized_duplicates += 1
            training_identities.add(identity)

    expected_no_gold = round(output_rows * 0.20)
    if counters["no_gold"] != expected_no_gold:
        raise AssertionError(
            f"Sai P80 ratio: expected no_gold={expected_no_gold:,}, "
            f"actual={counters['no_gold']:,}."
        )
    error_counters = {key: value for key, value in counters.items() if key not in {"gold", "no_gold"}}
    failures = {key: value for key, value in error_counters.items() if value}
    if failures:
        raise AssertionError(f"{domain} audit failures: {failures}")

    result = {
        "domain": domain,
        "revision": output_revision,
        "rows": output_rows,
        "gold": counters["gold"],
        "no_gold": counters["no_gold"],
        "normalized_duplicates": normalized_duplicates,
        "sealed_test_leakage": 0,
        "target_mismatch": 0,
        "status": "PASS",
    }
    print(result)
    return result


def main():
    import os

    args = parse_args()
    if args.batch_size <= 0:
        raise ValueError("--batch-size phải lớn hơn 0.")
    token = os.getenv("HF_TOKEN") or os.getenv("HUGGING_FACE_HUB_TOKEN")
    results = [
        validate_domain(domain, token, args.batch_size, args.streaming)
        for domain in args.domains
    ]
    print("\nAll requested domains: PASS")
    for result in results:
        print(result)


if __name__ == "__main__":
    main()
