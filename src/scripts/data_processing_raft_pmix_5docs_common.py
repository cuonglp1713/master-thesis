"""Build RAFT PMIX P80 data with exactly five visible documents.

The scenario changes only the golden-document mixture relative to the pinned
P100-5DOCS parent:

    80%: Q + G  + D1 + D2 + D3 + D4 -> original CoT + original Answer
    20%: Q + D1 + D2 + D3 + D4 + D5 -> original CoT + original Answer

P100-5DOCS is authoritative for Q/G/D1..D4/CoT/Answer and document order.  The
pinned P80-3DOCS dataset contributes only the exact no-gold source-row cohort.
For a no-gold row, a newly retrieved D5 replaces G at its previous position.
This isolates the P100 -> P80 intervention at K_train=5 and keeps target
semantics aligned with the original RAFT paper (no abstention target).
"""

import argparse
import hashlib
import json
import math
import os
import re
from dataclasses import dataclass
from pathlib import Path

import faiss
from datasets import Dataset, load_dataset
from sentence_transformers import SentenceTransformer

try:
    from .data_processing_raft_p100_5docs_common import (
        load_or_build_faiss_index,
        load_parquet,
    )
    from .data_processing_raft_pmix_3docs_common import (
        EMBEDDING_MODEL,
        EMBEDDING_REVISION,
        INVALID_TARGET_VALUES,
        MIN_QUESTION_CHARS,
        build_unique_corpus,
        contains_answer,
        corpus_fingerprint,
        encode_texts,
        load_or_encode_corpus_embeddings,
        normalize_quality_value,
        normalize_text,
        qa_fingerprint,
        values_equal,
    )
    from .raft_pmix_3docs_utils import combine_documents
except ImportError:
    from data_processing_raft_p100_5docs_common import (
        load_or_build_faiss_index,
        load_parquet,
    )
    from data_processing_raft_pmix_3docs_common import (
        EMBEDDING_MODEL,
        EMBEDDING_REVISION,
        INVALID_TARGET_VALUES,
        MIN_QUESTION_CHARS,
        build_unique_corpus,
        contains_answer,
        corpus_fingerprint,
        encode_texts,
        load_or_encode_corpus_embeddings,
        normalize_quality_value,
        normalize_text,
        qa_fingerprint,
        values_equal,
    )
    from raft_pmix_3docs_utils import combine_documents


GOLD_PERCENT = 80
SCENARIO = "RAFT_PMIX_P80_5DOCS_CoT_A"
P100_5DOCS_SCENARIO = "RAFT_P100_5DOCS_CoT_A"
P80_3DOCS_SCENARIO = "RAFT_PMIX_P80_3DOCS_CoT_A"
DEFAULT_TOP_K = 20
DEFAULT_INDEX_TYPE = "hnsw"

D5_FIELDS = (
    "distractor_5",
    "distractor_5_score",
    "distractor_5_corpus_index",
    "distractor_5_retrieval_rank",
)
PARENT_TEXT_FIELDS = (
    "question",
    "golden_context",
    "distractor_1",
    "distractor_2",
    "distractor_3",
    "distractor_4",
    "CoT",
    "answer",
)
PARENT_METADATA_FIELDS = tuple(
    f"distractor_{number}_{suffix}"
    for number in range(1, 5)
    for suffix in ("score", "corpus_index", "retrieval_rank")
)
PARENT_PROTECTED_FIELDS = PARENT_TEXT_FIELDS + PARENT_METADATA_FIELDS + (
    "document_order",
    "gold_position",
    "document_order_seed",
    "base_retrieval_model",
    "base_retrieval_top_k",
    "extension_retrieval_model",
    "extension_retrieval_revision",
    "extension_retrieval_top_k",
    "extension_index_type",
    "retrieval_contract_hash",
)
COHORT_PROTECTED_FIELDS = (
    "question",
    "golden_context",
    "distractor_1",
    "distractor_2",
    "CoT",
    "answer",
)


@dataclass(frozen=True)
class DomainConfig:
    source_dataset: str
    source_revision: str
    p100_5docs_dataset: str
    p100_5docs_revision: str
    p80_3docs_dataset: str
    p80_3docs_revision: str
    benchmark_dataset: str
    benchmark_revision: str
    output_dataset: str
    expected_canonical_train_rows: int
    expected_clean_rows: int
    expected_test_rows: int = 1_000


DOMAIN_CONFIGS = {
    "law": DomainConfig(
        source_dataset="strongpear/law_QA_with_context_95k_samples",
        source_revision="0e1b8a1b515e5369a0584c8e8b546bc911827f03",
        p100_5docs_dataset="strongpear/law_raft_p100_5docs_cot_a_bge_m3",
        p100_5docs_revision="62978c379c309c35869598979388eb57c08ca94b",
        p80_3docs_dataset="strongpear/law_raft_pmix_p80_3docs_cot_a_bge_m3",
        p80_3docs_revision="8dfb7ac428ebbf1c64efa41e740b76c1eabc2d8c",
        benchmark_dataset=(
            "strongpear/law_QA_with_context_95k_samples_benchmark_split_v1"
        ),
        benchmark_revision="b2455a28d66befa200ab4030440df1515d6e81e1",
        output_dataset="strongpear/law_raft_pmix_p80_5docs_cot_a_bge_m3",
        expected_canonical_train_rows=94_279,
        expected_clean_rows=94_219,
    ),
    "medical": DomainConfig(
        source_dataset="strongpear/medical_QA_with_context_120k_samples",
        source_revision="a7194d0c7d4d559332fc204562bd1456ed0dd9f5",
        p100_5docs_dataset="strongpear/medical_raft_p100_5docs_cot_a_bge_m3",
        p100_5docs_revision="25fdaa7cf7f08fbf9178446a8191b617f77142b2",
        p80_3docs_dataset=(
            "strongpear/medical_raft_pmix_p80_3docs_cot_a_bge_m3"
        ),
        p80_3docs_revision="4e8120a1d20ef76dab9d7855418ee5a9227dc1be",
        benchmark_dataset=(
            "strongpear/medical_QA_with_context_120k_samples_benchmark_split_v1"
        ),
        benchmark_revision="83aabb4edeab1122730579f5453597ec5bcf0bd8",
        output_dataset="strongpear/medical_raft_pmix_p80_5docs_cot_a_bge_m3",
        expected_canonical_train_rows=121_356,
        expected_clean_rows=121_205,
    ),
    "wiki": DomainConfig(
        source_dataset="strongpear/wiki_QA_with_context_150k_samples",
        source_revision="3e4b3be1362920c444ad05c6bb6a122d1e1c98bf",
        p100_5docs_dataset="strongpear/wiki_raft_p100_5docs_cot_a_bge_m3",
        p100_5docs_revision="561f1f0fe19ba602e27e83662a69352c0f3e7764",
        p80_3docs_dataset="strongpear/wiki_raft_pmix_p80_3docs_cot_a_bge_m3",
        p80_3docs_revision="241a6a34b1ad79389f234d6cee29c8e94abaf2af",
        benchmark_dataset=(
            "strongpear/wiki_QA_with_context_150k_samples_benchmark_split_v1"
        ),
        benchmark_revision="f360e2fd772baa64cd11415c2317caabdfb41388",
        output_dataset="strongpear/wiki_raft_pmix_p80_5docs_cot_a_bge_m3",
        expected_canonical_train_rows=146_507,
        expected_clean_rows=145_757,
    ),
}


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description=(
            "Tạo RAFT PMIX P80-5DOCS: 80% G+D1..D4, 20% D1..D5, "
            "giữ original CoT+Answer."
        )
    )
    parser.add_argument("--domain", choices=sorted(DOMAIN_CONFIGS), default="law")
    parser.add_argument("--source-dataset", default=None)
    parser.add_argument("--source-revision", default=None)
    parser.add_argument("--source-split", default="train")
    parser.add_argument("--p100-5docs-dataset", default=None)
    parser.add_argument("--p100-5docs-revision", default=None)
    parser.add_argument("--p100-5docs-split", default="train")
    parser.add_argument("--p80-3docs-dataset", default=None)
    parser.add_argument("--p80-3docs-revision", default=None)
    parser.add_argument("--p80-3docs-split", default="train")
    parser.add_argument("--benchmark-dataset", default=None)
    parser.add_argument("--benchmark-revision", default=None)
    parser.add_argument("--benchmark-train-split", default="train")
    parser.add_argument("--benchmark-test-split", default="test")
    parser.add_argument("--output-dataset", default=None)
    parser.add_argument("--embedding-model", default=EMBEDDING_MODEL)
    parser.add_argument("--embedding-revision", default=EMBEDDING_REVISION)
    parser.add_argument("--amount", type=int, default=None)
    parser.add_argument("--corpus-amount", type=int, default=None)
    parser.add_argument("--top-k", type=int, default=DEFAULT_TOP_K)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--query-batch-size", type=int, default=512)
    parser.add_argument("--max-seq-length", type=int, default=2048)
    parser.add_argument("--min-question-chars", type=int, default=MIN_QUESTION_CHARS)
    parser.add_argument("--device", default=None)
    parser.add_argument(
        "--index-type", choices=["flat", "hnsw"], default=DEFAULT_INDEX_TYPE
    )
    parser.add_argument("--faiss-threads", type=int, default=16)
    parser.add_argument("--faiss-index-cache", default=None)
    parser.add_argument("--no-faiss-index-cache", action="store_true")
    parser.add_argument(
        "--corpus-cache-dir",
        default="data_cache/raft_p100_5docs/corpus",
        help=(
            "Dùng chung exact source/BGE-M3 corpus cache đã tạo ở P100-5DOCS; "
            "metadata fingerprint vẫn được kiểm tra trước khi reuse."
        ),
    )
    parser.add_argument("--no-corpus-cache", action="store_true")
    parser.add_argument("--retrieval-checkpoint", default=None)
    parser.add_argument("--checkpoint-every", type=int, default=4096)
    parser.add_argument("--no-retrieval-checkpoint", action="store_true")
    parser.add_argument("--output-parquet", default=None)
    parser.add_argument("--validate-quality-only", action="store_true")
    parser.add_argument("--push-to-hub", action="store_true")
    parser.add_argument("--public", action="store_true")

    parser.add_argument("--source-file", default=None)
    parser.add_argument("--p100-5docs-file", default=None)
    parser.add_argument("--p80-3docs-file", default=None)
    parser.add_argument("--benchmark-train-file", default=None)
    parser.add_argument("--benchmark-test-file", default=None)
    return parser.parse_args(argv)


def _slug(value):
    return re.sub(r"[^a-zA-Z0-9._-]+", "_", str(value))


def finalize_args(args):
    config = DOMAIN_CONFIGS[args.domain]
    args.source_dataset = args.source_dataset or config.source_dataset
    args.source_revision = args.source_revision or config.source_revision
    args.p100_5docs_dataset = (
        args.p100_5docs_dataset or config.p100_5docs_dataset
    )
    args.p100_5docs_revision = (
        args.p100_5docs_revision or config.p100_5docs_revision
    )
    args.p80_3docs_dataset = args.p80_3docs_dataset or config.p80_3docs_dataset
    args.p80_3docs_revision = (
        args.p80_3docs_revision or config.p80_3docs_revision
    )
    args.benchmark_dataset = args.benchmark_dataset or config.benchmark_dataset
    args.benchmark_revision = args.benchmark_revision or config.benchmark_revision
    args.output_dataset = args.output_dataset or config.output_dataset
    args.scenario_name = SCENARIO

    for name in (
        "top_k",
        "batch_size",
        "query_batch_size",
        "max_seq_length",
        "min_question_chars",
        "faiss_threads",
        "checkpoint_every",
    ):
        if getattr(args, name) <= 0:
            raise ValueError(f"--{name.replace('_', '-')} phải lớn hơn 0.")
    if args.top_k < 6:
        raise ValueError("--top-k phải >= 6 để tìm D5 sau G/D1/D2/D3/D4.")
    if args.amount is not None and args.amount < 5:
        raise ValueError("--amount phải >= 5 để có ít nhất một row no-gold.")
    if args.corpus_amount is not None and args.corpus_amount < 6:
        raise ValueError("--corpus-amount phải >= 6.")
    if args.push_to_hub and (args.amount is not None or args.corpus_amount is not None):
        raise ValueError("Không push Hub khi đang dùng --amount/--corpus-amount.")

    scope = "full" if args.corpus_amount is None else f"corpus{args.corpus_amount}"
    cache_stem = (
        f"{args.domain}_{args.p100_5docs_revision[:12]}_"
        f"{args.p80_3docs_revision[:12]}_{_slug(args.embedding_model)}_"
        f"{args.index_type}_top{args.top_k}_{scope}_d5"
    )
    if args.retrieval_checkpoint is None and not args.no_retrieval_checkpoint:
        args.retrieval_checkpoint = str(
            Path("data_cache/raft_pmix_p80_5docs/retrieval")
            / f"{cache_stem}.parquet"
        )
    if args.faiss_index_cache is None and not args.no_faiss_index_cache:
        args.faiss_index_cache = str(
            Path("data_cache/raft_pmix_p80_5docs/index")
            / f"{cache_stem}.faiss"
        )
    return args


def validate_wrapper_contract(args, expected_config=None):
    config = expected_config or DOMAIN_CONFIGS[args.domain]
    actual = (
        args.source_dataset,
        args.source_revision,
        args.p100_5docs_dataset,
        args.p100_5docs_revision,
        args.p80_3docs_dataset,
        args.p80_3docs_revision,
        args.benchmark_dataset,
        args.benchmark_revision,
        args.output_dataset,
    )
    expected = (
        config.source_dataset,
        config.source_revision,
        config.p100_5docs_dataset,
        config.p100_5docs_revision,
        config.p80_3docs_dataset,
        config.p80_3docs_revision,
        config.benchmark_dataset,
        config.benchmark_revision,
        config.output_dataset,
    )
    if actual != expected:
        raise ValueError(
            "Wrapper khóa exact source/P100-5DOCS/P80-3DOCS/benchmark/output "
            f"contract: expected={expected}, actual={actual}."
        )


def validate_hub_revision_pins(args):
    local_files = (
        args.source_file,
        args.p100_5docs_file,
        args.p80_3docs_file,
        args.benchmark_train_file,
        args.benchmark_test_file,
    )
    if any(local_files):
        if not all(local_files):
            raise ValueError(
                "Local smoke cần đủ source, P100-5DOCS, P80-3DOCS và hai "
                "benchmark split files."
            )
        return
    revisions = {
        "source": args.source_revision,
        "P100-5DOCS": args.p100_5docs_revision,
        "P80-3DOCS": args.p80_3docs_revision,
        "benchmark": args.benchmark_revision,
    }
    invalid = {
        name: revision
        for name, revision in revisions.items()
        if not re.fullmatch(r"[0-9a-f]{40}", str(revision or ""))
    }
    if invalid:
        raise ValueError(f"Hub inputs phải pin exact 40-char revisions: {invalid}")


def load_core_inputs(args, token):
    if args.p100_5docs_file:
        return (
            load_parquet(args.p100_5docs_file),
            load_parquet(args.p80_3docs_file),
            load_parquet(args.benchmark_train_file),
            load_parquet(args.benchmark_test_file),
        )
    return (
        load_dataset(
            args.p100_5docs_dataset,
            split=args.p100_5docs_split,
            revision=args.p100_5docs_revision,
            token=token,
        ),
        load_dataset(
            args.p80_3docs_dataset,
            split=args.p80_3docs_split,
            revision=args.p80_3docs_revision,
            token=token,
        ),
        load_dataset(
            args.benchmark_dataset,
            split=args.benchmark_train_split,
            revision=args.benchmark_revision,
            token=token,
        ),
        load_dataset(
            args.benchmark_dataset,
            split=args.benchmark_test_split,
            revision=args.benchmark_revision,
            token=token,
        ),
    )


def load_source(args, token):
    if args.source_file:
        return load_parquet(args.source_file)
    return load_dataset(
        args.source_dataset,
        split=args.source_split,
        revision=args.source_revision,
        token=token,
    )


def row_hash(row, fields):
    payload = json.dumps(
        [row.get(field) for field in fields],
        ensure_ascii=False,
        separators=(",", ":"),
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def validate_parent_schema(dataset):
    required = {
        "source_row_id",
        "context",
        "has_gold",
        "gold_percent",
        "document_count",
        "scenario",
        "target_unchanged_from_source",
        "target_may_reference_removed_gold",
        *PARENT_PROTECTED_FIELDS,
    }
    missing = required.difference(dataset.column_names)
    if missing:
        raise ValueError(f"P100-5DOCS parent thiếu columns: {sorted(missing)}")
    if not len(dataset):
        raise ValueError("P100-5DOCS parent rỗng.")


def validate_p100_5docs_parent(dataset, args):
    validate_parent_schema(dataset)
    seen = set()
    for row in dataset:
        key = str(row["source_row_id"])
        if key in seen:
            raise AssertionError(f"P100-5DOCS parent trùng source_row_id={key}.")
        seen.add(key)
        required_text = PARENT_TEXT_FIELDS
        if any(
            row.get(field) is None or not str(row[field]).strip()
            for field in required_text
        ):
            raise AssertionError(f"P100-5DOCS parent có text rỗng tại {key}.")
        if (
            normalize_quality_value(row["CoT"]) in INVALID_TARGET_VALUES
            or normalize_quality_value(row["answer"]) in INVALID_TARGET_VALUES
        ):
            raise AssertionError(f"P100-5DOCS parent có target placeholder tại {key}.")
        if len(str(row["question"]).strip()) < args.min_question_chars:
            raise AssertionError(f"P100-5DOCS parent có question quá ngắn tại {key}.")
        if row["scenario"] != P100_5DOCS_SCENARIO:
            raise AssertionError(f"Sai parent scenario tại {key}.")
        if not bool(row["has_gold"]) or int(row["gold_percent"]) != 100:
            raise AssertionError(f"Parent không phải P100 tại {key}.")
        if int(row["document_count"]) != 5:
            raise AssertionError(f"Parent không có 5 documents tại {key}.")
        if not bool(row["target_unchanged_from_source"]):
            raise AssertionError(f"Parent target-change flag sai tại {key}.")
        if bool(row["target_may_reference_removed_gold"]):
            raise AssertionError(f"Parent removed-gold flag sai tại {key}.")
        if row["extension_retrieval_model"] != EMBEDDING_MODEL:
            raise AssertionError(f"Parent extension model sai tại {key}.")
        if row["extension_retrieval_revision"] != EMBEDDING_REVISION:
            raise AssertionError(f"Parent extension revision sai tại {key}.")

        order = str(row["document_order"]).split(",")
        if sorted(order) != ["D1", "D2", "D3", "D4", "G"]:
            raise AssertionError(f"Parent document_order sai tại {key}: {order}.")
        documents_by_label = {
            "G": row["golden_context"],
            **{f"D{i}": row[f"distractor_{i}"] for i in range(1, 5)},
        }
        documents = [documents_by_label[label] for label in order]
        if len({normalize_text(value) for value in documents}) != 5:
            raise AssertionError(f"Parent có document trùng tại {key}.")
        if row["context"] != combine_documents(documents):
            raise AssertionError(f"Parent context/order mismatch tại {key}.")
        if int(row["gold_position"]) != order.index("G") + 1:
            raise AssertionError(f"Parent gold_position sai tại {key}.")
        for number in range(1, 5):
            if contains_answer(row[f"distractor_{number}"], row["answer"]):
                raise AssertionError(f"Parent D{number} chứa answer tại {key}.")
            for suffix in ("score", "corpus_index", "retrieval_rank"):
                if row.get(f"distractor_{number}_{suffix}") is None:
                    raise AssertionError(f"Parent D{number} thiếu {suffix} tại {key}.")
    print(f"P100-5DOCS parent validation: PASS; rows={len(dataset):,}.")


def canonical_index(dataset, split_name):
    required = {"source_row_id", "question", "context"}
    missing = required.difference(dataset.column_names)
    if missing:
        raise ValueError(f"Canonical {split_name} thiếu columns: {sorted(missing)}")
    by_id = {}
    fingerprints = set()
    for row in dataset:
        key = str(row["source_row_id"])
        if key in by_id:
            raise ValueError(f"Canonical {split_name} trùng source_row_id={key}.")
        fingerprint = qa_fingerprint(row["question"], row["context"])
        by_id[key] = fingerprint
        fingerprints.add(fingerprint)
    return by_id, fingerprints


def validate_canonical_alignment(parent, canonical_train, canonical_test):
    train_by_id, train_fingerprints = canonical_index(canonical_train, "train")
    test_by_id, test_fingerprints = canonical_index(canonical_test, "test")
    if set(train_by_id).intersection(test_by_id):
        raise ValueError("Canonical train/test trùng source_row_id.")
    if train_fingerprints.intersection(test_fingerprints):
        raise ValueError("Canonical train/test trùng normalized Q+G.")
    seen = set()
    for row in parent:
        key = str(row["source_row_id"])
        fingerprint = qa_fingerprint(row["question"], row["golden_context"])
        if train_by_id.get(key) != fingerprint:
            raise AssertionError(f"P100-5DOCS không thuộc canonical train tại {key}.")
        if fingerprint in test_fingerprints:
            raise AssertionError(f"Sealed-test leakage tại {key}.")
        if key in seen:
            raise AssertionError(f"Parent trùng source_row_id={key}.")
        seen.add(key)
    print(
        f"Canonical parent alignment: PASS; parent={len(parent):,}; "
        "sealed-test leakage=0."
    )


def validate_replacement_distribution(counts, total_rows, no_gold_count, label):
    if total_rows < 100:
        return
    spread = max(counts.values()) - min(counts.values())
    tolerance = max(10, math.ceil(6 * math.sqrt(no_gold_count * 0.2 * 0.8)))
    if any(value == 0 for value in counts.values()):
        raise AssertionError(f"{label} thiếu một replacement position: {counts}.")
    if spread > tolerance:
        raise AssertionError(
            f"{label} lệch replacement positions: {counts}; "
            f"tolerance={tolerance}."
        )


def validate_p80_cohort(parent, cohort):
    required = {
        "source_row_id",
        "has_gold",
        "gold_percent",
        "scenario",
        "distractor_3",
        "distractor_3_score",
        "distractor_3_corpus_index",
        "distractor_3_retrieval_rank",
        *COHORT_PROTECTED_FIELDS,
    }
    missing = required.difference(cohort.column_names)
    if missing:
        raise ValueError(f"P80-3DOCS cohort source thiếu columns: {sorted(missing)}")
    parent_by_id = {str(row["source_row_id"]): row for row in parent}
    if len(parent_by_id) != len(parent):
        raise AssertionError("P100-5DOCS parent trùng source_row_id.")
    seen = set()
    no_gold_ids = set()
    d3_match_by_id = {}
    d3_text_matches = 0
    d3_signature_matches = 0
    replacement_positions = {position: 0 for position in range(1, 6)}
    for row in cohort:
        key = str(row["source_row_id"])
        if key in seen:
            raise AssertionError(f"P80-3DOCS trùng source_row_id={key}.")
        seen.add(key)
        parent_row = parent_by_id.get(key)
        if parent_row is None:
            raise AssertionError(f"P80-3DOCS có ID ngoài P100-5DOCS: {key}.")
        if row_hash(row, COHORT_PROTECTED_FIELDS) != row_hash(
            parent_row, COHORT_PROTECTED_FIELDS
        ):
            raise AssertionError(f"P80/P100 protected Q/G/D1/D2/target lệch tại {key}.")
        if row["scenario"] != P80_3DOCS_SCENARIO:
            raise AssertionError(f"P80-3DOCS scenario sai tại {key}.")
        if int(row["gold_percent"]) != GOLD_PERCENT:
            raise AssertionError(f"P80-3DOCS gold_percent sai tại {key}.")
        if not bool(row["has_gold"]):
            no_gold_ids.add(key)
            replacement_positions[int(parent_row["gold_position"])] += 1
            if row["distractor_3"] is None:
                raise AssertionError(f"P80-3DOCS no-gold row thiếu D3 tại {key}.")
            text_match = normalize_text(row["distractor_3"]) == normalize_text(
                parent_row["distractor_3"]
            )
            signature_match = text_match and all(
                values_equal(
                    row[f"distractor_3_{suffix}"],
                    parent_row[f"distractor_3_{suffix}"],
                )
                for suffix in ("score", "corpus_index", "retrieval_rank")
            )
            d3_text_matches += int(text_match)
            d3_signature_matches += int(signature_match)
            d3_match_by_id[key] = signature_match
    if seen != set(parent_by_id):
        raise AssertionError(
            "P80-3DOCS và P100-5DOCS không cùng cohort: "
            f"parent_only={len(set(parent_by_id) - seen):,}."
        )
    expected_no_gold = round(len(parent) * (100 - GOLD_PERCENT) / 100)
    if len(no_gold_ids) != expected_no_gold:
        raise AssertionError(
            f"P80 cohort sai ratio: expected={expected_no_gold:,}, "
            f"actual={len(no_gold_ids):,}."
        )
    validate_replacement_distribution(
        replacement_positions,
        len(parent),
        len(no_gold_ids),
        "P80 cohort",
    )
    statistics = {
        "rows": len(parent),
        "no_gold": len(no_gold_ids),
        "replacement_positions": replacement_positions,
        "d3_text_matches": d3_text_matches,
        "d3_signature_matches": d3_signature_matches,
        "d3_signature_mismatches": len(no_gold_ids) - d3_signature_matches,
    }
    print(f"P80 cohort alignment: PASS; {statistics}")
    return no_gold_ids, d3_match_by_id, statistics


def select_smoke_parent(parent, no_gold_ids, amount):
    if amount is None or amount >= len(parent):
        return parent
    no_gold_needed = round(amount * (100 - GOLD_PERCENT) / 100)
    no_gold_positions = []
    gold_positions = []
    for position, source_row_id in enumerate(parent["source_row_id"]):
        target = (
            no_gold_positions
            if str(source_row_id) in no_gold_ids
            else gold_positions
        )
        target.append(position)
    selected = no_gold_positions[:no_gold_needed] + gold_positions[
        : amount - no_gold_needed
    ]
    if len(selected) != amount:
        raise ValueError("Không đủ từng P80 stratum cho --amount.")
    return parent.select(sorted(selected))


def choose_d5(parent_row, corpus_contexts, indices, scores):
    excluded = {
        normalize_text(parent_row["golden_context"]),
        *(
            normalize_text(parent_row[f"distractor_{number}"])
            for number in range(1, 5)
        ),
    }
    for rank, (corpus_index, score) in enumerate(zip(indices, scores), start=1):
        corpus_index = int(corpus_index)
        if not 0 <= corpus_index < len(corpus_contexts):
            continue
        candidate = corpus_contexts[corpus_index]
        normalized = normalize_text(candidate)
        if not normalized or normalized in excluded:
            continue
        if contains_answer(candidate, parent_row["answer"]):
            continue
        return {
            "text": candidate,
            "score": float(score),
            "corpus_index": corpus_index,
            "retrieval_rank": rank,
        }
    return None


def build_retrieval_contract(args, corpus_contexts):
    payload = {
        "scenario": SCENARIO,
        "gold_percent": GOLD_PERCENT,
        "source_dataset": args.source_file or args.source_dataset,
        "source_revision": None if args.source_file else args.source_revision,
        "p100_5docs_dataset": args.p100_5docs_file or args.p100_5docs_dataset,
        "p100_5docs_revision": (
            None if args.p100_5docs_file else args.p100_5docs_revision
        ),
        "p80_3docs_dataset": args.p80_3docs_file or args.p80_3docs_dataset,
        "p80_3docs_revision": (
            None if args.p80_3docs_file else args.p80_3docs_revision
        ),
        "benchmark_revision": (
            None if args.benchmark_train_file else args.benchmark_revision
        ),
        "embedding_model": args.embedding_model,
        "embedding_revision": args.embedding_revision,
        "max_seq_length": args.max_seq_length,
        "index_type": args.index_type,
        "faiss_threads": args.faiss_threads,
        "faiss_version": faiss.__version__,
        "top_k": args.top_k,
        "corpus_count": len(corpus_contexts),
        "corpus_fingerprint": corpus_fingerprint(corpus_contexts),
    }
    serialized = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest(), payload


def checkpoint_row(parent_row, selected, contract_hash):
    return {
        "source_row_id": parent_row["source_row_id"],
        "parent_row_fingerprint": row_hash(parent_row, PARENT_PROTECTED_FIELDS),
        "retrieval_contract_hash": contract_hash,
        "distractor_5": selected["text"],
        "distractor_5_score": selected["score"],
        "distractor_5_corpus_index": selected["corpus_index"],
        "distractor_5_retrieval_rank": selected["retrieval_rank"],
    }


def validate_checkpoint_row(row, parent_row, corpus_contexts, args):
    key = str(parent_row["source_row_id"])
    if row["parent_row_fingerprint"] != row_hash(
        parent_row, PARENT_PROTECTED_FIELDS
    ):
        raise ValueError(f"D5 checkpoint parent fingerprint mismatch tại {key}.")
    corpus_index = int(row["distractor_5_corpus_index"])
    rank = int(row["distractor_5_retrieval_rank"])
    score = float(row["distractor_5_score"])
    if not 0 <= corpus_index < len(corpus_contexts):
        raise ValueError(f"D5 checkpoint corpus index sai tại {key}.")
    if normalize_text(row["distractor_5"]) != normalize_text(
        corpus_contexts[corpus_index]
    ):
        raise ValueError(f"D5 checkpoint text/index mismatch tại {key}.")
    if not 1 <= rank <= args.top_k:
        raise ValueError(f"D5 checkpoint retrieval rank sai tại {key}.")
    if not math.isfinite(score):
        raise ValueError(f"D5 checkpoint score không finite tại {key}.")
    documents = [
        parent_row["golden_context"],
        *(parent_row[f"distractor_{number}"] for number in range(1, 5)),
        row["distractor_5"],
    ]
    if len({normalize_text(value) for value in documents}) != 6:
        raise ValueError(f"D5 checkpoint trùng G/D1..D4 tại {key}.")
    if contains_answer(row["distractor_5"], parent_row["answer"]):
        raise ValueError(f"D5 checkpoint chứa answer tại {key}.")


def load_retrieval_checkpoint(
    path, no_gold_parent, corpus_contexts, contract_hash, args
):
    if path is None or not Path(path).exists():
        return {}
    checkpoint = load_parquet(path)
    required = {
        "source_row_id",
        "parent_row_fingerprint",
        "retrieval_contract_hash",
        *D5_FIELDS,
    }
    missing = required.difference(checkpoint.column_names)
    if missing:
        raise ValueError(f"D5 checkpoint thiếu columns: {sorted(missing)}")
    parent_by_id = {str(row["source_row_id"]): row for row in no_gold_parent}
    loaded = {}
    ignored = 0
    for row in checkpoint:
        key = str(row["source_row_id"])
        if row["retrieval_contract_hash"] != contract_hash:
            raise ValueError("D5 checkpoint retrieval contract mismatch.")
        if key in loaded:
            raise ValueError(f"D5 checkpoint trùng source_row_id={key}.")
        parent_row = parent_by_id.get(key)
        if parent_row is None:
            ignored += 1
            continue
        validate_checkpoint_row(row, parent_row, corpus_contexts, args)
        loaded[key] = dict(row)
    print(
        f"Loaded D5 checkpoint: usable={len(loaded):,}, "
        f"outside_current_amount={ignored:,}; path={path}"
    )
    return loaded


def save_retrieval_checkpoint(path, results_by_id):
    if path is None:
        return
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(target.name + ".tmp")
    Dataset.from_list([results_by_id[key] for key in sorted(results_by_id)]).to_parquet(
        temporary
    )
    os.replace(temporary, target)
    print(f"Atomic D5 checkpoint: rows={len(results_by_id):,}; path={target}")


def retrieve_d5(
    no_gold_parent,
    corpus_contexts,
    index,
    model,
    args,
    contract_hash,
    preloaded_results=None,
):
    checkpoint_path = (
        None if args.no_retrieval_checkpoint else args.retrieval_checkpoint
    )
    results = preloaded_results
    if results is None:
        results = load_retrieval_checkpoint(
            checkpoint_path,
            no_gold_parent,
            corpus_contexts,
            contract_hash,
            args,
        )
    pending_positions = [
        position
        for position, source_row_id in enumerate(no_gold_parent["source_row_id"])
        if str(source_row_id) not in results
    ]
    print(
        f"D5 retrieval: resumed={len(results):,}; "
        f"pending={len(pending_positions):,}/{len(no_gold_parent):,}."
    )
    failures = []
    added_since_save = 0
    for start in range(0, len(pending_positions), args.query_batch_size):
        positions = pending_positions[start : start + args.query_batch_size]
        questions = [no_gold_parent[position]["question"] for position in positions]
        embeddings = encode_texts(
            model, questions, args.batch_size, show_progress_bar=False
        )
        scores, indices = index.search(embeddings, args.top_k)
        for offset, position in enumerate(positions):
            parent_row = no_gold_parent[position]
            selected = choose_d5(
                parent_row, corpus_contexts, indices[offset], scores[offset]
            )
            if selected is None:
                failures.append(str(parent_row["source_row_id"]))
                continue
            result = checkpoint_row(parent_row, selected, contract_hash)
            validate_checkpoint_row(result, parent_row, corpus_contexts, args)
            results[str(parent_row["source_row_id"])] = result
            added_since_save += 1
        checked = min(start + len(positions), len(pending_positions))
        print(
            f"D5 progress: checked={checked:,}/{len(pending_positions):,}; "
            f"total_ready={len(results):,}/{len(no_gold_parent):,}; "
            f"failures={len(failures):,}."
        )
        if checkpoint_path and added_since_save >= args.checkpoint_every:
            save_retrieval_checkpoint(checkpoint_path, results)
            added_since_save = 0
    if checkpoint_path and added_since_save:
        save_retrieval_checkpoint(checkpoint_path, results)
    if failures or len(results) != len(no_gold_parent):
        preview = ", ".join(failures[:10])
        raise ValueError(
            f"Có {len(failures):,} rows không tìm được D5 trong top-{args.top_k}; "
            f"ví dụ {preview}. Kết quả thành công đã checkpoint; nếu đổi top-k "
            "phải dùng retrieval contract/checkpoint path mới."
        )
    return results


def materialize_p80_5docs(
    parent, no_gold_ids, d3_match_by_id, d5_by_id, args, contract_hash
):
    rows = []
    for parent_row in parent:
        key = str(parent_row["source_row_id"])
        has_gold = key not in no_gold_ids
        parent_order = str(parent_row["document_order"]).split(",")
        d5 = d5_by_id.get(key)
        if has_gold:
            order = parent_order
            context = parent_row["context"]
            gold_position = int(parent_row["gold_position"])
            replacement_position = None
        else:
            if d5 is None:
                raise AssertionError(f"No-gold row thiếu D5 tại {key}.")
            order = ["D5" if label == "G" else label for label in parent_order]
            documents_by_label = {
                **{
                    f"D{number}": parent_row[f"distractor_{number}"]
                    for number in range(1, 5)
                },
                "D5": d5["distractor_5"],
            }
            context = combine_documents(
                [documents_by_label[label] for label in order]
            )
            gold_position = 0
            replacement_position = int(parent_row["gold_position"])

        row = {
            "source_row_id": parent_row["source_row_id"],
            "question": parent_row["question"],
            "golden_context": parent_row["golden_context"],
            **{
                f"distractor_{number}": parent_row[f"distractor_{number}"]
                for number in range(1, 5)
            },
            "distractor_5": None if d5 is None else d5["distractor_5"],
            "context": context,
            "CoT": parent_row["CoT"],
            "answer": parent_row["answer"],
            "has_gold": has_gold,
            "gold_percent": GOLD_PERCENT,
            "document_count": 5,
            "document_order": ",".join(order),
            "parent_document_order": parent_row["document_order"],
            "gold_position": gold_position,
            "replacement_position": replacement_position,
            "target_unchanged_from_source": True,
            "target_may_reference_removed_gold": not has_gold,
            **{
                f"distractor_{number}_{suffix}": parent_row[
                    f"distractor_{number}_{suffix}"
                ]
                for number in range(1, 5)
                for suffix in ("score", "corpus_index", "retrieval_rank")
            },
            "distractor_5_score": None if d5 is None else d5["distractor_5_score"],
            "distractor_5_corpus_index": (
                None if d5 is None else d5["distractor_5_corpus_index"]
            ),
            "distractor_5_retrieval_rank": (
                None if d5 is None else d5["distractor_5_retrieval_rank"]
            ),
            "base_retrieval_model": parent_row["base_retrieval_model"],
            "base_retrieval_top_k": parent_row["base_retrieval_top_k"],
            "extension_retrieval_model": parent_row["extension_retrieval_model"],
            "extension_retrieval_revision": parent_row[
                "extension_retrieval_revision"
            ],
            "extension_retrieval_top_k": parent_row["extension_retrieval_top_k"],
            "extension_index_type": parent_row["extension_index_type"],
            "d5_retrieval_model": args.embedding_model,
            "d5_retrieval_revision": args.embedding_revision,
            "d5_retrieval_top_k": args.top_k,
            "d5_index_type": args.index_type,
            "retrieval_contract_hash": contract_hash,
            "parent_retrieval_contract_hash": parent_row[
                "retrieval_contract_hash"
            ],
            "document_order_seed": parent_row["document_order_seed"],
            "p80_3docs_d3_matches_parent_d3": (
                None if has_gold else bool(d3_match_by_id[key])
            ),
            "scenario": SCENARIO,
            "parent_p100_5docs_dataset": args.p100_5docs_dataset,
            "parent_p100_5docs_revision": args.p100_5docs_revision,
            "no_gold_cohort_dataset": args.p80_3docs_dataset,
            "no_gold_cohort_revision": args.p80_3docs_revision,
            "source_corpus_dataset": args.source_dataset,
            "source_corpus_revision": args.source_revision,
            "canonical_benchmark_dataset": args.benchmark_dataset,
            "canonical_benchmark_revision": args.benchmark_revision,
        }
        rows.append(row)
    return Dataset.from_list(rows)


def validate_output(
    output,
    parent,
    no_gold_ids,
    d3_match_by_id,
    args,
    contract_hash,
    corpus_contexts=None,
):
    if len(output) != len(parent):
        raise AssertionError(f"Output/parent size mismatch: {len(output)}/{len(parent)}.")
    parent_by_id = {str(row["source_row_id"]): row for row in parent}
    seen = set()
    actual_no_gold = 0
    replacement_positions = {position: 0 for position in range(1, 6)}
    d3_match_count = 0
    for row in output:
        key = str(row["source_row_id"])
        if key in seen:
            raise AssertionError(f"Output trùng source_row_id={key}.")
        seen.add(key)
        parent_row = parent_by_id.get(key)
        if parent_row is None:
            raise AssertionError(f"Output có ID ngoài parent: {key}.")
        if row_hash(row, PARENT_TEXT_FIELDS + PARENT_METADATA_FIELDS) != row_hash(
            parent_row, PARENT_TEXT_FIELDS + PARENT_METADATA_FIELDS
        ):
            raise AssertionError(f"Output thay đổi Q/G/D1..D4/target tại {key}.")
        expected_has_gold = key not in no_gold_ids
        if bool(row["has_gold"]) != expected_has_gold:
            raise AssertionError(f"Output lệch exact P80 cohort tại {key}.")
        if row["scenario"] != SCENARIO or int(row["gold_percent"]) != GOLD_PERCENT:
            raise AssertionError(f"Output scenario/P sai tại {key}.")
        if int(row["document_count"]) != 5:
            raise AssertionError(f"Output không có 5 documents tại {key}.")
        if not bool(row["target_unchanged_from_source"]):
            raise AssertionError(f"Output target-change flag sai tại {key}.")
        if bool(row["target_may_reference_removed_gold"]) != (not expected_has_gold):
            raise AssertionError(f"Output removed-gold flag sai tại {key}.")
        if row["retrieval_contract_hash"] != contract_hash:
            raise AssertionError(f"Output retrieval contract sai tại {key}.")
        if row["parent_retrieval_contract_hash"] != parent_row[
            "retrieval_contract_hash"
        ]:
            raise AssertionError(f"Output parent retrieval contract sai tại {key}.")
        if row["parent_p100_5docs_revision"] != args.p100_5docs_revision:
            raise AssertionError(f"Output parent revision sai tại {key}.")
        if row["no_gold_cohort_revision"] != args.p80_3docs_revision:
            raise AssertionError(f"Output cohort revision sai tại {key}.")
        if row["source_corpus_revision"] != args.source_revision:
            raise AssertionError(f"Output corpus revision sai tại {key}.")
        if row["canonical_benchmark_revision"] != args.benchmark_revision:
            raise AssertionError(f"Output benchmark revision sai tại {key}.")

        parent_order = str(parent_row["document_order"]).split(",")
        order = str(row["document_order"]).split(",")
        if row["parent_document_order"] != parent_row["document_order"]:
            raise AssertionError(f"Output parent order drift tại {key}.")
        if expected_has_gold:
            if order != parent_order or row["context"] != parent_row["context"]:
                raise AssertionError(f"Gold row không byte-equivalent parent tại {key}.")
            if int(row["gold_position"]) != int(parent_row["gold_position"]):
                raise AssertionError(f"Gold row gold_position drift tại {key}.")
            if row["replacement_position"] is not None:
                raise AssertionError(f"Gold row có replacement_position tại {key}.")
            if any(row[field] is not None for field in D5_FIELDS):
                raise AssertionError(f"Gold row materialize D5 tại {key}.")
            documents_by_label = {
                "G": row["golden_context"],
                **{f"D{i}": row[f"distractor_{i}"] for i in range(1, 5)},
            }
        else:
            actual_no_gold += 1
            expected_order = ["D5" if label == "G" else label for label in parent_order]
            if order != expected_order or sorted(order) != [
                "D1",
                "D2",
                "D3",
                "D4",
                "D5",
            ]:
                raise AssertionError(f"No-gold replacement order sai tại {key}.")
            if int(row["gold_position"]) != 0:
                raise AssertionError(f"No-gold row gold_position phải bằng 0 tại {key}.")
            replacement = int(row["replacement_position"])
            if replacement != int(parent_row["gold_position"]):
                raise AssertionError(f"No-gold replacement position sai tại {key}.")
            replacement_positions[replacement] += 1
            if row["d5_retrieval_model"] != args.embedding_model:
                raise AssertionError(f"D5 model metadata sai tại {key}.")
            if row["d5_retrieval_revision"] != args.embedding_revision:
                raise AssertionError(f"D5 revision metadata sai tại {key}.")
            if int(row["d5_retrieval_top_k"]) != args.top_k:
                raise AssertionError(f"D5 top-k metadata sai tại {key}.")
            if row["d5_index_type"] != args.index_type:
                raise AssertionError(f"D5 index metadata sai tại {key}.")
            if bool(row["p80_3docs_d3_matches_parent_d3"]) != bool(
                d3_match_by_id[key]
            ):
                raise AssertionError(f"D3 overlap flag sai tại {key}.")
            d3_match_count += int(bool(row["p80_3docs_d3_matches_parent_d3"]))
            documents_by_label = {
                f"D{i}": row[f"distractor_{i}"] for i in range(1, 6)
            }
            if normalize_text(row["golden_context"]) in {
                normalize_text(value) for value in documents_by_label.values()
            }:
                raise AssertionError(f"No-gold context vẫn chứa G tại {key}.")
            for field in D5_FIELDS:
                if row[field] is None:
                    raise AssertionError(f"No-gold row thiếu {field} tại {key}.")
            rank = int(row["distractor_5_retrieval_rank"])
            score = float(row["distractor_5_score"])
            if not 1 <= rank <= args.top_k or not math.isfinite(score):
                raise AssertionError(f"D5 rank/score sai tại {key}.")
            if corpus_contexts is not None:
                corpus_index = int(row["distractor_5_corpus_index"])
                if not 0 <= corpus_index < len(corpus_contexts):
                    raise AssertionError(f"D5 corpus index sai tại {key}.")
                if normalize_text(row["distractor_5"]) != normalize_text(
                    corpus_contexts[corpus_index]
                ):
                    raise AssertionError(f"D5 text/index mismatch tại {key}.")

        documents = [documents_by_label[label] for label in order]
        if len({normalize_text(value) for value in documents}) != 5:
            raise AssertionError(f"Output có visible documents trùng tại {key}.")
        if row["context"] != combine_documents(documents):
            raise AssertionError(f"Output context/order mismatch tại {key}.")
        for number in range(1, 6 if not expected_has_gold else 5):
            if contains_answer(row[f"distractor_{number}"], row["answer"]):
                raise AssertionError(f"Output D{number} chứa answer tại {key}.")

    expected_no_gold = round(len(output) * (100 - GOLD_PERCENT) / 100)
    if actual_no_gold != expected_no_gold:
        raise AssertionError(
            f"Output sai P80 ratio: expected no-gold={expected_no_gold}, "
            f"actual={actual_no_gold}."
        )
    if seen != set(parent_by_id):
        raise AssertionError("Output không phủ đúng parent cohort.")
    validate_replacement_distribution(
        replacement_positions,
        len(output),
        actual_no_gold,
        "P80-5DOCS output",
    )
    print(
        f"P80-5DOCS output validation: PASS; rows={len(output):,}; "
        f"gold={len(output) - actual_no_gold:,}; no_gold={actual_no_gold:,}; "
        f"replacement_positions={replacement_positions}; "
        f"P80/P100 D3 signature matches={d3_match_count:,}/{actual_no_gold:,}; "
        "target_mismatch=0; leakage=0."
    )


def enforce_expected_remote_counts(
    args, config, parent, cohort, canonical_train, canonical_test
):
    if any(
        (
            args.source_file,
            args.p100_5docs_file,
            args.p80_3docs_file,
            args.benchmark_train_file,
            args.benchmark_test_file,
        )
    ):
        return
    expected = (
        config.expected_clean_rows,
        config.expected_clean_rows,
        config.expected_canonical_train_rows,
        config.expected_test_rows,
    )
    actual = (len(parent), len(cohort), len(canonical_train), len(canonical_test))
    if actual != expected:
        raise AssertionError(
            f"Exact pinned {args.domain.upper()} counts drifted: "
            f"expected parent/cohort/train/test={expected}, actual={actual}."
        )


def main(argv=None, expected_config=None):
    args = finalize_args(parse_args(argv))
    validate_wrapper_contract(args, expected_config)
    validate_hub_revision_pins(args)
    token = os.getenv("HF_TOKEN") or os.getenv("HUGGING_FACE_HUB_TOKEN")
    if args.push_to_hub and not token:
        raise ValueError("--push-to-hub cần HF_TOKEN hoặc HUGGING_FACE_HUB_TOKEN.")
    if args.push_to_hub and (
        args.embedding_model != EMBEDDING_MODEL
        or args.embedding_revision != EMBEDDING_REVISION
        or args.top_k != DEFAULT_TOP_K
        or args.index_type != DEFAULT_INDEX_TYPE
    ):
        raise ValueError(
            "Full Hub output khóa BAAI/bge-m3 exact revision, top-20 và HNSW."
        )

    print(f"Domain: {args.domain.upper()}")
    print(f"Scenario: {SCENARIO}")
    print(
        f"Pinned P100-5DOCS parent: "
        f"{args.p100_5docs_file or args.p100_5docs_dataset}@"
        f"{args.p100_5docs_revision}"
    )
    print(
        f"Pinned P80-3DOCS cohort: "
        f"{args.p80_3docs_file or args.p80_3docs_dataset}@"
        f"{args.p80_3docs_revision}"
    )
    print(
        "Contract: 80% Q+G+D1..D4 / 20% Q+D1..D5 -> original "
        "CoT+Answer; D5 replaces G at the same position."
    )

    parent, cohort, canonical_train, canonical_test = load_core_inputs(args, token)
    validate_p100_5docs_parent(parent, args)
    validate_canonical_alignment(parent, canonical_train, canonical_test)
    no_gold_ids, d3_match_by_id, cohort_statistics = validate_p80_cohort(
        parent, cohort
    )
    config = DOMAIN_CONFIGS[args.domain]
    enforce_expected_remote_counts(
        args, config, parent, cohort, canonical_train, canonical_test
    )
    parent = select_smoke_parent(parent, no_gold_ids, args.amount)
    selected_ids = {str(value) for value in parent["source_row_id"]}
    selected_no_gold_ids = selected_ids.intersection(no_gold_ids)
    expected_selected_no_gold = round(len(parent) * 0.2)
    if len(selected_no_gold_ids) != expected_selected_no_gold:
        raise AssertionError("Smoke/full selection không giữ exact P80 ratio.")
    if args.amount is not None:
        print(
            f"Smoke cohort: rows={len(parent):,}; "
            f"gold={len(parent) - len(selected_no_gold_ids):,}; "
            f"no_gold={len(selected_no_gold_ids):,}."
        )
    if args.validate_quality_only:
        print(
            "Quality-only gate: PASS; no embedding/index loaded; "
            f"eligible={len(parent):,}; planned_gold="
            f"{len(parent) - len(selected_no_gold_ids):,}; "
            f"planned_no_gold={len(selected_no_gold_ids):,}; "
            f"full_parent_D3_overlap={cohort_statistics}."
        )
        return None

    source = load_source(args, token)
    corpus_contexts = build_unique_corpus(source, args.corpus_amount)
    if len(corpus_contexts) < 6:
        raise ValueError("Corpus phải có ít nhất 6 unique contexts.")
    print(f"Unique corpus contexts: {len(corpus_contexts):,}.")
    contract_hash, contract_payload = build_retrieval_contract(args, corpus_contexts)
    print(f"D5 retrieval contract: {contract_hash}; {contract_payload}")
    no_gold_positions = [
        position
        for position, source_row_id in enumerate(parent["source_row_id"])
        if str(source_row_id) in selected_no_gold_ids
    ]
    no_gold_parent = parent.select(no_gold_positions)
    checkpoint_path = (
        None if args.no_retrieval_checkpoint else args.retrieval_checkpoint
    )
    resumed = load_retrieval_checkpoint(
        checkpoint_path,
        no_gold_parent,
        corpus_contexts,
        contract_hash,
        args,
    )
    if len(resumed) == len(no_gold_parent):
        print("D5 checkpoint hoàn chỉnh; bỏ qua BGE-M3 và FAISS index.")
        d5_by_id = resumed
    else:
        print(
            f"Loading embedding model: {args.embedding_model}@"
            f"{args.embedding_revision}"
        )
        local_model = Path(args.embedding_model).exists()
        model = SentenceTransformer(
            args.embedding_model,
            device=args.device,
            revision=None if local_model else args.embedding_revision,
        )
        model.max_seq_length = args.max_seq_length
        corpus_embeddings = load_or_encode_corpus_embeddings(
            model, corpus_contexts, args
        )
        faiss.omp_set_num_threads(args.faiss_threads)
        index = load_or_build_faiss_index(corpus_embeddings, args, contract_hash)
        d5_by_id = retrieve_d5(
            no_gold_parent,
            corpus_contexts,
            index,
            model,
            args,
            contract_hash,
            preloaded_results=resumed,
        )

    output = materialize_p80_5docs(
        parent,
        selected_no_gold_ids,
        d3_match_by_id,
        d5_by_id,
        args,
        contract_hash,
    )
    validate_output(
        output,
        parent,
        selected_no_gold_ids,
        d3_match_by_id,
        args,
        contract_hash,
        corpus_contexts,
    )
    print(output)
    print(
        output.select_columns(
            [
                "source_row_id",
                "question",
                "has_gold",
                "document_order",
                "replacement_position",
                "p80_3docs_d3_matches_parent_d3",
            ]
        ).select(range(min(5, len(output))))
    )
    if args.output_parquet:
        output.to_parquet(args.output_parquet)
        print(f"Saved local output: {args.output_parquet}")
    if args.push_to_hub:
        commit_info = output.push_to_hub(
            args.output_dataset,
            private=not args.public,
            token=token,
        )
        revision = str(getattr(commit_info, "oid", ""))
        if not re.fullmatch(r"[0-9a-f]{40}", revision):
            raise RuntimeError(
                "Hub push không trả exact 40-char revision; chưa được phép train."
            )
        uploaded = load_dataset(
            args.output_dataset, split="train", revision=revision, token=token
        )
        validate_output(
            uploaded,
            parent,
            selected_no_gold_ids,
            d3_match_by_id,
            args,
            contract_hash,
            corpus_contexts,
        )
        print(
            "Post-push exact-revision reload audit: PASS; "
            f"dataset={args.output_dataset}@{revision}; rows={len(uploaded):,}."
        )
        print("Training gate: pin exact revision trước khi tạo/chạy trainer S6.")
    else:
        print("Dry run only. Add --push-to-hub to upload the dataset.")
    return output


if __name__ == "__main__":
    main()
