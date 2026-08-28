"""Build RAFT P100 data with one golden document and four hard distractors.

S5 changes only the number of visible documents relative to the existing P100
feature store:

    Q + G + D1 + D2 + D3 + D4 -> original CoT + original Answer

G/D1/D2 and their provenance are copied byte-for-byte from the pinned P100
dataset.  Only D3/D4 are retrieved.  Retrieval progress is checkpointed to an
atomic Parquet file so an interrupted full run can resume without silently
mining a different result for rows that were already completed.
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
import numpy as np
import pyarrow.parquet as pq
from datasets import Dataset, load_dataset
from sentence_transformers import SentenceTransformer

try:
    from .data_processing_raft_pmix_3docs_common import (
        INVALID_TARGET_VALUES,
        MIN_QUESTION_CHARS,
        build_faiss_index,
        build_unique_corpus,
        contains_answer,
        corpus_fingerprint,
        encode_texts,
        load_or_encode_corpus_embeddings,
        normalize_quality_value,
        normalize_text,
        qa_fingerprint,
    )
    from .raft_pmix_3docs_utils import combine_documents
except ImportError:
    from data_processing_raft_pmix_3docs_common import (
        INVALID_TARGET_VALUES,
        MIN_QUESTION_CHARS,
        build_faiss_index,
        build_unique_corpus,
        contains_answer,
        corpus_fingerprint,
        encode_texts,
        load_or_encode_corpus_embeddings,
        normalize_quality_value,
        normalize_text,
        qa_fingerprint,
    )
    from raft_pmix_3docs_utils import combine_documents


EMBEDDING_MODEL = "BAAI/bge-m3"
EMBEDDING_REVISION = "5617a9f61b028005a4858fdac845db406aefb181"
SCENARIO = "RAFT_P100_5DOCS_CoT_A"
DOCUMENT_ORDER_SEED = 29
DEFAULT_TOP_K = 20
EXTENSION_FIELDS = (
    "distractor_3",
    "distractor_3_score",
    "distractor_3_corpus_index",
    "distractor_3_retrieval_rank",
    "distractor_4",
    "distractor_4_score",
    "distractor_4_corpus_index",
    "distractor_4_retrieval_rank",
)
PROTECTED_FIELDS = (
    "question",
    "golden_context",
    "distractor_1",
    "distractor_2",
    "CoT",
    "answer",
    "distractor_1_score",
    "distractor_2_score",
    "distractor_1_corpus_index",
    "distractor_2_corpus_index",
    "distractor_1_retrieval_rank",
    "distractor_2_retrieval_rank",
)
REQUIRED_P100_COLUMNS = {
    "source_row_id",
    "context",
    "retrieval_model",
    "retrieval_top_k",
    "scenario",
    *PROTECTED_FIELDS,
}


@dataclass(frozen=True)
class DomainConfig:
    source_dataset: str
    source_revision: str
    p100_dataset: str
    p100_revision: str
    benchmark_dataset: str
    benchmark_revision: str
    output_dataset: str
    expected_canonical_train_rows: int | None = None
    expected_clean_rows: int | None = None
    expected_test_rows: int | None = None


DOMAIN_CONFIGS = {
    "law": DomainConfig(
        source_dataset="strongpear/law_QA_with_context_95k_samples",
        source_revision="0e1b8a1b515e5369a0584c8e8b546bc911827f03",
        p100_dataset="strongpear/law_q_g_d1_d2_cot_a_bge_m3",
        p100_revision="d9705d3141c5305703ac86dfb00eeae00ae17ad5",
        benchmark_dataset=(
            "strongpear/law_QA_with_context_95k_samples_benchmark_split_v1"
        ),
        benchmark_revision="b2455a28d66befa200ab4030440df1515d6e81e1",
        output_dataset="strongpear/law_raft_p100_5docs_cot_a_bge_m3",
        expected_canonical_train_rows=94_279,
        expected_clean_rows=94_219,
        expected_test_rows=1_000,
    ),
    "medical": DomainConfig(
        source_dataset="strongpear/medical_QA_with_context_120k_samples",
        source_revision="a7194d0c7d4d559332fc204562bd1456ed0dd9f5",
        p100_dataset="strongpear/medical_q_g_d1_d2_cot_a_bge_m3",
        p100_revision="26e7815c141cccb56ae3a503097c583a460f8f35",
        benchmark_dataset=(
            "strongpear/medical_QA_with_context_120k_samples_benchmark_split_v1"
        ),
        benchmark_revision="83aabb4edeab1122730579f5453597ec5bcf0bd8",
        output_dataset="strongpear/medical_raft_p100_5docs_cot_a_bge_m3",
        expected_canonical_train_rows=121_356,
        expected_clean_rows=121_205,
        expected_test_rows=1_000,
    ),
    "wiki": DomainConfig(
        source_dataset="strongpear/wiki_QA_with_context_150k_samples",
        source_revision="3e4b3be1362920c444ad05c6bb6a122d1e1c98bf",
        p100_dataset="strongpear/wiki_q_g_d1_d2_cot_a_bge_m3",
        p100_revision="9cbea8bb61345603e43aa7dc0795900abf6388e7",
        benchmark_dataset=(
            "strongpear/wiki_QA_with_context_150k_samples_benchmark_split_v1"
        ),
        benchmark_revision="f360e2fd772baa64cd11415c2317caabdfb41388",
        output_dataset="strongpear/wiki_raft_p100_5docs_cot_a_bge_m3",
        expected_canonical_train_rows=146_507,
        expected_clean_rows=145_757,
        expected_test_rows=1_000,
    ),
}


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description=(
            "Tạo S5 RAFT P100-5DOCS: G/D1/D2 từ exact P100, retrieve thêm "
            "D3/D4 bằng BAAI/bge-m3, giữ original CoT+Answer."
        )
    )
    parser.add_argument("--domain", choices=sorted(DOMAIN_CONFIGS), default="law")
    parser.add_argument("--source-dataset", default=None)
    parser.add_argument("--source-revision", default=None)
    parser.add_argument("--source-split", default="train")
    parser.add_argument("--p100-dataset", default=None)
    parser.add_argument("--p100-revision", default=None)
    parser.add_argument("--p100-split", default="train")
    parser.add_argument("--benchmark-dataset", default=None)
    parser.add_argument("--benchmark-revision", default=None)
    parser.add_argument("--benchmark-train-split", default="train")
    parser.add_argument("--benchmark-test-split", default="test")
    parser.add_argument("--output-dataset", default=None)
    parser.add_argument("--embedding-model", default=EMBEDDING_MODEL)
    parser.add_argument("--embedding-revision", default=EMBEDDING_REVISION)
    parser.add_argument("--amount", type=int, default=None)
    parser.add_argument(
        "--corpus-amount",
        type=int,
        default=None,
        help="Chỉ dành cho smoke test; full run phải bỏ cờ này.",
    )
    parser.add_argument("--top-k", type=int, default=DEFAULT_TOP_K)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--query-batch-size", type=int, default=512)
    parser.add_argument("--max-seq-length", type=int, default=2048)
    parser.add_argument("--min-question-chars", type=int, default=MIN_QUESTION_CHARS)
    parser.add_argument("--device", default=None)
    parser.add_argument(
        "--index-type",
        choices=["flat", "hnsw"],
        default="hnsw",
        help=(
            "HNSW phù hợp full corpus; flat là exact search cho smoke/audit nhỏ. "
            "D3/D4 đã chọn được khóa bằng retrieval checkpoint và Hub revision."
        ),
    )
    parser.add_argument("--faiss-threads", type=int, default=16)
    parser.add_argument(
        "--faiss-index-cache",
        default=None,
        help="Cache exact FAISS graph/index để interrupted HNSW run dùng lại đúng graph.",
    )
    parser.add_argument("--no-faiss-index-cache", action="store_true")
    parser.add_argument(
        "--corpus-cache-dir",
        default="data_cache/raft_p100_5docs/corpus",
    )
    parser.add_argument("--no-corpus-cache", action="store_true")
    parser.add_argument(
        "--retrieval-checkpoint",
        default=None,
        help="Parquet checkpoint D3/D4. Mặc định được tạo dưới data_cache/.",
    )
    parser.add_argument(
        "--checkpoint-every",
        type=int,
        default=4096,
        help="Atomic-save sau mỗi N row mới retrieve thành công.",
    )
    parser.add_argument("--no-retrieval-checkpoint", action="store_true")
    parser.add_argument("--document-order-seed", type=int, default=DOCUMENT_ORDER_SEED)
    parser.add_argument("--output-parquet", default=None)
    parser.add_argument("--validate-quality-only", action="store_true")
    parser.add_argument("--push-to-hub", action="store_true")
    parser.add_argument("--public", action="store_true")

    # Local fixtures exercise the same alignment/retrieval/materialization path.
    parser.add_argument("--source-file", default=None)
    parser.add_argument("--p100-file", default=None)
    parser.add_argument("--benchmark-train-file", default=None)
    parser.add_argument("--benchmark-test-file", default=None)
    return parser.parse_args(argv)


def _slug(value):
    return re.sub(r"[^a-zA-Z0-9._-]+", "_", str(value))


def finalize_args(args):
    config = DOMAIN_CONFIGS[args.domain]
    args.source_dataset = args.source_dataset or config.source_dataset
    args.source_revision = args.source_revision or config.source_revision
    args.p100_dataset = args.p100_dataset or config.p100_dataset
    args.p100_revision = args.p100_revision or config.p100_revision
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
    if args.top_k < 5:
        raise ValueError("--top-k phải >= 5 để tìm đủ G/D1/D2 cùng D3/D4.")
    if args.amount is not None and args.amount <= 0:
        raise ValueError("--amount phải lớn hơn 0.")
    if args.corpus_amount is not None and args.corpus_amount <= 0:
        raise ValueError("--corpus-amount phải lớn hơn 0.")
    if args.push_to_hub and args.corpus_amount is not None:
        raise ValueError("Không được --push-to-hub khi đang giới hạn --corpus-amount.")

    if args.retrieval_checkpoint is None and not args.no_retrieval_checkpoint:
        scope = "full" if args.corpus_amount is None else f"corpus{args.corpus_amount}"
        args.retrieval_checkpoint = str(
            Path("data_cache/raft_p100_5docs/retrieval")
            / (
                f"{args.domain}_{args.p100_revision[:12]}_"
                f"{_slug(args.embedding_model)}_{args.index_type}_"
                f"top{args.top_k}_{scope}_d3_d4.parquet"
            )
        )
    if args.faiss_index_cache is None and not args.no_faiss_index_cache:
        if args.retrieval_checkpoint:
            args.faiss_index_cache = str(
                Path(args.retrieval_checkpoint).with_suffix(".faiss")
            )
        else:
            scope = "full" if args.corpus_amount is None else f"corpus{args.corpus_amount}"
            args.faiss_index_cache = str(
                Path("data_cache/raft_p100_5docs/index")
                / (
                    f"{args.domain}_{args.p100_revision[:12]}_"
                    f"{_slug(args.embedding_model)}_{args.index_type}_{scope}.faiss"
                )
            )
    return args


def validate_wrapper_contract(args, expected_config=None):
    if expected_config is None:
        return
    actual = (
        args.source_dataset,
        args.source_revision,
        args.p100_dataset,
        args.p100_revision,
        args.benchmark_dataset,
        args.benchmark_revision,
        args.output_dataset,
    )
    expected = (
        expected_config.source_dataset,
        expected_config.source_revision,
        expected_config.p100_dataset,
        expected_config.p100_revision,
        expected_config.benchmark_dataset,
        expected_config.benchmark_revision,
        expected_config.output_dataset,
    )
    if actual != expected:
        raise ValueError(
            "Wrapper khóa exact domain source/P100/benchmark/output contract; "
            f"expected={expected}, actual={actual}."
        )


def validate_hub_revision_pins(args):
    local_overrides = (
        args.source_file,
        args.p100_file,
        args.benchmark_train_file,
        args.benchmark_test_file,
    )
    if any(local_overrides):
        if not all(local_overrides):
            raise ValueError(
                "Local smoke test cần đủ source, P100, benchmark train và test files."
            )
        return
    revisions = {
        "source": args.source_revision,
        "P100": args.p100_revision,
        "benchmark": args.benchmark_revision,
    }
    invalid = {
        name: revision
        for name, revision in revisions.items()
        if not re.fullmatch(r"[0-9a-f]{40}", str(revision or ""))
    }
    if invalid:
        raise ValueError(f"Hub inputs phải pin exact 40-char revisions: {invalid}")


def load_parquet(path):
    # Read local fixtures/checkpoints directly.  Besides being cheaper than a
    # Dataset builder, this avoids writing a second Hugging Face cache entry for
    # every atomic retrieval checkpoint reload.
    return Dataset(pq.read_table(path))


def load_inputs(args, token):
    if args.p100_file:
        return (
            load_parquet(args.p100_file),
            load_parquet(args.benchmark_train_file),
            load_parquet(args.benchmark_test_file),
            load_parquet(args.source_file),
        )
    p100 = load_dataset(
        args.p100_dataset,
        split=args.p100_split,
        revision=args.p100_revision,
        token=token,
    )
    canonical_train = load_dataset(
        args.benchmark_dataset,
        split=args.benchmark_train_split,
        revision=args.benchmark_revision,
        token=token,
    )
    canonical_test = load_dataset(
        args.benchmark_dataset,
        split=args.benchmark_test_split,
        revision=args.benchmark_revision,
        token=token,
    )
    source = load_dataset(
        args.source_dataset,
        split=args.source_split,
        revision=args.source_revision,
        token=token,
    )
    return p100, canonical_train, canonical_test, source


def validate_p100_schema(dataset):
    missing = REQUIRED_P100_COLUMNS.difference(dataset.column_names)
    if missing:
        raise ValueError(f"Pinned P100 thiếu columns: {sorted(missing)}")
    if not len(dataset):
        raise ValueError("Pinned P100 dataset rỗng.")


def canonical_identity_index(dataset, split_name):
    required = {"source_row_id", "question", "context"}
    missing = required.difference(dataset.column_names)
    if missing:
        raise ValueError(f"Canonical {split_name} thiếu columns: {sorted(missing)}")
    identities = {}
    fingerprints = set()
    duplicate_fingerprints = 0
    for row in dataset:
        key = str(row["source_row_id"])
        fingerprint = qa_fingerprint(row["question"], row["context"])
        if key in identities:
            raise ValueError(f"Canonical {split_name} trùng source_row_id={key}.")
        # Multiple source rows may legitimately materialize the same normalized
        # Q+G inside one split.  They are handled later by training dedup.  Only
        # a fingerprint crossing train/test is leakage and must fail.
        duplicate_fingerprints += int(fingerprint in fingerprints)
        identities[key] = fingerprint
        fingerprints.add(fingerprint)
    if duplicate_fingerprints:
        print(
            f"Canonical {split_name}: {duplicate_fingerprints:,} repeated "
            "normalized Q+G rows within the same split (allowed)."
        )
    return identities, fingerprints


def align_to_canonical_train(p100, canonical_train, canonical_test):
    train_by_id, train_fingerprints = canonical_identity_index(
        canonical_train, "train"
    )
    test_by_id, test_fingerprints = canonical_identity_index(canonical_test, "test")
    if set(train_by_id).intersection(test_by_id):
        raise ValueError("Canonical train/test trùng source_row_id.")
    if train_fingerprints.intersection(test_fingerprints):
        raise ValueError("Canonical train/test trùng normalized Q+G.")

    selected = []
    found_train_ids = set()
    seen_scenario_ids = set()
    removed_test = 0
    removed_unknown = 0
    for position, row in enumerate(p100):
        key = str(row["source_row_id"])
        if key in seen_scenario_ids:
            raise ValueError(f"Pinned P100 trùng source_row_id={key}.")
        seen_scenario_ids.add(key)
        fingerprint = qa_fingerprint(row["question"], row["golden_context"])
        expected_train = train_by_id.get(key)
        if expected_train is not None:
            if fingerprint != expected_train:
                raise ValueError(f"Pinned P100 sai Q+G tại train source_row_id={key}.")
            if fingerprint in test_fingerprints:
                raise ValueError("Leakage: canonical-train P100 row trùng sealed test Q+G.")
            found_train_ids.add(key)
            selected.append(position)
            continue
        if test_by_id.get(key) == fingerprint or fingerprint in test_fingerprints:
            removed_test += 1
        else:
            removed_unknown += 1

    missing_train = set(train_by_id).difference(found_train_ids)
    if missing_train:
        preview = ", ".join(sorted(missing_train)[:5])
        raise ValueError(
            f"Pinned P100 thiếu {len(missing_train):,} canonical train IDs: {preview}."
        )
    aligned = p100.select(selected)
    print(
        "Canonical alignment: "
        f"{len(p100):,} P100 -> {len(aligned):,} train; "
        f"removed_test={removed_test:,}, removed_unknown={removed_unknown:,}; "
        "sealed-test leakage=0."
    )
    return aligned


def clean_quality_rows(dataset, min_question_chars=MIN_QUESTION_CHARS):
    valid = []
    counters = {
        "empty_required": 0,
        "placeholder_target": 0,
        "short_question": 0,
    }
    required_text = (
        "question",
        "golden_context",
        "distractor_1",
        "distractor_2",
        "CoT",
        "answer",
    )
    for position, row in enumerate(dataset):
        empty = any(
            row.get(field) is None or not str(row[field]).strip()
            for field in required_text
        )
        placeholder = (
            normalize_quality_value(row.get("CoT")) in INVALID_TARGET_VALUES
            or normalize_quality_value(row.get("answer")) in INVALID_TARGET_VALUES
        )
        short = len(str(row.get("question") or "").strip()) < min_question_chars
        counters["empty_required"] += int(empty)
        counters["placeholder_target"] += int(placeholder)
        counters["short_question"] += int(short)
        if not (empty or placeholder or short):
            valid.append(position)
    cleaned = dataset.select(valid)
    print(
        f"Quality cleaning before D3/D4 retrieval: {len(dataset):,} -> "
        f"{len(cleaned):,}; {counters}."
    )
    if not len(cleaned):
        raise ValueError("Không còn row hợp lệ sau quality cleaning.")
    return cleaned


def protected_row_hash(row):
    payload = json.dumps(
        [row.get(field) for field in PROTECTED_FIELDS],
        ensure_ascii=False,
        separators=(",", ":"),
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def validate_p100_rows(dataset, expected_model=EMBEDDING_MODEL):
    seen = set()
    for row in dataset:
        key = str(row["source_row_id"])
        if key in seen:
            raise AssertionError(f"Trùng source_row_id sau cleaning: {key}")
        seen.add(key)
        if row["scenario"] != "Q_G_D1_D2_CoT_A":
            raise AssertionError(f"Sai source scenario tại source_row_id={key}.")
        if row["retrieval_model"] != expected_model:
            raise AssertionError(f"Sai source retrieval model tại source_row_id={key}.")
        documents = [
            row["golden_context"],
            row["distractor_1"],
            row["distractor_2"],
        ]
        if len({normalize_text(value) for value in documents}) != 3:
            raise AssertionError(f"Source G/D1/D2 bị trùng tại source_row_id={key}.")
        if row["context"] != combine_documents(documents):
            raise AssertionError(f"Source context không khớp G/D1/D2 tại {key}.")
        for number in (1, 2):
            distractor = row[f"distractor_{number}"]
            if contains_answer(distractor, row["answer"]):
                raise AssertionError(f"Source D{number} chứa answer tại {key}.")
            for suffix in ("score", "corpus_index", "retrieval_rank"):
                if row.get(f"distractor_{number}_{suffix}") is None:
                    raise AssertionError(f"Source D{number} thiếu {suffix} tại {key}.")
    print(f"Pinned P100 pre-retrieval validation: PASS; rows={len(dataset):,}.")


def choose_extension_distractors(row, corpus_contexts, indices, scores):
    excluded = {
        normalize_text(row["golden_context"]),
        normalize_text(row["distractor_1"]),
        normalize_text(row["distractor_2"]),
    }
    selected = []
    for rank, (corpus_index, score) in enumerate(zip(indices, scores), start=1):
        corpus_index = int(corpus_index)
        if corpus_index < 0:
            continue
        candidate = corpus_contexts[corpus_index]
        normalized = normalize_text(candidate)
        if not normalized or normalized in excluded:
            continue
        if contains_answer(candidate, row["answer"]):
            continue
        selected.append(
            {
                "text": candidate,
                "score": float(score),
                "corpus_index": corpus_index,
                "retrieval_rank": rank,
            }
        )
        excluded.add(normalized)
        if len(selected) == 2:
            return selected
    return None


def build_retrieval_contract(args, corpus_contexts):
    payload = {
        "scenario": SCENARIO,
        "source_dataset": args.source_file or args.source_dataset,
        "source_revision": None if args.source_file else args.source_revision,
        "p100_dataset": args.p100_file or args.p100_dataset,
        "p100_revision": None if args.p100_file else args.p100_revision,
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


def load_or_build_faiss_index(corpus_embeddings, args, contract_hash):
    """Persist the exact HNSW graph so resumed retrieval cannot drift."""
    cache_path = None if args.no_faiss_index_cache else args.faiss_index_cache
    if cache_path is None:
        return build_faiss_index(corpus_embeddings, args.index_type)

    target = Path(cache_path)
    metadata_path = target.with_suffix(target.suffix + ".json")
    if target.exists() != metadata_path.exists():
        raise ValueError(
            "FAISS cache không đầy đủ (thiếu index hoặc metadata). Hãy chuyển "
            "cả hai file sang chỗ khác rồi chạy lại."
        )
    if target.exists():
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        if metadata.get("retrieval_contract_hash") != contract_hash:
            raise ValueError(
                "FAISS cache contract mismatch; không được reuse graph từ "
                "corpus/model/index contract khác."
            )
        index = faiss.read_index(str(target))
        if (
            int(index.ntotal) != int(corpus_embeddings.shape[0])
            or int(index.d) != int(corpus_embeddings.shape[1])
        ):
            raise ValueError("FAISS cache shape mismatch với corpus embeddings.")
        print(
            f"Loaded exact FAISS index cache: {target}; "
            f"ntotal={index.ntotal:,}, dim={index.d}."
        )
        return index

    index = build_faiss_index(corpus_embeddings, args.index_type)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary_index = target.with_name(target.name + ".tmp")
    temporary_metadata = metadata_path.with_name(metadata_path.name + ".tmp")
    faiss.write_index(index, str(temporary_index))
    temporary_metadata.write_text(
        json.dumps(
            {
                "retrieval_contract_hash": contract_hash,
                "index_type": args.index_type,
                "ntotal": int(index.ntotal),
                "dimension": int(index.d),
                "faiss_version": faiss.__version__,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    os.replace(temporary_index, target)
    os.replace(temporary_metadata, metadata_path)
    print(f"Saved exact FAISS index cache: {target}")
    return index


def extension_to_checkpoint_row(row, selected, contract_hash):
    d3, d4 = selected
    return {
        "source_row_id": row["source_row_id"],
        "source_row_fingerprint": protected_row_hash(row),
        "retrieval_contract_hash": contract_hash,
        "distractor_3": d3["text"],
        "distractor_3_score": d3["score"],
        "distractor_3_corpus_index": d3["corpus_index"],
        "distractor_3_retrieval_rank": d3["retrieval_rank"],
        "distractor_4": d4["text"],
        "distractor_4_score": d4["score"],
        "distractor_4_corpus_index": d4["corpus_index"],
        "distractor_4_retrieval_rank": d4["retrieval_rank"],
    }


def validate_checkpoint_row(checkpoint_row, source_row, corpus_contexts, args):
    key = str(source_row["source_row_id"])
    if checkpoint_row["source_row_fingerprint"] != protected_row_hash(source_row):
        raise ValueError(f"Retrieval checkpoint source fingerprint mismatch tại {key}.")
    documents = [
        source_row["golden_context"],
        source_row["distractor_1"],
        source_row["distractor_2"],
        checkpoint_row["distractor_3"],
        checkpoint_row["distractor_4"],
    ]
    if len({normalize_text(value) for value in documents}) != 5:
        raise ValueError(f"Retrieval checkpoint có document trùng tại {key}.")
    for number in (3, 4):
        text = checkpoint_row[f"distractor_{number}"]
        corpus_index = int(checkpoint_row[f"distractor_{number}_corpus_index"])
        rank = int(checkpoint_row[f"distractor_{number}_retrieval_rank"])
        score = float(checkpoint_row[f"distractor_{number}_score"])
        if not 0 <= corpus_index < len(corpus_contexts):
            raise ValueError(f"Checkpoint D{number} corpus index sai tại {key}.")
        if normalize_text(text) != normalize_text(corpus_contexts[corpus_index]):
            raise ValueError(f"Checkpoint D{number} text/index mismatch tại {key}.")
        if not 1 <= rank <= args.top_k:
            raise ValueError(f"Checkpoint D{number} retrieval rank sai tại {key}.")
        if not math.isfinite(score):
            raise ValueError(f"Checkpoint D{number} score không finite tại {key}.")
        if contains_answer(text, source_row["answer"]):
            raise ValueError(f"Checkpoint D{number} chứa answer tại {key}.")


def load_retrieval_checkpoint(path, scenario, corpus_contexts, contract_hash, args):
    if path is None or not Path(path).exists():
        return {}
    checkpoint = load_parquet(path)
    required = {
        "source_row_id",
        "source_row_fingerprint",
        "retrieval_contract_hash",
        *EXTENSION_FIELDS,
    }
    missing = required.difference(checkpoint.column_names)
    if missing:
        raise ValueError(f"Retrieval checkpoint thiếu columns: {sorted(missing)}")
    source_by_id = {str(row["source_row_id"]): row for row in scenario}
    loaded = {}
    ignored = 0
    for row in checkpoint:
        key = str(row["source_row_id"])
        if row["retrieval_contract_hash"] != contract_hash:
            raise ValueError(
                "Retrieval checkpoint contract mismatch; không được trộn kết quả "
                "khác corpus/model/top-k/index. Hãy dùng checkpoint path mới."
            )
        if key in loaded:
            raise ValueError(f"Retrieval checkpoint trùng source_row_id={key}.")
        source_row = source_by_id.get(key)
        if source_row is None:
            ignored += 1
            continue
        validate_checkpoint_row(row, source_row, corpus_contexts, args)
        loaded[key] = dict(row)
    print(
        f"Loaded retrieval checkpoint: usable={len(loaded):,}, "
        f"outside_current_amount={ignored:,}; path={path}"
    )
    return loaded


def save_retrieval_checkpoint(path, results_by_id):
    if path is None:
        return
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(target.name + ".tmp")
    ordered = [results_by_id[key] for key in sorted(results_by_id)]
    Dataset.from_list(ordered).to_parquet(temporary)
    os.replace(temporary, target)
    print(f"Atomic retrieval checkpoint: rows={len(ordered):,}; path={target}")


def retrieve_d3_d4(
    scenario,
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
            scenario,
            corpus_contexts,
            contract_hash,
            args,
        )
    pending_positions = [
        position
        for position, source_row_id in enumerate(scenario["source_row_id"])
        if str(source_row_id) not in results
    ]
    print(
        f"D3/D4 retrieval: resumed={len(results):,}; "
        f"pending={len(pending_positions):,}/{len(scenario):,}."
    )
    added_since_save = 0
    failures = []
    for start in range(0, len(pending_positions), args.query_batch_size):
        positions = pending_positions[start : start + args.query_batch_size]
        questions = [scenario[position]["question"] for position in positions]
        embeddings = encode_texts(
            model,
            questions,
            args.batch_size,
            show_progress_bar=False,
        )
        scores, indices = index.search(embeddings, args.top_k)
        for offset, position in enumerate(positions):
            source_row = scenario[position]
            selected = choose_extension_distractors(
                source_row,
                corpus_contexts,
                indices[offset],
                scores[offset],
            )
            if selected is None:
                failures.append(str(source_row["source_row_id"]))
                continue
            checkpoint_row = extension_to_checkpoint_row(
                source_row, selected, contract_hash
            )
            validate_checkpoint_row(
                checkpoint_row, source_row, corpus_contexts, args
            )
            results[str(source_row["source_row_id"])] = checkpoint_row
            added_since_save += 1
        checked = min(start + len(positions), len(pending_positions))
        print(
            f"D3/D4 progress: checked={checked:,}/{len(pending_positions):,}; "
            f"total_ready={len(results):,}/{len(scenario):,}; "
            f"failures={len(failures):,}."
        )
        if checkpoint_path and added_since_save >= args.checkpoint_every:
            save_retrieval_checkpoint(checkpoint_path, results)
            added_since_save = 0

    if checkpoint_path and added_since_save:
        save_retrieval_checkpoint(checkpoint_path, results)
    if failures or len(results) != len(scenario):
        preview = ", ".join(failures[:10])
        raise ValueError(
            f"Có {len(failures):,} rows không tìm đủ D3/D4 trong top-{args.top_k}; "
            f"ví dụ source_row_id={preview}. Kết quả thành công đã checkpoint; "
            "hãy tăng --top-k và dùng checkpoint path mới."
        )
    return [results[str(source_row_id)] for source_row_id in scenario["source_row_id"]]


def stable_document_order(source_row_id, seed):
    labels = ["G", "D1", "D2", "D3", "D4"]
    return sorted(
        labels,
        key=lambda label: hashlib.sha256(
            f"{seed}:document-order:{source_row_id}:{label}".encode("utf-8")
        ).digest(),
    )


def materialize_p100_5docs(scenario, extensions, args, contract_hash):
    rows = []
    for source_row, extension in zip(scenario, extensions):
        documents_by_label = {
            "G": source_row["golden_context"],
            "D1": source_row["distractor_1"],
            "D2": source_row["distractor_2"],
            "D3": extension["distractor_3"],
            "D4": extension["distractor_4"],
        }
        order = stable_document_order(
            source_row["source_row_id"], args.document_order_seed
        )
        row = {
            "source_row_id": source_row["source_row_id"],
            "question": source_row["question"],
            "golden_context": source_row["golden_context"],
            "distractor_1": source_row["distractor_1"],
            "distractor_2": source_row["distractor_2"],
            "distractor_3": extension["distractor_3"],
            "distractor_4": extension["distractor_4"],
            "context": combine_documents([documents_by_label[label] for label in order]),
            "CoT": source_row["CoT"],
            "answer": source_row["answer"],
            "has_gold": True,
            "gold_percent": 100,
            "document_count": 5,
            "document_order": ",".join(order),
            "gold_position": order.index("G") + 1,
            "target_unchanged_from_source": True,
            "target_may_reference_removed_gold": False,
            "distractor_1_score": source_row["distractor_1_score"],
            "distractor_2_score": source_row["distractor_2_score"],
            "distractor_3_score": extension["distractor_3_score"],
            "distractor_4_score": extension["distractor_4_score"],
            "distractor_1_corpus_index": source_row[
                "distractor_1_corpus_index"
            ],
            "distractor_2_corpus_index": source_row[
                "distractor_2_corpus_index"
            ],
            "distractor_3_corpus_index": extension[
                "distractor_3_corpus_index"
            ],
            "distractor_4_corpus_index": extension[
                "distractor_4_corpus_index"
            ],
            "distractor_1_retrieval_rank": source_row[
                "distractor_1_retrieval_rank"
            ],
            "distractor_2_retrieval_rank": source_row[
                "distractor_2_retrieval_rank"
            ],
            "distractor_3_retrieval_rank": extension[
                "distractor_3_retrieval_rank"
            ],
            "distractor_4_retrieval_rank": extension[
                "distractor_4_retrieval_rank"
            ],
            "base_retrieval_model": source_row["retrieval_model"],
            "base_retrieval_top_k": source_row["retrieval_top_k"],
            "extension_retrieval_model": args.embedding_model,
            "extension_retrieval_revision": args.embedding_revision,
            "extension_retrieval_top_k": args.top_k,
            "extension_index_type": args.index_type,
            "retrieval_contract_hash": contract_hash,
            "document_order_seed": args.document_order_seed,
            "scenario": SCENARIO,
            "source_scenario_dataset": args.p100_dataset,
            "source_scenario_revision": args.p100_revision,
            "source_corpus_dataset": args.source_dataset,
            "source_corpus_revision": args.source_revision,
            "canonical_benchmark_dataset": args.benchmark_dataset,
            "canonical_benchmark_revision": args.benchmark_revision,
        }
        rows.append(row)
    return Dataset.from_list(rows)


def validate_output(output, scenario, args, contract_hash):
    if len(output) != len(scenario):
        raise AssertionError(
            f"Output/source size mismatch: {len(output):,}/{len(scenario):,}."
        )
    source_by_id = {str(row["source_row_id"]): row for row in scenario}
    seen = set()
    gold_positions = {position: 0 for position in range(1, 6)}
    for row in output:
        key = str(row["source_row_id"])
        if key in seen:
            raise AssertionError(f"Output trùng source_row_id={key}.")
        seen.add(key)
        source = source_by_id.get(key)
        if source is None:
            raise AssertionError(f"Output có source_row_id ngoài P100: {key}.")
        if protected_row_hash(row) != protected_row_hash(source):
            raise AssertionError(f"Output thay đổi G/D1/D2/target/provenance tại {key}.")
        if row["scenario"] != SCENARIO:
            raise AssertionError(f"Sai scenario metadata tại {key}.")
        if not row["has_gold"] or int(row["gold_percent"]) != 100:
            raise AssertionError(f"S5 phải P100 tại {key}.")
        if int(row["document_count"]) != 5:
            raise AssertionError(f"S5 phải có năm document tại {key}.")
        if not row["target_unchanged_from_source"]:
            raise AssertionError(f"Target bị đánh dấu thay đổi tại {key}.")
        if row["target_may_reference_removed_gold"]:
            raise AssertionError(f"P100 không được đánh dấu removed-gold tại {key}.")
        if row["retrieval_contract_hash"] != contract_hash:
            raise AssertionError(f"Sai retrieval contract hash tại {key}.")
        if row["source_scenario_revision"] != args.p100_revision:
            raise AssertionError(f"Sai P100 revision provenance tại {key}.")
        if row["source_corpus_revision"] != args.source_revision:
            raise AssertionError(f"Sai corpus revision provenance tại {key}.")
        if row["canonical_benchmark_revision"] != args.benchmark_revision:
            raise AssertionError(f"Sai benchmark revision provenance tại {key}.")

        order = str(row["document_order"]).split(",")
        if sorted(order) != ["D1", "D2", "D3", "D4", "G"]:
            raise AssertionError(f"Sai document_order tại {key}: {order}")
        expected_order = stable_document_order(
            row["source_row_id"], args.document_order_seed
        )
        if order != expected_order:
            raise AssertionError(f"document_order không deterministic tại {key}.")
        documents_by_label = {
            "G": row["golden_context"],
            "D1": row["distractor_1"],
            "D2": row["distractor_2"],
            "D3": row["distractor_3"],
            "D4": row["distractor_4"],
        }
        documents = [documents_by_label[label] for label in order]
        if len({normalize_text(value) for value in documents}) != 5:
            raise AssertionError(f"Output có document trùng tại {key}.")
        if row["context"] != combine_documents(documents):
            raise AssertionError(f"Output context/order mismatch tại {key}.")
        expected_gold_position = order.index("G") + 1
        if int(row["gold_position"]) != expected_gold_position:
            raise AssertionError(f"Sai gold_position tại {key}.")
        gold_positions[expected_gold_position] += 1
        for number in (1, 2, 3, 4):
            if contains_answer(row[f"distractor_{number}"], row["answer"]):
                raise AssertionError(f"Output D{number} chứa answer tại {key}.")
            for suffix in ("score", "corpus_index", "retrieval_rank"):
                if row.get(f"distractor_{number}_{suffix}") is None:
                    raise AssertionError(f"Output D{number} thiếu {suffix} tại {key}.")

    if set(source_by_id) != seen:
        raise AssertionError("Output không phủ đúng toàn bộ cleaned P100 cohort.")
    if len(output) >= 100:
        if any(value == 0 for value in gold_positions.values()):
            raise AssertionError("Gold-position distribution thiếu một vị trí.")
        spread = max(gold_positions.values()) - min(gold_positions.values())
        # Hash assignment is deterministic but not artificially stratified.
        # Six standard deviations is strict enough to catch a broken ordering
        # function without falsely failing medium-size smoke cohorts.
        balance_tolerance = max(
            10, math.ceil(6 * math.sqrt(len(output) * 0.2 * 0.8))
        )
        if spread > balance_tolerance:
            raise AssertionError(
                "Gold-position distribution lệch bất thường: "
                f"{gold_positions}; tolerance={balance_tolerance}."
            )
    print(
        f"S5 output validation: PASS; rows={len(output):,}; "
        f"gold_positions={gold_positions}; target_mismatch=0; leakage=0."
    )


def enforce_expected_remote_counts(
    args, config, canonical_train, canonical_test, cleaned
):
    is_exact_remote = not any(
        (
            args.source_file,
            args.p100_file,
            args.benchmark_train_file,
            args.benchmark_test_file,
        )
    )
    if not is_exact_remote:
        return
    expected = (
        config.expected_canonical_train_rows,
        config.expected_test_rows,
        config.expected_clean_rows,
    )
    actual = (len(canonical_train), len(canonical_test), len(cleaned))
    if all(value is not None for value in expected) and actual != expected:
        raise AssertionError(
            f"Exact pinned {args.domain.upper()} counts drifted before retrieval: "
            f"expected train/test/clean={expected}, actual={actual}."
        )


def main(argv=None, expected_config=None):
    args = finalize_args(parse_args(argv))
    validate_wrapper_contract(
        args, expected_config or DOMAIN_CONFIGS[args.domain]
    )
    validate_hub_revision_pins(args)
    token = os.getenv("HF_TOKEN") or os.getenv("HUGGING_FACE_HUB_TOKEN")
    if args.push_to_hub and not token:
        raise ValueError("--push-to-hub cần HF_TOKEN hoặc HUGGING_FACE_HUB_TOKEN.")
    if args.push_to_hub and (
        args.embedding_model != EMBEDDING_MODEL
        or args.embedding_revision != EMBEDDING_REVISION
    ):
        raise ValueError(
            "Full Hub output khóa BAAI/bge-m3 exact revision "
            f"{EMBEDDING_REVISION}; nhận {args.embedding_model}@"
            f"{args.embedding_revision}."
        )

    print(f"Domain: {args.domain.upper()}")
    print(f"Scenario: {SCENARIO}")
    print(f"Pinned P100: {args.p100_file or args.p100_dataset}@{args.p100_revision}")
    print(
        f"Canonical: {args.benchmark_train_file or args.benchmark_dataset}@"
        f"{args.benchmark_revision}"
    )
    print(f"Corpus: {args.source_file or args.source_dataset}@{args.source_revision}")
    print("Contract: Q+G+D1+D2+D3+D4 -> original CoT+Answer; P=100.")

    p100, canonical_train, canonical_test, source = load_inputs(args, token)
    validate_p100_schema(p100)
    scenario = align_to_canonical_train(p100, canonical_train, canonical_test)
    scenario = clean_quality_rows(scenario, args.min_question_chars)
    validate_p100_rows(scenario)
    config = DOMAIN_CONFIGS[args.domain]
    enforce_expected_remote_counts(
        args, config, canonical_train, canonical_test, scenario
    )
    if args.amount is not None:
        scenario = scenario.select(range(min(args.amount, len(scenario))))
        print(f"Smoke-test amount after all pre-retrieval gates: {len(scenario):,}.")
    if args.validate_quality_only:
        print(
            "Quality-only gate: PASS. Embedding model/index were not loaded; "
            "sealed-test leakage=0; protected P100 rows valid."
        )
        return None

    corpus_contexts = build_unique_corpus(source, args.corpus_amount)
    if len(corpus_contexts) < 5:
        raise ValueError("Corpus phải có ít nhất 5 unique contexts.")
    print(f"Unique corpus contexts: {len(corpus_contexts):,}.")
    contract_hash, contract_payload = build_retrieval_contract(
        args, corpus_contexts
    )
    print(f"Retrieval contract: {contract_hash}; {contract_payload}")

    checkpoint_path = (
        None if args.no_retrieval_checkpoint else args.retrieval_checkpoint
    )
    resumed = load_retrieval_checkpoint(
        checkpoint_path,
        scenario,
        corpus_contexts,
        contract_hash,
        args,
    )
    if len(resumed) == len(scenario):
        print(
            "Retrieval checkpoint đã hoàn chỉnh; bỏ qua BGE-M3, corpus "
            "embeddings và FAISS index."
        )
        extensions = [
            resumed[str(source_row_id)] for source_row_id in scenario["source_row_id"]
        ]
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
        index = load_or_build_faiss_index(
            corpus_embeddings, args, contract_hash
        )
        extensions = retrieve_d3_d4(
            scenario,
            corpus_contexts,
            index,
            model,
            args,
            contract_hash,
            preloaded_results=resumed,
        )
    output = materialize_p100_5docs(
        scenario, extensions, args, contract_hash
    )
    validate_output(output, scenario, args, contract_hash)
    print(output)
    print(
        output.select_columns(
            [
                "source_row_id",
                "question",
                "document_order",
                "gold_position",
                "distractor_3_score",
                "distractor_4_score",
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
            args.output_dataset,
            split="train",
            revision=revision,
            token=token,
        )
        validate_output(uploaded, scenario, args, contract_hash)
        print(
            "Post-push exact-revision reload audit: PASS; "
            f"dataset={args.output_dataset}@{revision}; rows={len(uploaded):,}."
        )
        print("Training gate: pin exact revision trên trước khi tạo/chạy S5 trainer.")
    else:
        print("Dry run only. Add --push-to-hub to upload the dataset.")
    return output


if __name__ == "__main__":
    main()
