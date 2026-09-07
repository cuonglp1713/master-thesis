"""Tạo benchmark Lớp A bằng retrieval thật cho RAFT tiếng Việt.

Artifact output KHÔNG chứa golden context, reference CoT hoặc reference answer.
Nó chỉ chứa câu hỏi, Top-10 documents do BAAI/bge-m3 retrieve và provenance.
R3/R5 lúc inference luôn là prefix của cùng Top-10 ranking này.

Golden/reference vẫn được khóa tại ``strongpear/vi_raft_golden_benchmark_v1``
và chỉ được join bằng ``benchmark_id`` ở bước chấm điểm.

Preflight nguồn dữ liệu, không chạy embedding::

    HF_TOKEN=... uv run --frozen python \
      src/benchmark/build_rag_benchmark.py --validate-only

Build đầy đủ trên GPU, lưu local và push private DatasetDict::

    HF_TOKEN=... CUDA_VISIBLE_DEVICES=0 uv run --frozen python \
      src/benchmark/build_rag_benchmark.py \
      --device cuda --output-dir benchmark_artifacts/rag_benchmark_v2 \
      --push-to-hub
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import tempfile
import unicodedata
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable, Mapping, Sequence

import faiss
import numpy as np
from datasets import (
    Dataset,
    DatasetDict,
    Features,
    Sequence as HFSequence,
    Value,
    get_dataset_split_names,
    load_dataset,
)
from huggingface_hub import HfApi
from sentence_transformers import SentenceTransformer


PROTOCOL_VERSION = "vi_raft_rag_benchmark_v2"
OUTPUT_DATASET_ID = "strongpear/vi_raft_rag_benchmark_v2"
GOLD_DATASET_ID = "strongpear/vi_raft_golden_benchmark_v1"
GOLD_REVISION = "8037679f6333fd7478e6ede0de95eb235b2634b1"
EMBEDDING_MODEL_ID = "BAAI/bge-m3"
EMBEDDING_MODEL_REVISION = "5617a9f61b028005a4858fdac845db406aefb181"
DEFAULT_TOP_K = 10
DEFAULT_BATCH_SIZE = 16
DEFAULT_MAX_SEQ_LENGTH = 2_048
EXPECTED_ROWS = {"calibration": 200, "final": 800}


@dataclass(frozen=True)
class DomainConfig:
    domain: str
    corpus_dataset_id: str
    corpus_revision: str


DOMAIN_CONFIGS = {
    "law": DomainConfig(
        "law",
        "strongpear/law_QA_with_context_95k_samples_benchmark_split_v1",
        "b2455a28d66befa200ab4030440df1515d6e81e1",
    ),
    "medical": DomainConfig(
        "medical",
        "strongpear/medical_QA_with_context_120k_samples_benchmark_split_v1",
        "83aabb4edeab1122730579f5453597ec5bcf0bd8",
    ),
    "wiki": DomainConfig(
        "wiki",
        "strongpear/wiki_QA_with_context_150k_samples_benchmark_split_v1",
        "f360e2fd772baa64cd11415c2317caabdfb41388",
    ),
}


RAG_FEATURES = Features(
    {
        "benchmark_id": Value("string"),
        "domain": Value("string"),
        "benchmark_subset": Value("string"),
        "question": Value("string"),
        "benchmark_version": Value("string"),
        "gold_dataset_id": Value("string"),
        "gold_revision": Value("string"),
        "corpus_dataset_id": Value("string"),
        "corpus_revision": Value("string"),
        "corpus_splits": HFSequence(Value("string")),
        "corpus_document_count": Value("int64"),
        "corpus_fingerprint_sha256": Value("string"),
        "retrieval_model_id": Value("string"),
        "retrieval_model_revision": Value("string"),
        "retrieval_index_type": Value("string"),
        "retrieval_top_k": Value("int64"),
        "retrieved_document_ids": HFSequence(Value("string")),
        "retrieved_contexts": HFSequence(Value("string")),
        "retrieval_scores": HFSequence(Value("float64")),
        "retrieval_ranks": HFSequence(Value("int64")),
        "exact_gold_rank": Value("int64"),
        "exact_gold_hit_at_3": Value("bool"),
        "exact_gold_hit_at_5": Value("bool"),
        "exact_gold_hit_at_10": Value("bool"),
        "context_sufficiency_status_at_3": Value("string"),
        "context_sufficiency_status_at_5": Value("string"),
        "retrieval_result_sha256": Value("string"),
    }
)

FORBIDDEN_OUTPUT_COLUMNS = {
    "golden_context",
    "reference_cot",
    "reference_answer",
    "CoT",
    "answer",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--domains", nargs="+", choices=sorted(DOMAIN_CONFIGS), default=sorted(DOMAIN_CONFIGS)
    )
    parser.add_argument(
        "--subsets", nargs="+", choices=sorted(EXPECTED_ROWS), default=["calibration", "final"]
    )
    parser.add_argument("--gold-dataset-id", default=GOLD_DATASET_ID)
    parser.add_argument("--gold-revision", default=GOLD_REVISION)
    parser.add_argument("--embedding-model-id", default=EMBEDDING_MODEL_ID)
    parser.add_argument("--embedding-model-revision", default=EMBEDDING_MODEL_REVISION)
    parser.add_argument("--retrieval-top-k", type=int, default=DEFAULT_TOP_K)
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument("--max-seq-length", type=int, default=DEFAULT_MAX_SEQ_LENGTH)
    parser.add_argument("--device", default=None, help="cpu, cuda hoặc cuda:0")
    parser.add_argument("--faiss-threads", type=int, default=16)
    parser.add_argument(
        "--cache-dir", default="data_cache/benchmark_rag_v2", help="Cache corpus embeddings theo contract."
    )
    parser.add_argument("--limit", type=int, default=None, help="Smoke N câu/split; không được push.")
    parser.add_argument("--validate-only", action="store_true")
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--output-dataset-id", default=OUTPUT_DATASET_ID)
    parser.add_argument("--push-to-hub", action="store_true")
    parser.add_argument("--public", action="store_true")
    parser.add_argument("--max-shard-size", default="500MB")
    return parser.parse_args()


def sha256_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def stable_json_hash(value: object) -> str:
    return sha256_text(
        json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    )


def normalize_text(value: object) -> str:
    text = unicodedata.normalize("NFC", str(value or "")).casefold()
    return " ".join(text.split()).strip()


def document_id(context: object) -> str:
    normalized = normalize_text(context)
    if not normalized:
        raise ValueError("Không thể tạo document_id cho context rỗng.")
    return sha256_text(normalized)


def validate_runtime_args(args: argparse.Namespace) -> None:
    for name in ("gold_revision", "embedding_model_revision"):
        if not re.fullmatch(r"[0-9a-f]{40}", getattr(args, name) or ""):
            raise ValueError(f"--{name.replace('_', '-')} phải là exact 40-char SHA.")
    if args.retrieval_top_k != DEFAULT_TOP_K:
        raise ValueError("Protocol Lớp A v2 khóa retrieval-top-k=10.")
    if args.batch_size <= 0 or args.max_seq_length <= 0 or args.faiss_threads <= 0:
        raise ValueError("batch-size, max-seq-length và faiss-threads phải > 0.")
    if args.limit is not None and args.limit <= 0:
        raise ValueError("--limit phải > 0.")
    if args.push_to_hub:
        if args.limit is not None or args.validate_only:
            raise ValueError("Không push output smoke/validate-only.")
        if set(args.domains) != set(DOMAIN_CONFIGS) or set(args.subsets) != set(EXPECTED_ROWS):
            raise ValueError("Push v2 chính thức phải build đủ ba domain và calibration/final.")
        if args.gold_dataset_id != GOLD_DATASET_ID or args.gold_revision != GOLD_REVISION:
            raise ValueError("Push chính thức phải dùng đúng golden benchmark đã khóa.")
        if (
            args.embedding_model_id != EMBEDDING_MODEL_ID
            or args.embedding_model_revision != EMBEDDING_MODEL_REVISION
        ):
            raise ValueError("Push chính thức phải dùng exact BAAI/bge-m3 revision đã khóa.")


def build_unique_corpus(rows: Iterable[Mapping]) -> tuple[list[str], list[str]]:
    contexts: list[str] = []
    ids: list[str] = []
    seen: set[str] = set()
    for row in rows:
        context = str(row.get("context") or "").strip()
        if not context:
            continue
        doc_id = document_id(context)
        if doc_id in seen:
            continue
        seen.add(doc_id)
        ids.append(doc_id)
        contexts.append(context)
    return ids, contexts


def extend_unique_corpus(
    rows: Iterable[Mapping],
    document_ids: list[str],
    contexts: list[str],
    seen: set[str],
) -> None:
    """Append từng row để không materialize thêm một Python list toàn corpus."""
    for row in rows:
        context = str(row.get("context") or "").strip()
        if not context:
            continue
        doc_id = document_id(context)
        if doc_id in seen:
            continue
        seen.add(doc_id)
        document_ids.append(doc_id)
        contexts.append(context)


def corpus_fingerprint(document_ids: Sequence[str]) -> str:
    return sha256_text("\n".join(document_ids))


def load_domain_sources(
    config: DomainConfig, subsets: Sequence[str], args: argparse.Namespace, token: str
) -> tuple[dict[str, Dataset], list[str], list[str]]:
    golden: dict[str, Dataset] = {}
    for subset in subsets:
        split = f"{config.domain}_{subset}"
        dataset = load_dataset(
            args.gold_dataset_id,
            split=split,
            revision=args.gold_revision,
            token=token,
        )
        expected = EXPECTED_ROWS[subset]
        if len(dataset) != expected:
            raise ValueError(f"{split}: cần {expected} golden rows, nhận {len(dataset)}.")
        golden[subset] = dataset

    document_ids: list[str] = []
    contexts: list[str] = []
    seen: set[str] = set()
    for split in ("train", "test"):
        source = load_dataset(
            config.corpus_dataset_id,
            split=split,
            revision=config.corpus_revision,
            token=token,
        )
        extend_unique_corpus(
            source.select_columns(["context"]), document_ids, contexts, seen
        )
        del source
    if len(document_ids) < DEFAULT_TOP_K:
        raise ValueError(f"{config.domain}: corpus có ít hơn {DEFAULT_TOP_K} documents.")

    corpus_ids = set(document_ids)
    for subset, dataset in golden.items():
        for index, row in enumerate(dataset):
            if row["domain"] != config.domain or row["benchmark_subset"] != subset:
                raise ValueError(f"{config.domain}_{subset} row {index}: domain/subset sai.")
            if document_id(row["golden_context"]) not in corpus_ids:
                raise ValueError(
                    f"{row['benchmark_id']}: golden context không tồn tại trong retrieval corpus."
                )
    return golden, document_ids, contexts


def embedding_contract_hash(
    config: DomainConfig,
    document_ids: Sequence[str],
    args: argparse.Namespace,
) -> str:
    return stable_json_hash(
        {
            "protocol": PROTOCOL_VERSION,
            "domain": config.domain,
            "corpus_dataset_id": config.corpus_dataset_id,
            "corpus_revision": config.corpus_revision,
            "corpus_fingerprint": corpus_fingerprint(document_ids),
            "embedding_model_id": args.embedding_model_id,
            "embedding_model_revision": args.embedding_model_revision,
            "max_seq_length": args.max_seq_length,
            "normalize_embeddings": True,
        }
    )


def load_or_encode_corpus(
    model: SentenceTransformer,
    contexts: Sequence[str],
    config: DomainConfig,
    document_ids: Sequence[str],
    args: argparse.Namespace,
) -> np.ndarray:
    contract = embedding_contract_hash(config, document_ids, args)
    cache_root = Path(args.cache_dir) / config.domain / contract
    array_path = cache_root / "corpus_embeddings.npy"
    manifest_path = cache_root / "manifest.json"
    if array_path.exists() and manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest.get("contract_hash") != contract:
            raise ValueError("Corpus embedding cache contract mismatch.")
        embeddings = np.load(array_path, mmap_mode="r")
        if embeddings.shape[0] != len(contexts):
            raise ValueError("Corpus embedding cache row count mismatch.")
        print(f"Loaded corpus embedding cache: {array_path}; shape={embeddings.shape}")
        return np.asarray(embeddings, dtype="float32")

    cache_root.mkdir(parents=True, exist_ok=True)
    embeddings = model.encode(
        list(contexts),
        batch_size=args.batch_size,
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=True,
    )
    embeddings = np.asarray(embeddings, dtype="float32")
    temporary = array_path.with_suffix(".tmp.npy")
    np.save(temporary, embeddings)
    temporary.replace(array_path)
    manifest_path.write_text(
        json.dumps(
            {
                "contract_hash": contract,
                "rows": len(contexts),
                "dimensions": int(embeddings.shape[1]),
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"Saved corpus embedding cache: {array_path}")
    return embeddings


def exact_search(
    corpus_embeddings: np.ndarray,
    query_embeddings: np.ndarray,
    top_k: int,
    faiss_threads: int = 1,
):
    faiss.omp_set_num_threads(faiss_threads)
    index = faiss.IndexFlatIP(int(corpus_embeddings.shape[1]))
    index.add(np.asarray(corpus_embeddings, dtype="float32"))
    scores, indices = index.search(np.asarray(query_embeddings, dtype="float32"), top_k)
    return scores, indices


def _ordered_hits(
    indices: Sequence[int], scores: Sequence[float], document_ids: Sequence[str]
) -> list[tuple[int, float]]:
    hits = [(int(index), float(score)) for index, score in zip(indices, scores) if int(index) >= 0]
    return sorted(hits, key=lambda item: (-item[1], document_ids[item[0]]))


def retrieval_result_hash(document_ids: Sequence[str], scores: Sequence[float]) -> str:
    return stable_json_hash(
        {
            "document_ids": list(document_ids),
            "scores_rounded_8dp": [round(float(score), 8) for score in scores],
        }
    )


def materialize_retrieval_rows(
    golden: Dataset,
    config: DomainConfig,
    subset: str,
    corpus_document_ids: Sequence[str],
    corpus_contexts: Sequence[str],
    scores: np.ndarray,
    indices: np.ndarray,
    args: argparse.Namespace,
) -> Dataset:
    fingerprint = corpus_fingerprint(corpus_document_ids)
    rows = []
    for row_index, source in enumerate(golden):
        hits = _ordered_hits(indices[row_index], scores[row_index], corpus_document_ids)
        if len(hits) != args.retrieval_top_k:
            raise ValueError(f"{source['benchmark_id']}: không đủ Top-{args.retrieval_top_k}.")
        retrieved_ids = [corpus_document_ids[index] for index, _ in hits]
        retrieved_contexts = [corpus_contexts[index] for index, _ in hits]
        retrieved_scores = [score for _, score in hits]
        gold_id = document_id(source["golden_context"])
        gold_rank = retrieved_ids.index(gold_id) + 1 if gold_id in retrieved_ids else None
        rows.append(
            {
                "benchmark_id": source["benchmark_id"],
                "domain": config.domain,
                "benchmark_subset": subset,
                "question": source["question"],
                "benchmark_version": PROTOCOL_VERSION,
                "gold_dataset_id": args.gold_dataset_id,
                "gold_revision": args.gold_revision,
                "corpus_dataset_id": config.corpus_dataset_id,
                "corpus_revision": config.corpus_revision,
                "corpus_splits": ["train", "test"],
                "corpus_document_count": len(corpus_document_ids),
                "corpus_fingerprint_sha256": fingerprint,
                "retrieval_model_id": args.embedding_model_id,
                "retrieval_model_revision": args.embedding_model_revision,
                "retrieval_index_type": "IndexFlatIP",
                "retrieval_top_k": args.retrieval_top_k,
                "retrieved_document_ids": retrieved_ids,
                "retrieved_contexts": retrieved_contexts,
                "retrieval_scores": retrieved_scores,
                "retrieval_ranks": list(range(1, args.retrieval_top_k + 1)),
                "exact_gold_rank": gold_rank,
                "exact_gold_hit_at_3": gold_rank is not None and gold_rank <= 3,
                "exact_gold_hit_at_5": gold_rank is not None and gold_rank <= 5,
                "exact_gold_hit_at_10": gold_rank is not None,
                "context_sufficiency_status_at_3": (
                    "exact_gold_present" if gold_rank is not None and gold_rank <= 3 else "unknown"
                ),
                "context_sufficiency_status_at_5": (
                    "exact_gold_present" if gold_rank is not None and gold_rank <= 5 else "unknown"
                ),
                "retrieval_result_sha256": retrieval_result_hash(
                    retrieved_ids, retrieved_scores
                ),
            }
        )
    return Dataset.from_list(rows, features=RAG_FEATURES)


def validate_rag_split(
    dataset: Dataset,
    golden: Dataset,
    config: DomainConfig,
    subset: str,
    args: argparse.Namespace,
) -> dict:
    actual = set(dataset.column_names)
    expected = set(RAG_FEATURES)
    if actual != expected:
        raise AssertionError(
            f"RAG schema sai: missing={sorted(expected-actual)}, unexpected={sorted(actual-expected)}"
        )
    leaked = sorted(actual & FORBIDDEN_OUTPUT_COLUMNS)
    if leaked:
        raise AssertionError("RAG benchmark làm lộ reference fields: " + ", ".join(leaked))
    if len(dataset) != len(golden):
        raise AssertionError("RAG/golden row count không khớp.")
    if dataset["benchmark_id"] != golden["benchmark_id"]:
        raise AssertionError("RAG benchmark làm đổi membership/order golden.")

    seen = set()
    hit1 = hit3 = hit5 = hit10 = 0
    reciprocal_rank_sum = 0.0
    ndcg_sum = 0.0
    for index, row in enumerate(dataset):
        label = f"{config.domain}_{subset} row {index}"
        source = golden[index]
        if row["domain"] != config.domain or row["benchmark_subset"] != subset:
            raise AssertionError(f"{label}: domain/subset sai.")
        if row["benchmark_version"] != PROTOCOL_VERSION:
            raise AssertionError(f"{label}: benchmark_version sai.")
        if row["gold_dataset_id"] != args.gold_dataset_id or row["gold_revision"] != args.gold_revision:
            raise AssertionError(f"{label}: golden provenance sai.")
        if (
            row["corpus_dataset_id"] != config.corpus_dataset_id
            or row["corpus_revision"] != config.corpus_revision
        ):
            raise AssertionError(f"{label}: corpus provenance sai.")
        if (
            row["retrieval_model_id"] != args.embedding_model_id
            or row["retrieval_model_revision"] != args.embedding_model_revision
            or row["retrieval_top_k"] != args.retrieval_top_k
        ):
            raise AssertionError(f"{label}: retrieval provenance sai.")
        if row["benchmark_id"] in seen:
            raise AssertionError(f"{label}: benchmark_id trùng.")
        seen.add(row["benchmark_id"])
        lists = [
            row["retrieved_document_ids"],
            row["retrieved_contexts"],
            row["retrieval_scores"],
            row["retrieval_ranks"],
        ]
        if any(len(values) != args.retrieval_top_k for values in lists):
            raise AssertionError(f"{label}: Top-k list length sai.")
        if len(set(row["retrieved_document_ids"])) != args.retrieval_top_k:
            raise AssertionError(f"{label}: retrieved document bị trùng.")
        if any(not str(value).strip() for value in row["retrieved_contexts"]):
            raise AssertionError(f"{label}: retrieved context rỗng.")
        for document_hash, context in zip(
            row["retrieved_document_ids"], row["retrieved_contexts"]
        ):
            if document_hash != document_id(context):
                raise AssertionError(f"{label}: document ID/text hash không khớp.")
        if row["retrieval_ranks"] != list(range(1, args.retrieval_top_k + 1)):
            raise AssertionError(f"{label}: retrieval ranks sai.")
        if any(not math.isfinite(float(score)) for score in row["retrieval_scores"]):
            raise AssertionError(f"{label}: retrieval score không hữu hạn.")
        if any(
            left + 1e-7 < right
            for left, right in zip(row["retrieval_scores"], row["retrieval_scores"][1:])
        ):
            raise AssertionError(f"{label}: scores không giảm dần.")
        expected_hash = retrieval_result_hash(
            row["retrieved_document_ids"], row["retrieval_scores"]
        )
        if row["retrieval_result_sha256"] != expected_hash:
            raise AssertionError(f"{label}: retrieval result hash sai.")
        gold_id = document_id(source["golden_context"])
        expected_rank = (
            row["retrieved_document_ids"].index(gold_id) + 1
            if gold_id in row["retrieved_document_ids"]
            else None
        )
        rank = row["exact_gold_rank"]
        if rank != expected_rank:
            raise AssertionError(f"{label}: exact_gold_rank không khớp reference G.")
        if rank is not None and not 1 <= int(rank) <= args.retrieval_top_k:
            raise AssertionError(f"{label}: exact_gold_rank sai.")
        expected3 = rank is not None and rank <= 3
        expected5 = rank is not None and rank <= 5
        expected10 = rank is not None
        if (
            row["exact_gold_hit_at_3"] != expected3
            or row["exact_gold_hit_at_5"] != expected5
            or row["exact_gold_hit_at_10"] != expected10
        ):
            raise AssertionError(f"{label}: exact-gold hit flags sai.")
        expected_status3 = "exact_gold_present" if expected3 else "unknown"
        expected_status5 = "exact_gold_present" if expected5 else "unknown"
        if (
            row["context_sufficiency_status_at_3"] != expected_status3
            or row["context_sufficiency_status_at_5"] != expected_status5
        ):
            raise AssertionError(f"{label}: context sufficiency status sai.")
        hit1 += int(rank == 1)
        hit3 += int(expected3)
        hit5 += int(expected5)
        hit10 += int(expected10)
        if rank is not None:
            reciprocal_rank_sum += 1.0 / int(rank)
            # Với một exact golden document/câu hỏi, IDCG@10 = 1.
            ndcg_sum += 1.0 / math.log2(int(rank) + 1)
    rows = len(dataset)
    return {
        "rows": rows,
        "exact_gold_hit_at_1": hit1 / rows if rows else 0.0,
        "exact_gold_hit_at_3": hit3 / rows if rows else 0.0,
        "exact_gold_hit_at_5": hit5 / rows if rows else 0.0,
        "exact_gold_hit_at_10": hit10 / rows if rows else 0.0,
        "exact_gold_mrr_at_10": reciprocal_rank_sum / rows if rows else 0.0,
        "exact_gold_ndcg_at_10": ndcg_sum / rows if rows else 0.0,
        "membership_sha256": sha256_text("\n".join(dataset["benchmark_id"])),
    }


def build_domain(
    config: DomainConfig,
    args: argparse.Namespace,
    token: str,
    model: SentenceTransformer | None = None,
) -> tuple[dict[str, Dataset], dict[str, dict]]:
    golden, document_ids, contexts = load_domain_sources(config, args.subsets, args, token)
    print(
        f"{config.domain.upper()}: corpus={len(contexts):,} unique docs; "
        + ", ".join(f"{name}={len(data):,}" for name, data in golden.items())
    )
    if args.validate_only:
        return {}, {
            f"{config.domain}_source_preflight": {
                "corpus_documents": len(contexts),
                "corpus_fingerprint_sha256": corpus_fingerprint(document_ids),
                "gold_rows": {name: len(data) for name, data in golden.items()},
            }
        }

    if model is None:
        raise ValueError("Thiếu embedding model cho retrieval build.")
    corpus_embeddings = load_or_encode_corpus(
        model, contexts, config, document_ids, args
    )
    outputs: dict[str, Dataset] = {}
    audits: dict[str, dict] = {}
    for subset, source in golden.items():
        selected = source
        if args.limit is not None:
            selected = source.select(range(min(args.limit, len(source))))
        query_embeddings = model.encode(
            list(selected["question"]),
            batch_size=args.batch_size,
            show_progress_bar=True,
            convert_to_numpy=True,
            normalize_embeddings=True,
        )
        scores, indices = exact_search(
            corpus_embeddings,
            np.asarray(query_embeddings, dtype="float32"),
            args.retrieval_top_k,
            args.faiss_threads,
        )
        output = materialize_retrieval_rows(
            selected,
            config,
            subset,
            document_ids,
            contexts,
            scores,
            indices,
            args,
        )
        audit = validate_rag_split(output, selected, config, subset, args)
        outputs[f"{config.domain}_{subset}"] = output
        audits[f"{config.domain}_{subset}"] = audit
        print(f"{config.domain}_{subset} retrieval audit: PASS; {audit}")
    return outputs, audits


def save_and_push(
    benchmark: DatasetDict, manifest: Mapping, args: argparse.Namespace, token: str
) -> None:
    if args.output_dir:
        destination = Path(args.output_dir)
        if destination.exists():
            raise FileExistsError(f"Output local đã tồn tại: {destination}")
        destination.parent.mkdir(parents=True, exist_ok=True)
        benchmark.save_to_disk(destination / "dataset")
        (destination / "rag_benchmark_manifest.json").write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        print(f"Saved RAG benchmark: {destination}")
    if not args.push_to_hub:
        return
    api = HfApi(token=token)
    if api.repo_exists(repo_id=args.output_dataset_id, repo_type="dataset"):
        raise FileExistsError(
            f"Hub dataset đã tồn tại: {args.output_dataset_id}. Protocol v2 từ chối ghi đè."
        )
    benchmark.push_to_hub(
        args.output_dataset_id,
        private=not args.public,
        token=token,
        max_shard_size=args.max_shard_size,
        commit_message=f"Create immutable {PROTOCOL_VERSION}",
    )
    with tempfile.TemporaryDirectory(prefix="rag-benchmark-manifest-") as temp_dir:
        path = Path(temp_dir) / "rag_benchmark_manifest.json"
        path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
        api.upload_file(
            path_or_fileobj=path,
            path_in_repo=path.name,
            repo_id=args.output_dataset_id,
            repo_type="dataset",
            commit_message="Add Layer-A retrieval manifest",
        )
    revision = api.dataset_info(args.output_dataset_id).sha
    expected_splits = set(benchmark)
    actual_splits = set(
        get_dataset_split_names(
            args.output_dataset_id, revision=revision, token=token
        )
    )
    if actual_splits != expected_splits:
        raise AssertionError(
            f"Post-push split mismatch: expected={sorted(expected_splits)}, "
            f"actual={sorted(actual_splits)}"
        )
    for split, local in benchmark.items():
        remote = load_dataset(
            args.output_dataset_id,
            split=split,
            revision=revision,
            token=token,
        )
        if set(remote.column_names) != set(RAG_FEATURES):
            raise AssertionError(f"Post-push {split}: schema mismatch.")
        if remote["benchmark_id"] != local["benchmark_id"]:
            raise AssertionError(f"Post-push {split}: membership/order mismatch.")
        if remote["retrieval_result_sha256"] != local["retrieval_result_sha256"]:
            raise AssertionError(f"Post-push {split}: retrieval hash mismatch.")
    print(
        f"Post-push exact-revision reload audit: PASS; "
        f"{args.output_dataset_id}@{revision}; splits={sorted(expected_splits)}"
    )


def main() -> None:
    args = parse_args()
    validate_runtime_args(args)
    token = os.getenv("HF_TOKEN")
    if not token:
        raise EnvironmentError("Thiếu HF_TOKEN để đọc private benchmark datasets.")
    outputs: dict[str, Dataset] = {}
    audits: dict[str, dict] = {}
    model = None
    if not args.validate_only:
        model = SentenceTransformer(
            args.embedding_model_id,
            revision=args.embedding_model_revision,
            device=args.device,
        )
        model.max_seq_length = args.max_seq_length
    for domain in args.domains:
        domain_outputs, domain_audits = build_domain(
            DOMAIN_CONFIGS[domain], args, token, model
        )
        outputs.update(domain_outputs)
        audits.update(domain_audits)
    if args.validate_only:
        print(f"Layer-A source preflight: PASS; {json.dumps(audits, ensure_ascii=False)}")
        return
    benchmark = DatasetDict(outputs)
    manifest = {
        "protocol_version": PROTOCOL_VERSION,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "output_dataset_id": args.output_dataset_id,
        "gold_source": {"dataset_id": args.gold_dataset_id, "revision": args.gold_revision},
        "retriever": {
            "model_id": args.embedding_model_id,
            "revision": args.embedding_model_revision,
            "index": "FAISS IndexFlatIP",
            "faiss_version": faiss.__version__,
            "faiss_threads": args.faiss_threads,
            "similarity": "cosine via normalized inner product",
            "top_k": args.retrieval_top_k,
            "max_seq_length": args.max_seq_length,
        },
        "view_contract": {
            "R3": "first 3 documents of the frozen Top-10 ranking",
            "R5": "first 5 documents of the frozen Top-10 ranking",
            "gold_forced_into_retrieval": False,
            "reference_fields_in_output": False,
            "same_context_per_benchmark_id_for_every_model": True,
        },
        "domain_corpora": {
            domain: {
                "dataset_id": DOMAIN_CONFIGS[domain].corpus_dataset_id,
                "revision": DOMAIN_CONFIGS[domain].corpus_revision,
                "splits": ["train", "test"],
            }
            for domain in args.domains
        },
        "audits": audits,
    }
    save_and_push(benchmark, manifest, args, token)


if __name__ == "__main__":
    main()
