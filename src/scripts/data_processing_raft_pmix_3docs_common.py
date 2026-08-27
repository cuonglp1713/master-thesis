"""Common builder cho dữ liệu RAFT PMIX với đúng ba document slots.

Với tỷ lệ P truyền vào, mỗi sample luôn có đúng ba tài liệu:

    P%:       Q + G  + D1 + D2 -> original CoT + original Answer
    (100-P)%: Q + D1 + D2 + D3 -> original CoT + original Answer

Nhánh 20% cố ý vẫn dùng đáp án thật như công thức RAFT gốc. Script không chèn
câu từ chối và không báo cho model biết sample nào đã bị bỏ golden context.

Module này chứa implementation dùng chung cho các wrapper P80/P60/P40. G/D1/D2
được tái sử dụng từ feature store P=100; chỉ D3 được mine thêm bằng BAAI/bge-m3.
"""

import argparse
import hashlib
import json
import os
import re
from dataclasses import dataclass
from pathlib import Path

import faiss
import numpy as np
from datasets import Dataset, load_dataset
from sentence_transformers import SentenceTransformer


EMBEDDING_MODEL = "BAAI/bge-m3"
GOLD_PERCENT = 80
MIX_SEED = 17
SCENARIO = "RAFT_PMIX_P80_3DOCS_CoT_A"
MIN_QUESTION_CHARS = 10
INVALID_TARGET_VALUES = {
    "",
    "null",
    "none",
    "nan",
    "-",
    "n/a",
    "na",
    "ngữ cảnh không giá trị",
}


@dataclass(frozen=True)
class DomainConfig:
    source_dataset: str
    source_revision: str
    scenario_dataset: str
    scenario_revision: str
    benchmark_dataset: str
    benchmark_revision: str
    output_dataset: str


DOMAIN_CONFIGS = {
    "law": DomainConfig(
        source_dataset="strongpear/law_QA_with_context_95k_samples",
        source_revision="0e1b8a1b515e5369a0584c8e8b546bc911827f03",
        scenario_dataset="strongpear/law_q_g_d1_d2_cot_a_bge_m3",
        scenario_revision="d9705d3141c5305703ac86dfb00eeae00ae17ad5",
        benchmark_dataset=(
            "strongpear/law_QA_with_context_95k_samples_benchmark_split_v1"
        ),
        benchmark_revision="b2455a28d66befa200ab4030440df1515d6e81e1",
        output_dataset="strongpear/law_raft_pmix_p80_3docs_cot_a_bge_m3",
    ),
    "medical": DomainConfig(
        source_dataset="strongpear/medical_QA_with_context_120k_samples",
        source_revision="a7194d0c7d4d559332fc204562bd1456ed0dd9f5",
        scenario_dataset="strongpear/medical_q_g_d1_d2_cot_a_bge_m3",
        scenario_revision="26e7815c141cccb56ae3a503097c583a460f8f35",
        benchmark_dataset=(
            "strongpear/medical_QA_with_context_120k_samples_benchmark_split_v1"
        ),
        benchmark_revision="83aabb4edeab1122730579f5453597ec5bcf0bd8",
        output_dataset="strongpear/medical_raft_pmix_p80_3docs_cot_a_bge_m3",
    ),
    "wiki": DomainConfig(
        source_dataset="strongpear/wiki_QA_with_context_150k_samples",
        source_revision="3e4b3be1362920c444ad05c6bb6a122d1e1c98bf",
        scenario_dataset="strongpear/wiki_q_g_d1_d2_cot_a_bge_m3",
        scenario_revision="9cbea8bb61345603e43aa7dc0795900abf6388e7",
        benchmark_dataset=(
            "strongpear/wiki_QA_with_context_150k_samples_benchmark_split_v1"
        ),
        benchmark_revision="f360e2fd772baa64cd11415c2317caabdfb41388",
        output_dataset="strongpear/wiki_raft_pmix_p80_3docs_cot_a_bge_m3",
    ),
}


REQUIRED_SCENARIO_COLUMNS = {
    "source_row_id",
    "question",
    "golden_context",
    "distractor_1",
    "distractor_2",
    "CoT",
    "answer",
}


def build_scenario_name(gold_percent):
    return f"RAFT_PMIX_P{int(gold_percent)}_3DOCS_CoT_A"


def build_output_dataset(domain, gold_percent):
    return (
        f"strongpear/{domain}_raft_pmix_p{int(gold_percent)}_"
        "3docs_cot_a_bge_m3"
    )


def parse_args(argv=None, default_gold_percent=GOLD_PERCENT):
    parser = argparse.ArgumentParser(
        description=(
            f"Tạo RAFT PMIX P{default_gold_percent} với 3 document slots: "
            f"{default_gold_percent}% G+D1+D2, "
            f"{100 - default_gold_percent}% D1+D2+D3, "
            "cùng original CoT+Answer."
        )
    )
    parser.add_argument("--domain", choices=sorted(DOMAIN_CONFIGS), default="law")
    parser.add_argument("--source-dataset", default=None)
    parser.add_argument("--source-revision", default=None)
    parser.add_argument("--source-split", default="train")
    parser.add_argument("--scenario-dataset", default=None)
    parser.add_argument("--scenario-revision", default=None)
    parser.add_argument("--scenario-split", default="train")
    parser.add_argument("--benchmark-dataset", default=None)
    parser.add_argument("--benchmark-revision", default=None)
    parser.add_argument("--benchmark-train-split", default="train")
    parser.add_argument("--benchmark-test-split", default="test")
    parser.add_argument("--output-dataset", default=None)
    parser.add_argument("--embedding-model", default=EMBEDDING_MODEL)
    parser.add_argument(
        "--gold-percent",
        type=int,
        default=default_gold_percent,
        help="Tỷ lệ sample giữ golden document.",
    )
    parser.add_argument("--mix-seed", type=int, default=MIX_SEED)
    parser.add_argument(
        "--amount",
        type=int,
        default=None,
        help="Chỉ xử lý N row canonical-train đầu tiên để smoke test.",
    )
    parser.add_argument(
        "--corpus-amount",
        type=int,
        default=None,
        help="Chỉ dùng N source context đầu làm corpus; chỉ dành cho smoke test.",
    )
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument(
        "--query-batch-size",
        type=int,
        default=512,
        help="Số question encode/search mỗi lượt để không giữ toàn bộ query embeddings trong RAM.",
    )
    parser.add_argument("--max-seq-length", type=int, default=2048)
    parser.add_argument(
        "--min-question-chars",
        type=int,
        default=MIN_QUESTION_CHARS,
        help="Giống quality rule của training stage P=100; mặc định 10.",
    )
    parser.add_argument(
        "--device",
        default=None,
        help="Ví dụ cpu, cuda hoặc cuda:0. Bỏ trống để SentenceTransformer tự chọn.",
    )
    parser.add_argument(
        "--index-type",
        choices=["flat", "hnsw"],
        default="hnsw",
    )
    parser.add_argument(
        "--corpus-cache-dir",
        default="data_cache/raft_pmix",
        help="Cache corpus embeddings để rerun không phải encode lại toàn corpus.",
    )
    parser.add_argument(
        "--no-corpus-cache",
        action="store_true",
        help="Không đọc/ghi corpus embedding cache.",
    )
    parser.add_argument("--output-parquet", default=None)
    parser.add_argument(
        "--validate-quality-only",
        action="store_true",
        help="Dừng sau canonical alignment + quality cleaning, không load BGE-M3.",
    )
    parser.add_argument("--push-to-hub", action="store_true")
    parser.add_argument(
        "--public",
        action="store_true",
        help="Output Hub mặc định private.",
    )

    # Local fixtures giúp test đúng pipeline mà không ghi Hub.
    parser.add_argument("--source-file", default=None)
    parser.add_argument("--scenario-file", default=None)
    parser.add_argument("--benchmark-train-file", default=None)
    parser.add_argument("--benchmark-test-file", default=None)
    return parser.parse_args(argv)


def finalize_args(args):
    config = DOMAIN_CONFIGS[args.domain]
    args.source_dataset = args.source_dataset or config.source_dataset
    args.source_revision = args.source_revision or config.source_revision
    args.scenario_dataset = args.scenario_dataset or config.scenario_dataset
    args.scenario_revision = args.scenario_revision or config.scenario_revision
    args.benchmark_dataset = args.benchmark_dataset or config.benchmark_dataset
    args.benchmark_revision = args.benchmark_revision or config.benchmark_revision
    args.output_dataset = args.output_dataset or build_output_dataset(
        args.domain, args.gold_percent
    )
    args.scenario_name = build_scenario_name(args.gold_percent)

    if not 0 < args.gold_percent < 100:
        raise ValueError("--gold-percent phải nằm trong khoảng 1..99.")
    for name in (
        "top_k",
        "batch_size",
        "query_batch_size",
        "max_seq_length",
        "min_question_chars",
    ):
        if getattr(args, name) <= 0:
            raise ValueError(f"--{name.replace('_', '-')} phải lớn hơn 0.")
    if args.top_k < 4:
        raise ValueError("--top-k phải >= 4 để tìm G cùng ba distractors.")
    if args.amount is not None and args.amount <= 0:
        raise ValueError("--amount phải lớn hơn 0.")
    if args.corpus_amount is not None and args.corpus_amount <= 0:
        raise ValueError("--corpus-amount phải lớn hơn 0.")
    return args


def normalize_text(text):
    return re.sub(r"\s+", " ", str(text)).strip().casefold()


def normalize_quality_value(value):
    """Giống chính xác normalizer của training_raft_common.py."""
    return " ".join(str(value or "").split()).strip().casefold().rstrip(".")


def qa_fingerprint(question, context):
    payload = f"{normalize_text(question)}\n{normalize_text(context)}"
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def stable_priority(source_row_id, seed):
    payload = f"{seed}:{source_row_id}".encode("utf-8")
    return hashlib.sha256(payload).digest()


def load_parquet(path):
    return load_dataset("parquet", data_files=str(path), split="train")


def load_inputs(args, token):
    if args.scenario_file:
        scenario = load_parquet(args.scenario_file)
    else:
        scenario = load_dataset(
            args.scenario_dataset,
            split=args.scenario_split,
            revision=args.scenario_revision,
            token=token,
        )

    if args.benchmark_train_file:
        canonical_train = load_parquet(args.benchmark_train_file)
    else:
        canonical_train = load_dataset(
            args.benchmark_dataset,
            split=args.benchmark_train_split,
            revision=args.benchmark_revision,
            token=token,
        )

    if args.benchmark_test_file:
        canonical_test = load_parquet(args.benchmark_test_file)
    elif args.benchmark_train_file:
        canonical_test = None
    else:
        canonical_test = load_dataset(
            args.benchmark_dataset,
            split=args.benchmark_test_split,
            revision=args.benchmark_revision,
            token=token,
        )

    if args.source_file:
        source = load_parquet(args.source_file)
    else:
        source = load_dataset(
            args.source_dataset,
            split=args.source_split,
            revision=args.source_revision,
            token=token,
        )
    return scenario, canonical_train, canonical_test, source


def validate_scenario_schema(dataset):
    missing = REQUIRED_SCENARIO_COLUMNS.difference(dataset.column_names)
    if missing:
        raise ValueError(f"Scenario dataset thiếu columns: {sorted(missing)}")


def canonical_identity_index(dataset):
    index = {}
    for row in dataset:
        source_row_id = str(row["source_row_id"])
        fingerprint = qa_fingerprint(row["question"], row["context"])
        previous = index.get(source_row_id)
        if previous is not None and previous != fingerprint:
            raise ValueError(
                f"Canonical split có source_row_id={source_row_id} trỏ tới nhiều Q+G."
            )
        index[source_row_id] = fingerprint
    return index


def align_to_canonical_train(scenario, canonical_train, canonical_test, amount=None):
    train_index = canonical_identity_index(canonical_train)
    test_fingerprints = (
        set(canonical_identity_index(canonical_test).values())
        if canonical_test is not None
        else set()
    )

    selected_indices = []
    seen_ids = set()
    identity_mismatches = 0
    duplicate_source_ids = 0

    for position, row in enumerate(scenario):
        source_row_id = str(row["source_row_id"])
        expected = train_index.get(source_row_id)
        if expected is None:
            continue

        actual = qa_fingerprint(row["question"], row["golden_context"])
        if actual != expected:
            identity_mismatches += 1
            continue
        if actual in test_fingerprints:
            raise ValueError("Leakage: scenario canonical-train row trùng Q+G với sealed test.")
        if source_row_id in seen_ids:
            duplicate_source_ids += 1
            continue

        seen_ids.add(source_row_id)
        selected_indices.append(position)
        if amount is not None and len(selected_indices) >= amount:
            break

    if identity_mismatches:
        raise ValueError(
            f"Có {identity_mismatches:,} scenario rows trùng source_row_id nhưng sai Q+G."
        )
    if duplicate_source_ids:
        print(f"Dropped duplicate source_row_id rows: {duplicate_source_ids:,}")
    if not selected_indices:
        raise ValueError("Không có scenario row nào align với canonical train.")

    aligned = scenario.select(selected_indices)
    print(
        f"Canonical alignment: {len(scenario):,} scenario rows -> "
        f"{len(aligned):,} training rows."
    )
    return aligned


def clean_quality_rows(scenario, min_question_chars=MIN_QUESTION_CHARS):
    """Loại record lỗi trước retrieval, dùng cùng rule với training P=100."""
    required_text_columns = [
        "question",
        "golden_context",
        "distractor_1",
        "distractor_2",
        "CoT",
        "answer",
    ]
    valid_indices = []
    empty_required = 0
    placeholder_target = 0
    short_question = 0

    for position, row in enumerate(scenario):
        has_empty = any(
            row.get(column) is None or not str(row[column]).strip()
            for column in required_text_columns
        )
        has_placeholder = (
            normalize_quality_value(row.get("CoT")) in INVALID_TARGET_VALUES
            or normalize_quality_value(row.get("answer")) in INVALID_TARGET_VALUES
        )
        has_short_question = len(str(row.get("question") or "").strip()) < min_question_chars

        empty_required += int(has_empty)
        placeholder_target += int(has_placeholder)
        short_question += int(has_short_question)
        if not (has_empty or has_placeholder or has_short_question):
            valid_indices.append(position)

    cleaned = scenario.select(valid_indices)
    print(
        "Quality cleaning before D3 retrieval: "
        f"{len(scenario):,} -> {len(cleaned):,}; "
        f"empty_required={empty_required:,}, "
        f"placeholder_target={placeholder_target:,}, "
        f"short_question={short_question:,}."
    )
    if not len(cleaned):
        raise ValueError("Không còn record hợp lệ sau quality cleaning.")
    return cleaned


def build_unique_corpus(source, corpus_amount=None):
    contexts = []
    seen = set()
    limit = len(source) if corpus_amount is None else min(corpus_amount, len(source))

    for position in range(limit):
        row = source[position]
        context = str(row.get("context", "")).strip()
        normalized = normalize_text(context)
        if normalized and normalized not in seen:
            seen.add(normalized)
            contexts.append(context)
    if len(contexts) < 4:
        raise ValueError("Corpus phải có ít nhất 4 unique contexts.")
    return contexts


def encode_texts(model, texts, batch_size, show_progress_bar):
    embeddings = model.encode(
        texts,
        batch_size=batch_size,
        show_progress_bar=show_progress_bar,
        convert_to_numpy=True,
        normalize_embeddings=True,
    )
    return np.asarray(embeddings, dtype="float32")


def corpus_fingerprint(contexts):
    digest = hashlib.sha256()
    for context in contexts:
        digest.update(normalize_text(context).encode("utf-8"))
        digest.update(b"\0")
    return digest.hexdigest()


def corpus_cache_paths(args):
    model_slug = re.sub(r"[^a-zA-Z0-9._-]+", "_", args.embedding_model)
    scope = "full" if args.corpus_amount is None else f"n{args.corpus_amount}"
    revision = (args.source_revision or "local")[:12]
    stem = (
        f"{args.domain}_{revision}_{model_slug}_"
        f"maxseq{args.max_seq_length}_{scope}"
    )
    cache_dir = Path(args.corpus_cache_dir)
    return cache_dir / f"{stem}.npy", cache_dir / f"{stem}.json"


def load_or_encode_corpus_embeddings(model, corpus_contexts, args):
    expected_metadata = {
        "domain": args.domain,
        "source": args.source_file or args.source_dataset,
        "source_revision": None if args.source_file else args.source_revision,
        "embedding_model": args.embedding_model,
        "max_seq_length": args.max_seq_length,
        "corpus_amount": args.corpus_amount,
        "num_contexts": len(corpus_contexts),
        "corpus_fingerprint": corpus_fingerprint(corpus_contexts),
    }
    embeddings_path, metadata_path = corpus_cache_paths(args)

    if not args.no_corpus_cache and embeddings_path.exists() and metadata_path.exists():
        cached_metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        if all(cached_metadata.get(key) == value for key, value in expected_metadata.items()):
            embeddings = np.load(embeddings_path)
            if embeddings.shape[0] == len(corpus_contexts):
                print(f"Loaded corpus embeddings cache: {embeddings_path}")
                return np.asarray(embeddings, dtype="float32")
        print("Corpus cache metadata không khớp; encode và ghi cache mới.")

    print(f"Embedding {len(corpus_contexts):,} unique corpus contexts...")
    embeddings = encode_texts(
        model,
        corpus_contexts,
        args.batch_size,
        show_progress_bar=True,
    )
    if not args.no_corpus_cache:
        embeddings_path.parent.mkdir(parents=True, exist_ok=True)
        np.save(embeddings_path, embeddings)
        metadata = {
            **expected_metadata,
            "shape": list(embeddings.shape),
            "dtype": str(embeddings.dtype),
        }
        metadata_path.write_text(
            json.dumps(metadata, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        print(f"Saved corpus embeddings cache: {embeddings_path}")
    return embeddings


def build_faiss_index(corpus_embeddings, index_type):
    dimension = corpus_embeddings.shape[1]
    if index_type == "flat":
        index = faiss.IndexFlatIP(dimension)
    else:
        index = faiss.IndexHNSWFlat(dimension, 32, faiss.METRIC_INNER_PRODUCT)
        index.hnsw.efConstruction = 200
        index.hnsw.efSearch = 128
    index.add(corpus_embeddings)
    return index


def contains_answer(candidate, answer):
    normalized_answer = normalize_text(answer)
    normalized_candidate = normalize_text(candidate)
    return len(normalized_answer) >= 12 and normalized_answer in normalized_candidate


def choose_d3(row, corpus_contexts, indices, scores):
    excluded = {
        normalize_text(row["golden_context"]),
        normalize_text(row["distractor_1"]),
        normalize_text(row["distractor_2"]),
    }

    for rank, (corpus_index, score) in enumerate(zip(indices, scores), start=1):
        if int(corpus_index) < 0:
            continue
        candidate = corpus_contexts[int(corpus_index)]
        normalized = normalize_text(candidate)
        if not normalized or normalized in excluded:
            continue
        if contains_answer(candidate, row["answer"]):
            continue
        return {
            "text": candidate,
            "score": float(score),
            "corpus_index": int(corpus_index),
            "retrieval_rank": rank,
        }
    return None


def retrieve_no_gold_d3(scenario, corpus_contexts, index, model, args):
    """Mine D3 theo hash priority và dừng ngay khi đủ no-gold rows."""
    no_gold_count = round(len(scenario) * (100 - args.gold_percent) / 100)
    candidate_positions = sorted(
        range(len(scenario)),
        key=lambda position: stable_priority(
            scenario[position]["source_row_id"], args.mix_seed
        ),
    )
    results = [None] * len(scenario)
    no_gold_positions = set()

    for start in range(0, len(candidate_positions), args.query_batch_size):
        positions = candidate_positions[start : start + args.query_batch_size]
        questions = [scenario[position]["question"] for position in positions]
        question_embeddings = encode_texts(
            model,
            questions,
            args.batch_size,
            show_progress_bar=False,
        )
        scores, indices = index.search(question_embeddings, args.top_k)

        for offset, position in enumerate(positions):
            result = choose_d3(
                scenario[position],
                corpus_contexts,
                indices[offset],
                scores[offset],
            )
            if result is not None:
                results[position] = result
                no_gold_positions.add(position)
                if len(no_gold_positions) == no_gold_count:
                    break

        checked = min(start + len(positions), len(candidate_positions))
        print(
            f"D3 candidate progress: checked={checked:,}/{len(scenario):,}; "
            f"selected_no_gold={len(no_gold_positions):,}/{no_gold_count:,}"
        )
        if len(no_gold_positions) == no_gold_count:
            break

    if len(no_gold_positions) != no_gold_count:
        raise ValueError(
            f"Cần {no_gold_count:,} no-gold rows nhưng chỉ tìm được "
            f"{len(no_gold_positions):,} D3 hợp lệ trong top-{args.top_k}."
        )
    return results, no_gold_positions


def select_no_gold_positions(scenario, d3_results, gold_percent, seed):
    no_gold_count = round(len(scenario) * (100 - gold_percent) / 100)
    eligible = [position for position, result in enumerate(d3_results) if result]
    if len(eligible) < no_gold_count:
        raise ValueError(
            f"Cần {no_gold_count:,} no-gold rows nhưng chỉ {len(eligible):,} rows có D3 hợp lệ."
        )

    eligible.sort(
        key=lambda position: stable_priority(scenario[position]["source_row_id"], seed)
    )
    return set(eligible[:no_gold_count])


def combine_documents(documents):
    return "\n\n".join(
        f"[Tài liệu {position}]\n{document}"
        for position, document in enumerate(documents, start=1)
    )


def materialize_pmix(scenario, d3_results, no_gold_positions, args):
    output_rows = []
    for position, row in enumerate(scenario):
        has_gold = position not in no_gold_positions
        d3 = d3_results[position] if not has_gold else None

        if has_gold:
            documents = [
                row["golden_context"],
                row["distractor_1"],
                row["distractor_2"],
            ]
            document_order = "G,D1,D2"
        else:
            if d3 is None:
                raise AssertionError("No-gold row không có D3.")
            documents = [row["distractor_1"], row["distractor_2"], d3["text"]]
            document_order = "D1,D2,D3"

        output_rows.append(
            {
                "source_row_id": row["source_row_id"],
                "question": row["question"],
                "golden_context": row["golden_context"],
                "distractor_1": row["distractor_1"],
                "distractor_2": row["distractor_2"],
                "distractor_3": d3["text"] if d3 else None,
                "context": combine_documents(documents),
                # RAFT no-gold vẫn dùng đúng A*; không từ chối và không rewrite.
                "CoT": row["CoT"],
                "answer": row["answer"],
                "has_gold": has_gold,
                "gold_percent": args.gold_percent,
                "document_count": 3,
                "document_order": document_order,
                "target_unchanged_from_source": True,
                "target_may_reference_removed_gold": not has_gold,
                "distractor_1_score": row.get("distractor_1_score"),
                "distractor_2_score": row.get("distractor_2_score"),
                "distractor_3_score": d3["score"] if d3 else None,
                "distractor_1_corpus_index": row.get("distractor_1_corpus_index"),
                "distractor_2_corpus_index": row.get("distractor_2_corpus_index"),
                "distractor_3_corpus_index": d3["corpus_index"] if d3 else None,
                "distractor_1_retrieval_rank": row.get("distractor_1_retrieval_rank"),
                "distractor_2_retrieval_rank": row.get("distractor_2_retrieval_rank"),
                "distractor_3_retrieval_rank": d3["retrieval_rank"] if d3 else None,
                "retrieval_model": args.embedding_model,
                "retrieval_top_k": args.top_k,
                "mix_seed": args.mix_seed,
                "scenario": getattr(
                    args, "scenario_name", build_scenario_name(args.gold_percent)
                ),
                "source_scenario_dataset": args.scenario_dataset,
                "source_scenario_revision": args.scenario_revision,
                "source_corpus_dataset": args.source_dataset,
                "source_corpus_revision": args.source_revision,
                "canonical_benchmark_dataset": args.benchmark_dataset,
                "canonical_benchmark_revision": args.benchmark_revision,
            }
        )
    return Dataset.from_list(output_rows)


def validate_output(dataset, args):
    expected_no_gold = round(len(dataset) * (100 - args.gold_percent) / 100)
    actual_no_gold = sum(not value for value in dataset["has_gold"])
    expected_scenario = getattr(
        args, "scenario_name", build_scenario_name(args.gold_percent)
    )
    if actual_no_gold != expected_no_gold:
        raise AssertionError(
            f"Sai PMIX ratio: expected no-gold={expected_no_gold}, actual={actual_no_gold}."
        )

    seen_ids = set()
    for row in dataset:
        source_row_id = str(row["source_row_id"])
        if source_row_id in seen_ids:
            raise AssertionError(f"Trùng source_row_id trong output: {source_row_id}")
        seen_ids.add(source_row_id)

        if row["CoT"] is None or not str(row["CoT"]).strip():
            raise AssertionError("Output có CoT rỗng.")
        if row["answer"] is None or not str(row["answer"]).strip():
            raise AssertionError("Output có answer rỗng.")
        if row["scenario"] != expected_scenario:
            raise AssertionError(
                f"Sai scenario metadata: {row['scenario']} != {expected_scenario}."
            )
        if int(row["gold_percent"]) != args.gold_percent:
            raise AssertionError("Sai gold_percent metadata.")
        if int(row["document_count"]) != 3:
            raise AssertionError("Output phải có document_count=3.")
        if not bool(row["target_unchanged_from_source"]):
            raise AssertionError("Target phải giữ nguyên từ source.")
        if bool(row["target_may_reference_removed_gold"]) != (not row["has_gold"]):
            raise AssertionError("Sai cờ target_may_reference_removed_gold.")
        if row["source_scenario_revision"] != args.scenario_revision:
            raise AssertionError("Sai source scenario revision.")
        if row["source_corpus_revision"] != args.source_revision:
            raise AssertionError("Sai source corpus revision.")
        if row["canonical_benchmark_revision"] != args.benchmark_revision:
            raise AssertionError("Sai canonical benchmark revision.")

        if row["has_gold"]:
            documents = [
                row["golden_context"],
                row["distractor_1"],
                row["distractor_2"],
            ]
            if row["distractor_3"] is not None:
                raise AssertionError("Gold-present row không được materialize D3.")
        else:
            documents = [
                row["distractor_1"],
                row["distractor_2"],
                row["distractor_3"],
            ]
            if normalize_text(row["golden_context"]) in {
                normalize_text(document) for document in documents
            }:
                raise AssertionError("No-gold row vẫn chứa golden document.")
            if contains_answer(row["distractor_3"], row["answer"]):
                raise AssertionError("D3 chứa nguyên văn answer.")

        normalized_documents = [normalize_text(document) for document in documents]
        if len(set(normalized_documents)) != 3:
            raise AssertionError("Một output row có document trùng nhau.")
        if row["context"] != combine_documents(documents):
            raise AssertionError("Cột context không khớp ba document thành phần.")

    print(
        f"Output validation: PASS; total={len(dataset):,}, "
        f"gold={len(dataset) - actual_no_gold:,}, no_gold={actual_no_gold:,}."
    )


def main(default_gold_percent=GOLD_PERCENT, expected_gold_percent=None, argv=None):
    args = finalize_args(parse_args(argv, default_gold_percent))
    if (
        expected_gold_percent is not None
        and args.gold_percent != expected_gold_percent
    ):
        raise ValueError(
            f"Wrapper này dành cho P{expected_gold_percent}; nhận "
            f"--gold-percent={args.gold_percent}. Hãy dùng đúng wrapper scenario."
        )
    token = os.getenv("HF_TOKEN") or os.getenv("HUGGING_FACE_HUB_TOKEN")

    print(f"Domain: {args.domain.upper()}")
    print(f"Scenario: {args.scenario_name}")
    print(f"Scenario source: {args.scenario_file or args.scenario_dataset}")
    print(f"Canonical split: {args.benchmark_train_file or args.benchmark_dataset}")
    print(f"Corpus source: {args.source_file or args.source_dataset}")
    print(
        f"PMIX: {args.gold_percent}% G+D1+D2 / "
        f"{100 - args.gold_percent}% D1+D2+D3 -> original CoT+Answer"
    )

    scenario, canonical_train, canonical_test, source = load_inputs(args, token)
    validate_scenario_schema(scenario)
    scenario = align_to_canonical_train(
        scenario,
        canonical_train,
        canonical_test,
    )
    scenario = clean_quality_rows(scenario, args.min_question_chars)
    if args.amount is not None:
        scenario = scenario.select(range(min(args.amount, len(scenario))))
        print(f"Smoke-test amount after quality cleaning: {len(scenario):,}")
    if args.validate_quality_only:
        expected_no_gold = round(
            len(scenario) * (100 - args.gold_percent) / 100
        )
        print(
            f"Quality validation only: PASS; eligible={len(scenario):,}, "
            f"planned_gold={len(scenario) - expected_no_gold:,}, "
            f"planned_no_gold={expected_no_gold:,}."
        )
        return
    corpus_contexts = build_unique_corpus(source, args.corpus_amount)
    print(f"Unique corpus contexts: {len(corpus_contexts):,}")

    print(f"Loading embedding model: {args.embedding_model}")
    model = SentenceTransformer(args.embedding_model, device=args.device)
    model.max_seq_length = args.max_seq_length
    corpus_embeddings = load_or_encode_corpus_embeddings(
        model,
        corpus_contexts,
        args,
    )
    index = build_faiss_index(corpus_embeddings, args.index_type)
    d3_results, no_gold_positions = retrieve_no_gold_d3(
        scenario,
        corpus_contexts,
        index,
        model,
        args,
    )
    output = materialize_pmix(scenario, d3_results, no_gold_positions, args)
    validate_output(output, args)
    print(output)
    print(
        output.select_columns(
            ["source_row_id", "question", "has_gold", "document_order", "answer"]
        ).select(range(min(5, len(output))))
    )

    if args.output_parquet:
        output.to_parquet(args.output_parquet)
        print(f"Saved local output: {args.output_parquet}")

    if args.push_to_hub:
        output.push_to_hub(
            args.output_dataset,
            private=not args.public,
            token=token,
        )
        print(f"Pushed dataset: {args.output_dataset}")
    else:
        print("Dry run only. Add --push-to-hub to upload the dataset.")


if __name__ == "__main__":
    main()
