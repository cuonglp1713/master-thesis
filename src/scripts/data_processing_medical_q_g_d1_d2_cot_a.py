"""Tạo dữ liệu MEDICAL cho kịch bản Q + G + D1 + D2 -> CoT + Answer.

Quy ước tên file trong thư mục này:
    data_processing_{domain}_{scenario}.py
    training_{domain}_{scenario}.py

Ví dụ file training tương ứng sau này:
    training_medical_q_g_d1_d2_cot_a.py

Chạy thử trên tập nhỏ:
    python src/scripts/data_processing_medical_q_g_d1_d2_cot_a.py \
        --amount 8 \
        --corpus-amount 32 \
        --device cpu \
        --output-parquet /tmp/medical_q_g_d1_d2_test.parquet

Chạy toàn bộ và đẩy lên Hugging Face:
    HF_TOKEN=... python src/scripts/data_processing_medical_q_g_d1_d2_cot_a.py \
        --device cuda \
        --push-to-hub
"""

import argparse
import ast
import os
import re

import faiss
import numpy as np
import pandas as pd
from datasets import Dataset, load_dataset
from sentence_transformers import SentenceTransformer


SOURCE_DATASET = "strongpear/medical_QA_with_context_120k_samples"
OUTPUT_DATASET = "strongpear/medical_q_g_d1_d2_cot_a_bge_m3"
EMBEDDING_MODEL = "BAAI/bge-m3"


def parse_args():
    parser = argparse.ArgumentParser(
        description="Tạo hard distractors D1, D2 cho dữ liệu MEDICAL Q + G -> CoT + Answer."
    )
    parser.add_argument("--source-dataset", default=SOURCE_DATASET)
    parser.add_argument("--source-split", default="train")
    parser.add_argument("--output-dataset", default=OUTPUT_DATASET)
    parser.add_argument("--embedding-model", default=EMBEDDING_MODEL)
    parser.add_argument(
        "--amount",
        type=int,
        default=None,
        help="Số câu hỏi cần xử lý. Bỏ trống để xử lý toàn bộ.",
    )
    parser.add_argument(
        "--corpus-amount",
        type=int,
        default=None,
        help="Số context dùng làm corpus. Chỉ dùng để chạy test nhanh.",
    )
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--max-seq-length", type=int, default=2048)
    parser.add_argument(
        "--device",
        default=None,
        help="Ví dụ: cpu, cuda hoặc cuda:0. Bỏ trống để tự chọn.",
    )
    parser.add_argument(
        "--index-type",
        choices=["flat", "hnsw"],
        default="hnsw",
        help="hnsw nhanh hơn cho full dataset; flat là exact search.",
    )
    parser.add_argument(
        "--output-parquet",
        default=None,
        help="Đường dẫn lưu file parquet local, thường dùng khi test.",
    )
    parser.add_argument(
        "--push-to-hub",
        action="store_true",
        help="Đẩy output dataset lên Hugging Face.",
    )
    parser.add_argument(
        "--public",
        action="store_true",
        help="Mặc định repo output là private; dùng cờ này nếu muốn public.",
    )
    return parser.parse_args()


def get_qa_value(qa_dict, keyword):
    """Lấy value theo keyword, không phụ thuộc chính xác ký tự ### trong key."""
    keyword = keyword.casefold()
    for key, value in qa_dict.items():
        if keyword in str(key).casefold():
            return value
    return None


def parse_qa_pairs(raw_qa):
    """Parse qa_pairs thành question, CoT và answer."""
    try:
        qa_dict = ast.literal_eval(raw_qa) if isinstance(raw_qa, str) else raw_qa
    except (SyntaxError, ValueError):
        return None

    if not isinstance(qa_dict, dict):
        return None

    question = get_qa_value(qa_dict, "câu hỏi")
    cot = get_qa_value(qa_dict, "suy luận")
    answer = get_qa_value(qa_dict, "câu trả lời")

    if question is None or cot is None or answer is None:
        return None

    if isinstance(cot, list):
        cot = " ".join(str(item) for item in cot)

    return str(question).strip(), str(cot).strip(), str(answer).strip()


def prepare_dataframe(source_dataset):
    """Làm sạch schema notebook thành context, question, CoT và answer."""
    rows = []

    for source_row_id, row in enumerate(source_dataset):
        context = str(row.get("context", "")).strip()
        parsed_qa = parse_qa_pairs(row.get("qa_pairs"))

        if not context or parsed_qa is None:
            continue

        question, cot, answer = parsed_qa
        rows.append(
            {
                "source_row_id": source_row_id,
                "golden_context": context,
                "question": question,
                "CoT": cot,
                "answer": answer,
            }
        )

    return pd.DataFrame(rows)


def normalize_text(text):
    """Chuẩn hóa nhẹ để loại mọi record có nội dung giống golden context."""
    return re.sub(r"\s+", " ", str(text)).strip().casefold()


def build_unique_corpus(contexts):
    """Giữ một bản cho mỗi context trùng nhau để tránh retrieve duplicate."""
    unique_contexts = []
    normalized_seen = set()

    for context in contexts:
        normalized = normalize_text(context)
        if normalized and normalized not in normalized_seen:
            normalized_seen.add(normalized)
            unique_contexts.append(context)

    return unique_contexts


def prepare_corpus_contexts(source_dataset):
    """Lấy toàn bộ context không rỗng; corpus không phụ thuộc qa_pairs có parse được hay không."""
    contexts = []
    for row in source_dataset:
        context = str(row.get("context", "")).strip()
        if context:
            contexts.append(context)
    return build_unique_corpus(contexts)


def encode_texts(model, texts, batch_size):
    embeddings = model.encode(
        texts,
        batch_size=batch_size,
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=True,
    )
    return np.asarray(embeddings, dtype="float32")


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
    """Loại candidate chứa nguyên answer để giảm false negative rõ ràng."""
    normalized_answer = normalize_text(answer)
    normalized_candidate = normalize_text(candidate)
    return len(normalized_answer) >= 12 and normalized_answer in normalized_candidate


def choose_distractors(row, corpus_contexts, indices, scores):
    golden_normalized = normalize_text(row.golden_context)
    selected = []

    for rank, (corpus_index, score) in enumerate(zip(indices, scores), start=1):
        if corpus_index < 0:
            continue

        candidate = corpus_contexts[int(corpus_index)]

        if normalize_text(candidate) == golden_normalized:
            continue
        if contains_answer(candidate, row.answer):
            continue
        if any(normalize_text(candidate) == normalize_text(item[0]) for item in selected):
            continue

        selected.append((candidate, float(score), int(corpus_index), rank))
        if len(selected) == 2:
            return selected

    return None


def combine_contexts(golden_context, distractor_1, distractor_2):
    """Không ghi nhãn GOLD/DISTRACTOR để model phải tự chọn evidence."""
    return (
        f"[Tài liệu 1]\n{golden_context}\n\n"
        f"[Tài liệu 2]\n{distractor_1}\n\n"
        f"[Tài liệu 3]\n{distractor_2}"
    )


def add_hard_distractors(df, corpus_contexts, model, args):
    print(f"Embedding {len(corpus_contexts):,} unique contexts...")
    corpus_embeddings = encode_texts(model, corpus_contexts, args.batch_size)
    index = build_faiss_index(corpus_embeddings, args.index_type)

    print(f"Embedding {len(df):,} questions...")
    question_embeddings = encode_texts(model, df["question"].tolist(), args.batch_size)
    scores, indices = index.search(question_embeddings, args.top_k)

    output_rows = []
    skipped_rows = 0

    for row_position, row in enumerate(df.itertuples(index=False)):
        selected = choose_distractors(
            row,
            corpus_contexts,
            indices[row_position],
            scores[row_position],
        )

        if selected is None:
            skipped_rows += 1
            continue

        (d1, d1_score, d1_index, d1_rank), (d2, d2_score, d2_index, d2_rank) = selected
        output_rows.append(
            {
                "source_row_id": row.source_row_id,
                "question": row.question,
                "golden_context": row.golden_context,
                "distractor_1": d1,
                "distractor_2": d2,
                "context": combine_contexts(row.golden_context, d1, d2),
                "CoT": row.CoT,
                "answer": row.answer,
                "distractor_1_score": d1_score,
                "distractor_2_score": d2_score,
                "distractor_1_corpus_index": d1_index,
                "distractor_2_corpus_index": d2_index,
                "distractor_1_retrieval_rank": d1_rank,
                "distractor_2_retrieval_rank": d2_rank,
                "retrieval_model": args.embedding_model,
                "retrieval_top_k": args.top_k,
                "scenario": "Q_G_D1_D2_CoT_A",
            }
        )

    if skipped_rows:
        print(f"Skipped {skipped_rows:,} rows because top-{args.top_k} had fewer than 2 valid distractors.")

    return pd.DataFrame(output_rows)


def main():
    args = parse_args()
    token = os.getenv("HF_TOKEN")

    print(f"Loading source dataset: {args.source_dataset}")
    source_dataset = load_dataset(
        args.source_dataset,
        split=args.source_split,
        token=token,
    )

    corpus_source = source_dataset
    if args.corpus_amount is not None:
        corpus_source = source_dataset.select(range(min(args.corpus_amount, len(source_dataset))))

    question_source = source_dataset
    if args.amount is not None:
        question_source = source_dataset.select(range(min(args.amount, len(source_dataset))))

    question_df = prepare_dataframe(question_source)
    corpus_contexts = prepare_corpus_contexts(corpus_source)

    print(f"Valid questions: {len(question_df):,}")
    print(f"Unique corpus contexts: {len(corpus_contexts):,}")

    if len(question_df) == 0:
        raise ValueError("Không có question hợp lệ sau bước parse qa_pairs.")
    if len(corpus_contexts) < 3:
        raise ValueError("Corpus phải có ít nhất 3 context để tạo D1 và D2.")
    if args.top_k < 3:
        raise ValueError("top-k phải >= 3 để còn đủ D1 và D2 sau khi loại G.")

    print(f"Loading embedding model: {args.embedding_model}")
    model = SentenceTransformer(args.embedding_model, device=args.device)
    model.max_seq_length = args.max_seq_length

    output_df = add_hard_distractors(question_df, corpus_contexts, model, args)
    if len(output_df) == 0:
        raise ValueError("Không tạo được sample nào có đủ hai hard distractors.")

    output_dataset = Dataset.from_pandas(output_df, preserve_index=False)
    print(output_dataset)
    print(output_df[["question", "distractor_1_score", "distractor_2_score"]].head())

    if args.output_parquet:
        output_dataset.to_parquet(args.output_parquet)
        print(f"Saved local test output: {args.output_parquet}")

    if args.push_to_hub:
        output_dataset.push_to_hub(
            args.output_dataset,
            private=not args.public,
            token=token,
        )
        print(f"Pushed dataset: {args.output_dataset}")
    else:
        print("Dry run only. Add --push-to-hub to upload the dataset.")


if __name__ == "__main__":
    main()

