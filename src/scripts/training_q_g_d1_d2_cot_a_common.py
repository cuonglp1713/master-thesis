"""Các hàm dùng chung để train Q + G + D1 + D2 -> CoT + Answer.

Mỗi domain chỉ cần khai báo prompt và các giá trị khác biệt trong file training
riêng. Module này giữ chung data cleaning, deterministic document shuffling,
IQR, tokenization, QLoRA và Trainer.
"""

import argparse
import gc
import inspect
import json
import math
import os
import random
from collections import Counter
from dataclasses import dataclass
from functools import partial
from pathlib import Path

from datasets import Dataset, DatasetDict, load_dataset
from transformers import AutoTokenizer, DataCollatorForLanguageModeling


MODEL_BASE = "meta-llama/Llama-3.1-8B"
LORA_RANK = 64
LORA_ALPHA = 256
MAX_MEMORY_MB = 40960
SHUFFLE_SEED = 17
IQR_MULTIPLIER = 1.5
EOS_TOKEN = "<|end_of_text|>"
# SFT/causal-LM training dùng right padding. Với batched model.generate(), tạo
# tokenizer inference riêng và chuyển sang left padding.
TRAINING_PADDING_SIDE = "right"
DOCUMENT_COLUMNS = ["golden_context", "distractor_1", "distractor_2"]
REQUIRED_SOURCE_COLUMNS = ["source_row_id"] + DOCUMENT_COLUMNS + [
    "question",
    "CoT",
    "answer",
]
REQUIRED_COLUMNS = ["context", "question", "CoT", "answer"]
TRAINING_COLUMNS = REQUIRED_COLUMNS + ["max_length"]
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
class DomainTrainingConfig:
    domain: str
    dataset_id: str
    train_size: int
    instruction_intro: str
    min_question_chars: int = 10

    @property
    def version(self):
        return f"Q_G_D1_D2_CoT_A-{self.domain}-Instruct"

    @property
    def output_dir(self):
        return f"models/Llama3.1-8B-{self.version}"

    @property
    def hub_model_id(self):
        return f"strongpear/Llama3.1-8B-{self.version}-r{LORA_RANK}"

    @property
    def wandb_run_name(self):
        return f"Llama3.1-8B-{self.version}-r{LORA_RANK}"

    @property
    def artifact_slug(self):
        return self.domain.casefold()


def parse_args(config):
    parser = argparse.ArgumentParser(
        description=(
            f"QLoRA Llama 3.1 8B cho {config.domain} với golden context "
            "và 2 hard distractors."
        )
    )
    parser.add_argument("--dataset-id", default=config.dataset_id)
    parser.add_argument("--dataset-split", default="train")
    parser.add_argument(
        "--dataset-file",
        default=None,
        help="Parquet local thay cho Hub dataset; chủ yếu dùng với --validate-only.",
    )
    parser.add_argument("--model-base", default=MODEL_BASE)
    parser.add_argument("--output-dir", default=config.output_dir)
    parser.add_argument("--hub-model-id", default=config.hub_model_id)
    parser.add_argument(
        "--max-length",
        type=int,
        default=None,
        help=(
            "Override thủ công max_length. Mặc định tự tính upper fence "
            "Q3 + 1.5*IQR từ dataset hiện tại."
        ),
    )
    parser.add_argument(
        "--iqr-multiplier",
        type=float,
        default=IQR_MULTIPLIER,
        help="Hệ số k trong upper fence Q3 + k*IQR; mặc định 1.5.",
    )
    parser.add_argument(
        "--artifacts-dir",
        default=None,
        help="Nơi lưu histogram và JSON thống kê; mặc định <output-dir>/data_stats.",
    )
    parser.add_argument("--train-size", type=int, default=config.train_size)
    parser.add_argument(
        "--min-question-chars",
        type=int,
        default=config.min_question_chars,
        help="Loại câu hỏi ngắn bất thường; mặc định 10 ký tự.",
    )
    parser.add_argument(
        "--deduplicate",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Mặc định loại exact duplicate trước khi chia train/eval.",
    )
    parser.add_argument(
        "--shuffle-documents",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Mặc định xáo trộn vị trí G/D1/D2 deterministic như official RAFT.",
    )
    parser.add_argument("--max-memory-mb", type=int, default=MAX_MEMORY_MB)
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Chỉ đọc N record đầu để smoke test; không dùng cho training chính.",
    )
    parser.add_argument(
        "--validate-only",
        action="store_true",
        help="Kiểm tra schema, IQR, tokenization và collator mà không load weights 8B.",
    )
    parser.add_argument(
        "--push-to-hub",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Mặc định đẩy checkpoint và adapter cuối lên Hugging Face.",
    )
    parser.add_argument(
        "--hub-private-repo",
        action="store_true",
        help="Tạo model repo private; notebook gốc dùng public.",
    )
    parser.add_argument(
        "--wandb",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Mặc định ghi log W&B giống notebook gốc.",
    )
    parser.add_argument(
        "--resume-from-checkpoint",
        default=None,
        help="Đường dẫn checkpoint Trainer nếu cần chạy tiếp.",
    )
    return parser.parse_args()


def get_hf_token():
    return os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")


def load_source_dataset(args, token):
    if args.dataset_file:
        dataset_path = Path(args.dataset_file)
        if not dataset_path.is_file():
            raise FileNotFoundError(f"Không tìm thấy dataset file: {dataset_path}")
        dataset = load_dataset(
            "parquet",
            data_files={"train": str(dataset_path)},
            split="train",
        )
    else:
        dataset = load_dataset(
            args.dataset_id,
            split=args.dataset_split,
            token=token,
        )

    if args.limit is not None:
        if args.limit <= 0:
            raise ValueError("--limit phải lớn hơn 0.")
        dataset = dataset.select(range(min(args.limit, len(dataset))))
    return dataset


def validate_source_schema(dataset):
    missing = [
        column for column in REQUIRED_SOURCE_COLUMNS if column not in dataset.column_names
    ]
    if missing:
        raise ValueError("Dataset thiếu các cột dùng để train: " + ", ".join(missing))
    if len(dataset) == 0:
        raise ValueError("Dataset không có record nào.")


def create_instruction_from_values(context, question, cot, answer, config):
    """Phần sau đoạn mở đầu giống hệt các notebook WIKI và MEDICAL."""
    return f"""{config.instruction_intro} Hãy:
- Phân tích và sử dụng thông tin phù hợp từ các ngữ cảnh để trả lời câu hỏi
- Trình bày quá trình suy luận theo các bước rõ ràng
- Liên kết các thông tin trong ngữ cảnh một cách hợp lý
- Giải thích cách bạn đi đến câu trả lời cuối cùng
- Trích dẫn nguồn cụ thể khi cần thiết
- Thừa nhận khi không đủ thông tin hoặc không thể suy luận
- Đảm bảo câu trả lời cuối cùng ngắn gọn và đầy đủ

Hãy tuân theo format:
1. Phân tích thông tin trong ngữ cảnh
2. Suy luận từng bước để đi đến câu trả lời
3. Đưa ra câu trả lời cuối cùng rõ ràng

Ngữ cảnh: {context}
Câu hỏi: {question}
Suy luận: {cot}
Câu trả lời: {answer}"""


def create_instruction(row, config):
    return create_instruction_from_values(
        row.context,
        row.question,
        row.CoT,
        row.answer,
        config,
    )


def configure_tokenizer(model_base, token):
    tokenizer = AutoTokenizer.from_pretrained(model_base, token=token)
    tokenizer.padding_side = TRAINING_PADDING_SIDE
    tokenizer.add_eos_token = True
    tokenizer.pad_token = "<|finetune_right_pad_id|>"
    if tokenizer.pad_token_id is None:
        raise ValueError("Tokenizer không nhận diện được <|finetune_right_pad_id|>.")
    return tokenizer


def calculate_length_statistics(lengths, iqr_multiplier, manual_max_length=None):
    if iqr_multiplier <= 0:
        raise ValueError("--iqr-multiplier phải lớn hơn 0.")
    if manual_max_length is not None and manual_max_length <= 0:
        raise ValueError("--max-length phải lớn hơn 0.")

    q1 = float(lengths.quantile(0.25))
    median = float(lengths.quantile(0.50))
    q3 = float(lengths.quantile(0.75))
    iqr = q3 - q1
    upper_fence = q3 + iqr_multiplier * iqr
    automatic_max_length = math.ceil(upper_fence)
    selected_max_length = (
        manual_max_length if manual_max_length is not None else automatic_max_length
    )
    return {
        "method": "manual" if manual_max_length is not None else "iqr_upper_fence",
        "formula": f"Q3 + {iqr_multiplier} * (Q3 - Q1)",
        "iqr_multiplier": iqr_multiplier,
        "min": int(lengths.min()),
        "q1": q1,
        "median": median,
        "q3": q3,
        "max": int(lengths.max()),
        "iqr": iqr,
        "iqr_upper_fence": upper_fence,
        "automatic_max_length": automatic_max_length,
        "selected_max_length": selected_max_length,
    }


def save_length_artifacts(
    lengths,
    statistics,
    artifacts_dir,
    config,
    dataset_source,
    train_size,
):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import seaborn as sns

    artifacts_path = Path(artifacts_dir)
    artifacts_path.mkdir(parents=True, exist_ok=True)
    prefix = f"{config.artifact_slug}_q_g_d1_d2"
    histogram_path = artifacts_path / f"{prefix}_token_length_histogram.png"
    statistics_path = artifacts_path / f"{prefix}_token_length_stats.json"

    figure, axis = plt.subplots(figsize=(12, 6))
    sns.histplot(x=lengths, bins=50, kde=True, ax=axis)
    axis.axvline(
        statistics["selected_max_length"],
        color="red",
        linestyle="--",
        linewidth=2,
        label=f"MAX_LENGTH = {statistics['selected_max_length']}",
    )
    axis.set_xlabel("training_sequence_token_length")
    axis.set_ylabel("Count")
    axis.set_title(
        f"{config.domain} Q + G + D1 + D2 prompt token-length distribution"
    )
    axis.legend()
    figure.tight_layout()
    figure.savefig(histogram_path, dpi=160)
    plt.close(figure)

    statistics["domain"] = config.domain
    statistics["dataset"] = dataset_source
    statistics["train_size"] = train_size
    statistics_path.write_text(
        json.dumps(statistics, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"Đã lưu histogram: {histogram_path}")
    print(f"Đã lưu thống kê: {statistics_path}")


def normalize_quality_value(value):
    return " ".join(str(value or "").split()).strip().casefold().rstrip(".")


def combine_documents(documents):
    return "\n\n".join(
        f"[Tài liệu {index}]\n{document}"
        for index, document in enumerate(documents, start=1)
    )


def clean_and_shuffle_dataframe(dataset, args):
    """Lọc record lỗi, deduplicate và tránh để golden luôn ở vị trí đầu."""
    if args.min_question_chars <= 0:
        raise ValueError("--min-question-chars phải lớn hơn 0.")
    dataframe = dataset.select_columns(REQUIRED_SOURCE_COLUMNS).to_pandas()
    initial_records = len(dataframe)

    empty_mask = dataframe[REQUIRED_SOURCE_COLUMNS[1:]].isna().any(axis=1)
    for column in REQUIRED_SOURCE_COLUMNS[1:]:
        empty_mask |= dataframe[column].astype(str).str.strip().eq("")

    cot_normalized = dataframe["CoT"].map(normalize_quality_value)
    answer_normalized = dataframe["answer"].map(normalize_quality_value)
    placeholder_mask = cot_normalized.isin(INVALID_TARGET_VALUES) | answer_normalized.isin(
        INVALID_TARGET_VALUES
    )
    short_question_mask = (
        dataframe["question"].astype(str).str.strip().str.len()
        < args.min_question_chars
    )
    invalid_mask = empty_mask | placeholder_mask | short_question_mask

    cleaning_statistics = {
        "records_initial": initial_records,
        "records_with_empty_required_field": int(empty_mask.sum()),
        "records_with_placeholder_target": int(placeholder_mask.sum()),
        "records_with_short_question": int(short_question_mask.sum()),
        "records_removed_by_quality_rules": int(invalid_mask.sum()),
        "min_question_chars": args.min_question_chars,
    }
    dataframe = dataframe.loc[~invalid_mask].reset_index(drop=True)

    records_before_deduplication = len(dataframe)
    if args.deduplicate:
        dataframe = dataframe.drop_duplicates(
            subset=DOCUMENT_COLUMNS + ["question", "CoT", "answer"],
            keep="first",
        ).reset_index(drop=True)
    cleaning_statistics["deduplicate_enabled"] = args.deduplicate
    cleaning_statistics["exact_duplicates_removed"] = (
        records_before_deduplication - len(dataframe)
    )

    combined_contexts = []
    golden_positions = []
    for row in dataframe.itertuples(index=False):
        documents = [row.golden_context, row.distractor_1, row.distractor_2]
        order = [0, 1, 2]
        if args.shuffle_documents:
            random.Random(SHUFFLE_SEED + int(row.source_row_id)).shuffle(order)
        ordered_documents = [documents[index] for index in order]
        combined_contexts.append(combine_documents(ordered_documents))
        golden_positions.append(order.index(0) + 1)

    dataframe["context"] = combined_contexts
    dataframe["golden_position"] = golden_positions
    position_counts = Counter(golden_positions)
    cleaning_statistics["shuffle_documents_enabled"] = args.shuffle_documents
    cleaning_statistics["golden_position_counts"] = {
        str(position): position_counts.get(position, 0) for position in (1, 2, 3)
    }
    cleaning_statistics["records_after_cleaning"] = len(dataframe)

    # Từ đây chỉ cần 4 cột giống input của notebook. Bỏ source_row_id và ba
    # context thành phần để không giữ đồng thời cả G/D1/D2 lẫn context đã ghép
    # trong RAM (đặc biệt đáng kể với WIKI ~150k record).
    dataframe = dataframe[REQUIRED_COLUMNS].copy()

    print(
        "Data cleaning: "
        f"{initial_records:,} -> {len(dataframe):,} records; "
        f"quality removed={cleaning_statistics['records_removed_by_quality_rules']:,}, "
        f"exact duplicates removed={cleaning_statistics['exact_duplicates_removed']:,}."
    )
    print(f"Golden document positions: {cleaning_statistics['golden_position_counts']}")
    return dataframe, cleaning_statistics


def count_token_lengths(dataframe, tokenizer, config, batch_size=256):
    """Dựng prompt và đếm token theo batch để không giữ cột instruct trong RAM."""
    lengths = []
    total = len(dataframe)
    for start in range(0, total, batch_size):
        rows = dataframe.iloc[start : start + batch_size].itertuples(index=False)
        batch = [f"{create_instruction(row, config)}{EOS_TOKEN}" for row in rows]
        encoded = tokenizer(
            batch,
            truncation=False,
            add_special_tokens=True,
            return_length=True,
        )
        batch_lengths = encoded.get("length")
        if batch_lengths is None:
            batch_lengths = [len(input_ids) for input_ids in encoded["input_ids"]]
        lengths.extend(batch_lengths)
        if start and start % 20_480 == 0:
            print(f"Token count progress: {min(start + batch_size, total):,}/{total:,}")
    return lengths


def prepare_dataframe(dataset, tokenizer, args, config):
    dataframe, cleaning_statistics = clean_and_shuffle_dataframe(dataset, args)
    print(f"Đang đếm token cho {len(dataframe):,} record...")
    dataframe["max_length"] = count_token_lengths(
        dataframe, tokenizer, config
    )

    before_filter = len(dataframe)
    lengths = dataframe["max_length"]
    statistics = calculate_length_statistics(
        lengths,
        iqr_multiplier=args.iqr_multiplier,
        manual_max_length=args.max_length,
    )
    selected_max_length = statistics["selected_max_length"]
    print(
        "Token length trước lọc (min/Q1/median/Q3/max): "
        f"{statistics['min']}/{statistics['q1']:.2f}/{statistics['median']:.2f}/"
        f"{statistics['q3']:.2f}/{statistics['max']}"
    )
    print(
        f"IQR upper fence = {statistics['q3']:.2f} + {args.iqr_multiplier} * "
        f"{statistics['iqr']:.2f} = {statistics['iqr_upper_fence']:.2f}"
    )
    print(f"MAX_LENGTH được chọn: {selected_max_length} ({statistics['method']}).")

    dataframe = dataframe[
        dataframe["max_length"] <= selected_max_length
    ].reset_index(drop=True)
    statistics["records_before_filter"] = before_filter
    statistics["records_after_filter"] = len(dataframe)
    statistics["records_removed"] = before_filter - len(dataframe)
    statistics["retention_rate"] = len(dataframe) / before_filter
    statistics["data_cleaning"] = cleaning_statistics
    artifacts_dir = args.artifacts_dir or str(Path(args.output_dir) / "data_stats")
    save_length_artifacts(
        lengths,
        statistics,
        artifacts_dir,
        config,
        dataset_source=args.dataset_file or args.dataset_id,
        train_size=args.train_size,
    )
    print(
        f"Giữ lại {len(dataframe):,}/{before_filter:,} record có độ dài <= "
        f"{selected_max_length:,} token."
    )
    return dataframe, selected_max_length


def split_dataset(dataframe, train_size):
    validate_split_size(len(dataframe), train_size)
    dataframe = dataframe.sample(frac=1, random_state=SHUFFLE_SEED).reset_index(drop=True)
    train_frame = dataframe.iloc[:train_size][TRAINING_COLUMNS]
    eval_frame = dataframe.iloc[train_size:][TRAINING_COLUMNS]
    return DatasetDict(
        {
            "train": Dataset.from_pandas(train_frame, preserve_index=False),
            "test": Dataset.from_pandas(eval_frame, preserve_index=False),
        }
    )


def validate_split_size(record_count, train_size):
    if record_count <= train_size:
        raise ValueError(
            f"Sau lọc chỉ còn {record_count:,} record, không đủ {train_size:,} train "
            "và ít nhất 1 eval. Hãy xem histogram/JSON trước khi quyết định split."
        )
    return record_count - train_size


def preprocess_batch(batch, tokenizer, max_length, config):
    texts = [
        f"{create_instruction_from_values(context, question, cot, answer, config)}"
        f"{EOS_TOKEN}"
        for context, question, cot, answer in zip(
            batch["context"], batch["question"], batch["CoT"], batch["answer"]
        )
    ]
    return tokenizer(texts, max_length=max_length, truncation=True)


def tokenize_dataset(dataset, tokenizer, max_length, config):
    preprocess_function = partial(
        preprocess_batch,
        tokenizer=tokenizer,
        max_length=max_length,
        config=config,
    )

    def tokenize_split(split_name, split_dataset):
        return split_dataset.map(
            preprocess_function,
            batched=True,
            batch_size=256,
            writer_batch_size=256,
            remove_columns=split_dataset.column_names,
            desc=f"Tokenizing {split_name} dataset",
        )

    # DatasetDict.column_names là dict dạng {"train": [...], "test": [...]}.
    # Nếu truyền thẳng dict này vào remove_columns, datasets sẽ hiểu nhầm hai
    # key "train" và "test" là tên cột. Map từng split để luôn truyền đúng list
    # column_names của Dataset tương ứng.
    if isinstance(dataset, DatasetDict):
        return DatasetDict(
            {
                split_name: tokenize_split(split_name, split_dataset)
                for split_name, split_dataset in dataset.items()
            }
        )
    return tokenize_split("dataset", dataset)


def validate_without_gpu(dataframe, tokenizer, max_length, config):
    if dataframe.empty:
        raise ValueError("Không còn record nào sau bước lọc max_length.")
    sample_frame = dataframe.iloc[: min(4, len(dataframe))][TRAINING_COLUMNS]
    if len(sample_frame) < 2:
        raise ValueError("Cần ít nhất 2 record để validate train/test preprocessing.")
    split_point = len(sample_frame) - 1
    # Đi qua đúng split_dataset() như đường training thật để validate luôn giao
    # diện DataFrame -> DatasetDict -> tokenization cho cả train và test.
    sample_dataset = split_dataset(sample_frame, split_point)
    tokenized = tokenize_dataset(sample_dataset, tokenizer, max_length, config)
    collator = DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False)
    tokenized_records = [
        record
        for split_dataset in tokenized.values()
        for record in split_dataset
    ]
    batch = collator(tokenized_records)

    if batch["input_ids"].shape != batch["labels"].shape:
        raise AssertionError("input_ids và labels có shape khác nhau.")
    if batch["input_ids"].shape[1] > max_length:
        raise AssertionError("Tokenized batch vượt quá max_length.")
    padding_positions = batch["attention_mask"].eq(0)
    if padding_positions.any().item():
        if not batch["labels"][padding_positions].eq(-100).all().item():
            raise AssertionError("Padding token chưa được mask thành label -100.")
    content_positions = batch["attention_mask"].eq(1)
    if not batch["labels"][content_positions].eq(
        batch["input_ids"][content_positions]
    ).all().item():
        raise AssertionError("Labels nội dung không khớp input_ids cho causal LM loss.")
    print("Validation thành công, không load model weights và không cần GPU.")
    print(f"Domain: {config.domain}; schema input: {REQUIRED_COLUMNS}")
    print(f"Tokenizer padding_side: {tokenizer.padding_side}")
    print(f"Batch shape: {tuple(batch['input_ids'].shape)}")
    print(f"Pad token: {tokenizer.pad_token} (id={tokenizer.pad_token_id})")
    print(
        "Training config: Llama-3.1-8B, NF4 double quant, LoRA "
        f"r=64/alpha=256/dropout=0.1, max_length={max_length}, "
        "full-sequence causal LM loss."
    )


def find_all_linear_names(model, bitsandbytes):
    module_names = set()
    for name, module in model.named_modules():
        if isinstance(module, bitsandbytes.nn.Linear4bit):
            parts = name.split(".")
            module_names.add(parts[0] if len(parts) == 1 else parts[-1])
    module_names.discard("lm_head")
    return sorted(module_names)


def build_qlora_model(args, tokenizer, token):
    import bitsandbytes as bnb
    import torch
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import AutoModelForCausalLM, BitsAndBytesConfig

    gpu_count = torch.cuda.device_count()
    if gpu_count == 0:
        raise RuntimeError("Training cần GPU CUDA; máy CPU chỉ chạy --validate-only.")
    quantization_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
    )
    model = AutoModelForCausalLM.from_pretrained(
        args.model_base,
        quantization_config=quantization_config,
        device_map="auto",
        max_memory={
            index: f"{args.max_memory_mb}MB" for index in range(gpu_count)
        },
        token=token,
    )
    model.config.pad_token_id = tokenizer.pad_token_id
    model.gradient_checkpointing_enable()
    model = prepare_model_for_kbit_training(model)

    target_modules = find_all_linear_names(model, bnb)
    if not target_modules:
        raise RuntimeError("Không tìm thấy Linear4bit module để gắn LoRA.")
    print(f"LoRA target modules: {target_modules}")
    lora_config = LoraConfig(
        r=LORA_RANK,
        lora_alpha=LORA_ALPHA,
        target_modules=target_modules,
        lora_dropout=0.1,
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()
    return model


def build_training_arguments(args):
    from transformers import TrainingArguments

    kwargs = {
        "output_dir": args.output_dir,
        "eval_strategy": "steps",
        "eval_steps": 200,
        "logging_strategy": "steps",
        "save_strategy": "steps",
        "save_steps": 200,
        "save_total_limit": 3,
        "per_device_train_batch_size": 4,
        "per_device_eval_batch_size": 4,
        "gradient_accumulation_steps": 1,
        "gradient_checkpointing": True,
        "learning_rate": 3.6e-5,
        "weight_decay": 0.01,
        "fp16": True,
        "logging_steps": 10,
        "optim": "paged_adamw_8bit",
        "lr_scheduler_type": "cosine",
        "warmup_steps": 100,
        "num_train_epochs": 1,
        "metric_for_best_model": "eval_loss",
        "load_best_model_at_end": True,
        "hub_strategy": "every_save",
        "push_to_hub": args.push_to_hub,
        "hub_model_id": args.hub_model_id,
        "report_to": "wandb" if args.wandb else "none",
    }
    if "hub_private_repo" in inspect.signature(TrainingArguments.__init__).parameters:
        kwargs["hub_private_repo"] = args.hub_private_repo
    return TrainingArguments(**kwargs)


def train(args, dataset, tokenizer, token, config):
    from transformers import EarlyStoppingCallback, Trainer

    tokenized_dataset = tokenize_dataset(dataset, tokenizer, args.max_length, config)
    del dataset
    gc.collect()
    model = build_qlora_model(args, tokenizer, token)
    training_args = build_training_arguments(args)

    wandb_module = None
    if args.wandb:
        import wandb

        wandb_module = wandb
        wandb.init(
            project="SUPER_CHATBOT",
            job_type="training",
            name=config.wandb_run_name,
        )

    trainer = Trainer(
        model=model,
        train_dataset=tokenized_dataset["train"],
        eval_dataset=tokenized_dataset["test"],
        args=training_args,
        data_collator=DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False),
        callbacks=[EarlyStoppingCallback(early_stopping_patience=50)],
    )
    try:
        trainer.train(resume_from_checkpoint=args.resume_from_checkpoint)
        trainer.save_model(args.output_dir)
        tokenizer.save_pretrained(args.output_dir)
        if args.push_to_hub:
            trainer.push_to_hub(token=token)
    finally:
        if wandb_module is not None:
            wandb_module.finish()


def run(config):
    args = parse_args(config)
    token = get_hf_token()
    print(f"Domain: {config.domain}")
    print(f"Dataset: {args.dataset_file or args.dataset_id}")
    print(f"Base model: {args.model_base}")
    print(f"Output LoRA: {args.hub_model_id}")

    source_dataset = load_source_dataset(args, token)
    validate_source_schema(source_dataset)
    tokenizer = configure_tokenizer(args.model_base, token)
    dataframe, selected_max_length = prepare_dataframe(
        source_dataset, tokenizer, args, config
    )
    del source_dataset
    gc.collect()
    args.max_length = selected_max_length
    if args.validate_only:
        eval_size = validate_split_size(len(dataframe), args.train_size)
        print(
            f"Split dự kiến: train={args.train_size:,}; eval={eval_size:,}; "
            f"total={len(dataframe):,}."
        )
        validate_without_gpu(dataframe, tokenizer, selected_max_length, config)
        return

    dataset = split_dataset(dataframe, args.train_size)
    del dataframe
    gc.collect()
    print(f"Train records: {len(dataset['train']):,}")
    print(f"Eval records: {len(dataset['test']):,}")
    train(args, dataset, tokenizer, token, config)
