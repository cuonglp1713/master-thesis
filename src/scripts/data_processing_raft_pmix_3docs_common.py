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

try:
    from .raft_pmix_3docs_utils import combine_documents
except ImportError:
    from raft_pmix_3docs_utils import combine_documents


EMBEDDING_MODEL = "BAAI/bge-m3"
EMBEDDING_REVISION = "5617a9f61b028005a4858fdac845db406aefb181"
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


@dataclass(frozen=True)
class ParentPmixConfig:
    """Pinned parent cohort reused by a lower-P scenario."""

    dataset: str
    revision: str
    gold_percent: int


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


# Lower-P scenarios must inherit every no-gold row and its exact D3 signature
# from the immediately previous, already-audited scenario.  This prevents a
# BGE-M3/HNSW rerun from changing text/score/index/rank for shared IDs.
PARENT_PMIX_CONFIGS = {
    ("law", 60): ParentPmixConfig(
        dataset="strongpear/law_raft_pmix_p80_3docs_cot_a_bge_m3",
        revision="8dfb7ac428ebbf1c64efa41e740b76c1eabc2d8c",
        gold_percent=80,
    ),
    ("medical", 60): ParentPmixConfig(
        dataset="strongpear/medical_raft_pmix_p80_3docs_cot_a_bge_m3",
        revision="4e8120a1d20ef76dab9d7855418ee5a9227dc1be",
        gold_percent=80,
    ),
    ("wiki", 60): ParentPmixConfig(
        dataset="strongpear/wiki_raft_pmix_p80_3docs_cot_a_bge_m3",
        revision="241a6a34b1ad79389f234d6cee29c8e94abaf2af",
        gold_percent=80,
    ),
    ("law", 40): ParentPmixConfig(
        dataset="strongpear/law_raft_pmix_p60_3docs_cot_a_bge_m3",
        revision="e7f09e8d45b3ccbd31fb82017bff63b730ecc24a",
        gold_percent=60,
    ),
    ("medical", 40): ParentPmixConfig(
        dataset="strongpear/medical_raft_pmix_p60_3docs_cot_a_bge_m3",
        revision="11af22dbb22dd5144dc28cc5b8e167f67a06fcdf",
        gold_percent=60,
    ),
    ("wiki", 40): ParentPmixConfig(
        dataset="strongpear/wiki_raft_pmix_p60_3docs_cot_a_bge_m3",
        revision="a33fa071ae2ce678bfb11f0df5795dc90be9c3bf",
        gold_percent=60,
    ),
}


D3_FIELDS = (
    "distractor_3",
    "distractor_3_score",
    "distractor_3_corpus_index",
    "distractor_3_retrieval_rank",
)
PARENT_PROTECTED_FIELDS = (
    "question",
    "golden_context",
    "distractor_1",
    "distractor_2",
    "CoT",
    "answer",
)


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
    parser.add_argument(
        "--parent-pmix-dataset",
        default=None,
        help=(
            "Scenario PMIX P cao hơn đã audit. No-gold cohort/D3 của parent "
            "được giữ nguyên tuyệt đối trong output hiện tại."
        ),
    )
    parser.add_argument("--parent-pmix-revision", default=None)
    parser.add_argument("--parent-pmix-split", default="train")
    parser.add_argument("--parent-gold-percent", type=int, default=None)
    parser.add_argument("--embedding-model", default=EMBEDDING_MODEL)
    parser.add_argument("--embedding-revision", default=EMBEDDING_REVISION)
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
    parser.add_argument("--parent-pmix-file", default=None)
    return parser.parse_args(argv)


def finalize_args(args):
    config = DOMAIN_CONFIGS[args.domain]
    parent_config = PARENT_PMIX_CONFIGS.get((args.domain, args.gold_percent))
    args.source_dataset = args.source_dataset or config.source_dataset
    args.source_revision = args.source_revision or config.source_revision
    args.scenario_dataset = args.scenario_dataset or config.scenario_dataset
    args.scenario_revision = args.scenario_revision or config.scenario_revision
    args.benchmark_dataset = args.benchmark_dataset or config.benchmark_dataset
    args.benchmark_revision = args.benchmark_revision or config.benchmark_revision
    args.output_dataset = args.output_dataset or build_output_dataset(
        args.domain, args.gold_percent
    )
    if parent_config is not None:
        args.parent_pmix_dataset = (
            args.parent_pmix_dataset or parent_config.dataset
        )
        args.parent_pmix_revision = (
            args.parent_pmix_revision or parent_config.revision
        )
        args.parent_gold_percent = (
            args.parent_gold_percent or parent_config.gold_percent
        )
    required_parent_gold_percent = {60: 80, 40: 60}.get(args.gold_percent)
    if required_parent_gold_percent is not None and parent_config is None:
        args.parent_pmix_dataset = args.parent_pmix_dataset or build_output_dataset(
            args.domain, required_parent_gold_percent
        )
        args.parent_gold_percent = (
            args.parent_gold_percent or required_parent_gold_percent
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

    parent_values = (
        args.parent_pmix_dataset,
        args.parent_pmix_revision,
        args.parent_gold_percent,
    )
    if required_parent_gold_percent is not None and args.parent_pmix_revision is None:
        raise ValueError(
            f"P{args.gold_percent} {args.domain.upper()} cần exact P"
            f"{required_parent_gold_percent} parent revision. Chạy parent trước rồi "
            "truyền --parent-pmix-revision <40-char-SHA>."
        )
    if any(value is not None for value in parent_values):
        if any(value is None for value in parent_values):
            raise ValueError(
                "Parent PMIX cần đủ dataset, exact revision và gold-percent."
            )
        if not args.gold_percent < args.parent_gold_percent < 100:
            raise ValueError(
                "Parent PMIX phải có gold-percent lớn hơn scenario hiện tại."
            )
    elif args.parent_pmix_file:
        raise ValueError(
            "--parent-pmix-file vẫn cần parent dataset/revision/gold-percent "
            "để ghi provenance rõ ràng."
        )
    if required_parent_gold_percent is not None:
        expected_parent_dataset = build_output_dataset(
            args.domain, required_parent_gold_percent
        )
        if args.parent_pmix_dataset != expected_parent_dataset:
            raise ValueError(
                f"P{args.gold_percent} phải kế thừa đúng parent dataset "
                f"P{required_parent_gold_percent}: {expected_parent_dataset}."
            )
        if args.parent_gold_percent != required_parent_gold_percent:
            raise ValueError(
                f"P{args.gold_percent} phải kế thừa P{required_parent_gold_percent}."
            )
    elif any(value is not None for value in parent_values):
        raise ValueError(f"P{args.gold_percent} không dùng parent PMIX.")
    return args


def validate_domain_contract(args):
    """Lock canonical inputs/output and any known exact parent revision."""
    config = DOMAIN_CONFIGS[args.domain]
    actual = (
        args.source_dataset,
        args.source_revision,
        args.scenario_dataset,
        args.scenario_revision,
        args.benchmark_dataset,
        args.benchmark_revision,
        args.output_dataset,
    )
    expected = (
        config.source_dataset,
        config.source_revision,
        config.scenario_dataset,
        config.scenario_revision,
        config.benchmark_dataset,
        config.benchmark_revision,
        build_output_dataset(args.domain, args.gold_percent),
    )
    if actual != expected:
        raise ValueError(
            "Wrapper khóa exact source/scenario/benchmark/output contract cho "
            f"{args.domain.upper()} P{args.gold_percent}: expected={expected}, "
            f"actual={actual}."
        )

    pinned_parent = PARENT_PMIX_CONFIGS.get((args.domain, args.gold_percent))
    if pinned_parent is not None:
        actual_parent = (
            args.parent_pmix_dataset,
            args.parent_pmix_revision,
            args.parent_gold_percent,
        )
        expected_parent = (
            pinned_parent.dataset,
            pinned_parent.revision,
            pinned_parent.gold_percent,
        )
        if actual_parent != expected_parent:
            raise ValueError(
                "Wrapper khóa exact parent PMIX đã audit: "
                f"expected={expected_parent}, actual={actual_parent}."
            )


def validate_hub_revision_pins(args):
    local_core = (
        args.source_file,
        args.scenario_file,
        args.benchmark_train_file,
        args.benchmark_test_file,
    )
    if any(local_core) and not all(local_core):
        raise ValueError(
            "Local smoke test cần đủ source, scenario, benchmark train/test files."
        )
    if not any(local_core):
        revisions = {
            "source": args.source_revision,
            "scenario": args.scenario_revision,
            "benchmark": args.benchmark_revision,
        }
        invalid = {
            name: revision
            for name, revision in revisions.items()
            if not re.fullmatch(r"[0-9a-f]{40}", str(revision or ""))
        }
        if invalid:
            raise ValueError(f"Hub inputs phải pin exact 40-char revisions: {invalid}")
    if args.parent_pmix_dataset and not args.parent_pmix_file:
        if not re.fullmatch(r"[0-9a-f]{40}", str(args.parent_pmix_revision or "")):
            raise ValueError("Parent PMIX phải pin exact 40-char revision.")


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


def source_key(source_row_id):
    return str(source_row_id)


def values_equal(left, right):
    if isinstance(left, float) and isinstance(right, float):
        if np.isnan(left) and np.isnan(right):
            return True
    return left == right


def protected_row_hash(row):
    payload = json.dumps(
        [row.get(field) for field in PARENT_PROTECTED_FIELDS],
        ensure_ascii=False,
        separators=(",", ":"),
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def load_parquet(path):
    return load_dataset("parquet", data_files=str(path), split="train")


def load_parent_pmix(args, token):
    if not args.parent_pmix_dataset:
        return None
    if args.parent_pmix_file:
        return load_parquet(args.parent_pmix_file)
    return load_dataset(
        args.parent_pmix_dataset,
        split=args.parent_pmix_split,
        revision=args.parent_pmix_revision,
        token=token,
    )


def build_parent_contract(parent, args):
    """Validate the pinned parent and keep a compact exact inheritance map."""
    if parent is None:
        return None
    required = {
        "source_row_id",
        "has_gold",
        "gold_percent",
        "scenario",
        "context",
        *D3_FIELDS,
        *PARENT_PROTECTED_FIELDS,
    }
    missing = required.difference(parent.column_names)
    if missing:
        raise ValueError(f"Parent PMIX thiếu columns: {sorted(missing)}")

    protected_hashes = {}
    no_gold_d3 = {}
    expected_parent_scenario = build_scenario_name(args.parent_gold_percent)
    for row in parent:
        key = source_key(row["source_row_id"])
        if key in protected_hashes:
            raise ValueError(f"Parent PMIX trùng source_row_id: {key}")
        if int(row["gold_percent"]) != args.parent_gold_percent:
            raise ValueError(f"Parent PMIX sai gold_percent tại source_row_id={key}.")
        if row["scenario"] != expected_parent_scenario:
            raise ValueError(f"Parent PMIX sai scenario tại source_row_id={key}.")

        protected_hashes[key] = protected_row_hash(row)
        if row["has_gold"]:
            if any(row[field] is not None for field in D3_FIELDS):
                raise ValueError(f"Parent gold row có D3 tại source_row_id={key}.")
            expected_context = combine_documents(
                [row["golden_context"], row["distractor_1"], row["distractor_2"]]
            )
        else:
            if any(row[field] is None for field in D3_FIELDS):
                raise ValueError(f"Parent no-gold row thiếu D3 tại source_row_id={key}.")
            expected_context = combine_documents(
                [row["distractor_1"], row["distractor_2"], row["distractor_3"]]
            )
            if contains_answer(row["distractor_3"], row["answer"]):
                raise ValueError(f"Parent D3 chứa answer tại source_row_id={key}.")
            no_gold_d3[key] = {
                "text": row["distractor_3"],
                "score": row["distractor_3_score"],
                "corpus_index": row["distractor_3_corpus_index"],
                "retrieval_rank": row["distractor_3_retrieval_rank"],
            }
        if row["context"] != expected_context:
            raise ValueError(f"Parent context sai tại source_row_id={key}.")

    expected_no_gold = round(
        len(parent) * (100 - args.parent_gold_percent) / 100
    )
    if len(no_gold_d3) != expected_no_gold:
        raise ValueError(
            "Parent PMIX sai ratio: "
            f"expected no-gold={expected_no_gold:,}, actual={len(no_gold_d3):,}."
        )
    return {
        "rows": len(parent),
        "protected_hashes": protected_hashes,
        "no_gold_d3": no_gold_d3,
    }


def validate_parent_source_alignment(scenario, parent_contract):
    if parent_contract is None:
        return
    scenario_ids = set()
    for row in scenario:
        key = source_key(row["source_row_id"])
        if key in scenario_ids:
            raise ValueError(f"Scenario trùng source_row_id: {key}")
        scenario_ids.add(key)
        if parent_contract["protected_hashes"].get(key) != protected_row_hash(row):
            raise ValueError(
                f"Scenario khác protected Q/G/D1/D2/CoT/Answer của parent tại {key}."
            )
    parent_ids = set(parent_contract["protected_hashes"])
    if scenario_ids != parent_ids:
        raise ValueError(
            "Scenario và parent PMIX không có cùng source cohort: "
            f"scenario_only={len(scenario_ids - parent_ids):,}, "
            f"parent_only={len(parent_ids - scenario_ids):,}."
        )


def select_parent_compatible_smoke_scenario(
    scenario,
    parent_contract,
    amount,
    parent_gold_percent,
    child_gold_percent,
):
    """Select a small cohort that still has exact parent/child PMIX ratios."""
    if amount is None or amount >= len(scenario):
        return scenario
    parent_no_gold_count = round(amount * (100 - parent_gold_percent) / 100)
    child_no_gold_count = round(amount * (100 - child_gold_percent) / 100)
    if child_no_gold_count <= parent_no_gold_count:
        raise ValueError(
            "--amount quá nhỏ để smoke test thể hiện strict parent subset; "
            "hãy tăng amount (khuyến nghị >= 10)."
        )

    parent_no_gold_ids = set(parent_contract["no_gold_d3"])
    no_gold_positions = []
    gold_positions = []
    for position, source_row_id in enumerate(scenario["source_row_id"]):
        target = (
            no_gold_positions
            if source_key(source_row_id) in parent_no_gold_ids
            else gold_positions
        )
        target.append(position)
    selected = (
        no_gold_positions[:parent_no_gold_count]
        + gold_positions[: amount - parent_no_gold_count]
    )
    if len(selected) != amount:
        raise ValueError("Parent không đủ từng stratum cho smoke-test amount.")
    return scenario.select(sorted(selected))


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
        f"{args.embedding_revision[:12]}_"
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
        "embedding_revision": args.embedding_revision,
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


def retrieve_no_gold_d3(
    scenario,
    corpus_contexts,
    index,
    model,
    args,
    prefilled_d3_by_source_id=None,
):
    """Reuse parent D3 first, then mine only the additional no-gold cohort."""
    no_gold_count = round(len(scenario) * (100 - args.gold_percent) / 100)
    prefilled_d3_by_source_id = prefilled_d3_by_source_id or {}
    results = [None] * len(scenario)
    no_gold_positions = set()
    for position, source_row_id in enumerate(scenario["source_row_id"]):
        inherited = prefilled_d3_by_source_id.get(source_key(source_row_id))
        if inherited is None:
            continue
        results[position] = dict(inherited)
        no_gold_positions.add(position)
    if len(no_gold_positions) > no_gold_count:
        raise ValueError(
            "Parent no-gold cohort lớn hơn child no-gold budget: "
            f"parent={len(no_gold_positions):,}, child={no_gold_count:,}."
        )

    candidate_positions = sorted(
        (
            position
            for position in range(len(scenario))
            if position not in no_gold_positions
        ),
        key=lambda position: stable_priority(
            scenario[position]["source_row_id"], args.mix_seed
        ),
    )
    print(
        "D3 inheritance: "
        f"prefilled={len(no_gold_positions):,}; "
        f"additional_required={no_gold_count - len(no_gold_positions):,}."
    )
    if len(no_gold_positions) == no_gold_count:
        return results, no_gold_positions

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
            f"D3 candidate progress: checked={checked:,}/{len(candidate_positions):,}; "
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

        output_row = {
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
            "retrieval_revision": args.embedding_revision,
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
        if getattr(args, "parent_pmix_dataset", None):
            output_row.update(
                {
                    "parent_pmix_dataset": args.parent_pmix_dataset,
                    "parent_pmix_revision": args.parent_pmix_revision,
                    "parent_gold_percent": args.parent_gold_percent,
                }
            )
        output_rows.append(output_row)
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
        if row["retrieval_model"] != args.embedding_model:
            raise AssertionError("Sai retrieval model metadata.")
        if row["retrieval_revision"] != args.embedding_revision:
            raise AssertionError("Sai retrieval revision metadata.")
        if int(row["retrieval_top_k"]) != args.top_k:
            raise AssertionError("Sai retrieval top-k metadata.")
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
        if getattr(args, "parent_pmix_dataset", None):
            if row.get("parent_pmix_dataset") != args.parent_pmix_dataset:
                raise AssertionError("Sai parent PMIX dataset provenance.")
            if row.get("parent_pmix_revision") != args.parent_pmix_revision:
                raise AssertionError("Sai parent PMIX revision provenance.")
            if int(row.get("parent_gold_percent")) != args.parent_gold_percent:
                raise AssertionError("Sai parent PMIX gold-percent provenance.")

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


def validate_parent_inheritance(dataset, parent_contract, args):
    """Prove parent no-gold is a strict subset with byte-equivalent D3 fields."""
    if parent_contract is None:
        return None
    output_ids = set()
    output_no_gold_ids = set()
    parent_no_gold = parent_contract["no_gold_d3"]
    common_ids = set()
    d3_mismatches = {field: 0 for field in D3_FIELDS}

    d3_result_keys = {
        "distractor_3": "text",
        "distractor_3_score": "score",
        "distractor_3_corpus_index": "corpus_index",
        "distractor_3_retrieval_rank": "retrieval_rank",
    }
    for row in dataset:
        key = source_key(row["source_row_id"])
        if key in output_ids:
            raise AssertionError(f"Child PMIX trùng source_row_id: {key}")
        output_ids.add(key)
        expected_hash = parent_contract["protected_hashes"].get(key)
        if expected_hash != protected_row_hash(row):
            raise AssertionError(
                f"Child thay đổi protected Q/G/D1/D2/CoT/Answer tại {key}."
            )
        if not row["has_gold"]:
            output_no_gold_ids.add(key)
        inherited = parent_no_gold.get(key)
        if inherited is None:
            continue
        common_ids.add(key)
        if row["has_gold"]:
            raise AssertionError(f"Child làm mất parent no-gold membership tại {key}.")
        for field, result_key in d3_result_keys.items():
            if not values_equal(row[field], inherited[result_key]):
                d3_mismatches[field] += 1

    parent_ids = set(parent_contract["protected_hashes"])
    if not output_ids <= parent_ids:
        raise AssertionError(
            f"Child có {len(output_ids - parent_ids):,} IDs nằm ngoài parent cohort."
        )
    expected_common = round(
        len(dataset) * (100 - args.parent_gold_percent) / 100
    )
    if len(common_ids) != expected_common:
        raise AssertionError(
            "Child subset không giữ exact parent ratio: "
            f"expected common={expected_common:,}, actual={len(common_ids):,}."
        )
    if not common_ids < output_no_gold_ids:
        raise AssertionError("Parent no-gold IDs phải là strict subset của child no-gold.")
    failures = {field: count for field, count in d3_mismatches.items() if count}
    if failures:
        raise AssertionError(f"Parent/child shared D3 mismatch: {failures}")

    additional = output_no_gold_ids - common_ids
    statistics = {
        "parent_common_no_gold": len(common_ids),
        "additional_child_no_gold": len(additional),
        "child_no_gold": len(output_no_gold_ids),
        "d3_mismatches": d3_mismatches,
    }
    print(f"Parent inheritance validation: PASS; {statistics}")
    return statistics


def main(
    default_gold_percent=GOLD_PERCENT,
    expected_gold_percent=None,
    expected_output_dataset=None,
    expected_parent_dataset=None,
    expected_parent_revision=None,
    expected_parent_gold_percent=None,
    argv=None,
):
    args = finalize_args(parse_args(argv, default_gold_percent))
    validate_domain_contract(args)
    validate_hub_revision_pins(args)
    if (
        expected_gold_percent is not None
        and args.gold_percent != expected_gold_percent
    ):
        raise ValueError(
            f"Wrapper này dành cho P{expected_gold_percent}; nhận "
            f"--gold-percent={args.gold_percent}. Hãy dùng đúng wrapper scenario."
        )
    if (
        expected_output_dataset is not None
        and args.output_dataset != expected_output_dataset
    ):
        raise ValueError(
            "Wrapper khóa exact output dataset để tránh ghi nhầm scenario: "
            f"expected={expected_output_dataset}, actual={args.output_dataset}."
        )
    expected_parent = (
        expected_parent_dataset,
        expected_parent_revision,
        expected_parent_gold_percent,
    )
    actual_parent = (
        args.parent_pmix_dataset,
        args.parent_pmix_revision,
        args.parent_gold_percent,
    )
    if (
        any(value is not None for value in expected_parent)
        and actual_parent != expected_parent
    ):
        raise ValueError(
            "Wrapper khóa exact parent PMIX để giữ nested cohort/D3: "
            f"expected={expected_parent}, actual={actual_parent}."
        )
    token = os.getenv("HF_TOKEN") or os.getenv("HUGGING_FACE_HUB_TOKEN")
    if args.push_to_hub and not token:
        raise ValueError(
            "--push-to-hub cần HF_TOKEN hoặc HUGGING_FACE_HUB_TOKEN."
        )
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
    print(f"Scenario: {args.scenario_name}")
    print(f"Scenario source: {args.scenario_file or args.scenario_dataset}")
    print(f"Canonical split: {args.benchmark_train_file or args.benchmark_dataset}")
    print(f"Corpus source: {args.source_file or args.source_dataset}")
    if args.parent_pmix_dataset:
        print(
            "Pinned parent PMIX: "
            f"{args.parent_pmix_file or args.parent_pmix_dataset}@"
            f"{args.parent_pmix_revision}; P={args.parent_gold_percent}"
        )
    print(
        f"PMIX: {args.gold_percent}% G+D1+D2 / "
        f"{100 - args.gold_percent}% D1+D2+D3 -> original CoT+Answer"
    )

    scenario, canonical_train, canonical_test, source = load_inputs(args, token)
    parent = load_parent_pmix(args, token)
    validate_scenario_schema(scenario)
    scenario = align_to_canonical_train(
        scenario,
        canonical_train,
        canonical_test,
    )
    scenario = clean_quality_rows(scenario, args.min_question_chars)
    parent_contract = build_parent_contract(parent, args)
    validate_parent_source_alignment(scenario, parent_contract)
    if args.amount is not None:
        amount = min(args.amount, len(scenario))
        if parent_contract is None:
            scenario = scenario.select(range(amount))
        else:
            scenario = select_parent_compatible_smoke_scenario(
                scenario,
                parent_contract,
                amount,
                args.parent_gold_percent,
                args.gold_percent,
            )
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
        if parent_contract is not None:
            selected_ids = {source_key(value) for value in scenario["source_row_id"]}
            inherited = len(selected_ids.intersection(parent_contract["no_gold_d3"]))
            expected_inherited = round(
                len(scenario) * (100 - args.parent_gold_percent) / 100
            )
            if inherited != expected_inherited:
                raise AssertionError(
                    "Quality-only cohort không giữ exact parent ratio: "
                    f"expected={expected_inherited}, actual={inherited}."
                )
            print(
                "Parent quality gate: PASS; "
                f"inherited_no_gold={inherited:,}; "
                f"additional_planned={expected_no_gold - inherited:,}."
            )
        return
    corpus_contexts = build_unique_corpus(source, args.corpus_amount)
    print(f"Unique corpus contexts: {len(corpus_contexts):,}")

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
        model,
        corpus_contexts,
        args,
    )
    index = build_faiss_index(corpus_embeddings, args.index_type)
    selected_ids = {source_key(value) for value in scenario["source_row_id"]}
    inherited_d3 = (
        {
            key: value
            for key, value in parent_contract["no_gold_d3"].items()
            if key in selected_ids
        }
        if parent_contract is not None
        else None
    )
    d3_results, no_gold_positions = retrieve_no_gold_d3(
        scenario,
        corpus_contexts,
        index,
        model,
        args,
        prefilled_d3_by_source_id=inherited_d3,
    )
    output = materialize_pmix(scenario, d3_results, no_gold_positions, args)
    validate_output(output, args)
    validate_parent_inheritance(output, parent_contract, args)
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
        commit_info = output.push_to_hub(
            args.output_dataset,
            private=not args.public,
            token=token,
        )
        revision = str(getattr(commit_info, "oid", ""))
        if not re.fullmatch(r"[0-9a-f]{40}", revision):
            raise RuntimeError(
                "Hub push không trả về exact 40-char revision; chưa được phép train."
            )
        print(f"Pushed dataset: {args.output_dataset}@{revision}")
        uploaded = load_dataset(
            args.output_dataset,
            split="train",
            revision=revision,
            token=token,
        )
        validate_output(uploaded, args)
        validate_parent_inheritance(uploaded, parent_contract, args)
        print(
            "Post-push exact-revision reload audit: PASS; "
            f"rows={len(uploaded):,}; revision={revision}."
        )
        print(
            f"Training gate: pin exact revision trên vào P{args.gold_percent} "
            "training wrapper "
            "hoặc truyền --dataset-revision <SHA>."
        )
    else:
        print("Dry run only. Add --push-to-hub to upload the dataset.")


if __name__ == "__main__":
    main()
