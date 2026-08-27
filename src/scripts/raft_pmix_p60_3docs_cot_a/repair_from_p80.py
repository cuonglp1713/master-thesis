"""Repair LAW P60 D3 fields for the no-gold cohort shared with pinned P80.

This is deliberately a metadata/text repair, not a retrieval rerun.  The script
never imports or loads an embedding model or a vector index.  It copies exactly
four D3 fields from every pinned P80 no-gold row into the corresponding pinned
P60 no-gold row, rebuilds ``context`` with the shared PMIX formatter, validates
the complete result, and only then permits a parquet write or Hub push.
"""

import argparse
import hashlib
import json
import math
import os
import re
from dataclasses import asdict, dataclass
from pathlib import Path

from datasets import Dataset, load_dataset

try:
    from ..raft_pmix_3docs_utils import combine_documents
except ImportError:
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from raft_pmix_3docs_utils import combine_documents


P80_DATASET_ID = "strongpear/law_raft_pmix_p80_3docs_cot_a_bge_m3"
P80_REVISION = "8dfb7ac428ebbf1c64efa41e740b76c1eabc2d8c"
P60_DATASET_ID = "strongpear/law_raft_pmix_p60_3docs_cot_a_bge_m3"
P60_BROKEN_REVISION = "ccf963d9bebbf4b2d8730b2d56a9d71337d75b9c"
P100_DATASET_ID = "strongpear/law_q_g_d1_d2_cot_a_bge_m3"
P100_REVISION = "d9705d3141c5305703ac86dfb00eeae00ae17ad5"
CANONICAL_DATASET_ID = (
    "strongpear/law_QA_with_context_95k_samples_benchmark_split_v1"
)
CANONICAL_REVISION = "b2455a28d66befa200ab4030440df1515d6e81e1"
SOURCE_CORPUS_DATASET_ID = "strongpear/law_QA_with_context_95k_samples"
SOURCE_CORPUS_REVISION = "0e1b8a1b515e5369a0584c8e8b546bc911827f03"

EXPECTED_ROWS = 94_219
EXPECTED_GOLD = 56_531
EXPECTED_NO_GOLD = 37_688
EXPECTED_COMMON_NO_GOLD = 18_844
EXPECTED_P60_ONLY_NO_GOLD = 18_844

D3_FIELDS = (
    "distractor_3",
    "distractor_3_score",
    "distractor_3_corpus_index",
    "distractor_3_retrieval_rank",
)
PROTECTED_COMMON_FIELDS = (
    "question",
    "golden_context",
    "distractor_1",
    "distractor_2",
    "CoT",
    "answer",
)
REPAIRABLE_FIELDS = set(D3_FIELDS) | {"context"}
REPAIR_REQUIRED_COLUMNS = {
    "source_row_id",
    "has_gold",
    "context",
    *D3_FIELDS,
    *PROTECTED_COMMON_FIELDS,
}
FULL_AUDIT_COLUMNS = REPAIR_REQUIRED_COLUMNS | {
    "gold_percent",
    "document_count",
    "document_order",
    "target_unchanged_from_source",
    "target_may_reference_removed_gold",
    "retrieval_model",
    "retrieval_top_k",
    "mix_seed",
    "scenario",
    "source_scenario_revision",
    "source_corpus_revision",
    "canonical_benchmark_revision",
}


@dataclass(frozen=True)
class PreRepairAudit:
    rows: int
    gold: int
    no_gold: int
    common_ids: int
    additional_p60_only_ids: int
    common_text_mismatch_before: int
    common_score_mismatch_before: int
    common_index_mismatch_before: int
    common_rank_mismatch_before: int
    common_any_d3_mismatch_before: int
    common_rank_only_mismatch_before: int


@dataclass(frozen=True)
class FullAudit:
    rows: int
    gold: int
    no_gold: int
    target_mismatch: int
    canonical_mismatch: int
    sealed_test_leakage: int
    invalid_documents: int
    invalid_context: int
    invalid_d3_metadata: int
    answer_leakage: int
    invalid_provenance: int
    normalized_duplicates: int
    common_ids: int
    additional_p60_only_ids: int
    common_d3_text_mismatch: int
    common_d3_score_mismatch: int
    common_d3_index_mismatch: int
    common_d3_rank_mismatch: int


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--p80-dataset-id", default=P80_DATASET_ID)
    parser.add_argument("--p80-revision", default=P80_REVISION)
    parser.add_argument("--p80-split", default="train")
    parser.add_argument("--p60-dataset-id", default=P60_DATASET_ID)
    parser.add_argument("--p60-revision", default=P60_BROKEN_REVISION)
    parser.add_argument("--p60-split", default="train")
    parser.add_argument("--p100-dataset-id", default=P100_DATASET_ID)
    parser.add_argument("--p100-revision", default=P100_REVISION)
    parser.add_argument("--p100-split", default="train")
    parser.add_argument("--canonical-dataset-id", default=CANONICAL_DATASET_ID)
    parser.add_argument("--canonical-revision", default=CANONICAL_REVISION)
    parser.add_argument("--canonical-train-split", default="train")
    parser.add_argument("--canonical-test-split", default="test")
    parser.add_argument(
        "--source-corpus-revision",
        default=SOURCE_CORPUS_REVISION,
        help="Expected provenance revision; the source corpus is not loaded.",
    )
    parser.add_argument("--batch-size", type=int, default=2_048)
    parser.add_argument("--output-parquet", default=None)
    parser.add_argument("--push-to-hub", action="store_true")

    # Optional local inputs support an offline, already-downloaded recovery path.
    parser.add_argument("--p80-file", default=None)
    parser.add_argument("--p60-file", default=None)
    parser.add_argument("--p100-file", default=None)
    parser.add_argument("--canonical-train-file", default=None)
    parser.add_argument("--canonical-test-file", default=None)
    args = parser.parse_args(argv)
    if args.batch_size <= 0:
        raise ValueError("--batch-size phải lớn hơn 0.")
    if args.push_to_hub and args.p60_dataset_id != P60_DATASET_ID:
        raise ValueError(
            "Repair P60 LAW chỉ được push vào đúng repo private đã đăng ký: "
            f"{P60_DATASET_ID}."
        )
    return args


def get_hf_token():
    return os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")


def _load_parquet(path):
    return load_dataset("parquet", data_files=str(path), split="train")


def _load_input(file_path, dataset_id, split, revision, token):
    if file_path:
        path = Path(file_path)
        if not path.is_file():
            raise FileNotFoundError(f"Không tìm thấy local input: {path}")
        return _load_parquet(path)
    return load_dataset(
        dataset_id,
        split=split,
        revision=revision,
        token=token,
    )


def _require_columns(dataset, required, label):
    missing = sorted(set(required) - set(dataset.column_names))
    if missing:
        raise ValueError(f"{label} thiếu columns: {missing}")


def _source_key(source_row_id):
    return str(source_row_id)


def _values_equal(left, right):
    if left == right:
        return True
    return (
        isinstance(left, float)
        and isinstance(right, float)
        and math.isnan(left)
        and math.isnan(right)
    )


def normalize_text(value):
    return re.sub(r"\s+", " ", str(value or "")).strip().casefold()


def contains_answer(candidate, answer):
    normalized_answer = normalize_text(answer)
    return len(normalized_answer) >= 12 and normalized_answer in normalize_text(
        candidate
    )


def qa_fingerprint(question, context):
    payload = f"{normalize_text(question)}\n{normalize_text(context)}"
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def target_hash(cot, answer):
    payload = f"{str(cot)}\0{str(answer)}".encode("utf-8")
    return hashlib.sha256(payload).digest()


def training_identity_hash(documents, question, cot, answer):
    digest = hashlib.sha256()
    for value in [*documents, question, cot, answer]:
        digest.update(normalize_text(value).encode("utf-8"))
        digest.update(b"\0")
    return digest.digest()


def build_p80_no_gold_map(dataset, batch_size=2_048):
    _require_columns(
        dataset,
        {"source_row_id", "has_gold", *D3_FIELDS},
        "P80",
    )
    mapping = {}
    for batch in dataset.select_columns(
        ["source_row_id", "has_gold", *D3_FIELDS]
    ).iter(batch_size=batch_size):
        for offset, source_row_id in enumerate(batch["source_row_id"]):
            if bool(batch["has_gold"][offset]):
                continue
            key = _source_key(source_row_id)
            if key in mapping:
                raise AssertionError(f"P80 no-gold source_row_id trùng: {key}")
            values = tuple(batch[field][offset] for field in D3_FIELDS)
            if any(value is None for value in values):
                raise AssertionError(f"P80 no-gold source_row_id={key} thiếu D3.")
            mapping[key] = values
    if not mapping:
        raise AssertionError("P80 không có no-gold row để repair.")
    return mapping


def preflight_p60(dataset, p80_no_gold_map, batch_size=2_048):
    """Validate membership and all common rows before creating any output."""
    _require_columns(dataset, REPAIR_REQUIRED_COLUMNS, "P60")
    seen_ids = set()
    p60_no_gold_ids = set()
    common_found = set()
    mismatch_by_field = {field: 0 for field in D3_FIELDS}
    any_d3_mismatch = 0
    rank_only_mismatch = 0
    gold = 0

    columns = ["source_row_id", "has_gold", *D3_FIELDS]
    for batch in dataset.select_columns(columns).iter(batch_size=batch_size):
        for offset, source_row_id in enumerate(batch["source_row_id"]):
            key = _source_key(source_row_id)
            if key in seen_ids:
                raise AssertionError(f"P60 source_row_id trùng: {key}")
            seen_ids.add(key)
            has_gold = bool(batch["has_gold"][offset])
            gold += int(has_gold)
            if not has_gold:
                p60_no_gold_ids.add(key)
            if key not in p80_no_gold_map:
                continue
            if has_gold:
                raise AssertionError(
                    f"P80 common no-gold source_row_id={key} lại là gold-present ở P60."
                )
            common_found.add(key)
            expected = p80_no_gold_map[key]
            mismatched_fields = []
            for field_index, field in enumerate(D3_FIELDS):
                if not _values_equal(batch[field][offset], expected[field_index]):
                    mismatch_by_field[field] += 1
                    mismatched_fields.append(field)
            any_d3_mismatch += int(bool(mismatched_fields))
            rank_only_mismatch += int(
                mismatched_fields == ["distractor_3_retrieval_rank"]
            )

    missing = set(p80_no_gold_map) - common_found
    if missing:
        preview = ", ".join(sorted(missing)[:5])
        raise AssertionError(
            f"P60 thiếu {len(missing):,} P80 common no-gold IDs (ví dụ: {preview})."
        )
    if not set(p80_no_gold_map) < p60_no_gold_ids:
        raise AssertionError("P80 no-gold IDs phải là strict subset của P60 no-gold IDs.")

    return PreRepairAudit(
        rows=len(dataset),
        gold=gold,
        no_gold=len(dataset) - gold,
        common_ids=len(common_found),
        additional_p60_only_ids=len(p60_no_gold_ids - set(p80_no_gold_map)),
        common_text_mismatch_before=mismatch_by_field["distractor_3"],
        common_score_mismatch_before=mismatch_by_field["distractor_3_score"],
        common_index_mismatch_before=mismatch_by_field[
            "distractor_3_corpus_index"
        ],
        common_rank_mismatch_before=mismatch_by_field[
            "distractor_3_retrieval_rank"
        ],
        common_any_d3_mismatch_before=any_d3_mismatch,
        common_rank_only_mismatch_before=rank_only_mismatch,
    )


def _repair_batch(batch, p80_no_gold_map):
    repaired = {field: list(batch[field]) for field in D3_FIELDS}
    repaired["context"] = list(batch["context"])
    for offset, source_row_id in enumerate(batch["source_row_id"]):
        values = p80_no_gold_map.get(_source_key(source_row_id))
        if values is None:
            continue
        if bool(batch["has_gold"][offset]):
            raise AssertionError(
                f"Common source_row_id={source_row_id} không phải no-gold ở P60."
            )
        for field_index, field in enumerate(D3_FIELDS):
            repaired[field][offset] = values[field_index]
        repaired["context"][offset] = combine_documents(
            [
                batch["distractor_1"][offset],
                batch["distractor_2"][offset],
                repaired["distractor_3"][offset],
            ]
        )
    return repaired


def repair_p60_dataset(dataset, p80_no_gold_map, batch_size=2_048):
    """Overwrite all shared P80 no-gold D3 values via memory-safe batches."""
    preflight = preflight_p60(dataset, p80_no_gold_map, batch_size)
    repaired = dataset.map(
        _repair_batch,
        batched=True,
        batch_size=batch_size,
        writer_batch_size=batch_size,
        fn_kwargs={"p80_no_gold_map": p80_no_gold_map},
        load_from_cache_file=False,
        desc="Repairing pinned P80 no-gold D3 fields in P60",
    )
    return repaired, preflight


def validate_exact_repair(
    original,
    repaired,
    p80_no_gold_map,
    batch_size=2_048,
):
    """Prove that only the five allowed fields changed and every copy is exact."""
    if original.column_names != repaired.column_names:
        raise AssertionError("Repair làm thay đổi P60 schema hoặc column order.")
    if len(original) != len(repaired):
        raise AssertionError("Repair làm thay đổi số row P60.")

    common_seen = set()
    for before_batch, after_batch in zip(
        original.iter(batch_size=batch_size),
        repaired.iter(batch_size=batch_size),
    ):
        row_count = len(before_batch["source_row_id"])
        if len(after_batch["source_row_id"]) != row_count:
            raise AssertionError("Repair làm thay đổi batch row count.")
        for offset in range(row_count):
            key = _source_key(before_batch["source_row_id"][offset])
            if after_batch["source_row_id"][offset] != before_batch["source_row_id"][offset]:
                raise AssertionError("Repair làm thay đổi source_row_id/order.")
            expected_d3 = p80_no_gold_map.get(key)
            if expected_d3 is None:
                for column in original.column_names:
                    if not _values_equal(
                        before_batch[column][offset], after_batch[column][offset]
                    ):
                        raise AssertionError(
                            f"Non-common source_row_id={key} bị sửa field={column}."
                        )
                continue

            common_seen.add(key)
            for column in original.column_names:
                if column in REPAIRABLE_FIELDS:
                    continue
                if not _values_equal(
                    before_batch[column][offset], after_batch[column][offset]
                ):
                    raise AssertionError(
                        f"Common source_row_id={key} bị sửa protected field={column}."
                    )
            for field_index, field in enumerate(D3_FIELDS):
                if not _values_equal(
                    after_batch[field][offset], expected_d3[field_index]
                ):
                    raise AssertionError(
                        f"Common source_row_id={key} chưa exact-match field={field}."
                    )
            expected_context = combine_documents(
                [
                    after_batch["distractor_1"][offset],
                    after_batch["distractor_2"][offset],
                    after_batch["distractor_3"][offset],
                ]
            )
            if after_batch["context"][offset] != expected_context:
                raise AssertionError(
                    f"Common source_row_id={key} có context chưa rebuild đúng."
                )

    missing = set(p80_no_gold_map) - common_seen
    if missing:
        raise AssertionError(f"Repair validation bỏ sót {len(missing):,} common IDs.")


def _build_target_map(dataset, batch_size):
    _require_columns(dataset, {"source_row_id", "CoT", "answer"}, "P100")
    mapping = {}
    for batch in dataset.select_columns(
        ["source_row_id", "CoT", "answer"]
    ).iter(batch_size=batch_size):
        for source_row_id, cot, answer in zip(
            batch["source_row_id"], batch["CoT"], batch["answer"]
        ):
            key = _source_key(source_row_id)
            if key in mapping:
                raise AssertionError(f"P100 source_row_id trùng: {key}")
            mapping[key] = target_hash(cot, answer)
    return mapping


def _build_canonical_map(dataset, label, batch_size):
    _require_columns(
        dataset,
        {"source_row_id", "question", "context"},
        label,
    )
    mapping = {}
    for batch in dataset.select_columns(
        ["source_row_id", "question", "context"]
    ).iter(batch_size=batch_size):
        for source_row_id, question, context in zip(
            batch["source_row_id"], batch["question"], batch["context"]
        ):
            key = _source_key(source_row_id)
            if key in mapping:
                raise AssertionError(f"{label} source_row_id trùng: {key}")
            mapping[key] = qa_fingerprint(question, context)
    return mapping


def audit_repaired_dataset(
    repaired,
    p80_no_gold_map,
    p100,
    canonical_train,
    canonical_test,
    source_corpus_revision=SOURCE_CORPUS_REVISION,
    batch_size=2_048,
    enforce_law_counts=True,
):
    """Run the complete LAW post-repair audit before any output mutation."""
    _require_columns(repaired, FULL_AUDIT_COLUMNS, "Repaired P60")
    source_targets = _build_target_map(p100, batch_size)
    canonical_train_map = _build_canonical_map(
        canonical_train, "canonical[train]", batch_size
    )
    canonical_test_map = _build_canonical_map(
        canonical_test, "canonical[test]", batch_size
    )
    test_ids = set(canonical_test_map)
    test_qg = set(canonical_test_map.values())

    counters = {
        "gold": 0,
        "no_gold": 0,
        "target_mismatch": 0,
        "canonical_mismatch": 0,
        "sealed_test_leakage": 0,
        "invalid_documents": 0,
        "invalid_context": 0,
        "invalid_d3_metadata": 0,
        "answer_leakage": 0,
        "invalid_provenance": 0,
    }
    common_d3_mismatch = {field: 0 for field in D3_FIELDS}
    seen_ids = set()
    no_gold_ids = set()
    training_identities = set()
    normalized_duplicates = 0

    for batch in repaired.iter(batch_size=batch_size):
        row_count = len(batch["source_row_id"])
        for offset in range(row_count):
            row = {column: batch[column][offset] for column in batch}
            key = _source_key(row["source_row_id"])
            if key in seen_ids:
                raise AssertionError(f"Repaired P60 source_row_id trùng: {key}")
            seen_ids.add(key)
            has_gold = bool(row["has_gold"])
            counters["gold" if has_gold else "no_gold"] += 1
            if not has_gold:
                no_gold_ids.add(key)

            if has_gold:
                documents = [
                    row["golden_context"],
                    row["distractor_1"],
                    row["distractor_2"],
                ]
                expected_order = "G,D1,D2"
                if any(row[field] is not None for field in D3_FIELDS):
                    counters["invalid_d3_metadata"] += 1
                distractors = documents[1:]
            else:
                documents = [
                    row["distractor_1"],
                    row["distractor_2"],
                    row["distractor_3"],
                ]
                expected_order = "D1,D2,D3"
                if any(row[field] is None for field in D3_FIELDS):
                    counters["invalid_d3_metadata"] += 1
                distractors = documents

            normalized_documents = [normalize_text(value) for value in documents]
            if any(not value for value in normalized_documents) or len(
                set(normalized_documents)
            ) != 3:
                counters["invalid_documents"] += 1
            if row["context"] != combine_documents(documents):
                counters["invalid_context"] += 1
            if row["document_order"] != expected_order:
                counters["invalid_context"] += 1
            if any(contains_answer(document, row["answer"]) for document in distractors):
                counters["answer_leakage"] += 1

            if source_targets.get(key) != target_hash(row["CoT"], row["answer"]):
                counters["target_mismatch"] += 1
            qg = qa_fingerprint(row["question"], row["golden_context"])
            if canonical_train_map.get(key) != qg:
                counters["canonical_mismatch"] += 1
            if key in test_ids or qg in test_qg:
                counters["sealed_test_leakage"] += 1

            provenance_ok = (
                row["scenario"] == "RAFT_PMIX_P60_3DOCS_CoT_A"
                and int(row["gold_percent"]) == 60
                and int(row["document_count"]) == 3
                and bool(row["target_unchanged_from_source"])
                and bool(row["target_may_reference_removed_gold"]) == (not has_gold)
                and row["retrieval_model"] == "BAAI/bge-m3"
                and int(row["retrieval_top_k"]) == 10
                and int(row["mix_seed"]) == 17
                and row["source_scenario_revision"] == P100_REVISION
                and row["source_corpus_revision"] == source_corpus_revision
                and row["canonical_benchmark_revision"] == CANONICAL_REVISION
            )
            if not provenance_ok:
                counters["invalid_provenance"] += 1

            expected_d3 = p80_no_gold_map.get(key)
            if expected_d3 is not None:
                for field_index, field in enumerate(D3_FIELDS):
                    if not _values_equal(row[field], expected_d3[field_index]):
                        common_d3_mismatch[field] += 1

            identity = training_identity_hash(
                documents, row["question"], row["CoT"], row["answer"]
            )
            normalized_duplicates += int(identity in training_identities)
            training_identities.add(identity)

    common_ids = set(p80_no_gold_map)
    if not common_ids < no_gold_ids:
        raise AssertionError("P80 no-gold IDs không là strict subset của repaired P60.")
    additional_ids = no_gold_ids - common_ids

    error_values = {
        **{
            name: value
            for name, value in counters.items()
            if name not in {"gold", "no_gold"}
        },
        **{f"common_{field}_mismatch": value for field, value in common_d3_mismatch.items()},
    }
    failures = {name: value for name, value in error_values.items() if value}
    if failures:
        raise AssertionError(f"Full repaired P60 audit failures: {failures}")

    expected_no_gold = round(len(repaired) * 0.40)
    if counters["no_gold"] != expected_no_gold:
        raise AssertionError(
            "Repaired dataset không giữ exact P60 ratio: "
            f"expected no_gold={expected_no_gold:,}, "
            f"actual={counters['no_gold']:,}."
        )

    if enforce_law_counts:
        expected = {
            "rows": EXPECTED_ROWS,
            "gold": EXPECTED_GOLD,
            "no_gold": EXPECTED_NO_GOLD,
            "common_ids": EXPECTED_COMMON_NO_GOLD,
            "additional_p60_only_ids": EXPECTED_P60_ONLY_NO_GOLD,
        }
        actual = {
            "rows": len(repaired),
            "gold": counters["gold"],
            "no_gold": counters["no_gold"],
            "common_ids": len(common_ids),
            "additional_p60_only_ids": len(additional_ids),
        }
        if actual != expected:
            raise AssertionError(
                f"LAW repaired P60 count contract sai: expected={expected}, actual={actual}."
            )

    return FullAudit(
        rows=len(repaired),
        gold=counters["gold"],
        no_gold=counters["no_gold"],
        target_mismatch=0,
        canonical_mismatch=0,
        sealed_test_leakage=0,
        invalid_documents=0,
        invalid_context=0,
        invalid_d3_metadata=0,
        answer_leakage=0,
        invalid_provenance=0,
        normalized_duplicates=normalized_duplicates,
        common_ids=len(common_ids),
        additional_p60_only_ids=len(additional_ids),
        common_d3_text_mismatch=common_d3_mismatch["distractor_3"],
        common_d3_score_mismatch=common_d3_mismatch["distractor_3_score"],
        common_d3_index_mismatch=common_d3_mismatch[
            "distractor_3_corpus_index"
        ],
        common_d3_rank_mismatch=common_d3_mismatch[
            "distractor_3_retrieval_rank"
        ],
    )


def _validate_default_revision_contract(args):
    """Prevent accidental audit/push under a false pinned-provenance claim."""
    expected = {
        "p80_dataset_id": P80_DATASET_ID,
        "p80_revision": P80_REVISION,
        "p60_dataset_id": P60_DATASET_ID,
        "p60_revision": P60_BROKEN_REVISION,
        "p100_dataset_id": P100_DATASET_ID,
        "p100_revision": P100_REVISION,
        "canonical_dataset_id": CANONICAL_DATASET_ID,
        "canonical_revision": CANONICAL_REVISION,
        "source_corpus_revision": SOURCE_CORPUS_REVISION,
    }
    actual = {name: getattr(args, name) for name in expected}
    if actual != expected:
        raise ValueError(
            "Full LAW repair bắt buộc dùng exact pinned inputs. "
            f"expected={expected}, actual={actual}."
        )


def _extract_commit_revision(commit_info):
    revision = getattr(commit_info, "oid", None)
    revision = str(revision) if revision else ""
    if not re.fullmatch(r"[0-9a-f]{40}", revision):
        raise RuntimeError(
            "Hub push không trả về exact 40-char commit revision; không thể pin dataset."
        )
    if revision == P60_BROKEN_REVISION:
        raise RuntimeError("Hub push không tạo revision mới; từ chối đánh dấu repaired.")
    return revision


def _print_audit(label, audit):
    print(f"{label}: {json.dumps(asdict(audit), ensure_ascii=False, sort_keys=True)}")


def main(argv=None):
    args = parse_args(argv)
    _validate_default_revision_contract(args)
    token = get_hf_token()
    if args.push_to_hub and not token:
        raise ValueError(
            "--push-to-hub cần HF_TOKEN hoặc HUGGING_FACE_HUB_TOKEN trong environment."
        )

    print(f"Pinned P80: {args.p80_dataset_id}@{args.p80_revision}")
    print(f"Pinned broken P60: {args.p60_dataset_id}@{args.p60_revision}")
    print(f"Pinned P100: {args.p100_dataset_id}@{args.p100_revision}")
    print(
        f"Pinned canonical: {args.canonical_dataset_id}@{args.canonical_revision}"
    )
    print("Repair mode: copy pinned D3 only; no embedding model; no retrieval index.")

    p80 = _load_input(
        args.p80_file,
        args.p80_dataset_id,
        args.p80_split,
        args.p80_revision,
        token,
    )
    p60 = _load_input(
        args.p60_file,
        args.p60_dataset_id,
        args.p60_split,
        args.p60_revision,
        token,
    )
    p100 = _load_input(
        args.p100_file,
        args.p100_dataset_id,
        args.p100_split,
        args.p100_revision,
        token,
    )
    canonical_train = _load_input(
        args.canonical_train_file,
        args.canonical_dataset_id,
        args.canonical_train_split,
        args.canonical_revision,
        token,
    )
    canonical_test = _load_input(
        args.canonical_test_file,
        args.canonical_dataset_id,
        args.canonical_test_split,
        args.canonical_revision,
        token,
    )

    p80_no_gold_map = build_p80_no_gold_map(p80, args.batch_size)
    repaired, preflight = repair_p60_dataset(
        p60, p80_no_gold_map, args.batch_size
    )
    _print_audit("Pre-repair mismatch audit", preflight)
    validate_exact_repair(p60, repaired, p80_no_gold_map, args.batch_size)
    full_audit = audit_repaired_dataset(
        repaired,
        p80_no_gold_map,
        p100,
        canonical_train,
        canonical_test,
        source_corpus_revision=args.source_corpus_revision,
        batch_size=args.batch_size,
        enforce_law_counts=True,
    )
    _print_audit("Post-repair full audit PASS", full_audit)

    if args.output_parquet:
        output_path = Path(args.output_parquet)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        repaired.to_parquet(output_path)
        print(f"Saved validated repaired parquet: {output_path}")

    if not args.push_to_hub:
        print("Dry run complete. Add --push-to-hub after reviewing the full audit.")
        return None

    commit_info = repaired.push_to_hub(
        P60_DATASET_ID,
        private=True,
        token=token,
        commit_message=(
            "Repair shared P80/P60 no-gold D3 determinism from pinned P80 revision"
        ),
    )
    repaired_revision = _extract_commit_revision(commit_info)
    print(f"New repaired P60 revision: {repaired_revision}")

    # Reload the exact new Hub commit and repeat both the copy and full audits.
    remote_repaired = load_dataset(
        P60_DATASET_ID,
        split=args.p60_split,
        revision=repaired_revision,
        token=token,
    )
    validate_exact_repair(p60, remote_repaired, p80_no_gold_map, args.batch_size)
    remote_audit = audit_repaired_dataset(
        remote_repaired,
        p80_no_gold_map,
        p100,
        canonical_train,
        canonical_test,
        source_corpus_revision=args.source_corpus_revision,
        batch_size=args.batch_size,
        enforce_law_counts=True,
    )
    _print_audit("Remote pinned post-push audit PASS", remote_audit)
    print(
        "TRAINING-READY dataset: "
        f"{P60_DATASET_ID}@{repaired_revision}"
    )
    return repaired_revision


if __name__ == "__main__":
    main()
