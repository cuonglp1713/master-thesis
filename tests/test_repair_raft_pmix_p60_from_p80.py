import ast
import unittest
from pathlib import Path

from datasets import Dataset

from src.scripts.raft_pmix_3docs_utils import combine_documents
from src.scripts.raft_pmix_p60_3docs_cot_a.repair_from_p80 import (
    CANONICAL_DATASET_ID,
    CANONICAL_REVISION,
    P100_DATASET_ID,
    P100_REVISION,
    P60_BROKEN_REVISION,
    P60_DATASET_ID,
    P80_DATASET_ID,
    P80_REVISION,
    SOURCE_CORPUS_REVISION,
    audit_repaired_dataset,
    build_p80_no_gold_map,
    parse_args,
    repair_p60_dataset,
    validate_exact_repair,
)


def make_p60_row(index, has_gold):
    golden = f"Golden legal context {index}"
    d1 = f"Distractor one {index}"
    d2 = f"Distractor two {index}"
    d3 = None if has_gold else f"P60 distractor three {index}"
    documents = [golden, d1, d2] if has_gold else [d1, d2, d3]
    return {
        "source_row_id": index,
        "question": f"Câu hỏi pháp luật đủ dài số {index}?",
        "golden_context": golden,
        "distractor_1": d1,
        "distractor_2": d2,
        "distractor_3": d3,
        "context": combine_documents(documents),
        "CoT": f"Suy luận gốc không đổi {index}",
        "answer": f"Đáp án gốc đủ dài {index}",
        "has_gold": has_gold,
        "gold_percent": 60,
        "document_count": 3,
        "document_order": "G,D1,D2" if has_gold else "D1,D2,D3",
        "target_unchanged_from_source": True,
        "target_may_reference_removed_gold": not has_gold,
        "distractor_3_score": None if has_gold else 0.50 + index / 100,
        "distractor_3_corpus_index": None if has_gold else 300 + index,
        "distractor_3_retrieval_rank": None if has_gold else 4,
        "retrieval_model": "BAAI/bge-m3",
        "retrieval_top_k": 10,
        "mix_seed": 17,
        "scenario": "RAFT_PMIX_P60_3DOCS_CoT_A",
        "source_scenario_revision": P100_REVISION,
        "source_corpus_revision": SOURCE_CORPUS_REVISION,
        "canonical_benchmark_revision": CANONICAL_REVISION,
        "p60_membership_marker": f"keep-{index}",
    }


def make_p80_no_gold(index):
    return {
        "source_row_id": index,
        "has_gold": False,
        "distractor_3": f"Pinned P80 distractor three {index}",
        "distractor_3_score": 0.80 + index / 100,
        "distractor_3_corpus_index": 800 + index,
        "distractor_3_retrieval_rank": 3,
    }


class RepairP60FromP80Test(unittest.TestCase):
    def make_repair_fixture(self):
        p80 = Dataset.from_list([make_p80_no_gold(1), make_p80_no_gold(2)])
        rows = [
            make_p60_row(1, False),
            make_p60_row(2, False),
            make_p60_row(3, False),
            make_p60_row(4, True),
        ]
        # One prompt/text mismatch and one rank-only mismatch.
        rows[0]["distractor_3_score"] = make_p80_no_gold(1)[
            "distractor_3_score"
        ]
        rows[0]["distractor_3_corpus_index"] = make_p80_no_gold(1)[
            "distractor_3_corpus_index"
        ]
        rows[0]["distractor_3_retrieval_rank"] = make_p80_no_gold(1)[
            "distractor_3_retrieval_rank"
        ]
        rows[1]["distractor_3"] = make_p80_no_gold(2)["distractor_3"]
        rows[1]["distractor_3_score"] = make_p80_no_gold(2)[
            "distractor_3_score"
        ]
        rows[1]["distractor_3_corpus_index"] = make_p80_no_gold(2)[
            "distractor_3_corpus_index"
        ]
        rows[1]["context"] = combine_documents(
            [rows[1]["distractor_1"], rows[1]["distractor_2"], rows[1]["distractor_3"]]
        )
        return p80, Dataset.from_list(rows)

    def test_text_and_rank_only_mismatches_are_both_repaired_exactly(self):
        p80, p60 = self.make_repair_fixture()
        p80_map = build_p80_no_gold_map(p80, batch_size=2)
        before_by_id = {
            row["source_row_id"]: dict(row) for row in p60
        }

        repaired, preflight = repair_p60_dataset(p60, p80_map, batch_size=2)
        validate_exact_repair(p60, repaired, p80_map, batch_size=2)
        repaired_by_id = {
            row["source_row_id"]: dict(row) for row in repaired
        }

        self.assertEqual(preflight.common_text_mismatch_before, 1)
        self.assertEqual(preflight.common_rank_mismatch_before, 1)
        self.assertEqual(preflight.common_any_d3_mismatch_before, 2)
        self.assertEqual(preflight.common_rank_only_mismatch_before, 1)
        for source_row_id in (1, 2):
            expected = make_p80_no_gold(source_row_id)
            row = repaired_by_id[source_row_id]
            for field in (
                "distractor_3",
                "distractor_3_score",
                "distractor_3_corpus_index",
                "distractor_3_retrieval_rank",
            ):
                self.assertEqual(row[field], expected[field])
            self.assertEqual(
                row["context"],
                combine_documents(
                    [row["distractor_1"], row["distractor_2"], row["distractor_3"]]
                ),
            )
            for field in (
                "question",
                "golden_context",
                "distractor_1",
                "distractor_2",
                "CoT",
                "answer",
                "p60_membership_marker",
            ):
                self.assertEqual(row[field], before_by_id[source_row_id][field])

        # P60-only no-gold and gold-present rows are byte-for-byte equivalent
        # at the Dataset scalar level.
        self.assertEqual(repaired_by_id[3], before_by_id[3])
        self.assertEqual(repaired_by_id[4], before_by_id[4])

    def test_missing_common_id_fails_loudly(self):
        p80, p60 = self.make_repair_fixture()
        p60 = p60.filter(lambda row: row["source_row_id"] != 2)
        with self.assertRaisesRegex(AssertionError, "P60 thiếu 1 P80 common"):
            repair_p60_dataset(p60, build_p80_no_gold_map(p80), batch_size=2)

    def test_common_id_that_is_gold_present_fails_loudly(self):
        p80, p60 = self.make_repair_fixture()
        rows = [dict(row) for row in p60]
        rows[0] = make_p60_row(1, True)
        with self.assertRaisesRegex(AssertionError, "gold-present ở P60"):
            repair_p60_dataset(
                Dataset.from_list(rows),
                build_p80_no_gold_map(p80),
                batch_size=2,
            )

    def test_full_synthetic_post_repair_audit(self):
        # Exact synthetic P60: 10 rows = 6 gold + 4 no-gold.  P80 common
        # no-gold IDs are a strict subset with two additional P60-only IDs.
        rows = [make_p60_row(index, index >= 5) for index in range(1, 11)]
        p60 = Dataset.from_list(rows)
        p80 = Dataset.from_list([make_p80_no_gold(1), make_p80_no_gold(2)])
        p80_map = build_p80_no_gold_map(p80)
        repaired, _ = repair_p60_dataset(p60, p80_map)
        p100 = Dataset.from_list(
            [
                {
                    "source_row_id": row["source_row_id"],
                    "CoT": row["CoT"],
                    "answer": row["answer"],
                }
                for row in rows
            ]
        )
        canonical_train = Dataset.from_list(
            [
                {
                    "source_row_id": row["source_row_id"],
                    "question": row["question"],
                    "context": row["golden_context"],
                }
                for row in rows
            ]
        )
        canonical_test = Dataset.from_list(
            [{"source_row_id": 99, "question": "sealed", "context": "sealed gold"}]
        )

        audit = audit_repaired_dataset(
            repaired,
            p80_map,
            p100,
            canonical_train,
            canonical_test,
            enforce_law_counts=False,
        )
        self.assertEqual((audit.rows, audit.gold, audit.no_gold), (10, 6, 4))
        self.assertEqual(audit.common_ids, 2)
        self.assertEqual(audit.additional_p60_only_ids, 2)
        self.assertEqual(audit.common_d3_text_mismatch, 0)
        self.assertEqual(audit.common_d3_score_mismatch, 0)
        self.assertEqual(audit.common_d3_index_mismatch, 0)
        self.assertEqual(audit.common_d3_rank_mismatch, 0)

    def test_cli_defaults_pin_all_exact_revisions_and_repo(self):
        args = parse_args([])
        self.assertEqual(args.p80_dataset_id, P80_DATASET_ID)
        self.assertEqual(args.p80_revision, P80_REVISION)
        self.assertEqual(args.p60_dataset_id, P60_DATASET_ID)
        self.assertEqual(args.p60_revision, P60_BROKEN_REVISION)
        self.assertEqual(args.p100_dataset_id, P100_DATASET_ID)
        self.assertEqual(args.p100_revision, P100_REVISION)
        self.assertEqual(args.canonical_dataset_id, CANONICAL_DATASET_ID)
        self.assertEqual(args.canonical_revision, CANONICAL_REVISION)
        self.assertEqual(args.source_corpus_revision, SOURCE_CORPUS_REVISION)

    def test_repair_import_graph_has_no_embedding_or_vector_index_dependency(self):
        paths = [
            Path("src/scripts/raft_pmix_p60_3docs_cot_a/repair_from_p80.py"),
            Path("src/scripts/raft_pmix_3docs_utils.py"),
        ]
        forbidden = {"sentence_transformers", "faiss"}
        imported_roots = set()
        for path in paths:
            tree = ast.parse(path.read_text(encoding="utf-8"))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    imported_roots.update(alias.name.split(".")[0] for alias in node.names)
                elif isinstance(node, ast.ImportFrom) and node.module:
                    imported_roots.add(node.module.split(".")[0])
        self.assertTrue(forbidden.isdisjoint(imported_roots))


if __name__ == "__main__":
    unittest.main()
