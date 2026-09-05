import unittest

from datasets import Dataset, DatasetDict

from src.benchmark.build_golden_benchmark import (
    BENCHMARK_VERSION,
    CANONICAL_SOURCES,
    CANONICAL_SPLIT_VERSION,
    build_unified_benchmark,
    qa_fingerprint,
    qg_identity,
    validate_unified_benchmark,
)


def make_canonical_dataset(domain, size=10, reverse=False):
    rows = []
    for index in range(size):
        context = f"Golden context {domain} duy nhất số {index}."
        question = f"Câu hỏi {domain} duy nhất số {index}?"
        cot = f"Lập luận tham chiếu {domain} số {index}."
        answer = f"Đáp án tham chiếu {domain} số {index}."
        fingerprint = qa_fingerprint(domain, context, question, cot, answer)
        rows.append(
            {
                "benchmark_id": f"{domain}-{fingerprint[:20]}",
                "source_row_id": index,
                "domain": domain,
                "question": question,
                "context": context,
                "CoT": cot,
                "answer": answer,
                "qg_identity_sha256": qg_identity(domain, context, question),
                "qa_fingerprint_sha256": fingerprint,
                "split_version": CANONICAL_SPLIT_VERSION,
            }
        )
    if reverse:
        rows.reverse()
    return Dataset.from_list(rows)


def make_sources(size=10, reverse=False):
    return {
        domain: make_canonical_dataset(domain, size=size, reverse=reverse)
        for domain in CANONICAL_SOURCES
    }


class BuildGoldenBenchmarkTest(unittest.TestCase):
    def test_builds_six_disjoint_splits_and_preserves_union(self):
        sources = make_sources()
        benchmark = build_unified_benchmark(
            sources, calibration_size=2, final_size=8, seed=123
        )

        self.assertEqual(
            set(benchmark),
            {
                "law_calibration",
                "law_final",
                "medical_calibration",
                "medical_final",
                "wiki_calibration",
                "wiki_final",
            },
        )
        for domain, source in sources.items():
            calibration = benchmark[f"{domain}_calibration"]
            final = benchmark[f"{domain}_final"]
            self.assertEqual(len(calibration), 2)
            self.assertEqual(len(final), 8)
            calibration_ids = set(calibration["benchmark_id"])
            final_ids = set(final["benchmark_id"])
            self.assertFalse(calibration_ids & final_ids)
            self.assertEqual(
                calibration_ids | final_ids, set(source["benchmark_id"])
            )
            self.assertEqual(set(calibration["benchmark_subset"]), {"calibration"})
            self.assertEqual(set(final["benchmark_subset"]), {"final"})
            self.assertTrue(
                all(value == BENCHMARK_VERSION for value in final["benchmark_version"])
            )

    def test_split_is_deterministic_when_source_order_changes(self):
        first = build_unified_benchmark(
            make_sources(reverse=False), calibration_size=2, final_size=8, seed=456
        )
        second = build_unified_benchmark(
            make_sources(reverse=True), calibration_size=2, final_size=8, seed=456
        )
        for split in first:
            self.assertEqual(first[split].to_list(), second[split].to_list())

    def test_rejects_wrong_size_duplicate_and_corrupt_fingerprint(self):
        sources = make_sources()
        with self.assertRaisesRegex(ValueError, "phải có đúng"):
            build_unified_benchmark(
                sources, calibration_size=2, final_size=7, seed=123
            )

        duplicate_rows = sources["law"].to_list()
        duplicate_rows[-1] = dict(duplicate_rows[0])
        duplicate_sources = dict(sources)
        duplicate_sources["law"] = Dataset.from_list(duplicate_rows)
        with self.assertRaisesRegex(ValueError, "benchmark_id bị trùng"):
            build_unified_benchmark(
                duplicate_sources, calibration_size=2, final_size=8, seed=123
            )

        corrupt_rows = sources["wiki"].to_list()
        corrupt_rows[0]["answer"] = "Đáp án đã bị sửa nhưng hash chưa đổi."
        corrupt_sources = dict(sources)
        corrupt_sources["wiki"] = Dataset.from_list(corrupt_rows)
        with self.assertRaisesRegex(ValueError, "qa_fingerprint_sha256"):
            build_unified_benchmark(
                corrupt_sources, calibration_size=2, final_size=8, seed=123
            )

    def test_validator_detects_output_content_or_provenance_drift(self):
        sources = make_sources()
        benchmark = build_unified_benchmark(
            sources, calibration_size=2, final_size=8, seed=789
        )
        rows = benchmark["medical_final"].to_list()
        rows[0]["golden_context"] = "Context output bị thay đổi."
        tampered = DatasetDict(dict(benchmark))
        tampered["medical_final"] = Dataset.from_list(rows)

        with self.assertRaisesRegex(AssertionError, "lệch canonical"):
            validate_unified_benchmark(
                tampered,
                sources,
                calibration_size=2,
                final_size=8,
                seed=789,
            )


if __name__ == "__main__":
    unittest.main()
