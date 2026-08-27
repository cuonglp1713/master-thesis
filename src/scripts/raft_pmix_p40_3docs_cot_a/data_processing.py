"""Create LAW RAFT PMIX P40: 40% G+D1+D2 / 60% D1+D2+D3 -> CoT+A.

The exact repaired P60 revision is the parent.  Its 40% no-gold cohort and all
four D3 fields are copied unchanged; BGE-M3 retrieves D3 only for the additional
20% no-gold cohort.  This prevents the cross-scenario drift found before the P60
repair.

Memory-safe smoke test (use local fixtures for parent/scenario/canonical/source):
    python src/scripts/raft_pmix_p40_3docs_cot_a/data_processing.py \
        --domain law --amount 10 --corpus-amount 64 --device cpu \
        --index-type flat --output-parquet /tmp/law_p40_smoke.parquet

Full LAW run:
    HF_TOKEN=... CUDA_VISIBLE_DEVICES=0 python \
        src/scripts/raft_pmix_p40_3docs_cot_a/data_processing.py \
        --domain law --device cuda --push-to-hub

Default output:
    strongpear/law_raft_pmix_p40_3docs_cot_a_bge_m3
"""

try:
    from ..data_processing_raft_pmix_3docs_common import *  # noqa: F403
    from ..data_processing_raft_pmix_3docs_common import main as _common_main
except ImportError:
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from data_processing_raft_pmix_3docs_common import *  # noqa: F403
    from data_processing_raft_pmix_3docs_common import main as _common_main


GOLD_PERCENT = 40
SCENARIO = build_scenario_name(GOLD_PERCENT)  # noqa: F405
PARENT_GOLD_PERCENT = 60
PARENT_PMIX_DATASET = "strongpear/law_raft_pmix_p60_3docs_cot_a_bge_m3"
PARENT_PMIX_REVISION = "e7f09e8d45b3ccbd31fb82017bff63b730ecc24a"
OUTPUT_DATASET = "strongpear/law_raft_pmix_p40_3docs_cot_a_bge_m3"


def main(argv=None):
    return _common_main(
        default_gold_percent=GOLD_PERCENT,
        expected_gold_percent=GOLD_PERCENT,
        expected_output_dataset=OUTPUT_DATASET,
        expected_parent_dataset=PARENT_PMIX_DATASET,
        expected_parent_revision=PARENT_PMIX_REVISION,
        expected_parent_gold_percent=PARENT_GOLD_PERCENT,
        argv=argv,
    )


if __name__ == "__main__":
    main()
