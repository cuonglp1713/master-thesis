"""Tạo RAFT PMIX P80: 80% G+D1+D2 và 20% D1+D2+D3 -> CoT+Answer.

Smoke test LAW:
    python src/scripts/raft_pmix_p80_3docs_cot_a/data_processing.py \
        --domain law --amount 10 --corpus-amount 64 --device cpu \
        --index-type flat --output-parquet /tmp/law_p80_smoke.parquet

Full run:
    HF_TOKEN=... python \
        src/scripts/raft_pmix_p80_3docs_cot_a/data_processing.py \
        --domain law --device cuda --push-to-hub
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


GOLD_PERCENT = 80
SCENARIO = build_scenario_name(GOLD_PERCENT)  # noqa: F405


def main(argv=None):
    return _common_main(
        default_gold_percent=GOLD_PERCENT,
        expected_gold_percent=GOLD_PERCENT,
        argv=argv,
    )


if __name__ == "__main__":
    main()
