"""Build LAW S5: Q + G + D1 + D2 + D3 + D4 -> CoT + Answer.

Memory-safe local smoke test:

    python src/scripts/raft_p100_5docs_cot_a/data_processing.py \
        --amount 8 --corpus-amount 64 --device cpu --index-type flat \
        --output-parquet /tmp/law_p100_5docs_smoke.parquet

Full LAW run (HNSW is intentional for full-corpus feasibility):

    HF_TOKEN=... CUDA_VISIBLE_DEVICES=0 python \
        src/scripts/raft_p100_5docs_cot_a/data_processing.py \
        --device cuda --push-to-hub

The full run resumes D3/D4 from an atomic checkpoint under
``data_cache/raft_p100_5docs/retrieval``.  Do not delete or replace that file
between interrupted runs with the same retrieval contract.
"""

try:
    from ..data_processing_raft_p100_5docs_common import *  # noqa: F403
    from ..data_processing_raft_p100_5docs_common import main as _common_main
except ImportError:
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from data_processing_raft_p100_5docs_common import *  # noqa: F403
    from data_processing_raft_p100_5docs_common import main as _common_main


DOMAIN = "law"
CONFIG = DOMAIN_CONFIGS[DOMAIN]  # noqa: F405
OUTPUT_DATASET = CONFIG.output_dataset


def main(argv=None):
    return _common_main(argv=argv, expected_config=CONFIG)


if __name__ == "__main__":
    main()
