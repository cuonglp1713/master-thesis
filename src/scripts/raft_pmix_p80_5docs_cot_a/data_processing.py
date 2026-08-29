"""Create S6 RAFT PMIX P80-5DOCS datasets for LAW/MEDICAL/WIKI.

Quality-only gate:
    uv run --frozen python \
      src/scripts/raft_pmix_p80_5docs_cot_a/data_processing.py \
      --domain law --validate-quality-only

Full LAW run:
    CUDA_VISIBLE_DEVICES=0 uv run --frozen python \
      src/scripts/raft_pmix_p80_5docs_cot_a/data_processing.py \
      --domain law --device cuda --push-to-hub

Output:
    strongpear/{domain}_raft_pmix_p80_5docs_cot_a_bge_m3

The corpus-embedding cache is compatible with the pinned P100-5DOCS run and
is reused only after its source/model/fingerprint metadata passes validation.
"""

try:
    from ..data_processing_raft_pmix_5docs_common import main
except ImportError:
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from data_processing_raft_pmix_5docs_common import main


if __name__ == "__main__":
    main()
