"""Create S7 P80-5DOCS Answer-only datasets from exact S6 parents.

S7 is a target-format ablation.  It inherits every question, five-document
context, P80 cohort decision, document order and retrieval-provenance field
from S6, removes the ``CoT`` column and keeps only the original answer target.
No embedding model, corpus or FAISS index is loaded by this wrapper.

LAW validation::

    uv run --frozen python \
      src/scripts/raft_pmix_p80_5docs_a/data_processing.py \
      --domain law --validate-only

LAW materialization and Hub push::

    uv run --frozen python \
      src/scripts/raft_pmix_p80_5docs_a/data_processing.py \
      --domain law --push-to-hub

Output::

    strongpear/{domain}_raft_pmix_p80_5docs_a_bge_m3
"""

try:
    from ..data_processing_raft_pmix_5docs_common import main_answer_only
except ImportError:
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from data_processing_raft_pmix_5docs_common import main_answer_only


if __name__ == "__main__":
    main_answer_only()
