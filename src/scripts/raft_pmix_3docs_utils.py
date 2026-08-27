"""Lightweight helpers shared by RAFT data-processing scripts.

Keep this module free of retrieval and embedding dependencies.  Dataset repair and
audit tools must be able to rebuild prompts without importing FAISS or an embedding
model.
"""


def combine_documents(documents):
    """Render any number of visible documents without gold/distractor labels."""
    return "\n\n".join(
        f"[Tài liệu {position}]\n{document}"
        for position, document in enumerate(documents, start=1)
    )
