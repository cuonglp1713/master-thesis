"""Lightweight helpers shared by RAFT PMIX three-document scripts.

Keep this module free of retrieval and embedding dependencies.  Dataset repair and
audit tools must be able to rebuild prompts without importing FAISS or an embedding
model.
"""


def combine_documents(documents):
    """Render the three visible documents exactly as used by PMIX prompts."""
    return "\n\n".join(
        f"[Tài liệu {position}]\n{document}"
        for position, document in enumerate(documents, start=1)
    )
