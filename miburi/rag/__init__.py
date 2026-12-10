# Copyright (c) Kyutai, all rights reserved.
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
"""Retrieval plumbing for MoshiRAG.

The model signals that it wants external knowledge by emitting a single text
token (`rag_token_id`, 4 in the released checkpoint). Everything downstream of
that signal -- what to search, how, and where -- is pluggable: a backend is just
text in, text out. `backends/bm25.py` is the reference one (BM25 over `Corpus/`).

    from .rag import RetrievalManager, load_backend

    manager = RetrievalManager(load_backend())
    ...
    if manager.should_retrieve(text_token):
        manager.request(context_text)
    reference = manager.poll()      # None until the backend answers
"""

from .backend import RetrievalBackend, NullBackend, load_backend
from .manager import RetrievalManager

__all__ = [
    "RetrievalBackend",
    "NullBackend",
    "load_backend",
    "RetrievalManager",
]
