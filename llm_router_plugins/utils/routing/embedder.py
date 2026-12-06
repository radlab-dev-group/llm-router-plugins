"""
Shared embedding-based router using a BiEncoder with a FAISS vector store.

For each routing target, the embedder pre-computes a set of embeddings from the
target's description and examples using a sliding-window context.  At query time
the user message is embedded and matched against all stored embeddings via FAISS
(inner product on L2-normalized vectors = cosine similarity), returning the
best-matching target.  A query longer than the model's ``max_seq_length`` is
split into overlapping token windows (capped at the first
:data:`MAX_QUERY_WINDOWS` windows from the head of the text); each window is
embedded in a single batch and the final query vector is the L2-normalised mean
of the per-window vectors, so the cosine scale of the lookup is unchanged.

When *persist_dir* is provided the FAISS index and docstore are saved to disk
(on ``{persist_dir}/index.faiss`` and ``{persist_dir}/docstore.pkl``) and
re-loaded on the next initialization.

The router is deliberately duck-typed on its configuration: it only needs the
``embedding_model``, ``chunk_size``, ``chunk_overlap``, ``top_k`` and
``routing_targets`` attributes (each target must expose ``name``,
``model_name``, ``description`` and ``examples``).  :class:`EmbeddingRouterConfig`
is a ready-made dataclass for that contract, and the per-plugin config dataclasses
(``SemanticBiEncoderConfig``, ``CodexRoutingConfig``) satisfy it as well.
"""

import functools
import logging
import os

# The docstore beside the FAISS index is pickled by _persist and read back by
# _load, and the file is the deployment's own: written beside the index it
# belongs to, in a directory nothing outside the deployment writes.  The load
# carries the same annotation where it happens.
import pickle  # nosec B403
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Tuple

import numpy as np

if TYPE_CHECKING:
    from sentence_transformers import SentenceTransformer


@functools.lru_cache(maxsize=1)
def _import_faiss() -> Any:
    """
    Lazy-import FAISS on first call, then cache the result.

    Returns
    -------
    Any
        The faiss module object.
    """
    import faiss

    return faiss


#: Maximum number of token windows used to encode an over-length routing query.
#: The windows are taken from the head of the text (the newest user messages
#: when the query is a concatenated conversation), so a very long query costs
#: at most this many embedding passes instead of growing with the token count.
MAX_QUERY_WINDOWS = 4


@dataclass(frozen=True)
class EmbeddingRouterConfig:
    """
    Configuration contract for :class:`EmbeddingRouter`.

    A minimal, plugin-agnostic view of the semantic routing settings: the
    embedding model, the chunking parameters and the sequence of routing
    targets to index.

    Parameters
    ----------
    embedding_model : str
        The HuggingFace model identifier (or local path) used to compute
        embeddings.
    chunk_size : int
        Number of tokens per chunk when splitting target text.
    chunk_overlap : int
        Number of tokens overlapping between adjacent chunks.
    top_k : int
        Global neighbour limit, or maximum fragments per target in balanced mode.
    routing_targets : Tuple[Any, ...]
        Routing targets to index — any object exposing ``name``, ``model_name``,
        ``description`` and ``examples`` (e.g. :class:`RoutingTarget` or its
        subclasses).
    aggregation : str
        ``global_top_k`` preserves legacy behaviour. ``per_target_top_k`` scores
        all targets using an equal count of their best available fragments.
    """

    embedding_model: str
    chunk_size: int
    chunk_overlap: int
    top_k: int
    routing_targets: Tuple[Any, ...]
    aggregation: str = "global_top_k"


class EmbeddingRouter:
    """
    Router that uses a BiEncoder model to compute embeddings and selects the
    nearest semantic target for each incoming user message.

    Parameters
    ----------
    config : Any
        Routing configuration — must expose ``embedding_model``,
        ``chunk_size``, ``chunk_overlap``, ``top_k`` and ``routing_targets``
        (see :class:`EmbeddingRouterConfig` for a ready-made dataclass).
    logger : logging.Logger, optional
        Logger instance.
    persist_dir : str, optional
        Directory where the FAISS index and docstore are saved.  If
        ``None`` the index is kept in memory only.
    """

    def __init__(
        self,
        config: Any,
        logger: Optional[logging.Logger] = None,
        persist_dir: Optional[str] = None,
    ) -> None:
        """
        Initialize the router with configuration and optional persistence.

        Parameters
        ----------
        config : Any
            Routing configuration (targets, chunking params, embedding model).
        logger : logging.Logger, optional
            Logger instance.
        persist_dir : str, optional
            Directory where the FAISS index and docstore are saved.

        Raises
        ------
        ValueError
            If *config* contains no routing targets.
        """
        self._config = config
        if getattr(config, "aggregation", "global_top_k") not in (
            "global_top_k",
            "per_target_top_k",
        ):
            raise ValueError("Unknown embedding score aggregation")
        self._logger = logger
        self._persist_dir: Optional[str] = persist_dir
        self._model: Optional["SentenceTransformer"] = None
        self._faiss_index: Any = None

        # doc_id -> target_name
        self._doc_store: Dict[int, str] = {}

        self._id_counter: int = 0
        self._initialized = False

    @property
    def has_vectors(self) -> bool:
        """True when the FAISS index contains at least one vector."""
        return (
            self._faiss_index is not None
            and getattr(self._faiss_index, "ntotal", 0) > 0
        )

    def initialize(self) -> None:
        """
        Load the model and pre-compute / load the FAISS index.

        Returns
        -------
        None

        Raises
        ------
        RuntimeError
            If the embedding model cannot be loaded (e.g. network failure).
        ValueError
            If no routing targets are defined.
        """
        if self._initialized:
            return

        model = self._load_model()

        if self._persist_dir and self._load_index():
            if self._logger:
                self._logger.info(
                    "FAISS index loaded from %s (%d vectors)",
                    self._persist_dir,
                    self._faiss_index.ntotal if self._faiss_index else 0,
                )
            self._initialized = True
            return

        self._build_index(model)
        self._save_index()
        self._initialized = True

    def route(self, user_message: str) -> Dict[str, Any]:
        """
        Embed *user_message* and return the best-matching routing target.

        A message that fits within the model's ``max_seq_length`` is embedded
        as-is; a longer one is encoded as a sliding window of overlapping
        token chunks (see :meth:`_encode_query`) and the window vectors are
        combined into a single unit-norm query vector before the FAISS lookup.

        Parameters
        ----------
        user_message : str
            The user's input text to route.

        Returns
        -------
        dict
            Dictionary with keys:
            - ``model_name`` (str): the model to use
            - ``target_name`` (str): the matched target name
            - ``similarity`` (float): cosine similarity score (-1–1)
            - ``all_scores`` (List[dict]): ranking (complete in per-target mode)

        Raises
        ------
        RuntimeError
            If the router has not been initialised.
        """
        self._ensure_initialized()
        assert self._model is not None
        assert self._faiss_index is not None

        user_embedding = self._encode_query(user_message)  # (1, embed_dim)
        return self._route_embedding(user_embedding)

    def route_context(self, parts: Tuple[str, ...]) -> Dict[str, Any]:
        """Encode each context section independently, then perform one lookup.

        Each section has its own query-window budget, so a long first section
        cannot displace the subsequent section before embedding.
        """
        self._ensure_initialized()
        vectors = [self._encode_query(part) for part in parts if part.strip()]
        if not vectors:
            raise ValueError("Routing context must contain non-empty text")
        embedding = np.mean(np.concatenate(vectors, axis=0), axis=0)
        norm = float(np.linalg.norm(embedding))
        if norm > 0:
            embedding = embedding / norm
        return self._route_embedding(embedding.reshape(1, -1))

    def _route_embedding(self, user_embedding: np.ndarray) -> Dict[str, Any]:
        """Aggregate a query's similarities using the configured strategy."""
        assert self._faiss_index is not None
        balanced = (
            getattr(self._config, "aggregation", "global_top_k")
            == "per_target_top_k"
        )
        target_models: Dict[str, str] = {
            t.name: t.model_name for t in self._config.routing_targets
        }

        # FAISS query
        k = (
            self._faiss_index.ntotal
            if balanced
            else min(self._config.top_k, self._faiss_index.ntotal)
        )
        if k < 1:
            raise ValueError("Routing index contains no vectors")
        scores, doc_ids = self._faiss_index.search(user_embedding, k)

        # Aggregate scores per target
        target_scores: Dict[str, List[float]] = {}
        for s, doc_id in zip(scores[0], doc_ids[0], strict=True):
            if doc_id < 0:
                continue
            tname = self._doc_store.get(doc_id, "unknown")
            if balanced and tname not in target_models:
                continue
            if balanced and not np.isfinite(s):
                raise ValueError("Routing index returned a non-finite similarity")
            # Unit-vector float32 inner products can slightly exceed cosine bounds.
            similarity = float(np.clip(s, -1.0, 1.0)) if balanced else float(s)
            target_scores.setdefault(tname, []).append(similarity)

        if balanced:
            if not target_models or set(target_scores) != set(target_models):
                raise ValueError(
                    "Routing index is missing configured targets; rebuild it"
                )
            per_target_k = min(
                self._config.top_k, min(len(sims) for sims in target_scores.values())
            )
            target_scores = {
                name: sorted(sims, reverse=True)[:per_target_k]
                for name, sims in target_scores.items()
            }

        # Build ranked list
        all_scores: List[Tuple[str, float, str]] = []
        for tname, sims in target_scores.items():
            avg_sim = float(np.mean(sims))
            all_scores.append((tname, avg_sim, target_models.get(tname, "unknown")))
        all_scores.sort(key=lambda x: x[1], reverse=True)

        if all_scores:
            best_name, best_sim, best_model = all_scores[0]
        else:
            best_name, best_sim, best_model = "unknown", 0.0, "unknown"

        return {
            "model_name": best_model,
            "target_name": best_name,
            "similarity": best_sim,
            "all_scores": [{"target": n, "similarity": s} for n, s, _ in all_scores],
        }

    def _encode_query(self, text: str) -> np.ndarray[Any, Any]:
        """
        Embed the query text as a single L2-normalised row.

        When the text fits within the model context it is encoded verbatim,
        which reproduces the single-encode path exactly.  A longer text is
        split into overlapping token windows of ``max_seq_length`` tokens
        (overlap taken from the configured ``chunk_overlap``, clamped to
        ``max_seq_length // 4``), the windows are encoded in one batch and
        the result is the L2-normalised mean of the per-window unit vectors.
        Re-normalising keeps the cosine scale of the FAISS lookup identical
        to the single-window case.  Without a usable tokenizer or
        ``max_seq_length`` (e.g. mocked models) the single-encode fallback
        is used.

        Parameters
        ----------
        text : str
            The user's input text to embed.

        Returns
        -------
        np.ndarray
            A ``(1, embed_dim)`` array holding the L2-normalised query
            vector, ready for ``IndexFlatIP.search``.

        Raises
        ------
        RuntimeError
            If the embedding model is not loaded.
        """
        assert self._model is not None

        tokenizer = getattr(self._model, "tokenizer", None)
        max_seq = getattr(self._model, "max_seq_length", None)
        if tokenizer is None or not isinstance(max_seq, int) or max_seq <= 0:
            embedding = self._model.encode(
                [text], show_progress_bar=False, convert_to_numpy=True
            )
            embedding = self._to_numpy(embedding).squeeze()
            norm = float(np.linalg.norm(embedding))
            if norm > 0:
                embedding = embedding / norm
            return embedding.reshape(1, -1)

        ids = tokenizer.encode(text, return_tensors="pt")[0].tolist()
        if len(ids) <= max_seq:
            windows = [text]
        else:
            overlap = min(
                max(int(getattr(self._config, "chunk_overlap", 0) or 0), 0),
                max_seq // 4,
            )
            windows = self._split_into_chunks(text, max_seq, overlap, tokenizer)[
                :MAX_QUERY_WINDOWS
            ]
            if self._logger:
                self._logger.info(
                    "Query of %d tokens exceeds max_seq_length %d — "
                    "encoding %d of the first %d sliding windows",
                    len(ids),
                    max_seq,
                    len(windows),
                    MAX_QUERY_WINDOWS,
                )

        embeddings = self._model.encode(
            windows, show_progress_bar=False, convert_to_numpy=True
        )
        embeddings = self._to_numpy(embeddings)
        if embeddings.ndim == 1:
            embeddings = embeddings.reshape(1, -1)

        # Combine the window vectors: L2-normalised mean of unit vectors,
        # re-normalised so the cosine scale of the lookup is unchanged.
        norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
        norms[norms == 0] = 1e-10
        aggregated = embeddings / norms
        mean_vector = aggregated.mean(axis=0)
        norm = float(np.linalg.norm(mean_vector))
        if norm > 0:
            mean_vector = mean_vector / norm
        return mean_vector.reshape(1, -1)

    def _load_model(self) -> "SentenceTransformer":
        """
        Load the SentenceTransformer embedding model.

        Returns
        -------
        SentenceTransformer
            The model that was loaded, for the index built from it.

        Raises
        ------
        RuntimeError
            If the model cannot be loaded.
        """
        from sentence_transformers import SentenceTransformer

        model_name = self._config.embedding_model
        if self._logger:
            self._logger.info("Loading embedding model: %s", model_name)
        self._model = SentenceTransformer(
            model_name, device="cpu", trust_remote_code=True
        )
        if self._logger:
            self._logger.info("Embedding model loaded successfully.")
        return self._model

    def _build_index(self, model: "SentenceTransformer") -> None:
        """
        Encode all target chunks and build the FAISS index.

        Returns
        -------
        None

        Raises
        ------
        ValueError
            If no embeddings can be produced.
        RuntimeError
            If FAISS fails to create the index.
        """
        tokenizer = getattr(model, "tokenizer", None)
        chunk_size = self._config.chunk_size
        overlap = self._config.chunk_overlap
        total_chunks = 0

        for target in self._config.routing_targets:
            texts: List[str] = [f"Target: {target.name}. {target.description}"]
            texts.extend(target.examples)

            chunks: List[str] = []
            for text in texts:
                chunks.extend(
                    self._split_into_chunks(text, chunk_size, overlap, tokenizer)
                )

            if not chunks:
                continue

            embeddings = model.encode(
                chunks,
                show_progress_bar=False,
                convert_to_numpy=True,
            )
            embeddings = self._to_numpy(embeddings)

            # L2-normalise so inner-product = cosine similarity
            norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
            norms[norms == 0] = 1e-10
            normalized = embeddings / norms

            # Create the FAISS index on first batch (needs the dimension)
            if self._faiss_index is None:
                dim = normalized.shape[1]
                self._faiss_index = _import_faiss().IndexFlatIP(dim)

            # Batch-add all chunks for this target in one call
            n_before = len(self._doc_store)
            self._faiss_index.add(normalized)
            for i in range(len(normalized)):
                self._doc_store[n_before + i] = target.name
                self._id_counter += 1
                total_chunks += 1

        if self._logger:
            self._logger.info(
                "Index built: %d targets, %d total embeddings.",
                len(self._config.routing_targets),
                total_chunks,
            )

    def _load_index(self) -> bool:
        """
        Load a previously-saved FAISS index and docstore. Returns False on failure.

        Returns
        -------
        bool
            True if the index was loaded successfully, False otherwise.

        Raises
        ------
        RuntimeError
            If the FAISS index is corrupted.
        pickle.UnpicklingError
            If the docstore pickle file is corrupted.
        """
        persist_dir = self._persist_dir
        if not persist_dir:
            return False
        index_path = os.path.join(persist_dir, "index.faiss")
        docstore_path = os.path.join(persist_dir, "docstore.pkl")
        if not (
            os.path.isdir(persist_dir)
            and os.path.isfile(index_path)
            and os.path.isfile(docstore_path)
        ):
            return False

        faiss = _import_faiss()
        faiss_index = faiss.read_index(index_path)
        with open(docstore_path, "rb") as fh:
            # The file _persist wrote into this directory, beside the index it
            # belongs to; nothing outside the deployment writes it.
            docstore = pickle.load(fh)  # nosec B301

        # Verify dimensionality matches the current model
        if self._model is not None:
            dummy = self._model.encode(
                ["."], show_progress_bar=False, convert_to_numpy=True
            )
            dim = len(self._to_numpy(dummy))
            try:
                if faiss_index.d != dim:
                    if self._logger:
                        self._logger.warning(
                            "Dimension mismatch (%d vs %d) — rebuilding index",
                            faiss_index.d,
                            dim,
                        )
                    return False
            except AttributeError:
                if self._logger:
                    self._logger.warning(
                        "Corrupted FAISS index (no .d) — rebuilding"
                    )
                return False

        self._faiss_index = faiss_index
        self._doc_store = docstore
        self._id_counter = faiss_index.ntotal
        return True

    def save_index(self) -> None:
        """
        Persist the current FAISS index and docstore to disk.

        Returns
        -------
        None

        Raises
        ------
        IOError
            If the directory cannot be created or files cannot be written.
        """
        if not self._persist_dir or self._faiss_index is None:
            return
        os.makedirs(self._persist_dir, exist_ok=True)
        _import_faiss().write_index(
            self._faiss_index, os.path.join(self._persist_dir, "index.faiss")
        )
        with open(os.path.join(self._persist_dir, "docstore.pkl"), "wb") as fh:
            pickle.dump(self._doc_store, fh)
        if self._logger:
            self._logger.info("FAISS index saved to %s", self._persist_dir)

    def _save_index(self) -> None:
        """
        Internal save — always run after building the index.

        Returns
        -------
        None

        Raises
        ------
        IOError
            If disk write fails.
        """
        self.save_index()

    def _ensure_initialized(self) -> None:
        """
        Ensure the router is initialised.

        Returns
        -------
        None

        Raises
        ------
        RuntimeError
            If :meth:`initialize` fails.
        """
        if not self._initialized:
            self.initialize()

    @staticmethod
    def _to_numpy(embedding: Any) -> np.ndarray:
        """Convert an embedding (possibly a Python ``list``) to a NumPy array."""
        return np.asarray(embedding) if isinstance(embedding, list) else embedding

    @staticmethod
    def _split_into_chunks(
        text: str, chunk_size: int, overlap: int, tokenizer: Optional[Any] = None
    ) -> List[str]:
        """
        Split *text* into overlapping chunks of *chunk_size* tokens.

        Parameters
        ----------
        text : str
            The input text to split.
        chunk_size : int
            Maximum number of **tokens** per chunk (not words).
        overlap : int
            Number of overlapping tokens between consecutive chunks.
        tokenizer : SentenceTransformerTokenizer, optional
            When provided, *chunk_size* is measured in real model tokens
            (via ``tokenizer.encode`` / ``decode``).  Without a tokenizer the
            method falls back to simple word splitting (``text.split()``), so
            *chunk_size* becomes an approximation based on whitespace-delimited
            words.

        Returns
        -------
        List[str]
            A list of overlapping text chunks.

        Raises
        ------
        ValueError
            If *chunk_size* <= 0 or *overlap* >= *chunk_size*.
        """
        if chunk_size <= 0:
            raise ValueError(f"chunk_size must be > 0, got {chunk_size}")
        if overlap >= chunk_size:
            raise ValueError(
                f"chunk_overlap ({overlap}) must be < chunk_size ({chunk_size})"
            )

        # Tokenizer-based path (produces correct token counts)
        if tokenizer is not None:
            ids = tokenizer.encode(text, return_tensors="pt")[0].tolist()
            n_tokens = len(ids)
            if n_tokens <= chunk_size:
                return [text]

            stride = max(chunk_size - overlap, 1)
            chunks: List[str] = []
            start = 0
            while start < n_tokens:
                end = min(start + chunk_size, n_tokens)
                chunks.append(
                    tokenizer.decode(ids[start:end], skip_special_tokens=True)
                )
                if end >= n_tokens:
                    break
                start += stride
            return chunks

        # Word-splitting fallback (chunk_size ≈ word count)
        tokens = text.split()
        if len(tokens) <= chunk_size:
            return [text]

        stride = max(chunk_size - overlap, 1)
        chunks = []
        start = 0
        while start < len(tokens):
            end = min(start + chunk_size, len(tokens))
            chunks.append(" ".join(tokens[start:end]))
            if end >= len(tokens):
                break
            start += stride
        return chunks
