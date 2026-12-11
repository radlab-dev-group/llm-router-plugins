"""
Reading the knowledge base, without ever breaking a request.

One call, one short timeout, no retry: the search runs in the path of a live
agent request, and an agent waiting on a knowledge base has already lost.  Any
failure — the library missing, the engine unreachable, a malformed answer — is
a status, not an exception, and the request proceeds as if the knowledge base
were empty.

The engine reports a document's name and its text but not its metadata, so the
two are read back from where the plugin can see them: the name gives the kind
and the retention day, the embedded header gives the failure signature, the
paths and the thread (see
:mod:`llm_router_plugins.utils.knowledge.agentic_knowledge.documents`).

Two engine details shape how filters may be written
(``sse_api.engine.controllers.search.semantic``).  ``use_and_operator``
(default ``False``) combines the *filter families* — categories, directly named
documents, query templates, the metadata filter, ``relative_path_contains`` —
by intersection; left alone their document names are unioned.  Within the
metadata family, though, several ``metadata_filters`` are always unioned with
each other: the controller calls its own metadata filter with
``use_and_operator=False`` hardcoded.  This module therefore sets
``use_and_operator: True`` and sends a single ``metadata_filters`` entry — the
thread an archived window belongs to, intersected with the requested categories
rather than added to them, and with nothing in it that would quietly widen the
set again.  Isolation between repositories does not come from a filter at all;
it comes from there being one collection per repository, so a forgotten filter
cannot leak another team's fixes into the prompt.

A third detail is the one that broke the read path in production.  Unless told
otherwise the engine detects the language *of the question* and uses it twice:
as a metadata filter on the vector leg (``metadata["text_language"] == lang``)
and as the name of the Postgres full-text configuration (``pl`` → ``polish``).
A knowledge base is written in whatever the repository and its code are written
in, and asked in whatever language the agent's operator types, so neither use
fits: a Polish question against an English knowledge base filters the vector leg
to nothing, and a PostgreSQL cluster without a ``polish`` text search
configuration answers the full-text leg with a 500.  The engine offers
``ignore_question_lang_detect`` precisely for a caller who knows better, and
this module sends it by default (:meth:`KnowledgeStore.search`).
"""

import inspect
import logging
import re
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass, replace
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from llm_router_plugins.utils.knowledge.agentic_knowledge.documents import (
    parse_document_name,
)

__all__ = [
    "KnowledgeStore",
    "REASON_MEMO",
    "REASON_READ_BUDGET",
    "SCALE_COSINE",
    "SCALE_RRF",
    "SCALE_RERANKER",
    "SearchRequest",
    "SearchResult",
    "StoreHit",
    "STATUS_DISABLED",
    "STATUS_OK",
    "STATUS_UNAVAILABLE",
]

#: The search answered.
STATUS_OK = "ok"

#: The search is switched off or unconfigured.
STATUS_DISABLED = "disabled"

#: The search was attempted and failed, or its library is not installed.
STATUS_UNAVAILABLE = "unavailable"

#: :attr:`SearchResult.reason` — the request's read budget had no room left for
#: a whole call, so this search was not started.  Distinguished from a failure
#: because the answer to it is a bigger budget, not a healthier engine.
REASON_READ_BUDGET = "read budget"

#: :attr:`SearchResult.score_scale` — cosine similarity of the vector leg.
SCALE_COSINE = "cosine"

#: :attr:`SearchResult.score_scale` — Reciprocal Rank Fusion of both legs.
SCALE_RRF = "rrf"

#: :attr:`SearchResult.score_scale` — a cross-encoder logit, squashed to
#: :math:`[0, 1]` by the sigmoid when it is normalized.
SCALE_RERANKER = "reranker"

_MAX_HIT_CHARS = 4000

#: How much of a query a log line quotes: enough to recognize the question
#: again in a log, short enough that one search is one line and not a
#: paragraph of stack trace.
_LOG_QUERY_CHARS = 160

#: The engine's code for "collection not found or access denied"
#: (``sse_api/engine/core/errors.py``, ``COLLECTION_ACCESS_DENIED``).  The
#: engine answers with HTTP 200 and this code in the body, so it arrives as an
#: API error rather than as an empty answer.
_COLLECTION_MISSING_CODE = "engine_001"

#: How long an identical, already answered question is remembered: long enough
#: that a generation which asks the same question of the same collection more
#: than once pays the engine only the first time, short enough that an answer
#: that goes stale goes stale inside one generation and not across them.
_MEMO_TTL_SECONDS = 300.0

#: The memo is a per-process LRU; the ceiling is what one generation of
#: requests can plausibly fill, not what the machine can hold.
_MEMO_MAX_ENTRIES = 128

#: :attr:`SearchResult.reason` — the answer came from this process's memo of
#: an identical question, not from the engine.  It is an ``ok`` result; the
#: reason is how the caller tells a remembered answer from a fresh one.
REASON_MEMO = "memo"


@dataclass(frozen=True)
class SearchRequest:
    """
    One search the assembler wants run.

    Parameters
    ----------
    collection : str
        Collection to search.
    query : str
        Query text built for the work mode.
    categories : Tuple[str, ...]
        Document categories to restrict the search to.
    max_results : int
        Most chunks to ask for.
    thread_id : str
        Restrict to one conversation thread; the archive's filter, ``""`` for
        everything else.
    phases : Tuple[str, ...]
        Work phases to restrict the search to — the phase an episode was mined
        in, not the document kind.  Honored only without a *thread_id*: the
        engine ORs several ``metadata_filters`` with each other, so a phase
        filter next to a thread filter would widen the archived window to every
        thread of the repository instead of narrowing it.
    modes : Tuple[str, ...]
        Routing modes to restrict the search to — the mode the router resolved
        for the request that produced the episode.  Same single metadata slot
        as *phases*, and it wins over them: one request expresses one metadata
        dimension, never a conjunction of two.
    doc_types : Tuple[str, ...]
        Documentation kinds to restrict the search to — ``readme``, ``guide``,
        ``changelog``.  The third occupant of the same metadata slot, and the
        one the ``doc`` collection is searched with; it is read only when the
        request carries neither a *thread_id* nor *modes*, which is how a
        documentation search is shaped.
    """

    collection: str
    query: str
    categories: Tuple[str, ...] = ()
    max_results: int = 15
    thread_id: str = ""
    phases: Tuple[str, ...] = ()
    modes: Tuple[str, ...] = ()
    doc_types: Tuple[str, ...] = ()
    keywords: Tuple[str, ...] = ()
    #: How the engine combines the keywords on its full-text leg: ``and``
    #: keeps every keyword, ``any`` one of them; ``""`` leaves the choice to
    #: the engine, which is ``and``.
    keywords_match: str = ""
    relative_path_contains: str = ""
    #: Answer from the engine's full-text leg alone: no embedding of the
    #: query, no vector store.  The caller has decided the question is
    #: literal — an exception class, an identifier — and a text index
    #: answers it better than a cosine.  Wins over the store's
    #: ``hybrid_search``.
    lexical_only: bool = False
    #: Ask this question twice when the first answer is undecided.  Under a
    #: store with ``rerank_when_contested`` the first pass runs without the
    #: cross-encoder, and only a ranking whose top candidates sit within a
    #: hair of each other is re-asked with one.  The caller marks the
    #: questions where order is worth paying for — the failure a debug turn
    #: is stuck on, where which recipe is first decides what the agent tries
    #: next — and leaves the rest to a single pass.
    rerank_if_contested: bool = False


@dataclass(frozen=True)
class StoreHit:
    """
    One retrieved chunk, with what the plugin can read about it.

    Parameters
    ----------
    collection : str
        Collection the hit came from — the repository it belongs to.
    document_name : str
        Engine-level document name.
    text : str
        The chunk, header not yet removed.
    score : float or None
        Raw retrieval score, on whatever scale the run used — see
        :attr:`score_scale`.
    score_normalized : float or None
        :attr:`score` mapped onto ``[0, 1]`` by the engine.  The mapping depends
        on :attr:`score_scale` — linear for cosine, a sigmoid for a reranker
        logit, a rescaling for a fused rank — so this is *not* a cosine
        similarity and must not be compared with the configured
        ``min_similarity``, which the engine applies to the vector leg before
        any of that.  Relative order within one result set is the only safe use.
    relative_path : str
        Path the engine associates with the document, when it has one.
    score_scale : str
        ``"reranker"``, ``"rrf"``, ``"cosine"`` or ``""`` when the answer did
        not say; what the two scores mean.
    """

    collection: str = ""
    document_name: str = ""
    text: str = ""
    score: Optional[float] = None
    score_normalized: Optional[float] = None
    relative_path: str = ""
    score_scale: str = ""


@dataclass(frozen=True)
class SearchResult:
    """
    Outcome of one search.

    Parameters
    ----------
    status : str
        :data:`STATUS_OK`, :data:`STATUS_DISABLED` or :data:`STATUS_UNAVAILABLE`.
    hits : Tuple[StoreHit, ...]
        Retrieved chunks; empty unless the search answered.
    reason : str
        Why a search did not answer; a class name, never a payload.
    score_scale : str
        The scale every hit's scores were produced on, taken from the engine's
        own ``results.score_scale``: :data:`SCALE_RERANKER` under
        ``rerank_results=True``, :data:`SCALE_RRF` in a plain hybrid search,
        :data:`SCALE_COSINE` for a vector-only one, ``""`` when the answer did
        not state it.  Recorded so that no consumer mistakes
        :attr:`StoreHit.score_normalized` for the cosine similarity
        ``min_similarity`` cuts on.
    """

    status: str = STATUS_DISABLED
    hits: Tuple[StoreHit, ...] = ()
    reason: str = ""
    score_scale: str = ""


class KnowledgeStore:
    """
    Thin, fail-open facade over :class:`sse_lib.SSEClient`.

    Parameters
    ----------
    host : str
        Engine host; empty means the store is unavailable.
    api_prefix : str
        API prefix of the engine.  ``""`` — the default — leaves the choice to
        :data:`sse_lib.endpoints.DEFAULT_API_PREFIX`, which is what the
        deployment in front of us actually serves; guessing ``/api/v1`` here
        404s against an unversioned engine and fails open into a silently
        empty knowledge base.
    token : str
        Bearer token.
    username : str
        Login name, for an engine that authenticates by login rather than by a
        pre-issued token.  Used only together with *password*, and only when no
        *token* was configured: the client then logs in on its first call.
    password : str
        The matching secret.  Never logged; a name without a secret is no
        credential at all, and the client is left to stay anonymous.
    timeout_seconds : float
        Ceiling of one call.
    verify : bool
        Whether TLS certificates are verified.
    min_similarity : float
        Cosine floor of the *vector leg only*.  The engine hands it to the
        vector store before the full-text leg runs and before the two are
        fused, so a chunk found by the full-text side never meets it, and it is
        not a floor on anything the caller sees — see :func:`_options`.
    hybrid_search : bool
        Ask the engine to fuse its vector leg with its full-text leg.
    rerank_results : bool
        Ask the engine to re-score what it retrieved with the cross-encoder
        bound to the collection.  Off by default: it costs a model call per
        search, and it decides the scale every score comes back on — see
        :func:`_options`.
    ignore_language_detect : bool
        Tell the engine not to guess a language from the query (default
        ``True``).  A detected language is applied twice on the way in — as a
        metadata filter on the vector leg and as the name of the full-text
        configuration — and both are wrong for a knowledge base, which is
        indexed in the language of the code and asked in the language of the
        operator.  ``False`` restores the engine's behaviour for a deployment
        that indexes one language per collection and asks in that language.
    logger : logging.Logger, optional
        Where to report failures; never with payload content.
    client : Any, optional
        Pre-built client.  Tests pass a fake one here.
    """

    # ``token`` defaults to "" meaning "not configured", and the value comes
    # from the environment; bandit reads the parameter's default as a password.
    def __init__(  # nosec B107
        self,
        host: str = "",
        api_prefix: str = "",
        token: str = "",
        timeout_seconds: float = 1.5,
        verify: bool = True,
        min_similarity: float = 0.35,
        hybrid_search: bool = True,
        rerank_results: bool = False,
        fts_only_min_identifier_share: float = 0.0,
        rerank_when_contested: bool = False,
        rerank_contested_gap: float = 0.05,
        rerank_top_k: int = 5,
        logger: Optional[logging.Logger] = None,
        client: Any = None,
        username: str = "",
        password: str = "",
        ignore_language_detect: bool = True,
    ) -> None:
        """Bind the connection; build no client until the first search."""
        self._host = (host or "").strip()
        self._api_prefix = (api_prefix or "").strip()
        self._token = (token or "").strip()
        # A login is attempted only with both halves of a credential and no
        # token to use instead; passing ``None`` keeps the client's own
        # behaviour of never logging in.
        self._username = (username or "").strip()
        self._password = (password or "").strip()
        self._timeout = float(timeout_seconds)
        self._verify = bool(verify)
        self._min_similarity = float(min_similarity)
        self._hybrid_search = bool(hybrid_search)
        self._rerank_results = bool(rerank_results)
        # Above this share of identifier-looking tokens a question is asked of
        # the text index alone; ``0`` keeps the fast path off.
        self._fts_only_share = float(fts_only_min_identifier_share)
        # The cross-encoder is the most expensive thing this layer asks of the
        # engine, and it is asked for the sake of *ordering*.  When the first
        # pass already separates the winner from the field, the order is not
        # in doubt and the second opinion is bought for nothing; a contested
        # ranking is the one case where it is.  Off by default, because a
        # contested re-ask is a second round trip, and the read budget is the
        # same three seconds either way.
        self._rerank_when_contested = bool(rerank_when_contested)
        self._rerank_contested_gap = float(rerank_contested_gap)
        self._rerank_top_k = max(1, int(rerank_top_k))
        self._ignore_language_detect = bool(ignore_language_detect)
        # Whether the client in use accepts the language switch, resolved once
        # and only when it is needed: an older ``sse_lib`` has no such keyword,
        # and passing it there would turn every search into a TypeError the
        # layer can only report as an unavailable engine.
        self._language_switch: Optional[bool] = None
        self._logger = logger
        self._client = client
        self._unavailable_reason = (
            "" if (client is not None or self._host) else ("no host configured")
        )
        self._memo: "OrderedDict[SearchRequest, Tuple[SearchResult, float]]" = (
            OrderedDict()
        )
        self._memo_lock = threading.Lock()

    @property
    def available(self) -> bool:
        """Whether a search could be attempted at all."""
        return self._client is not None or bool(self._host)

    @property
    def reason_unavailable(self) -> str:
        """Why the store cannot search, for a single log line."""
        return self._unavailable_reason

    def search(
        self, request: SearchRequest, *, deadline: Optional[float] = None
    ) -> SearchResult:
        """
        Run *request* against the engine.

        Parameters
        ----------
        request : SearchRequest
            What to look for.
        deadline : float, optional
            Monotonic reading by which the read of this request has to be over.
            A search is started only while a whole call still fits before it:
            the transport timeout belongs to the client and cannot be shortened
            per call, so the budget is spent by not starting a call that would
            overrun it.  What the operator wrote is then the ceiling it looks
            like — three searches of a mode do not each get to wait the
            transport timeout on top of the one before them.

        Returns
        -------
        SearchResult
            The hits, or the reason there are none.
        """
        if not self.available:
            return SearchResult(STATUS_DISABLED, reason=self._unavailable_reason)
        if not request.query.strip():
            return SearchResult(STATUS_OK)
        if deadline is not None and deadline - time.monotonic() < self._timeout:
            return SearchResult(STATUS_UNAVAILABLE, reason=REASON_READ_BUDGET)
        # The question is frozen, and a generation asks the same frozen
        # question of the same collection more than once: once for the query
        # and once more when the same wording resurfaces.  The first answer is
        # good enough for the second within the memo's life, so the second
        # never reaches the engine at all.
        started = time.monotonic()
        memoed = self._memo_get(request, started)
        if memoed is not None:
            self._info(
                "knowledge search answered from memo (%s): %d hits, engine not asked",
                request.collection,
                len(memoed.hits),
            )
            return SearchResult(
                memoed.status,
                hits=memoed.hits,
                reason=REASON_MEMO,
                score_scale=memoed.score_scale,
            )
        self._info("knowledge search asked %s", _log_subject(request))
        try:
            client = self._ensure_client()
        except Exception as exc:
            self._warn("knowledge store is unavailable: %s", type(exc).__name__)
            self._unavailable_reason = type(exc).__name__
            return SearchResult(STATUS_UNAVAILABLE, reason="client")
        # Which of the two passes this one is.  A question the caller marked
        # worth a second look runs cheap first, and the cross-encoder is spent
        # only on the answer that left the ordering in doubt.
        deferred = self._defers_rerank(request)
        try:
            response = self._ask(client, request, rerank=not deferred)
        except Exception as exc:  # sse_lib.SSEError and anything transport-shaped
            if _collection_missing(exc):
                # A repository whose first episode has not been indexed yet has
                # no collection at all, and the worker creates it on that first
                # event.  To a reader that is the same answer as an empty
                # collection — nothing known yet — so it is reported as an
                # empty result rather than as a failure on every request of a
                # young project.
                self._info(
                    "knowledge search answered (%s): nothing indexed yet",
                    request.collection,
                )
                return SearchResult(STATUS_OK, reason="no collection")
            self._warn(
                "knowledge search failed (%s) after %d ms: %s",
                request.collection,
                _elapsed_ms(started),
                type(exc).__name__,
            )
            return SearchResult(STATUS_UNAVAILABLE, reason=type(exc).__name__)
        scale = _score_scale(response)
        result = SearchResult(
            STATUS_OK,
            hits=tuple(_hits(request.collection, response, scale)),
            score_scale=scale,
        )
        described = _log_answer(result.hits)
        self._info(
            "knowledge search answered (%s): %d hits in %d ms, scale=%s%s",
            request.collection,
            len(result.hits),
            _elapsed_ms(started),
            scale or "unknown",
            f"; {described}" if described else "",
        )
        if deferred:
            result = self._reask_if_contested(client, request, result, deadline)
        # Only a real answer is worth remembering: a failure is a state the
        # engine may leave before the next identical question, and a missing
        # collection is the worker's to create, so neither is memoed.
        if result.status == STATUS_OK and result.reason != "no collection":
            self._memo_put(request, started, result)
        return result

    def _ask(self, client: Any, request: SearchRequest, *, rerank: bool) -> Any:
        """One call to the engine, shaped by this store and by *rerank*."""
        return client.search(
            request.collection,
            request.query,
            _options(
                request,
                self._min_similarity,
                hybrid_search=self._hybrid_search,
                rerank_results=rerank and self._rerank_results,
                lexical_only=self._wants_lexical(request.query)
                or bool(request.lexical_only),
            ),
            **self._language_switch_arguments(client),
        )

    def _defers_rerank(self, request: SearchRequest) -> bool:
        """
        Whether this question runs un-reranked first.

        Three switches have to agree: the deployment must own a cross-encoder
        at all, it must have opted into paying for it only when it matters,
        and the caller must have marked this particular question as one whose
        order is worth a second look.  Anything else keeps the single pass it
        had before, in both directions: a store that reranks everything does
        not start skipping on its own, and one that was told to skip never
        reranks more than it was told to.
        """
        return bool(
            self._rerank_results
            and self._rerank_when_contested
            and getattr(request, "rerank_if_contested", False)
        )

    def _reask_if_contested(
        self,
        client: Any,
        request: SearchRequest,
        result: SearchResult,
        deadline: Optional[float],
    ) -> SearchResult:
        """
        Re-ask *request* with the cross-encoder when the answer is undecided.

        Contested means the top of the first pass is not separated from the
        rest of it: the winner and the third hit sit within
        :attr:`_rerank_contested_gap` of each other on the scale the engine
        produced, so which recipe the agent reads first is decided by a margin
        the fusion leg does not actually stand behind.  A wide gap is the
        engine saying it is sure, and a sure answer needs no second opinion.

        The re-ask asks for the top few, not for the whole retrieval: the
        question is which of the leaders is first.  A second call is only
        started while a whole one still fits the read budget, and any failure
        of the second pass keeps the first answer — a ranking that may be
        wrongly ordered beats a request that answers nothing.
        """
        if result.status != STATUS_OK or not _contested(
            result.hits, self._rerank_contested_gap
        ):
            return result
        if deadline is not None and deadline - time.monotonic() < self._timeout:
            # No room for the second pass.  The first answer stands: an
            # ordering that may be wrong still names the same documents.
            return result
        retry = replace(
            request, max_results=min(int(request.max_results), self._rerank_top_k)
        )
        started = time.monotonic()
        try:
            response = self._ask(client, retry, rerank=True)
        except Exception as exc:
            self._warn(
                "contested knowledge re-ask failed (%s): %s",
                request.collection,
                type(exc).__name__,
            )
            return result
        scale = _score_scale(response)
        reasked = SearchResult(
            STATUS_OK,
            hits=tuple(_hits(request.collection, response, scale)),
            score_scale=scale,
        )
        if not reasked.hits:
            # An empty rerank is an engine that did not like anything enough;
            # the first pass at least found something worth looking at.
            return result
        self._info(
            "knowledge re-ask re-ranked (%s): %d hits in %d ms",
            request.collection,
            len(reasked.hits),
            _elapsed_ms(started),
        )
        return reasked

    def push_quality(
        self,
        collection: str,
        document_name: str,
        upvotes: int,
        downvotes: int,
    ) -> bool:
        """
        Push one document's quality verdict to the engine's metadata.

        The engine's counters are monotonic and its endpoint takes absolute
        totals, so a caller sends what it has counted and never re-sends the
        same verdict twice: an upvote recorded in this process is the one the
        engine will hold, and a second process's recount of the same turn is
        not a second opinion, it is a duplicate the engine cannot tell from a
        real one.  The document is named the way the engine knows it — the
        name a search reports, suffix and all — because the endpoint resolves
        against its own listing.

        Parameters
        ----------
        collection : str
            The document's collection.
        document_name : str
            The engine-level name of the document.
        upvotes : int
            The total of recorded successes; never a delta.
        downvotes : int
            The total of recorded failures; never a delta.

        Returns
        -------
        bool
            Whether the engine accepted the totals.  A failure is a status,
            not an exception: the request path must not die on the way to
            answering an agent because the scoreboard could not be updated.
        """
        if not self.available or not collection or not document_name:
            return False
        try:
            client = self._ensure_client()
            client.post(
                "update_knowledge_quality",
                {
                    "collection_name": collection,
                    "document_name": document_name,
                    "upvotes": int(upvotes),
                    "downvotes": int(downvotes),
                },
            )
        except Exception as exc:
            self._note(
                "knowledge quality push failed for %s: %s",
                document_name,
                type(exc).__name__,
            )
            return False
        return True

    def close(self) -> None:
        """
        Release the connection, if one was built and knows how.

        Returns
        -------
        None
        """
        client = self._client
        if client is None:
            return
        for name in ("close", "shutdown"):
            hook = getattr(client, name, None)
            if callable(hook):
                try:
                    hook()
                except Exception:  # closing must not raise
                    return
                return

    def _memo_get(
        self, request: SearchRequest, now: float
    ) -> Optional[SearchResult]:
        """The remembered answer to an identical question, if it is still young."""
        with self._memo_lock:
            entry = self._memo.get(request)
            if entry is None:
                return None
            result, stored_at = entry
            if now - stored_at > _MEMO_TTL_SECONDS:
                del self._memo[request]
                return None
            self._memo.move_to_end(request)
            return result

    def _memo_put(
        self, request: SearchRequest, now: float, result: SearchResult
    ) -> None:
        """Remember *result* for *request*, evicting the oldest past the ceiling."""
        with self._memo_lock:
            self._memo[request] = (result, now)
            self._memo.move_to_end(request)
            while len(self._memo) > _MEMO_MAX_ENTRIES:
                self._memo.popitem(last=False)

    # -------------------------------------------------------------- helpers -
    def _wants_lexical(self, query: str) -> bool:
        """
        Whether *query* is literal enough to ask the text index alone.

        The vector leg costs an embedding and a round trip to the vector store
        to answer a question whose terms are already exact — an exception
        class, a module path, an underscored function — and answers it worse:
        a cosine drifts to whatever the code resembles, while the text index
        finds the chunk that says the name.  A question that merely mentions
        one identifier among its prose stays on both legs, and a policy that
        set the share to ``0`` never leaves them.
        """
        if self._fts_only_share <= 0.0:
            return False
        return _identifier_share(query) >= self._fts_only_share

    def _ensure_client(self) -> Any:
        """Build the engine client on first use."""
        if self._client is not None:
            return self._client
        from sse_lib import SSEClient  # imported lazily: an optional dependency

        self._client = SSEClient(
            self._host,
            api_prefix=self._api_prefix or None,
            token=self._token,
            timeout=self._timeout,
            verify=self._verify,
            username=self._username or None,
            password=self._password or None,
        )
        return self._client

    def _language_switch_arguments(self, client: Any) -> Dict[str, bool]:
        """
        Return the keyword that keeps the engine from guessing a language.

        Asked not to guess is the right default for a knowledge base: the
        engine would filter the vector leg to chunks of the *question's*
        language and ask PostgreSQL for a full-text configuration named after
        it — a cluster without a ``polish`` configuration answers that with a
        500, and an English knowledge base answers a Polish question with
        nothing.  With the guess off the engine drops the filter and falls back
        to the ``simple`` configuration, which exists everywhere.
        """
        if not self._ignore_language_detect:
            return {}
        if self._language_switch is None:
            self._language_switch = _accepts_language_switch(client)
            if not self._language_switch:
                self._note(
                    "engine client cannot disable language detection; queries "
                    "will be filtered to the language of the question"
                )
        return {"ignore_question_lang_detect": True} if self._language_switch else {}

    def _warn(self, message: str, *args: Any) -> None:
        """Log a warning when a logger was given."""
        if self._logger is not None:
            self._logger.warning(message, *args)

    def _info(self, message: str, *args: Any) -> None:
        """Log one operational fact when a logger was given."""
        if self._logger is not None:
            self._logger.info(message, *args)

    def _note(self, message: str, *args: Any) -> None:
        """Log at debug level when a logger was given."""
        if self._logger is not None:
            self._logger.debug(message, *args)


def _accepts_language_switch(client: Any) -> bool:
    """
    Return whether *client*'s ``search`` takes the language switch.

    Checked against the client rather than assumed, because the library is an
    optional dependency: a deployment pinned to a release without the keyword
    would otherwise meet a ``TypeError`` on every search and read it as an
    engine that is down.  A client that takes anything (``**kwargs``) counts.
    """
    method = getattr(client, "search", None)
    if not callable(method):
        return False
    try:
        parameters = inspect.signature(method).parameters
    except (TypeError, ValueError):
        return False
    if "ignore_question_lang_detect" in parameters:
        return True
    return any(
        parameter.kind is inspect.Parameter.VAR_KEYWORD
        for parameter in parameters.values()
    )


def _elapsed_ms(started: float) -> int:
    """Milliseconds since *started*, the unit a timeout is read in."""
    return int((time.monotonic() - started) * 1000)


def _log_subject(request: SearchRequest) -> str:
    """
    Describe what is being asked, on one line, for a log.

    The filters travel with the sentence because the same sentence asked of a
    different bucket is a different search: a mode fans its sources out over
    threads, and an operator reading the lines back has to be able to tell
    which source asked what, and why one of them came back empty.
    """
    quoted = " ".join((request.query or "").split())
    if len(quoted) > _LOG_QUERY_CHARS:
        quoted = quoted[:_LOG_QUERY_CHARS] + "..."
    parts = [f"'{quoted}'"]
    for label, values in (
        ("categories", request.categories),
        ("doc_types", request.doc_types),
        ("modes", request.modes),
        ("phases", request.phases),
    ):
        if values:
            parts.append(f"{label}={','.join(str(value) for value in values)}")
    if request.thread_id:
        parts.append(f"thread={request.thread_id}")
    if request.relative_path_contains:
        parts.append(f"path~{request.relative_path_contains}")
    if request.keywords:
        match = f"/{request.keywords_match}" if request.keywords_match else ""
        parts.append(f"keywords={len(request.keywords)}{match}")
    return f"{request.collection}: {' '.join(parts)}"


def _log_answer(hits: Iterable[StoreHit]) -> str:
    """
    Describe what came back: how many of each kind, and the best-scoring
    document.  A count alone says the engine answered; the kinds say whether
    it answered with a recipe, a dead end or a documentation page, which is
    the difference between knowledge working and knowledge noise.  The kind is
    read back out of the document name, the one field a search always reports.
    """
    kinds: Dict[str, int] = {}
    best = ""
    for hit in hits:
        kind = parse_document_name(hit.document_name).kind or "other"
        kinds[kind] = kinds.get(kind, 0) + 1
        if not best:
            best = hit.document_name
    described = " ".join(f"{kind}={count}" for kind, count in sorted(kinds.items()))
    return f"{described} best={best}" if best else described


def _collection_missing(exc: Exception) -> bool:
    """
    Return whether *exc* is the engine saying it has no such collection.

    Duck-typed on ``sse_lib.SSEAPIError.errors`` — the payload the engine puts
    behind the message — because the client library is an optional dependency
    and may not be importable here.
    """
    for entry in getattr(exc, "errors", None) or ():
        code = entry.get("error_code") if isinstance(entry, dict) else None
        if code == _COLLECTION_MISSING_CODE:
            return True
    return False


#: Punctuation a query token may be wrapped in; it is not part of the
#: identifier, so it is cut off before the token is judged.
_QUERY_PUNCTUATION = ".,;:()[]{}" + chr(34) + chr(39)

#: A token that looks like code rather than prose: an exception class, a
#: dotted module path, an ``::``-joined C++ or Rust path, or an underscored
#: identifier of a reasonable length.
_IDENTIFIER_TOKEN = re.compile(
    r"^(?:[A-Z][A-Za-z0-9]*(?:Error|Exception|Timeout|Failure|Warning)"
    r"|[a-z_][a-z0-9_]*\.[A-Za-z_][A-Za-z0-9_.]*"
    r"|(?:[A-Za-z_][A-Za-z0-9_]*::)+[A-Za-z_][A-Za-z0-9_]*"
    r"|[a-z_][a-z0-9_]{4,})$"
)

#: Words a question is made of; they keep a query semantic even when it
#: carries one identifier among them.
_PROSE_WORDS = frozenset(
    {
        "why",
        "what",
        "when",
        "where",
        "how",
        "which",
        "who",
        "whose",
        "the",
        "a",
        "an",
        "and",
        "or",
        "in",
        "on",
        "at",
        "to",
        "for",
        "of",
        "with",
        "is",
        "are",
        "was",
        "were",
        "be",
        "been",
        "being",
        "do",
        "does",
        "did",
        "it",
        "its",
        "this",
        "that",
        "these",
        "those",
        "not",
        "no",
        "yes",
        "can",
        "could",
        "should",
        "would",
        "will",
        "shall",
        "may",
        "might",
        "must",
        "there",
        "here",
        "as",
        "by",
        "from",
        "into",
        "over",
        "under",
        "between",
        "during",
        "before",
        "after",
        "because",
        "while",
        "unless",
        "if",
        "then",
        "else",
        "than",
        "so",
        "such",
        "only",
        "just",
        "very",
        "too",
        "also",
        "again",
        "further",
        "once",
        "own",
        "same",
        "some",
        "any",
        "each",
        "all",
        "both",
        "few",
        "more",
        "most",
        "other",
        "several",
        "run",
        "running",
        "ran",
        "runs",
        "make",
        "made",
        "making",
        "get",
        "got",
        "use",
        "used",
        "using",
        "fix",
        "fixed",
        "failing",
        "broken",
        "worker",
        "workers",
        "startup",
        "raise",
        "raised",
    }
)


def _identifier_share(text: str) -> float:
    """
    Share of the tokens of *text* that look like identifiers.

    A query that is mostly code names — an exception class, a module path,
    an underscored function — is a literal question, and the engine's text
    index answers a literal question better than its vector leg does.  A
    sentence that merely *mentions* an identifier is still a sentence: the
    prose words around it keep the share below the threshold, and the vector
    leg stays.
    """
    tokens = [
        token.strip(_QUERY_PUNCTUATION)
        for token in (text or "").split()
        if token.strip(_QUERY_PUNCTUATION)
    ]
    if not tokens:
        return 0.0
    identifiers = 0
    for token in tokens:
        if token.lower() in _PROSE_WORDS:
            continue
        if _IDENTIFIER_TOKEN.match(token):
            identifiers += 1
    return identifiers / len(tokens)


def _options(
    request: SearchRequest,
    min_similarity: float,
    hybrid_search: bool = True,
    rerank_results: bool = False,
    lexical_only: bool = False,
) -> Any:
    """
    Build the search options of one request, as the engine expects them.

    A mapping rather than a ``SearchOptions`` instance, so that building a
    query never requires the optional dependency to be installed; the client
    accepts either.

    The two retrieval legs are the operator's, not the caller's: they come
    from the policy, and they decide what the scores mean.  A reranked answer
    comes back on a squashed cross-encoder logit, an unreranked hybrid one on
    a Reciprocal Rank Fusion rank, a plain vector one on cosine similarity,
    and a lexical-only one on the full-text rank — see
    :attr:`SearchResult.score_scale`.

    Parameters
    ----------
    request : SearchRequest
        What to look for.
    min_similarity : float
        Cosine floor of the vector leg only.  The engine passes it straight to
        the vector store (``semantic.py``, ``self.search(min_similarity=…)``),
        which runs *before* the PostgreSQL full-text leg and the Reciprocal
        Rank Fusion of the two; a chunk found only by the full-text search was
        never measured against it.  It is a pre-rerank cutoff on one leg, not a
        floor on the relevance of what comes back.
    hybrid_search : bool
        Fuse the vector leg with the full-text leg.
    rerank_results : bool
        Re-score the retrieved chunks with the collection's cross-encoder.

    Returns
    -------
    Dict[str, Any]
        One accepted ``SearchOptions`` payload.
    """
    if not lexical_only:
        lexical_only = bool(getattr(request, "lexical_only", False))
    options: dict = {
        "max_results": int(request.max_results),
        # The flag wins over the store's own switch: asking for both is
        # asking to skip the vectors.
        "hybrid_search": False if lexical_only else bool(hybrid_search),
        "rerank_results": bool(rerank_results),
        "min_similarity": float(min_similarity),
        "lexical_only": lexical_only,
        # ``use_and_operator`` is what intersects the *filter families* —
        # categories, named documents, templates, the metadata filter,
        # relative_path_contains.  At the engine default of False their
        # document names are unioned and the categories only widen the set.
        "use_and_operator": True,
    }
    if request.categories:
        options["categories"] = list(request.categories)
    if getattr(request, "keywords", None):
        options["keywords"] = list(request.keywords)
    keywords_match = str(getattr(request, "keywords_match", "") or "")
    if keywords_match:
        options["keywords_match"] = keywords_match
    if getattr(request, "relative_path_contains", ""):
        options["relative_path_contains"] = request.relative_path_contains
    # Exactly one metadata filter, whatever it filters on: the engine unions
    # several ``metadata_filters`` with each other even here
    # (``semantic.py`` calls ``__filter_documents_based_on_metadata`` with
    # ``use_and_operator=False`` hardcoded), so a second one would broaden the
    # archived window instead of narrowing it.
    # One metadata dimension per request: the engine unions several
    # ``metadata_filters`` with each other, so a second dimension would widen
    # the result instead of narrowing it.  Priority: thread, mode, phase,
    # doc_type.
    if request.thread_id:
        options["metadata_filters"] = [
            {"operator": "eq", "field": {"thread_id": request.thread_id}}
        ]
    elif request.modes:
        options["metadata_filters"] = [
            {"operator": "eq", "field": {"mode": mode}} for mode in request.modes
        ]
    elif request.phases:
        # One filter per phase: the engine unions several ``metadata_filters``
        # with each other, which here is exactly "the phase is one of these".
        options["metadata_filters"] = [
            {"operator": "eq", "field": {"phase": phase}} for phase in request.phases
        ]
    elif request.doc_types:
        # Same trick for the documentation's own dimension: one ``eq`` per
        # kind, unioned by the engine into "this document is one of the kinds
        # the mode agreed to read".
        options["metadata_filters"] = [
            {"operator": "eq", "field": {"doc_type": doc_type}}
            for doc_type in request.doc_types
        ]
    return options


def _contested(hits: Sequence[StoreHit], gap: float) -> bool:
    """
    Whether a first-pass ranking left the order in doubt.

    The measure is the distance from the best hit to the third — the margin
    the caller is actually about to act on, since a block quotes two or three
    documents.  A ranking with one or two hits has nothing to be undecided
    about: there is no order left to get wrong, and a cross-encoder would be
    buying a reshuffle of a short list.
    """
    if gap <= 0.0 or len(hits) < 3:
        return False
    scores = [
        (
            float(hit.score_normalized)
            if hit.score_normalized is not None
            else (float(hit.score) if hit.score is not None else None)
        )
        for hit in hits
    ]
    known = [score for score in scores if score is not None]
    if len(known) < 3:
        return False
    return abs(known[0] - known[2]) < float(gap)


def _hits(
    collection: str, response: Any, score_scale: str = ""
) -> Iterable[StoreHit]:
    """
    Turn one engine response into hits, tolerating an unusual body.

    *score_scale* is what the caller read off the same answer; when it is not
    given it is read here, so a hit is never stamped with a scale nobody
    established.
    """
    scale = score_scale or _score_scale(response)
    for hit in _iter_hits(response):
        raw = getattr(hit, "raw", None) or {}
        text = getattr(hit, "text", None) or _text_of(raw)
        if not text:
            continue
        yield StoreHit(
            collection=collection,
            document_name=str(getattr(hit, "document_name", "") or ""),
            text=str(text)[:_MAX_HIT_CHARS],
            score=_number(getattr(hit, "score", None)),
            score_normalized=_number(getattr(hit, "score_normalized", None)),
            relative_path=str(getattr(hit, "relative_filepath", "") or ""),
            score_scale=scale,
        )


def _iter_hits(response: Any) -> List[Any]:
    """Return the hit objects of a response, whichever shape it came in."""
    hits = getattr(response, "hits", None)
    if callable(hits):
        try:
            return list(hits())
        except Exception:
            return []
    if isinstance(hits, (list, tuple)):
        return list(hits)
    if isinstance(response, dict):
        results = response.get("results") or {}
        detailed = (
            results.get("detailed_results") or response.get("detailed_results") or {}
        )
        entries = (
            list(detailed.values())
            if isinstance(detailed, dict)
            else list(detailed or [])
        )
        return [_flatten(entry) for entry in entries]
    return []


def _flatten(entry: Any) -> Any:
    """
    Flatten one raw ``detailed_results`` entry into a namespace.

    Two shapes arrive here and they name the path differently.  The reformatted
    answer the endpoint actually serves — ``reformat_search_results_to_display``,
    which is what :meth:`sse_lib.models.SearchHit.from_api` reads — carries the
    path under ``relative_filepath``, taken from the document's ``relative_path``
    column.  An *un*reformatted entry nests the database row under
    ``result.text``, where the same value is keyed ``relative_path``.  Both are
    accepted, the served spelling first.
    """
    if not isinstance(entry, dict):
        return entry
    inner = (entry.get("result") or {}).get("text") or {}
    merged = {**inner, **{k: v for k, v in entry.items() if k != "result"}}
    return _Entry(
        document_name=merged.get("document_name"),
        relative_filepath=(
            merged.get("relative_filepath") or merged.get("relative_path")
        ),
        text=merged.get("text_str"),
        score=merged.get("score"),
        score_normalized=merged.get("score_normalized"),
    )


def _score_scale(response: Any) -> str:
    """Read ``results.score_scale`` off an answer, or ``""`` when it says none.

    The engine states which scale it scored on — ``"reranker"`` under
    ``rerank_results=True``, ``"rrf"`` for a plain hybrid search,
    ``"cosine"`` for a vector-only one — and the answer is not a hint: the
    number a hit carries means something different under each of them.
    """
    candidates = []
    if isinstance(response, dict):
        results = response.get("results")
        if isinstance(results, dict):
            candidates.append(results.get("score_scale"))
        candidates.append(response.get("score_scale"))
    else:
        results = getattr(response, "results", None)
        if isinstance(results, dict):
            candidates.append(results.get("score_scale"))
        candidates.append(getattr(response, "score_scale", None))
    for value in candidates:
        if value:
            return str(value)
    return ""


class _Entry:
    """Minimal stand-in for ``sse_lib.models.SearchHit``."""

    def __init__(self, **values: Any) -> None:
        """Copy the given fields onto the instance."""
        for key, value in values.items():
            setattr(self, key, value)
        self.raw = values


def _text_of(raw: Any) -> str:
    """Read chunk text out of a raw hit dictionary."""
    if not isinstance(raw, dict):
        return ""
    return str(raw.get("text_str") or raw.get("text") or "")


def _number(value: Any) -> Optional[float]:
    """Coerce a score to a float, or ``None``."""
    if value is None or isinstance(value, bool):
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None
