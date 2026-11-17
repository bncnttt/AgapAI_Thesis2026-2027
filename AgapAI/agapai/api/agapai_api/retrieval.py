"""Cebu disaster retrieval: eligibility, author-context cascade, persistence and tracing."""
import json
import logging
import os
import re
from collections import Counter
from contextvars import ContextVar
from datetime import datetime, timedelta, timezone
from functools import lru_cache
from pathlib import Path
from uuid import uuid4
# Study: Connect evaluation to relevance.py for the final semantic check.
from agapai_api.relevance import analyze_disaster_relevance

# Study: Import provider search, date, field-reading, and author-context helpers from bluesky.py.
from agapai_api.bluesky import (
    format_bluesky_date_bound,
    get_attr,
    get_author_bio_text,
    get_recent_post_texts,
    get_reply_parent_uri,
    resolve_incremental_since,
    search_bluesky_posts,
)
# Study: Reuse the MongoDB connection created by clients.py.
from agapai_api.clients import db, mongo_connected
# Study: Import disaster seeds and vocabulary builders for discovery and filtering.
from agapai_api.corpus import (
    DISASTER_CONCEPT_SEEDS,
    get_dialect_only_disaster_terms,
    get_retrieval_keyword_groups,
)
# Study: Import Cebu reference sets and helpers for geographic discovery and checks.
from agapai_api.geography import (
    CEBU_EXPLICIT_MARKERS,
    CEBU_LANDMARK_MARKERS,
    PSGC_CEBU_ALL_LOCATIONS,
    PSGC_CEBU_BARANGAYS,
    PSGC_CEBU_CITIES_MUNICIPALITIES,
    find_out_of_bounds_matches,
    format_location_name,
    get_cebu_location_search_terms,
    load_psgc_cebu_gazetteer,
)


# Study: Create dedicated retrieval logging and track the active run per execution context.
logger = logging.getLogger("agapai.retrieval")
_active_retrieval_run = ContextVar("agapai_retrieval_run", default=None)


# Study: Attach the active run ID to log records without an existing retrieval ID.
class _RunContextFilter(logging.Filter):
    def filter(self, record):
        if not hasattr(record, "retrieval_run"):
            record.retrieval_run = _active_retrieval_run.get()
        return True


# Study: Let each trace file receive only records tagged with its run ID.
class _RunFileFilter(logging.Filter):
    def __init__(self, run_id):
        super().__init__()
        self.run_id = run_id

    def filter(self, record):
        return getattr(record, "retrieval_run", None) == self.run_id


# A dedicated handler leaves NER/classifier/root logging unchanged.
# Study: Configure retrieval console tracing without changing other component loggers.
if not logger.handlers:
    handler = logging.StreamHandler()
    handler.setFormatter(logging.Formatter("%(message)s"))
    # Detailed terminal tracing is enabled by default. Explicitly setting 0
    # quiets the console while the run file still records every trace event.
    handler.setLevel(logging.DEBUG if os.getenv("AGAPAI_RETRIEVAL_DEBUG", "1").lower()
                     in {"1", "true", "yes"} else logging.INFO)
    logger.addHandler(handler)
logger.addFilter(_RunContextFilter())
logger.setLevel(logging.DEBUG)
logger.propagate = False
# Study: Save the current rule version with accepted posts for traceability.
RETRIEVAL_RULE_VERSION = 5

# Study: Require address context before treating these ordinary words as Cebu place names.
COMMON_PLACE_WORDS = frozenset({
    "talaga", "bagay", "sunog", "daan", "mga", "manga", "sugat", "bato", "bago",
    "bahay", "bala", "bili", "bunga", "bulak", "guba", "gabi", "lupa", "luka",
    "luyo", "lubo", "libo", "lanas", "lamak", "lamesa", "mainit", "maalat",
    "mabasa", "masa", "hagdan", "balud", "agus", "apas", "gawi", "duyan",
    "bugas", "centro", "campo", "poblacion",
})
# Study: Mask known non-event expressions before checking other disaster wording in the post.
NON_EVENT = re.compile(
    r"\bfire\s+(?:records?|departments?|stations?|engines?|trucks?|drills?|safety|"
    r"prevention|insurance|sales?|emblem)\b|\blandslide\s+(?:victory|win)\b|"
    r"\bflood\s+of\s+(?:emails?|messages?|notifications?)\b|\bbaha[’']i\b",
    re.IGNORECASE,
)


# Study: Collapse whitespace and trim working text.
def normalize(text):
    return re.sub(r"\s+", " ", text or "").strip()


# Study: Combine English disaster seeds from corpus.py with Cebu cities and municipalities from geography.py.
def location_disaster_queries():
    return sorted({f"{kind} {place}" for kind in DISASTER_CONCEPT_SEEDS
                   for place in PSGC_CEBU_CITIES_MUNICIPALITIES})


# Study: Cache escaped phrase patterns with flexible spacing and boundaries against partial-word matches.
@lru_cache(maxsize=32)
def phrase_pattern(phrases):
    parts = [re.escape(p).replace(r"\ ", r"\s+") for p in phrases if p]
    return re.compile(r"(?<!\w)(?:" + "|".join(parts) + r")(?!\w)", re.IGNORECASE)


# Study: Return unique normalized phrase matches for keyword and location checks.
def matches(text, phrases):
    names = tuple(sorted(phrases, key=lambda p: (-len(p), p)))
    if not names:
        return []
    return sorted({normalize(m.group()).lower() for m in phrase_pattern(names).finditer(text)})


# Study: Mask non-event phrases and match grouped multilingual vocabulary from corpus.py.
def disaster_matches(text):
    event_text = NON_EVENT.sub(" ", re.sub(r"https?://\S+", " ", normalize(text)))
    return {kind: found for kind, terms in get_retrieval_keyword_groups().items()
            if (found := matches(event_text, terms))}


# Study: Match gazetteer names while guarding names shared with ordinary words.
def locality_matches(text):
    found = matches(text, PSGC_CEBU_ALL_LOCATIONS)
    return [name for name in found if name not in COMMON_PLACE_WORDS or re.search(
        r"\b(?:brgy|bgy|barangay|city of|municipality of|sitio|purok)[\s.,:-]+"
        + re.escape(name) + r"\b|\b" + re.escape(name) + r"[\s,.-]+(?:cebu|city)\b",
        text, re.IGNORECASE)]


# Study: Match configured Cebu expressions or landmarks as direct candidate-location evidence.
def explicit_matches(text):
    return matches(text, CEBU_EXPLICIT_MARKERS | CEBU_LANDMARK_MARKERS)


# Study: Detect configured outside names and unresolved address or event-location qualifiers.
def conflicting_location(text, locations):
    # Study: Ask geography.py for any configured excluded names in the candidate.
    if find_out_of_bounds_matches(text):
        return True
    # The current gazetteer has no blacklist section. A shared name with
    # an explicit, unresolved address qualifier must not be rescued by bio.
    # Study: Check locality qualifiers so unresolved addresses cannot be rescued by author context.
    for name in locations:
        address = re.search(r"\b(?i:" + re.escape(name) + r"),\s*([A-Z][\w-]*(?:\s+[A-Z][\w-]*){0,2})", text)
        if address:
            qualifier = address.group(1)
            if not (explicit_matches(qualifier) or locality_matches(qualifier)
                    or qualifier.lower() in {"philippines", "ph"}):
                return True
    # Study: Inspect capitalized event-location wording as another conflict heuristic.
    event = re.search(
        r"\b(?i:fire|flood|earthquake|landslide|typhoon|sunog|baha|linog|bagyo)\b"
        r"[^.!?\n]{0,45}?\b(?:in|at|sa)\s+([A-Z][\w-]*(?:\s+[A-Z][\w-]*){0,2})", text)
    if event:
        place = event.group(1)
        return not (explicit_matches(place) or locality_matches(place))
    return False


# Study: Cache actual barangay-to-municipality pairs from the gazetteer.
@lru_cache(maxsize=1)
def hierarchy_pairs():
    gazetteer = load_psgc_cebu_gazetteer()
    return [(name.lower(), str(row.get("municipality", "")).lower())
            for name, rows in gazetteer.get("barangays", {}).items() for row in rows]


# Study: Require supported Cebu address wording or a related barangay-municipality pair in author context.
def credible_context(text, recent=False):
    """Resolve profile geography, rather than accepting any shared place name."""
    text = re.sub(r"https?://\S+", " ", text or "")
    # Study: Reject empty or conflicting author context before considering positive evidence.
    if not text or conflicting_location(text, locality_matches(text)):
        return False
    explicit = explicit_matches(text)
    # Study: Require locative or address wording rather than any casual Cebu mention.
    if explicit:
        # Study: Recognize wording such as based in Cebu or taga Sugbo.
        locative = bool(re.search(
            r"\b(?:in|at|from|sa|taga|based in|live in|located in)\s+(?:\w+\s+){0,3}"
            r"(?:cebu|sugbo)\b|\b(?:cebu|sugbo)[ -]+based\b",
            text, re.IGNORECASE))
        # Study: Recognize a simple Cebu or Sugbo address with optional address suffixes.
        address = bool(re.fullmatch(
            r"(?:cebu|sugbo)(?:\s+(?:city|province))?(?:,?\s*philippines)?[.!]?", text.strip(), re.IGNORECASE))
        # Study: Require recognized locality and barangay-style wording tied to Cebu or Sugbo.
        resolved_address = bool(locality_matches(text) and re.search(
            r"\b(?:brgy|barangay|sitio|purok)\b.*\b(?:cebu|sugbo)\b", text, re.IGNORECASE))
        return locative or address or resolved_address
    # Study: Without explicit markers, require a barangay and its actual municipality together.
    localities = set(locality_matches(text))
    # Reuse the gazetteer's actual barangay -> municipality hierarchy.
    return any(b != m and b in localities and m in localities for b, m in hierarchy_pairs())


# Study: Build acceptance evidence shared by both main saving paths.
def retrieval_metadata(decision):
    return {"retrieval_status": "accepted", "retrieval_rule_version": RETRIEVAL_RULE_VERSION,
            "cebu_matched_level": decision["verification"],
            "matched_disaster_keywords": decision["disasters"],
            "semantic_relevance": decision.get("semantic_relevance"),
            "retrieval_disaster_types": list(decision["disasters"])}


# Study: Manage evaluation, author caches, counters, and trace logging for one pass.
class RetrievalRun:
    # Study: Initialize this pass identity, context fetchers, caches, counters, and trace file.
    def __init__(self, bio_fetch, recent_fetch):
        # Study: Give the pass its own identity, caches, and counters.
        self.id = uuid4().hex[:10]
        self.bio_fetch, self.recent_fetch = bio_fetch, recent_fetch
        self.bios, self.recent = {}, {}
        self.counts = Counter()
        self.closed = False
        self.current_search_query = None
        self._file_handler = None
        self.log_path = None
        self._context_token = _active_retrieval_run.set(self.id)
        # Study: Create a per-run file in the configured or default api/logs/retrieval directory.
        try:
            log_dir = Path(os.getenv("AGAPAI_RETRIEVAL_LOG_DIR") or
                           Path(__file__).resolve().parents[1] / "logs" / "retrieval")
            log_dir.mkdir(parents=True, exist_ok=True)
            timestamp = datetime.now(timezone(timedelta(hours=8))).strftime("%Y%m%d_%H%M%S_%f")
            self.log_path = (log_dir / f"retrieval_{timestamp}_{self.id}.log").resolve()
            self._file_handler = logging.FileHandler(self.log_path, encoding="utf-8")
            self._file_handler.setLevel(logging.DEBUG)
            self._file_handler.setFormatter(logging.Formatter("%(message)s"))
            self._file_handler.addFilter(_RunFileFilter(self.id))
            logger.addHandler(self._file_handler)
        # Study: Continue console tracing if the run file cannot be opened.
        except OSError as error:
            self.log_path = None
            self.error("OPEN_LOG_FILE", error)
        self.log("START_RETRIEVAL", detail=False,
                 log_file=str(self.log_path) if self.log_path else None)

    # Study: Expose the run object to its with block.
    def __enter__(self):
        return self

    # Study: Record an escaping error and always finish the run when the with block ends.
    def __exit__(self, kind, error, traceback):
        if error is not None:
            self.error("RETRIEVAL", error)
        self.finish()

    # Study: Write a named stage and structured fields with the run ID.
    def log(self, stage, detail=True, **fields):
        message = "[RETRIEVAL_TRACE] run=%s %s %s"
        (logger.debug if detail else logger.info)(
            message, self.id, stage, json.dumps(fields, ensure_ascii=True, sort_keys=True),
            extra={"retrieval_run": self.id})

    # Study: Remember the current discovery query and log its optional candidate count.
    def query(self, query, count=None):
        self.current_search_query = query
        self.log("SEARCH_QUERY", query=query, candidates_returned=count)

    # Study: Count failures and log exception types without provider messages that could contain credentials.
    def error(self, stage, error, post_id=None):
        self.counts["errors"] += 1
        # Exception type only: provider messages can contain request credentials.
        self.log("ERROR", detail=False, failed_stage=stage, post_id=post_id, error=type(error).__name__)

    # Study: Fetch or reuse author bio or recent-post evidence supporting Cebu geography.
    def context(self, actor, stage, post_id, available_bio=None):
        # Study: Keep bio and recent-post evidence in separate per-author caches.
        cache = self.bios if stage == "AUTHOR_BIO" else self.recent
        # Study: Fetch context only on the first check of this actor at this stage in the run.
        if actor not in cache:
            try:
                # Study: Use an available bio even if empty, or fetch the profile when no bio was supplied.
                if stage == "AUTHOR_BIO":
                    text = available_bio if available_bio is not None else self.bio_fetch(actor)
                    cache[actor] = credible_context(text)
                # Study: Inspect at most five returned recent texts and pass if any has credible Cebu context.
                else:
                    cache[actor] = any(credible_context(text, recent=True)
                                       for text in list(self.recent_fetch(actor, limit=5))[:5])
            # Study: Cache failed context checks as false rather than counting missing information as evidence.
            except Exception as error:
                self.error(stage, error, post_id)
                cache[actor] = False
        self.log("CASCADE_LEVEL=" + stage, post_id=post_id, cebu_verified=cache[actor])
        return cache[actor]

    # Study: Apply the shared disaster-keyword, Cebu verification, and semantic gates.
    def evaluate(self, text, post_id=None, actor=None, available_bio=None, *,
                 author_did=None, author_handle=None, search_query=None, search_term=None):
        # Study: Preserve original text while removing HTTP links and normalizing the text used by rules.
        original_text = text
        text = normalize(re.sub(r"https?://\S+", " ", text or ""))
        self.counts["candidates"] += 1
        self.log("CANDIDATE_FOUND", post_id=post_id)
        # Study: Apply corpus.py-backed keywords before author requests or semantic inference.
        disaster = disaster_matches(text)
        self.log("DISASTER_CHECK", post_id=post_id, matched=bool(disaster), matches=disaster)
        locations, explicit, verification = [], [], None
        # Study: Default to keyword rejection until a later gate establishes another result.
        reason = "NO_DISASTER_MATCH"
        # Study: Check geography only after a supported disaster keyword matches.
        if disaster:
            # Study: Find supported locality names and direct Cebu or landmark markers in the candidate itself.
            locations, explicit = locality_matches(text), explicit_matches(text)
            self.log("LOCATION_CHECK", post_id=post_id, source="CEBU_GAZETTEER",
                     locations=locations, explicit_cebu=bool(explicit))
            # Study: Reject conflicts before a positive marker or author context can verify Cebu.
            if conflicting_location(text, locations):
                reason = "CONFLICTING_LOCATION"
            # Study: Reject absent candidate geography without consulting the author bio or recent posts.
            elif not locations and not explicit:
                reason = "NO_GAZETTEER_LOCATION"
            # Study: Verify Cebu directly from the candidate marker or configured landmark.
            elif explicit:
                verification = "EXPLICIT_CEBU"
            # Study: Try author-bio evidence for a candidate locality lacking a direct marker.
            elif actor and self.context(actor, "AUTHOR_BIO", post_id, available_bio):
                verification = "AUTHOR_BIO"
            # Study: Try recent author context only when the bio did not verify Cebu.
            elif actor and self.context(actor, "AUTHOR_RECENT_POSTS", post_id):
                verification = "AUTHOR_RECENT_POSTS"
            else:
                reason = "CEBU_NOT_VERIFIED"
        semantic = None
        # Study: Run semantic relevance only after keyword and geographic verification succeed.
        if verification is not None:
            self.log("SEMANTIC_CHECK_START", detail=False, post_id=post_id)
            try:
                # Study: Delegate meaning analysis to relevance.py and its local model helpers.
                semantic = analyze_disaster_relevance(text)
                self.log("SEMANTIC_CHECK", detail=False, post_id=post_id, **semantic)
                # Study: Reject when semantic output fails the winning-disaster-label and score rule.
                if not semantic["relevant"]:
                    reason = "MODEL_NOT_DISASTER"
            # Study: Reject translation or inference failure instead of bypassing the semantic gate.
            except Exception as error:
                semantic = None
                self.error("SEMANTIC_CHECK", error, post_id)
                reason = "MODEL_CHECK_FAILED"
        # Study: Accept only after keyword-driven geographic verification and a positive semantic result.
        accepted = verification is not None and semantic is not None and semantic["relevant"]
        # Study: Count acceptance by verification method or rejection by decision reason.
        if accepted:
            reason = "DISASTER_AND_VERIFIED_CEBU_LOCATION"
            self.counts["accepted"] += 1
            self.counts[verification] += 1
        else:
            self.counts["rejected"] += 1
            self.counts[reason] += 1
        # Study: Preserve author identifiers, the query, and original content for decision inspection.
        post_details = {
            "author_did": author_did or (actor if actor and actor.startswith("did:") else None),
            "author_handle": author_handle or (actor if actor and not actor.startswith("did:") else None),
            "text": original_text,
            "search_query": search_query,
        }
        self.log("DECISION=" + ("ACCEPT" if accepted else "REJECT"), post_id=post_id,
                 reason=reason, verification=verification, **post_details)
        # Study: Convert internal reason codes into readable decision explanations.
        reason_description = {
            "DISASTER_AND_VERIFIED_CEBU_LOCATION": "Disaster keywords, Cebu verification, and model relevance checks passed.",
            "MODEL_NOT_DISASTER": "The model did not confidently identify a literal disaster-related post.",
            "MODEL_CHECK_FAILED": "The model relevance check failed; the post was not accepted.",
            "NO_DISASTER_MATCH": "No supported disaster keywords matched.",
            "CONFLICTING_LOCATION": "The post mentions a conflicting location outside Cebu.",
            "NO_GAZETTEER_LOCATION": "No Cebu gazetteer location or explicit Cebu mention was found.",
            "CEBU_NOT_VERIFIED": "The location could not be verified as being in Cebu.",
        }[reason]
        # Study: Describe how the candidate location was verified for the readable log.
        verification_description = {
            "EXPLICIT_CEBU": "Explicit Cebu mention in the post",
            "AUTHOR_BIO": "Cebu location verified through the author's bio",
            "AUTHOR_RECENT_POSTS": "Cebu location verified through the author's recent posts",
            None: "Not verified",
        }[verification]

        # Study: Log the query, result, author, evidence method, and original text together.
        logger.info(
            "[RETRIEVAL POST] run=%s\n"
            "Search query: %s\n"
            "Status: %s\n"
            "Post ID or URI: %s\n"
            "Author DID: %s\n"
            "Author handle: %s\n"
            "Search query: %s\n"
            "Decision reason: %s\n"
            "Cebu verification method: %s\n"
            "Full post text:\n%s\n"
            "[END RETRIEVAL POST]",
            self.id, search_term or self.current_search_query or search_query or "Not available",
            "ACCEPTED" if accepted else "DECLINED",
            post_id or "Not available", post_details["author_did"] or "Not available",
            post_details["author_handle"] or "Not available", search_query or "Not available",
            reason_description, verification_description, original_text or "",
            extra={"retrieval_run": self.id},
        )
        # Study: Return the decision and evidence to the collection loop that controls saving.
        return {"accepted": accepted, "reason": reason, "verification": verification,
                "locations": sorted(set(locations + explicit)), "disasters": disaster,
                "semantic_relevance": semantic}

    # Study: Write final counters once and close the handler while restoring previous run context.
    def finish(self):
        # Study: Prevent repeated summaries when explicit finish and context exit both call cleanup.
        if not self.closed:
            self.closed = True
            try:
                self.log("RETRIEVAL SUMMARY", detail=False, candidates_found=self.counts["candidates"],
                         accepted=self.counts["accepted"], rejected=self.counts["rejected"],
                         rejected_no_disaster=self.counts["NO_DISASTER_MATCH"],
                         rejected_no_cebu_location=self.counts["NO_GAZETTEER_LOCATION"],
                         rejected_cebu_unverified=self.counts["CEBU_NOT_VERIFIED"],
                         rejected_conflicting=self.counts["CONFLICTING_LOCATION"],
                         rejected_model=self.counts["MODEL_NOT_DISASTER"],
                         rejected_model_error=self.counts["MODEL_CHECK_FAILED"],
                         verified_explicit=self.counts["EXPLICIT_CEBU"],
                         verified_bio=self.counts["AUTHOR_BIO"],
                         verified_recent=self.counts["AUTHOR_RECENT_POSTS"], errors=self.counts["errors"])
                self.log("END_RETRIEVAL", detail=False,
                         log_file=str(self.log_path) if self.log_path else None)
            # Study: Close the handler and restore context even if summary logging fails.
            finally:
                if self._file_handler is not None:
                    logger.removeHandler(self._file_handler)
                    self._file_handler.close()
                _active_retrieval_run.reset(self._context_token)


# Study: Inject the bio and recent-feed fetchers from bluesky.py into a new run.
def new_retrieval_run():
    return RetrievalRun(get_author_bio_text, get_recent_post_texts)


# Study: Check keywords only without geographic or semantic evaluation.
def is_disaster_related_text(text):
    return bool(disaster_matches(text))


# Study: Expose guarded locality matching to callers needing Cebu names.
def find_valid_cebu_localities(text):
    return locality_matches(text or "")


# Study: Expose marker and landmark matching without full evaluation.
def mentions_cebu_explicitly(text):
    return bool(explicit_matches(text or ""))


# Study: Run full evaluation and translate its verification category into the wrapper output.
def cascade_check_cebu_relevance(post_text, author_did=None, author_handle=None):
    run = new_retrieval_run()
    try:
        decision = run.evaluate(post_text, actor=author_did or author_handle,
                                author_did=author_did, author_handle=author_handle)
        level = {"EXPLICIT_CEBU": "post_text", "AUTHOR_BIO": "author_bio",
                 "AUTHOR_RECENT_POSTS": "author_recent_posts"}.get(decision["verification"])
        return decision["accepted"], level, decision["locations"]
    finally:
        run.finish()


# Study: Return full acceptance alongside a separate keyword-match boolean.
def post_matches_dual_condition(post_text, author_did=None, author_handle=None):
    relevant, _, _ = cascade_check_cebu_relevance(post_text, author_did, author_handle)
    return relevant, bool(disaster_matches(post_text))


# Study: Run location-query discovery and save only posts accepted by the shared evaluator.
def retrieve_and_filter_cebu_disaster_posts(
    start_date,
    end_date,
    max_posts=-1,
    location_terms=None,
):
    # Study: Require MongoDB for saved-URI checks and accepted-post persistence.
    if not mongo_connected or db is None:
        raise RuntimeError("MongoDB is not connected.")

    # Study: Use route-prepared location queries or get default queries from geography.py.
    location_terms = location_terms if location_terms is not None else get_cebu_location_search_terms()

    # Study: Use bluesky.py to format the requested lower and upper date bounds.
    since_value = format_bluesky_date_bound(start_date)
    until_value = format_bluesky_date_bound(end_date, end_of_day=True)

    # Study: Select the collection storing posts accepted by this retrieval flow.
    raw_posts_col = db["raw_posts"]

    # Study: Load saved identifiers to skip them before evaluation.
    existing_uris = set(raw_posts_col.distinct("uri"))
    skipped_already_saved = 0

    # originally requested since_value when raw_posts is empty (first run).
    # Study: Use the latest saved timestamp when available, which can narrow the requested interval.
    bluesky_since_value = resolve_incremental_since(raw_posts_col, fallback_since=since_value)
    used_incremental_fetch = bluesky_since_value != since_value
    # Study: Start independent tracing, author caches, and counters for this pass.
    with new_retrieval_run() as run:
        run.log("DATE_WINDOW", since=bluesky_since_value, until=until_value,
                incremental=used_incremental_fetch)
        # Study: Initialize new-candidate, acceptance, rejection, and seen-URI tracking.
        total_fetched = 0
        matched_count = 0
        discarded_count = 0
        seen_uris = set()

        # Study: Search each prepared location phrase separately.
        for search_query in location_terms:
            run.query(search_query)
            try:
                # Study: Fetch query results through bluesky.py with the effective dates and per-query cap.
                search_results = search_bluesky_posts(
                    search_query, max_posts, since=bluesky_since_value, until=until_value
                )
            # Study: Log query failure and continue to the next query instead of ending the pass.
            except RuntimeError as search_error:
                run.error("SEARCH_QUERY", search_error)
                continue

            run.query(search_query, len(search_results))
            # Study: Inspect each returned candidate before content or geographic checks.
            for post_view in search_results:
                post_uri = get_attr(post_view, "uri")
                # Study: Skip missing identifiers and candidates already encountered in this pass.
                if not post_uri or post_uri in seen_uris:
                    continue

                # Study: Skip saved posts without rerunning the current acceptance rules.
                if post_uri in existing_uris:
                    seen_uris.add(post_uri)
                    skipped_already_saved += 1
                    continue
                seen_uris.add(post_uri)
                # Study: Count one unique unsaved candidate rather than every provider result.
                total_fetched += 1

                # Study: Extract original content and author fields from the provider response.
                record = get_attr(post_view, "record")
                post_text = get_attr(record, "text", "") if record else get_attr(post_view, "text", "")

                author = get_attr(post_view, "author")
                # Study: Evaluate the candidate using its text, author evidence, and discovery query.
                decision = run.evaluate(post_text, post_id=post_uri,
                                        actor=get_attr(author, "did") or get_attr(author, "handle"),
                                        available_bio=get_attr(author, "description"),
                                        author_did=get_attr(author, "did"),
                                        author_handle=get_attr(author, "handle"), search_query=search_query)
                # Study: Count a rejection and skip saving this candidate.
                if not decision["accepted"]:
                    discarded_count += 1
                    continue

                matched_count += 1
                # Study: Combine original post fields with acceptance evidence from retrieval_metadata.
                raw_post_document = {
                    **retrieval_metadata(decision),
                    "uri": post_uri,
                    "author_did": get_attr(author, "did"),
                    "author_handle": get_attr(author, "handle"),
                    "text": post_text,
                    "reply_parent_uri": get_reply_parent_uri(post_view),
                    "created_at": get_attr(record, "created_at") if record else None,
                    "retrieval_source": "dual_condition_cebu_disaster_filter",
                    "date_range_start": start_date,
                    "date_range_end": end_date,
                }
                # Study: Save by URI and insert when no matching document exists.
                raw_posts_col.update_one({"uri": post_uri}, {"$set": raw_post_document}, upsert=True)
                # Study: Trace the successful database write and its save time.
                run.log("MONGODB_POST_SAVED", detail=False, post_id=post_uri,
                        database=db.name, collection=raw_posts_col.name,
                        saved_at=datetime.now(timezone.utc).isoformat())

        # Study: Log final save and already-stored skip counts.
        run.log("PERSISTENCE_SUMMARY", saved=matched_count,
                skipped_already_saved=skipped_already_saved)

        run.finish()
        # Study: Return counters and the effective start bound to routes.py.
        return {
            "total_fetched": total_fetched,
            "matched": matched_count,
            "discarded": discarded_count,
            "skipped_already_saved": skipped_already_saved,
            "bluesky_since_value": bluesky_since_value,
            "used_incremental_fetch": used_incremental_fetch,
        }


# Study: Run disaster-query discovery with the same evaluator and saving rules.
def retrieve_and_cascade_filter_disaster_posts(
    start_date,
    end_date,
    max_posts=-1,
    include_barangays=False,
):
    """Discover dialect-only candidates; validate rules before raw persistence."""
    # Study: Require MongoDB for saved-URI checks and accepted-post persistence.
    if not mongo_connected or db is None:
        raise RuntimeError("MongoDB is not connected.")

    # Study: Get translated and explicit disaster discovery forms from corpus.py.
    search_source_terms = get_dialect_only_disaster_terms()

    # Study: Use bluesky.py to format the requested lower and upper date bounds.
    since_value = format_bluesky_date_bound(start_date)
    until_value = format_bluesky_date_bound(end_date, end_of_day=True)

    # Study: Select the collection storing posts accepted by this retrieval flow.
    raw_posts_col = db["raw_posts"]
    # Study: Load saved identifiers to skip them before evaluation.
    existing_uris = set(raw_posts_col.distinct("uri"))
    skipped_already_saved = 0

    # Study: Use the latest saved timestamp when available, which can narrow the requested interval.
    bluesky_since_value = resolve_incremental_since(raw_posts_col, fallback_since=since_value)
    used_incremental_fetch = bluesky_since_value != since_value
    # Study: Start independent tracing, author caches, and counters for this pass.
    with new_retrieval_run() as run:
        run.log("DATE_WINDOW", since=bluesky_since_value, until=until_value,
                incremental=used_incremental_fetch)
        # Study: Initialize new-candidate, acceptance, rejection, and seen-URI tracking.
        total_fetched = 0
        matched_count = 0
        discarded_count = 0
        seen_uris = set()

        # Study: Keep terms of at least four characters and add English disaster-plus-municipality queries.
        search_terms = sorted({term for term in search_source_terms if len(term) >= 4}
                              | set(location_disaster_queries()))

        # Study: Add standalone formatted barangay queries when requested by the route.
        if include_barangays:
            barangay_terms = {format_location_name(name) for name in PSGC_CEBU_BARANGAYS}
            search_terms = sorted(set(search_terms) | barangay_terms)

        # Study: Search second-pass discovery terms with the same provider helper and evaluator.
        for search_query in search_terms:
            run.query(search_query)
            try:
                # Study: Fetch query results through bluesky.py with the effective dates and per-query cap.
                search_results = search_bluesky_posts(
                    search_query, max_posts, since=bluesky_since_value, until=until_value
                )
            # Study: Log query failure and continue to the next query instead of ending the pass.
            except RuntimeError as search_error:
                run.error("SEARCH_QUERY", search_error)
                continue

            run.query(search_query, len(search_results))
            # Study: Inspect each returned candidate before content or geographic checks.
            for post_view in search_results:
                post_uri = get_attr(post_view, "uri")
                # Study: Skip missing identifiers and candidates already encountered in this pass.
                if not post_uri or post_uri in seen_uris:
                    continue
                # Study: Skip saved posts without rerunning the current acceptance rules.
                if post_uri in existing_uris:
                    seen_uris.add(post_uri)
                    skipped_already_saved += 1
                    continue
                seen_uris.add(post_uri)
                # Study: Count one unique unsaved candidate rather than every provider result.
                total_fetched += 1

                # Study: Extract original content and author fields from the provider response.
                record = get_attr(post_view, "record")
                post_text = get_attr(record, "text", "") if record else get_attr(post_view, "text", "")
                author = get_attr(post_view, "author")
                author_did = get_attr(author, "did")
                author_handle = get_attr(author, "handle")

                # Study: Evaluate the candidate using its text, author evidence, and discovery query.
                decision = run.evaluate(post_text, post_id=post_uri,
                                        actor=author_did or author_handle,
                                        available_bio=get_attr(author, "description"),
                                        author_did=author_did, author_handle=author_handle,
                                        search_query=search_query)
                # Study: Count a rejection and skip saving this candidate.
                if not decision["accepted"]:
                    discarded_count += 1
                    continue

                matched_count += 1
                # Study: Combine original post fields with acceptance evidence from retrieval_metadata.
                raw_post_document = {
                    **retrieval_metadata(decision),
                    "uri": post_uri,
                    "author_did": author_did,
                    "author_handle": author_handle,
                    "text": post_text,
                    "reply_parent_uri": get_reply_parent_uri(post_view),
                    "created_at": get_attr(record, "created_at") if record else None,
                    "retrieval_source": "cascade_disaster_term_filter",
                    "date_range_start": start_date,
                    "date_range_end": end_date,
                }
                # Study: Save by URI and insert when no matching document exists.
                raw_posts_col.update_one({"uri": post_uri}, {"$set": raw_post_document}, upsert=True)
                # Study: Trace the successful database write and its save time.
                run.log("MONGODB_POST_SAVED", detail=False, post_id=post_uri,
                        database=db.name, collection=raw_posts_col.name,
                        saved_at=datetime.now(timezone.utc).isoformat())

        # Study: Log final save and already-stored skip counts.
        run.log("PERSISTENCE_SUMMARY", saved=matched_count,
                skipped_already_saved=skipped_already_saved)

        run.finish()
        # Study: Return counters and the effective start bound to routes.py.
        return {
            "total_fetched": total_fetched,
            "matched": matched_count,
            "discarded": discarded_count,
            "skipped_already_saved": skipped_already_saved,
            "bluesky_since_value": bluesky_since_value,
            "used_incremental_fetch": used_incremental_fetch,
        }
