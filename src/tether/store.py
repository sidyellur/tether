"""store.py - the memory store. Owns ALL SQL.

One table (`memories`) plus an external-content FTS5 index kept in sync by
triggers. The four verbs and the boot index are the only public surface;
nothing outside this module speaks SQL.
"""

import bisect
import functools
import json
import re
import struct
import sys
import threading
import time
import warnings
from datetime import datetime, timedelta, timezone

from . import graph, sync
from .graph import Graph

VALID_TYPES = ("user", "feedback", "project", "reference")

_TABLE_SCHEMA = """
CREATE TABLE IF NOT EXISTS memories (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    type       TEXT NOT NULL CHECK (type IN ('user','feedback','project','reference')),
    title      TEXT NOT NULL,
    title_norm TEXT NOT NULL,
    body       TEXT NOT NULL,
    tags       TEXT NOT NULL DEFAULT '',
    links      TEXT NOT NULL DEFAULT '[]',
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    device_id  TEXT NOT NULL DEFAULT ''
);
-- idx_memories_dedup is created/upgraded in _ensure_dedup_unique_index(), not
-- here: it needs to become a partial UNIQUE index (#41) but must degrade
-- gracefully on a live DB that already has duplicate current rows, which
-- plain executescript() can't express.
CREATE INDEX IF NOT EXISTS idx_memories_updated ON memories(updated_at);

-- #111: a derived index over `memories.tags` (which stays the source of
-- truth - row shape, export format and existing tests all depend on the
-- comma-joined string). Kept in sync by the triggers in _TAGS_TRIGGER_SCHEMA
-- below, so tag-filtered recall can use an indexed lookup instead of pulling
-- every current row's tags into Python and filtering there.
CREATE TABLE IF NOT EXISTS memory_tags (
    memory_id INTEGER NOT NULL,
    tag       TEXT NOT NULL,
    PRIMARY KEY (memory_id, tag)
);
CREATE INDEX IF NOT EXISTS idx_memory_tags_tag ON memory_tags(tag);

-- What an update replaced (see Store._archive_previous). Its own table, not
-- archived rows in `memories`: there they stayed in the FTS index (lowering
-- the rank of the very memory being refined), survived a purge, burned ids,
-- and were re-embedded on every model change.
CREATE TABLE IF NOT EXISTS memory_versions (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    memory_id   INTEGER NOT NULL,
    title       TEXT NOT NULL,
    body        TEXT NOT NULL,
    tags        TEXT NOT NULL DEFAULT '',
    updated_at  TEXT NOT NULL,
    replaced_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_memory_versions_memory
    ON memory_versions(memory_id, id);
"""

# #111: keeps memory_tags in sync with memories.tags on every write path
# (remember()'s upsert, import_records, restore(), the CLI) without any of
# them having to know memory_tags exists. The json_each trick below turns
# "a,b,c" into the JSON array ["a","b","c"] by wrapping it in quotes and
# swapping the comma separators for `","`.
#
# #124: `"`, `\`, tab, newline and CR are all unsafe inside that wrapped
# string - a `"` breaks the quoting outright, and the other three make the
# wrapped text invalid JSON, which raised `malformed JSON` straight out of
# whatever write fired the trigger. _tags_to_str/_sanitize_tag strip all
# five from every tag at write time (see _TAG_UNSAFE_CHARS) so a value built
# through remember() is always safe - but _tags_json_array_sql() ALSO
# sanitizes inline, in SQL, because two things write `memories.tags` without
# going through _tags_to_str: a raw import/hand-edit of the DB file, and any
# row that predates this fix. Backfilling those (_backfill_memory_tags) must
# not crash on tags that were never sanitized - see #124's issue for the
# concrete case: opening any pre-existing DB with one bad tag made the
# server fail to start entirely. One shared SQL fragment, used by both the
# triggers and the backfill, keeps the two from drifting apart the way the
# Python (_sanitize_tag) and SQL (this file, pre-#124) sides once did.
#
# A soft-delete (forget()) only ever touches valid_to, never tags, so it
# does not fire memories_tags_au and a forgotten row's memory_tags entries
# are left in place - restore() then needs no memory_tags work of its own.
# _recall_by_tags (like every other reader) already joins through
# `valid_to IS NULL`, so an archived row's leftover memory_tags rows are
# naturally invisible until restore() clears valid_to again. Only a real
# DELETE (purge(), or a superseded row process never issues) should drop
# them, which memories_tags_ad handles.
def _tags_json_array_sql(tags_expr: str) -> str:
    """SQL expression turning a `memories.tags`-shaped column/value into the
    JSON array json_each() can walk, sanitizing inline first (see above)."""
    sanitized = tags_expr
    for ch, esc in (('"', ''), ('\\', ''), ('char(9)', ''),
                    ('char(10)', ''), ('char(13)', '')):
        lit = f"'{ch}'" if ch in ('"', "\\") else ch
        sanitized = f"replace({sanitized}, {lit}, '{esc}')"
    return f"""'["' || replace({sanitized}, ',', '","') || '"]'"""


_TAGS_TRIGGER_SCHEMA = f"""
CREATE TRIGGER IF NOT EXISTS memories_tags_ai AFTER INSERT ON memories BEGIN
    INSERT OR IGNORE INTO memory_tags(memory_id, tag)
    SELECT new.id, trim(value) FROM json_each({_tags_json_array_sql("new.tags")})
    WHERE trim(value) != '';
END;
CREATE TRIGGER IF NOT EXISTS memories_tags_au AFTER UPDATE OF tags ON memories BEGIN
    DELETE FROM memory_tags WHERE memory_id = old.id;
    INSERT OR IGNORE INTO memory_tags(memory_id, tag)
    SELECT new.id, trim(value) FROM json_each({_tags_json_array_sql("new.tags")})
    WHERE trim(value) != '';
END;
CREATE TRIGGER IF NOT EXISTS memories_tags_ad AFTER DELETE ON memories BEGIN
    DELETE FROM memory_tags WHERE memory_id = old.id;
END;
"""

# The FTS5 tokenizer is a property of the virtual table (#90). `porter`
# stems both index and query ("tests" matches "test", "deciding" matches
# "decided"): +4 points of evidence recall on LoCoMo. It is English-only, so
# it can be turned off (TETHER_FTS_STEMMING=0); either way migrate() rebuilds
# the table whenever the on-disk tokenizer differs from the configured one.
_FTS_TOKENIZE = {True: "tokenize='porter unicode61', ", False: ""}


def _fts_schema(stemming: bool) -> str:
    return ("CREATE VIRTUAL TABLE IF NOT EXISTS memories_fts USING fts5("
            f"title, body, tags, {_FTS_TOKENIZE[bool(stemming)]}"
            "content='memories', content_rowid='id');")


_TRIGGER_SCHEMA = """
CREATE TRIGGER IF NOT EXISTS memories_ai AFTER INSERT ON memories BEGIN
    INSERT INTO memories_fts(rowid, title, body, tags)
        VALUES (new.id, new.title, new.body, new.tags);
END;
CREATE TRIGGER IF NOT EXISTS memories_ad AFTER DELETE ON memories BEGIN
    INSERT INTO memories_fts(memories_fts, rowid, title, body, tags)
        VALUES ('delete', old.id, old.title, old.body, old.tags);
END;
CREATE TRIGGER IF NOT EXISTS memories_au AFTER UPDATE OF title, body, tags ON memories BEGIN
    INSERT INTO memories_fts(memories_fts, rowid, title, body, tags)
        VALUES ('delete', old.id, old.title, old.body, old.tags);
    INSERT INTO memories_fts(rowid, title, body, tags)
        VALUES (new.id, new.title, new.body, new.tags);
END;
"""

_META_SCHEMA = """
CREATE TABLE IF NOT EXISTS meta (
    key   TEXT PRIMARY KEY,
    value TEXT NOT NULL
);
"""


class AgentError(ValueError):
    """An error whose message is written for the calling agent: a bad
    argument, an unknown id, a disabled feature. A ValueError subclass so
    existing `except ValueError` callers keep working; its own class so the
    server can tell it apart from a ValueError raised by a library (libsql
    reports database errors as plain ValueError) and so a failed write knows
    it was the request that was wrong, not the connection."""


# Errors that say the REQUEST was wrong, not the connection (see
# Store._write_with_replica_fallback). Plain ValueError is deliberately not
# here: the libsql client reports database errors as bare ValueError.
_REQUEST_ERRORS = (AgentError, TypeError, AttributeError, LookupError,
                   OverflowError, UnicodeError, json.JSONDecodeError)

def _is_busy(exc) -> bool:
    text = str(exc).lower()
    return "database is locked" in text or "database is busy" in text


# Limits on what one call may ask for. None of these is close to real use;
# they exist so a single malformed or hostile request cannot bloat every
# later session (titles are auto-loaded in the boot index), hold the store
# lock for seconds, or exhaust SQLite's bound-parameter limit.
_TITLE_MAX_CHARS = 500
_INDEX_TITLE_CHARS = 200        # per-line cap when rendering the boot index
_QUERY_MAX_TERMS = 64
_TAG_FILTER_MAX = 32
_SESSION_MAX_CHARS = 128
_LIMIT_MAX = 10_000
_BUDGET_MAX = 64
_INT64_MIN, _INT64_MAX = -2 ** 63, 2 ** 63 - 1

_SPACE_OR_CONTROL = re.compile(r"[\s\x00-\x1f\x7f-\x9f\u2028\u2029]+")


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _scrub(text: str) -> str:
    """`text` with any lone surrogate replaced by U+FFFD. A truncated emoji
    escape from a model ("\\ud83d") decodes to one, and SQLite cannot bind
    it: the write raised UnicodeEncodeError from deep inside the store."""
    try:
        text.encode("utf-8")
        return text
    except UnicodeEncodeError:
        return text.encode("utf-16", "surrogatepass").decode("utf-16", "replace")


def _clean_title(title: str) -> str:
    """A title as one line: every run of whitespace or control characters
    becomes a single space. Titles are printed one per line in the boot
    index that every session auto-loads, so a newline in one could forge
    further entries, a section header, or the status footer."""
    return _SPACE_OR_CONTROL.sub(" ", _scrub(title)).strip()


def _is_id(x) -> bool:
    """A real, storable memory id: an int (bool is an int subclass, and
    SQLite's affinity would match True or '1' or 1.0 to id 1) that fits a
    64-bit column."""
    return (isinstance(x, int) and not isinstance(x, bool)
            and _INT64_MIN <= x <= _INT64_MAX)


def _as_id(x):
    """`x` as a memory id, or None. Agents send ids as "12" or 12.0 often
    enough that refusing them would lose links that used to work; those are
    read as the integer they plainly mean (surrounding spaces ignored). What
    is NOT accepted is letting SQLite decide: its affinity also matches '1e0',
    '1.0' and True to id 1, and stored each spelling as it came."""
    # No 64-bit id has more than 19 digits; longer strings are not ids (and
    # int() refuses to parse more than a few thousand digits at all).
    if (isinstance(x, str) and 0 < len(x.strip()) <= 19
            and x.strip().isascii() and x.strip().isdigit()):
        x = int(x.strip())
    elif isinstance(x, float) and x.is_integer():
        x = int(x)
    return x if _is_id(x) else None


def _norm(title: str) -> str:
    """Normalize a title for the dedup probe: lowercase, collapse whitespace."""
    return re.sub(r"\s+", " ", title.strip().lower())


# #111 / #124: every character memories_tags_ai/au's json_each() trick can't
# survive unescaped: `"` breaks the quoting outright, `\` makes the wrapped
# string invalid JSON (SQLite's json_each then raises `malformed JSON` -
# which propagated out of remember() and, worse, out of migrate() when a
# pre-existing row already had one), and a raw control character (tab,
# newline, CR) is invalid inside a JSON string per spec even though SQLite's
# parser tolerates some of them inconsistently. _tags_to_str strips all four
# rather than rejecting, so a cosmetic character in a tag never raises.
_TAG_UNSAFE_CHARS = ('"', "\\", "\t", "\n", "\r", "\x00")


def _sanitize_tag(t: str) -> str:
    for ch in _TAG_UNSAFE_CHARS:
        t = t.replace(ch, "")
    return t.strip()


def _tags_to_str(tags) -> str:
    """Normalize tags into the stored comma-joined string. See
    _TAG_UNSAFE_CHARS for why these particular characters are stripped."""
    if not tags:
        return ""
    if isinstance(tags, str):
        parts = tags.split(",")
    else:
        parts = list(tags)
    cleaned = (_sanitize_tag(_scrub(t)) for t in parts
               if isinstance(t, str) and t.strip())
    return ",".join(t for t in cleaned if t)


def _parse_tags(tags) -> list:
    """Split a tag filter (comma-separated string or iterable) into normalized
    tokens. [] when there is nothing to filter on."""
    if not tags:
        return []
    if isinstance(tags, str):
        parts = tags.split(",")
    else:
        parts = list(tags)
    # Sanitized exactly as stored tags are, so a filter can match them.
    cleaned = (_sanitize_tag(_scrub(t)) for t in parts
               if isinstance(t, str) and t.strip())
    return [t for t in cleaned if t]


def _tags_match(stored_tags: str, required: list) -> bool:
    """Exact membership check: every tag in `required` must be one of the
    stored tags, split on commas - never a substring/LIKE match, so
    "proj:tether" never matches "proj:tether2"."""
    if not required:
        return True
    stored = {t.strip() for t in stored_tags.split(",") if t.strip()}
    return all(t in stored for t in required)


def _loads_links(text) -> list:
    """A row's `links` column as a list; [] if it is empty or not valid JSON
    (a hand-edited or damaged row must not make every later write to that
    memory, or the server's startup, raise)."""
    try:
        value = json.loads(text or "[]")
    except (TypeError, ValueError):
        return []
    return value if isinstance(value, list) else []


def _dedupe_links(links) -> list:
    """Order-preserving de-dupe of a links list, tolerant of None (#47)."""
    seen = set()
    out = []
    for x in (links or []):
        if x not in seen:
            seen.add(x)
            out.append(x)
    return out


# Function words that carry no retrieval signal. Dropped from the FTS query
# (#89) so a question's "when did ... the" doesn't OR in every memory that
# happens to contain "the"; FTS5's bm25 already down-weights them, but at
# OR-time they still cost candidates and rank. Deliberately short - anything
# not here just gets its (low) bm25 weight.
_STOPWORDS = frozenset("""
a an the and or but of to in on at for with by from as is are was were be been
being am do does did have has had will would can could should may might shall
what when where who whom whose which why how this that these those it its i
you he she they we me him her them us my your his their our mine yours theirs
ours if then than so not no yes about into over under again there here
""".split())


def _fts_query(raw: str):
    """Turn a free-text query into a safe FTS5 MATCH string.

    Each token is escaped and double-quoted so punctuation in the query can
    never produce an FTS5 syntax error (degrade, never throw), and the tokens
    are joined with OR so a natural-language query matches memories that
    contain SOME of its words - FTS5's bm25 then ranks a memory matching more
    of them higher. Before #89 tokens were space-joined, which FTS5 reads as
    AND: a memory had to contain EVERY word, so a question-shaped query
    ("when did I decide on the testing framework?") matched nothing 99.7% of
    the time on LoCoMo and the keyword arm was silent. Stop-words are dropped
    unless that would empty the query. Returns None when nothing usable is
    left.
    """
    # A NUL ends the string as far as FTS5's parser is concerned, leaving
    # the quoting below unterminated - treat it as whitespace.
    raw = raw.replace("\x00", " ")
    toks = [t for t in re.split(r"\s+", raw.strip()) if re.search(r"\w", t)]
    if not toks:
        return None
    kept = [t for t in toks
            if re.sub(r"[^\w]+", "", t).lower() not in _STOPWORDS]
    # Distinct terms, capped: FTS5's cost grows faster than linearly in the
    # number of OR-ed terms (tens of thousands take seconds, with the store
    # lock held), and nothing useful is asked with more than a few dozen.
    toks = list(dict.fromkeys(kept or toks))[:_QUERY_MAX_TERMS]
    return " OR ".join('"' + t.replace('"', '""') + '"' for t in toks)


def _embed_text(title: str, body: str) -> str:
    """The text an embedding represents: title and body together."""
    return f"{title}\n{body}"


def _pack(vec) -> bytes:
    """Serialize a float vector as little-endian float32 bytes."""
    return struct.pack(f"<{len(vec)}f", *vec)


def _unpack(blob: bytes) -> tuple:
    """Inverse of _pack: bytes -> tuple of floats."""
    return struct.unpack(f"<{len(blob) // 4}f", blob)


# Set in `meta` when a write that would have produced graph edges happened
# while the associative graph was disabled: a link made, or a memory
# embedded, with nothing wired. That is every `tether import` (the CLI opens
# the store without the graph) and any server run with TETHER_ASSOC=0. The
# next boot WITH the graph enabled replays what was missed - links from the
# `links` column in migrate(), semantic neighbours in backfill_embeddings()
# - and clears the marker. Without it, restored or imported links existed in
# the column but never in `edges`, so recall never followed them. Two
# markers because the two replays live in different places and the semantic
# one needs an embedder that may not be present on the same boot.
_UNWIRED_LINKS = "graph_unwired_links"
_UNWIRED_SEMANTIC = "graph_unwired_semantic"

# How many superseded versions of one memory are kept (see _archive_previous).
_VERSIONS_KEPT = 10

_RECENCY_WEIGHT = 0.25
_PRIMING_WEIGHT = 0.25
# #92: a flat bonus added to the seed score of every hit tagged with the
# current project. RRF scores are ~1/(60+rank), so adjacent ranks differ by
# ~0.00026 and 0.002 lifts a same-project hit about eight places past an
# otherwise-equal hit from another project - enough to win ties and near-ties,
# not enough to bury a clearly better match. Untagged memories (type "user",
# anything remembered before project awareness) are neither boosted nor
# penalized.
_PROJECT_BONUS = 0.002
# Memories about the person are global; everything else is about the work
# and gets the project tag by default.
_PROJECT_TAGGED_TYPES = frozenset({"project", "feedback", "reference"})


def _project_tag(project) -> str:
    return f"proj:{project}"


def _has_project_tag(tags_s: str) -> bool:
    return any(t.strip().startswith("proj:") for t in tags_s.split(","))
# Associative ranking protects the head and re-ranks the tail. _PROTECT_HEAD
# locks that many top v0.2 hits in place (so a direct hit can't be buried by
# spreading - the #25 regression), and everything below is re-ranked by spread
# activation to surface connected-but-weakly-matched memories. Larger == more
# protection, less upside. 8 predates the #15 seed floor, which bounds the seed
# set to genuinely-relevant hits (so `head` is now "protect the real seeds", not
# "protect the top 8 of the whole store"); the default likely wants re-tuning
# downward now that spread governs real slots -- tracked as a bench follow-up.
_PROTECT_HEAD = 8
# Minimum cosine a vector hit needs to seed an associative walk (#15). Without
# it, _vector_ids returns the whole store as near-tied seeds, so the associative
# tier can never label an edge-reached memory (everything is already a seed) and
# protect-head guards a meaningless order. 0.35 sits in the clean gap the bench
# corpus shows between entry targets (>=0.49) and distant golds (<=0.29 -- these
# should be reached by edges, not seeded); it leaves margin for real paraphrases.
_SEED_FLOOR = 0.35
# The relevance floor (Store(relevance_floor=...)) drops a direct hit whose
# bm25 score is under that fraction of the best hit's. A hit the vector arm
# found is exempt when its cosine reaches this: it matched by meaning, which
# a keyword score says nothing about. 0.5 is deliberately above _SEED_FLOOR -
# a hit can be similar enough to seed a walk without being similar enough to
# stand in a result on similarity alone.
_SEMANTIC_KEEP = 0.5


def _locked(method):
    """Serialize a public Store method's DB work under the store's lock
    (#83), but let any sync network wait it queues up happen AFTER the lock
    is released (#105).

    The mcp SDK runs sync tool functions on worker threads, one per inbound
    request, and an agent issues tool calls in parallel - so two calls can
    run at once against tether's single sqlite3 connection and single Store.
    sqlite3 serializes statements, not transactions: the module's implicit
    BEGIN races another thread's open transaction, one thread's commit()
    lands the other's half-finished write, and remember()'s
    last_insert_rowid() bookkeeping sees the other thread's inserts. Under a
    4-thread stress this produced "cannot start a transaction within a
    transaction", "cannot commit - no transaction is active" and dozens of
    creates misreported as updates per run. One re-entrant lock around each
    public entry point's DB work makes every call atomic; re-entrant because
    import_records calls remember()/link().

    #105: every write ends with `self._sync()`, and every read starts with
    `self._maybe_sync_for_read()`, either of which can block for up to a
    couple of seconds on the replica's network round-trip. Holding `_lock`
    across that wait serialized ALL threads' DB work (sub-millisecond)
    behind ONE thread's network wait. Neither `_sync()` nor
    `_maybe_sync_for_read()` now waits on the network directly - they just
    record `self._pending_sync = timeout` (see `_sync`). This wrapper drains
    that: it runs `method` under the lock as before, then - once the lock is
    released - performs the deferred `_sync_now(pending)` wait, if one was
    queued.

    `_locked` is re-entrant (import_records calls remember()/link(), both
    already `@_locked`), and only the OUTERMOST call may perform the
    deferred wait: an inner call draining it would (a) wait on the network
    while the outer call still holds the lock, defeating the point, and (b)
    fire once per inner call instead of once for the whole outer operation.
    `self._lock_depth` (a plain int, touched only by whichever thread
    currently holds `self._lock` - RLock makes that always exactly the one
    thread already inside this wrapper, so no extra synchronization is
    needed) counts nesting: it's incremented on entry and decremented in a
    `finally` so an exception from `method` can't leak it, and only the call
    that brings it back to 0 reads and clears `self._pending_sync` and goes
    on to drain it. Inner calls each overwrite `self._pending_sync` with
    their own timeout (last write wins) and leave it for the outermost call
    to drain - so a multi-record import_records does ONE deferred sync wait,
    not one per remember()/link() inside it, exactly like the un-refactored
    code did (each nested `_sync()` used to fire immediately, but always
    inside the SAME outer lock, so only the last one's timeout was ever
    actually waited on in serial before the lock was released anyway).

    #105 follow-up: `method` can raise AFTER already recording a pending
    sync - a read that calls `_maybe_sync_for_read()` up front and then
    fails further down, say. The snapshot-and-clear step used to live after
    the `try/finally`, so an exception skipped straight past it: the flags
    stayed set, this call's own deferred wait never ran, and the next
    unrelated `_locked` call drained the STALE `_pending_sync` instead -
    performing (or skipping, per its `_safe` flag) a sync wait that belongs
    to a call it has nothing to do with. The snapshot-and-clear now happens
    in the `finally` itself, so it runs whether or not `method` raised;
    `exc`, captured explicitly, is re-raised only after the deferred wait
    below has had its chance to run, preserving the original exception (and
    its traceback) for the caller.
    """
    @functools.wraps(method)
    def wrapper(self, *args, **kwargs):
        exc = None
        pending = pending_safe = None
        with self._lock:
            self._lock_depth += 1
            try:
                result = method(self, *args, **kwargs)
            except Exception as e:
                exc = e
            finally:
                self._lock_depth -= 1
                if self._lock_depth == 0:
                    pending = self._pending_sync
                    pending_safe = self._pending_sync_safe
                    self._pending_sync = None
                    self._pending_sync_safe = False
        # Outside `with self._lock` from here on: other threads' @_locked
        # calls can now acquire the lock and do their DB work while this
        # thread waits on the network below.
        if pending is not None:
            if pending_safe:
                # #62's read contract: an unreachable backend must not turn a
                # read into an error. `_sync_now` in production never raises
                # (sync.py swallows every failure itself) - this only matters
                # for a test double, but preserves the pre-#105 guarantee
                # exactly.
                try:
                    self._sync_now(pending)
                except Exception:
                    pass
            else:
                self._sync_now(pending)
        if exc is not None:
            raise exc
        return result
    return wrapper


def _rrf_scores(ranked_lists, k=60):
    """Reciprocal Rank Fusion as a {id: score} map (deterministic)."""
    scores = {}
    for lst in ranked_lists:
        for rank, mid in enumerate(lst):
            scores[mid] = scores.get(mid, 0.0) + 1.0 / (k + rank + 1)
    return scores


def _rrf_fuse(ranked_lists, k=60):
    """Reciprocal Rank Fusion: merge several ranked id-lists into one order
    without needing comparable scores across lists. Deterministic - ties break
    by ascending id."""
    return [mid for mid, _ in sorted(
        _rrf_scores(ranked_lists, k).items(), key=lambda kv: (-kv[1], kv[0]))]


def _age_days(iso: str, now_iso: str) -> float:
    a = datetime.fromisoformat(iso)
    b = datetime.fromisoformat(now_iso)
    return max(0.0, (b - a).total_seconds() / 86400.0)


def _decay_factor(age_days: float, half_life_days: float) -> float:
    return 0.5 ** (age_days / half_life_days)


# How long a read-path sync is allowed to block (#62). Deliberately much
# shorter than the 2.0s write-path default: recall is the latency-visible hot
# path, and sync_now runs the pull on a background thread that keeps going
# after we stop waiting. So a slow backend costs at most this much, and its
# data lands for the NEXT read instead - the freshening is self-healing rather
# than something recall has to block on.
_READ_SYNC_TIMEOUT = 1.0

# Default excerpt width (#30). recall used to return every hit's FULL body, so
# one 55KB memory made unrelated queries cost 77KB of serialize-and-pipe while
# the retrieval itself took under a millisecond - the response was fat, not the
# engine. Search engines solved this long ago: return a ranked index of
# pointers with enough text to judge relevance, and let the caller fetch the
# one document it actually wants. 500 chars is the issue's own estimate for
# taking those 77KB payloads to ~1-2KB.
_EXCERPT_CHARS = 500
# How far to hunt for a word boundary before giving up and cutting mid-word.
_EXCERPT_SNAP = 40


def _excerpt_anchor(low: str, query, max_chars: int):
    """(first, last) character offsets of the stretch of `low` that best
    answers `query`, or None when no query word occurs in it.

    The best stretch is the `max_chars` window holding the most DISTINCT
    query words, each counted once and weighted so that a word that is rare
    in this body counts for more than one that is everywhere in it. Before
    this, the excerpt centred on the earliest occurrence of ANY query word -
    usually a name or a common word near the top - so 98% of excerpts of a
    long memory were just its opening lines, and the part that answered the
    question was in view only a quarter of the time (now over half, same
    width). Stop-words are ignored unless the query is nothing but.

    Two passes over the sorted occurrences with a sliding window, so the
    cost is linear in how often the query words appear; ties go to the
    earliest stretch, keeping the result deterministic.
    """
    # A word longer than the window can never fit in one (and broke the
    # window bookkeeping below: recall raised KeyError on a pasted hash).
    words = {t for t in re.split(r"\W+", (query or "").lower())
             if 3 <= len(t) <= max_chars}
    words = {t for t in words if t not in _STOPWORDS} or words
    occurrences = []
    for word in words:
        at = low.find(word)
        while at != -1:
            occurrences.append((at, word))
            at = low.find(word, at + 1)
    if not occurrences:
        return None
    occurrences.sort()
    total = {}
    for _, word in occurrences:
        total[word] = total.get(word, 0) + 1
    weight = {word: 1.0 + 1.0 / n for word, n in total.items()}
    best = -1.0
    best_words = set()
    in_window = {}
    score = 0.0
    right = 0
    for left in range(len(occurrences)):
        start = occurrences[left][0]
        while (right < len(occurrences) and
               occurrences[right][0] + len(occurrences[right][1]) - start <= max_chars):
            word = occurrences[right][1]
            if not in_window.get(word):
                score += weight[word]
            in_window[word] = in_window.get(word, 0) + 1
            right += 1
        if score > best + 1e-12:
            best = score
            best_words = {w for w, n in in_window.items() if n}
        word = occurrences[left][1]
        in_window[word] -= 1
        if not in_window[word]:
            score -= weight[word]
    # The winning window is only "some max_chars stretch holding these
    # words"; its left edge is wherever the scan happened to be. Centre the
    # excerpt on the TIGHTEST stretch that holds every one of them instead,
    # so a frequent word far to one side can't push the rare one - usually
    # the point of the query - out to the edge and cut off what follows it.
    need = len(best_words)
    have = {}
    span = None
    left = 0
    for right, (at, word) in enumerate(occurrences):
        if word not in best_words:
            continue
        have[word] = have.get(word, 0) + 1
        while len(have) == need:
            first_at, first_word = occurrences[left]
            if first_word in best_words:
                width = at + len(word) - first_at
                if span is None or width < span[1] - span[0]:
                    span = (first_at, at + len(word))
                have[first_word] -= 1
                if not have[first_word]:
                    del have[first_word]
            left += 1
    at, word = occurrences[0]
    return span or (at, at + len(word))


def _excerpt(body: str, query, max_chars: int):
    """(text, truncated) - a relevance-centered window of `body`.

    Centers on the stretch of the body where the query's words cluster (see
    _excerpt_anchor), so the caller sees WHY the memory matched rather than
    just its opening lines. Falls back to the head of the body when nothing
    matches (a semantic-only hit, or a tag lookup with no query at all).
    Ellipses mark where text was cut.
    """
    if max_chars <= 0 or not body or len(body) <= max_chars:
        return body, False
    low = body.lower()
    if len(low) != len(body):
        # A few characters lowercase to more than one code point ('İ'), which
        # would shift every offset found in `low` away from `body`. Fold
        # character by character instead, leaving those few as they are.
        low = "".join(c if len(c.lower()) != 1 else c.lower() for c in body)
    anchor = _excerpt_anchor(low, query, max_chars)
    if anchor is None:
        cut = body[:max_chars].rstrip()
        return cut + "…", True
    first, last = anchor
    start = max(0, first - max(0, max_chars - (last - first)) // 2)
    end = min(len(body), start + max_chars)
    start = max(0, end - max_chars)     # re-anchor if we hit the tail
    # Snap to word boundaries, but never past the matched stretch itself:
    # when it fills the window, snapping used to trim the matched words off.
    if start > 0:                       # snap forward to a word boundary
        space = body.find(" ", start, start + _EXCERPT_SNAP)
        if space != -1 and space + 1 <= first:
            start = space + 1
    if end < len(body):                 # snap back to a word boundary
        space = body.rfind(" ", max(start, end - _EXCERPT_SNAP), end)
        if space != -1 and space >= last:
            end = space
    out = body[start:end].strip()
    if start > 0:
        out = "…" + out
    if end < len(body):
        out = out + "…"
    return out, True


def _index_line(mid, type_, title) -> str:
    """One boot-index entry. The title is cleaned and capped again here, not
    only when it is written, because rows written by an older tether or
    pulled from another device never went through today's remember()."""
    title = _clean_title(title or "")
    if len(title) > _INDEX_TITLE_CHARS:
        title = title[:_INDEX_TITLE_CHARS].rstrip() + "…"
    return f"[{type_}] #{mid} {title}"


class Store:
    def __init__(self, conn, device_id: str, sync_now, embedder=None,
                 author="", consolidate=False, dedup_threshold=0.92,
                 decay_half_life_days=None, assoc=False, recall_budget=8,
                 protect_head=_PROTECT_HEAD, seed_floor=_SEED_FLOOR,
                 relevance_floor=0.0, assoc_max=None, crystallize=False,
                 boot_index_cap=50, forget=False, forget_age_days=90,
                 forget_interval=20, forget_max_per_sweep=10,
                 session_sweep_interval=50, sync_read_interval=30,
                 excerpt_chars=_EXCERPT_CHARS,
                 db_path=None, on_degrade=None, project=None, stemming=True):
        self._conn = conn
        self._stemming = bool(stemming)
        # #92: the project this server serves (config.project()), or None.
        # Drives the auto `proj:<name>` tag on remember, the "# This project"
        # slice of the boot index, and the same-project recall bonus.
        # Exactly the treatment a stored tag gets (and no more: collapsing
        # inner whitespace too would stop matching tags already stored for a
        # directory like "My  App").
        self._project = _sanitize_tag(project or "").replace(",", "-") or None
        # #83: every public method's DB work runs under this (see _locked),
        # making a call atomic from the agent's point of view. #105: it is
        # NOT held across a write-path sync or read-path pull any more -
        # those are deferred (see _pending_sync) and waited on after the
        # lock is released.
        self._lock = threading.RLock()
        # #105: set by _sync()/_maybe_sync_for_read() while `self._lock` is
        # held, to mean "the outermost @_locked wrapper should wait on
        # _sync_now(this timeout) after releasing the lock". Only ever
        # touched by the thread currently inside _locked's wrapper (RLock
        # guarantees that's a single thread at a time), so no separate
        # synchronization is needed. None means no sync is due.
        self._pending_sync = None
        # #105: paired with _pending_sync. True when the pending sync was
        # queued by _maybe_sync_for_read (a read must never raise because the
        # backend is unreachable - the #62 contract), False when queued by a
        # write's _sync() (whose failure has always been allowed to surface,
        # same as before this refactor). Only meaningful while _pending_sync
        # is not None.
        self._pending_sync_safe = False
        # #105: re-entrancy depth for _locked (import_records calls
        # remember()/link()). Only the call that brings this back to 0
        # drains _pending_sync. Same single-thread-at-a-time guarantee as
        # above.
        self._lock_depth = 0
        self._device_id = device_id
        self._sync_now = sync_now
        self._embedder = embedder
        # Set only when `conn` is a sync replica (server.py); lets a failed
        # replica write degrade to a fresh local-only connection instead of
        # raising (#44). None (the local-only default) means there is
        # nothing to degrade to, so failures propagate as before.
        self._db_path = db_path
        # Optional: notified once when a degrade actually happens, so a
        # caller (server.py's tether://status resource) can stop reporting a
        # stale "replica" sync mode. Never lets a notification failure break
        # the degrade itself.
        self._on_degrade = on_degrade
        self._degraded = False
        self._author = author
        self._consolidate = consolidate
        self._dedup_threshold = dedup_threshold
        self._decay_half_life_days = decay_half_life_days
        self._recall_budget = recall_budget
        self._protect_head = protect_head
        self._seed_floor = seed_floor
        # 0 = recall fills `limit` with every match, however weak (the
        # behavior before the floor existed). See _above_relevance_floor.
        self._relevance_floor = relevance_floor
        # None = below the protected head, direct matches and graph-reached
        # memories compete on spread activation (the ranking before the cap
        # existed). An int = every direct match first, then at most that
        # many graph-reached memories. See recall().
        self._assoc_max = assoc_max
        self._crystallize = crystallize
        self._cryst_sig = None
        self._cryst_cache = []
        # #112: boot_index() used to re-scan every current memory (and, above
        # boot_index_cap, every behavioral edge via Graph.degree_map()) on
        # EVERY call - and it's the auto-loaded MCP resource, so this ran at
        # the start of every session. Memoized on a cheap change signature
        # (_store_signature) the same way _cryst_sig/_cryst_cache memoize
        # crystallization_candidates().
        self._boot_sig = None
        self._boot_cache = None
        # #112 follow-up: an in-process write counter, bumped once per commit
        # (see _commit()). The signature used to lean on MAX(updated_at)
        # string comparison to detect a same-process write; that's exactly
        # the wall-clock-resolution trap #68 already hit once (Windows'
        # sub-millisecond datetime.now() granularity before Python 3.13 means
        # two writes issued inside one clock tick share a timestamp), and a
        # remember() immediately followed by a link() inside one tick made
        # the signature compare equal, silently serving a stale boot index.
        # A monotonic same-process counter can't tie, so it replaces
        # updated_at for detecting THIS process's own writes; the DB-side
        # counts/max-id remain for noticing a foreign connection's writes.
        self._write_seq = 0
        self._graph = Graph(conn, enabled=assoc)
        # Set for real by migrate()'s _ensure_dedup_unique_index(); defaults
        # to the conservative (locking) path if migrate() is somehow skipped.
        self._has_unique_dedup_index = False
        self._boot_index_cap = boot_index_cap
        self._forget = forget
        self._forget_age_days = forget_age_days
        self._forget_interval = forget_interval
        self._forget_max_per_sweep = forget_max_per_sweep
        self._session_sweep_interval = session_sweep_interval
        # Recalls since the last session sweep; starts at the interval so the
        # first recall of the process sweeps (see _maybe_sweep_sessions).
        self._recalls_since_sweep = session_sweep_interval
        # #62: sync_now only ran after writes, so a device that merely READS
        # never pulled other devices' updates - it saw the store as of its own
        # startup probe until it happened to write something. Reads now pull
        # too, debounced to at most once per this many seconds (0/None = off).
        self._sync_read_interval = sync_read_interval
        self._last_sync_at = None
        self._excerpt_chars = excerpt_chars
        # #61: (ids, matrix, types) for every current embedding, built once and
        # reused. Before this, _vector_ids, _find_near_duplicate and
        # graph.on_remember each re-read and re-deserialized every embedding
        # blob in the store on every call - a single remember() paid for two
        # full scans, and recall paid for one.
        #
        # #81: the cache is now maintained INCREMENTALLY by the row-level
        # writes (_cache_put / _cache_drop) instead of being dropped on every
        # write. Dropping it made each remember() re-read every blob in the
        # store to rebuild it for kNN wiring - O(N) per write, 77% of a
        # remember at 8k memories - and the next recall paid the same rebuild
        # again. `ids` is kept sorted ascending so the incremental matrix is
        # byte-identical to a fresh `ORDER BY id` scan (ranking ties break on
        # row order). Full rebuilds remain only where the rows change
        # wholesale (backfill, degrade) or behind our back (see
        # _emb_cache_version).
        self._emb_cache = None
        # Backing storage for the cached matrix: `mat` is a row-prefix view of
        # this buffer, which is over-allocated (doubling) so appending a new
        # memory is O(dims) rather than a copy of the whole matrix.
        self._emb_buf = None
        # The `PRAGMA data_version` observed when the cache was built. It
        # changes only when ANOTHER connection commits to the file (our own
        # writes never bump it), so it is a near-free way to notice a CLI
        # purge, a second server process, or a replica pull that landed rows
        # the incremental path never saw - and rebuild instead of serving a
        # stale matrix. None when the pragma is unavailable (-> no check).
        self._emb_cache_version = None

    def _note_unwired(self, links=False, semantic=False) -> None:
        """Record that this write skipped graph wiring because the graph is
        disabled, so a later boot with it enabled knows to catch up (see
        _UNWIRED_LINKS). A no-op with the graph on.

        Checked in `meta` every time, inside the caller's transaction, and
        deliberately not remembered in this process: a graph-enabled server
        can start, replay and clear the marker while this one is still
        running (a long `tether import`), and a rolled-back write takes its
        marker with it. Either way the next unwired write must set it again.
        """
        if self._graph.enabled:
            return
        for wanted, key in ((links, _UNWIRED_LINKS), (semantic, _UNWIRED_SEMANTIC)):
            if wanted and not self._meta_get(key):
                self._meta_set(key, "1")

    def _use_connection(self, conn, sync_now) -> None:
        self._conn = conn
        self._graph._conn = conn
        self._sync_now = sync_now
        self._invalidate_embedding_cache()   # different handle, maybe different rows

    def _mark_degraded(self) -> None:
        self._degraded = True
        if self._on_degrade is not None:
            try:
                self._on_degrade()
            except Exception:
                pass
        sys.stderr.write(
            "tether: replica write failed; degrading to local-only for the "
            "remainder of the process\n")

    def _degrade_to_local(self) -> bool:
        """Swap to a fresh local-only connection for the remainder of the
        process. Returns False (nothing to degrade to, or already degraded)
        when there is nothing to swap to."""
        if self._degraded or self._db_path is None:
            return False
        try:
            conn, sync_now, _mode = sync._local(self._db_path)
        except Exception:
            return False
        self._use_connection(conn, sync_now)
        self._mark_degraded()
        return True

    def _invalidate_embedding_cache(self) -> None:
        """Drop the whole cache so the next read rebuilds it from SQL. The
        blunt path (#61), now reserved for writes that change rows wholesale
        - backfill_embeddings, _degrade_to_local - or any incremental update
        that can't be applied cleanly. Row-level writes use _cache_put /
        _cache_drop instead (#81)."""
        self._emb_cache = None
        self._emb_buf = None
        self._emb_cache_version = None

    def _data_version(self):
        """SQLite's per-connection change counter for OTHER connections'
        commits, or None if the pragma is unavailable (never raises)."""
        try:
            return self._conn.execute("PRAGMA data_version").fetchone()[0]
        except Exception:
            return None

    def _commit(self) -> None:
        """The one place Store commits (#112 follow-up). Bumps the in-process
        write counters that boot_index()/degree_map() key their caches on, so
        every commit - remember/link/forget/restore/purge/dismiss_cluster,
        recall()'s associative learning, migrate(), backfill_embeddings() -
        invalidates them uniformly. Cheaper and more robust than re-deriving
        "did anything change" from table contents: it can't tie the way a
        wall-clock timestamp can (see _store_signature)."""
        self._conn.commit()
        self._write_seq += 1
        self._graph._touch()

    def _store_signature(self):
        """Cheap fingerprint of "could boot_index()'s answer have changed?"
        (#112): `_write_seq` (this process's own commits - see _commit) paired
        with `PRAGMA data_version` (any OTHER connection's commit - see
        _data_version). Between them every commit that could change
        boot_index()'s answer is caught, with no table scan at all.

        #128: the #112 follow-up used a row-count/max-id SELECT instead of
        data_version specifically to catch a foreign connection's write - but
        those counts, and the max id, are invariant under an UPDATE. A sync
        pull or a second process re-remembering an existing memory (changing
        its title or tags, not creating a new row) left this signature
        unchanged, so a stale boot index kept being served indefinitely - the
        exact failure mode the whole cache exists to avoid. `data_version`
        catches an UPDATE (or anything else) from another connection
        directly, so it doesn't share that blind spot; see the two-connection
        tests for both the original (insert) and this (update-only) case.

        Originally used MAX(updated_at) instead of _write_seq for the
        same-process case, but that's a wall-clock string comparison -
        exactly the trap #68 already hit once (Windows' datetime.now() has
        ~15.6ms resolution before Python 3.13, so a remember() immediately
        followed by a link() inside one clock tick shares a timestamp, and
        two such writes made a MAX(updated_at)-based signature compare equal).
        `_write_seq`, a monotonic in-process counter, can't tie that way.
        """
        return (self._write_seq, self._data_version())

    def _cache_put(self, mid, emb, type_) -> None:
        """Reflect one row's current embedding in the cache (#81): replace it
        if the row is already cached, otherwise insert it at its sorted
        position. `emb is None` means the row has no vector any more, so it
        is dropped. A no-op when there is no cache to maintain (the next read
        rebuilds from SQL, which already includes this row). Any surprise -
        a dimension mismatch, a numpy failure - falls back to a full rebuild
        rather than risking a subtly wrong matrix.

        Rows are edited in the backing buffer in place, and a new highest id
        (the AUTOINCREMENT common case) is appended into spare capacity, so
        the per-write cost is O(dims), not a copy of the matrix. Nothing
        holds a matrix across a put: remember() fetches its shared copy
        AFTER the upsert has patched the cache.
        """
        cache = self._emb_cache
        if cache is None:
            return
        if emb is None:
            self._cache_drop(mid)
            return
        try:
            import numpy as np

            ids, mat, types = cache
            vec = np.frombuffer(emb, dtype="<f4")
            if mat is not None and vec.shape[0] != mat.shape[1]:
                self._invalidate_embedding_cache()
                return
            pos = bisect.bisect_left(ids, mid)
            n = len(ids)
            if pos < n and ids[pos] == mid:
                mat[pos] = vec
                types = list(types)
                types[pos] = type_
                self._emb_cache = (ids, mat, types)
                return
            buf = self._emb_buf
            if (pos == n and mat is not None and buf is not None
                    and mat.base is buf and buf.shape[0] > n):
                buf[n] = vec                          # append, no copy
            else:
                # Grow (or insert mid-way, e.g. a restore of an old id):
                # one copy into a buffer with doubling headroom.
                buf = np.empty((max(16, 2 * (n + 1)), vec.shape[0]), dtype=np.float32)
                if mat is not None:
                    buf[:pos] = mat[:pos]
                    buf[pos + 1:n + 1] = mat[pos:]
                buf[pos] = vec
                self._emb_buf = buf
            self._emb_cache = ([*ids[:pos], mid, *ids[pos:]], buf[:n + 1],
                               [*types[:pos], type_, *types[pos:]])
        except Exception:
            self._invalidate_embedding_cache()

    def _cache_drop(self, mid) -> None:
        """Remove one row from the cache (#81): forgotten, superseded, swept,
        purged, or re-written without a vector. No-op if uncached. Shifts
        the rows above it down in place (numpy handles the overlap)."""
        cache = self._emb_cache
        if cache is None:
            return
        try:
            ids, mat, types = cache
            pos = bisect.bisect_left(ids, mid)
            n = len(ids)
            if pos >= n or ids[pos] != mid:
                return
            buf = self._emb_buf
            if n == 1:
                mat = None
            elif buf is not None and mat.base is buf:
                buf[pos:n - 1] = buf[pos + 1:n]
                mat = buf[:n - 1]
            else:
                import numpy as np
                mat = np.delete(mat, pos, axis=0)
            self._emb_cache = ([*ids[:pos], *ids[pos + 1:]], mat,
                               [*types[:pos], *types[pos + 1:]])
        except Exception:
            self._invalidate_embedding_cache()

    def _embedding_matrix(self):
        """(ids, matrix, types) over every CURRENT embedding, or (None, ...) if
        semantic support is unavailable. One scan, then kept current by the
        row-level writes (#81) - rebuilt only if another connection has
        committed to the file since. Never raises - callers degrade to
        keyword-only."""
        if self._emb_cache is not None:
            version = self._data_version()
            if version is None or version == self._emb_cache_version:
                return self._emb_cache
            self._invalidate_embedding_cache()
        try:
            import numpy as np

            # Read the version BEFORE the scan so a commit that lands between
            # the two is caught on the next read rather than missed forever.
            version = self._data_version()
            rows = self._conn.execute(
                "SELECT id, embedding, type FROM memories "
                "WHERE embedding IS NOT NULL AND valid_to IS NULL "
                "ORDER BY id").fetchall()
            if rows:
                # One vector of the wrong length (a damaged row, a blob from
                # a different model that slipped in through sync) used to
                # make the reshape below fail, which emptied semantic recall
                # for the WHOLE store without a word. Skip the odd ones out.
                sizes = {}
                for r in rows:
                    sizes[len(r[1])] = sizes.get(len(r[1]), 0) + 1
                want = (getattr(self._embedder, "dims", 0) or 0) * 4
                if want not in sizes:
                    want = max(sizes, key=lambda n: (sizes[n], n))
                rows = [r for r in rows if len(r[1]) == want and want % 4 == 0 and want]
            if not rows:
                self._emb_cache = ([], None, [])
            else:
                ids = [r[0] for r in rows]
                # A writable, exactly-sized buffer (frombuffer's view of the
                # joined blobs is read-only); the first append grows it.
                buf = np.array(np.frombuffer(b"".join(r[1] for r in rows),
                                             dtype="<f4").reshape(len(ids), -1))
                self._emb_buf = buf
                self._emb_cache = (ids, buf[:len(ids)], [r[2] for r in rows])
            self._emb_cache_version = version
            return self._emb_cache
        except Exception:
            return ([], None, [])

    def _sync(self, timeout=2.0, _safe=False) -> None:
        """Every sync goes through here so the read-path debounce (#62) sees
        writes too - a chatty writer shouldn't also pull on every read.

        #105: this used to call `self._sync_now(timeout)` right here, while
        still holding `self._lock` (every caller is a `@_locked` method) -
        blocking every OTHER thread's DB work behind this one's network
        round-trip. It now just records the timeout for `_locked`'s wrapper
        to wait on after the lock is released (see `_locked`); the actual
        wait happens exactly once, for the outermost call, wherever this
        `_sync()` call sits in the nesting. `_last_sync_at` is still stamped
        immediately (not deferred) so the read debounce below always sees an
        up-to-date "last sync requested" time regardless of when the network
        wait itself eventually runs.

        `_safe` is internal (set only by `_maybe_sync_for_read` below): it
        marks the deferred wait as one that must never raise, preserving the
        #62 guarantee that a read never breaks just because the sync backend
        is unreachable. A write's plain `_sync()` call leaves it False, same
        as the pre-#105 behavior of a write-path sync failure propagating.
        """
        self._last_sync_at = time.monotonic()
        self._pending_sync = timeout
        self._pending_sync_safe = _safe

    def _maybe_sync_for_read(self) -> None:
        """Pull before a read, at most once per _sync_read_interval seconds.

        Bounded by _READ_SYNC_TIMEOUT rather than the write default. #105:
        marks the pull pending via `_sync()` rather than waiting on it here,
        so this never blocks OTHER threads' DB work on the network - only
        the calling thread, after its own `@_locked` call unwinds, actually
        waits (preserving the read-waits-for-its-own-pull contract from
        #62). Marked `_safe` so that eventual wait can never turn a read
        into an error, exactly as the try/except right here used to.
        """
        if not self._sync_read_interval:
            return
        now = time.monotonic()
        if (self._last_sync_at is not None
                and now - self._last_sync_at < self._sync_read_interval):
            return
        self._sync(timeout=_READ_SYNC_TIMEOUT, _safe=True)

    def _rollback_quietly(self) -> None:
        """Best-effort rollback of whatever partial transaction a failed write
        left open on the current connection (#104). Every public write method
        runs under `_locked`, so only one caller is ever mid-write on this
        Store at a time - this can never discard another caller's in-flight
        work, only the failed call's own half-finished statements. Never
        raises: a connection with nothing to roll back (or already closed) is
        not itself a problem worth surfacing over the original error.

        #104 follow-up: also drops the embedding cache. `_cache_put`/
        `_cache_drop` patch it the instant the upsert's own INSERT/UPDATE
        runs, well before `_commit()` - so a failure anywhere between there
        and the commit (the commit itself included) rolls back the database
        but leaves the cache mid-write. `PRAGMA data_version` can't catch
        this the way it catches a FOREIGN connection's write: a rollback on
        THIS connection never bumps it, so nothing would otherwise tell
        `_embedding_matrix()` the cache disagrees with the file. Blunt but
        cheap - a failed write is already the rare, retried path - and the
        next embedding read simply rebuilds from SQL."""
        try:
            self._conn.rollback()
        except Exception:
            pass
        self._invalidate_embedding_cache()

    def _write_with_replica_fallback(self, fn):
        """Run a write. On failure, roll back the half-finished transaction
        so the connection isn't left poisoned for the next call (#104), and -
        only if the REPLICA was the problem - continue on a local connection.

        "The replica was the problem" used to mean "anything raised": a
        malformed argument, a deliberate refusal, a value SQLite cannot bind
        all switched a healthy replica to local-only for the rest of the
        process, silently ending cross-device sync. Two guards now:

        - An error that is plainly about the request (_REQUEST_ERRORS) is
          re-raised as it is. Arguments are validated before this wrapper
          runs, so this is the second line of defence, not the first.
        - A database that is merely busy (another writer held the lock past
          the busy timeout) says nothing about the replica either: the retry
          would succeed just because the lock had cleared.
        - Anything else is retried on a fresh local connection, and the
          switch is kept only if that retry SUCCEEDS. If the same call fails
          locally too, the replica was not at fault: the replica connection
          is put back and the original error raised. The retry's own partial
          work is rolled back either way (it used to be left open, to be
          committed by whatever call came next).
        """
        try:
            return fn()
        except Exception as first:
            self._rollback_quietly()
            if (isinstance(first, _REQUEST_ERRORS) or self._degraded
                    or self._db_path is None or _is_busy(first)):
                raise
            try:
                local_conn, local_sync, _mode = sync._local(self._db_path)
            except Exception:
                raise first from None
            replica = (self._conn, self._sync_now)
            self._use_connection(local_conn, local_sync)
            try:
                result = fn()
            except Exception:
                self._rollback_quietly()
                self._use_connection(*replica)
                try:
                    local_conn.close()
                except Exception:
                    pass
                raise first from None
            self._mark_degraded()
            return result

    @_locked
    def migrate(self) -> None:
        self._conn.executescript(_TABLE_SCHEMA)
        fts_existed = self._table_exists("memories_fts")
        if fts_existed and self._fts_tokenizer_mismatch():
            # #90: the tokenizer lives in the table definition, so switching
            # stemming on (the new default) or off means recreating the
            # index. The shadow tables go with the virtual table; the
            # triggers reference it by name and are unaffected. Rebuilt
            # from `memories` below, exactly like a first-time index.
            self._conn.execute("DROP TABLE memories_fts")
            fts_existed = False
        self._conn.execute(_fts_schema(self._stemming))
        self._drop_unscoped_fts_update_trigger()
        self._conn.executescript(_TRIGGER_SCHEMA)
        self._conn.executescript(_TAGS_TRIGGER_SCHEMA)
        self._conn.executescript(_META_SCHEMA)
        self._backfill_memory_tags()
        self._ensure_embedding_column()
        if not fts_existed:
            # FTS5 external-content tables don't auto-index pre-existing rows
            # in the content table; rebuild so a DB that predates the FTS5
            # table (or embedding column) isn't left with a stale/empty index.
            # Must happen before any UPDATE touches `memories` (e.g. the
            # valid_from backfill below) - an UPDATE trigger firing against a
            # not-yet-rebuilt FTS5 shadow index corrupts it.
            self._conn.execute("INSERT INTO memories_fts(memories_fts) VALUES('rebuild')")
        self._ensure_consolidation_columns()
        self._ensure_dedup_unique_index()
        self._clean_legacy_titles()
        self._graph.migrate()
        if self._graph.enabled and (
                not self._meta_get("explicit_links_backfilled")
                or self._meta_get(_UNWIRED_LINKS)):
            # #113: link() (and, since #103, remember(links=...)) already wire
            # the explicit edge at write time, so this replay only matters
            # once - to upgrade a database that predates the associative
            # graph. Without the meta gate below it re-scanned `memories` and
            # re-upserted every explicit edge on every single boot.
            #
            # #103: legacy/pre-existing rows can carry `links` JSON pointing at
            # ids that no longer (or never did) exist in `memories` - forgotten
            # by hard delete, or simply typo'd in before remember() validated
            # its own links argument. Filtering against the id set here, once,
            # keeps every future migrate() from re-minting the same dangling
            # `explicit` edges forever.
            # Clear the marker BEFORE reading what to replay, not after: the
            # delete takes the write lock, so a graph-less process linking at
            # the same time either commits first (and is read below) or
            # commits after us and finds the marker gone, and sets it again.
            self._conn.execute("DELETE FROM meta WHERE key=?", (_UNWIRED_LINKS,))
            valid_ids = {r[0] for r in
                         self._conn.execute("SELECT id FROM memories").fetchall()}
            pairs = []
            for (rid, links_json) in self._conn.execute(
                    # archived/superseded rows' stale links shouldn't be
                    # replayed even on this one-time backfill.
                    "SELECT id, links FROM memories WHERE valid_to IS NULL").fetchall():
                for other in _loads_links(links_json):
                    if other in valid_ids:
                        pairs.append((rid, other))
            self._graph.backfill_explicit(pairs)
            self._meta_set("explicit_links_backfilled", "1")
        self._prune_legacy_session_meta()
        self._commit()

    def _prune_legacy_session_meta(self) -> None:
        """Remove the per-process session rows older versions left in `meta`
        (`assoc_session:<pid>` / `assoc_last_activity:<pid>`, two per server
        start, never deleted, and synced to every device). The session bucket
        is in memory now (Graph.resolve_session), so nothing reads them.

        Only pairs idle for longer than the session sweep horizon go: a
        server still running an older version, here or on another synced
        device, keeps its live bucket. Reads first, so a database with
        nothing to prune costs no write. Never raises.
        """
        try:
            cutoff = (datetime.now(timezone.utc) - timedelta(
                seconds=graph.SESSION_SWEEP_HORIZON_SECONDS)).isoformat()
            stale = [r[0] for r in self._conn.execute(
                "SELECT key FROM meta WHERE key LIKE 'assoc_last_activity:%' "
                "AND value < ?", (cutoff,)).fetchall()]
            prefix = len("assoc_last_activity:")
            for key in stale:
                self._conn.execute(
                    "DELETE FROM meta WHERE key IN (?, ?)",
                    (key, "assoc_session:" + key[prefix:]))
        except Exception:
            return

    def _clean_legacy_titles(self) -> None:
        """One-time: bring titles written before titles were cleaned into the
        shape remember() now stores. Without it, a memory whose old title
        holds a control character could never be updated again: the cleaned
        title normalizes to a different dedup key, so re-remembering it made
        a second memory instead. A title whose cleaned form collides with
        another current memory is left as it is. Never raises."""
        try:
            if self._meta_get("titles_cleaned"):
                return
            for mid, title in self._conn.execute(
                    "SELECT id, title FROM memories").fetchall():
                clean = _clean_title(title or "")
                if not clean or clean == title:
                    continue
                try:
                    self._conn.execute(
                        "UPDATE memories SET title=?, title_norm=? WHERE id=?",
                        (clean, _norm(clean), mid))
                except Exception:
                    continue
            self._meta_set("titles_cleaned", "1")
        except Exception:
            return

    def _backfill_memory_tags(self) -> None:
        """One-time backfill of memory_tags (#111) for a DB that already has
        `memories` rows predating this table - the triggers only fire on
        writes going forward, so pre-existing rows would otherwise never get
        an entry. Gated on memory_tags being empty (never overwrites/repeats)
        and memories being non-empty (nothing to backfill from a fresh DB, so
        `migrate()` doesn't pay this scan on every first-ever run either, and
        - concurrency-tested - stays a single round-trip statement rather
        than a Python read-then-write that widens the window for a
        concurrent migrate() on another connection to contend with it).

        Uses the same sanitize-then-JSON-array SQL as the triggers
        (_tags_json_array_sql), NOT raw _parse_tags-in-Python splitting: a
        PRE-EXISTING row's tags can contain a `\\`, tab, newline or CR that
        was never rejected before this backfill's own sanitizing shipped (or
        by any version before #111, or by a raw import) - #124 was exactly
        this handed unsanitized to json_each(), raising `malformed JSON` out
        of a one-time backfill that runs unconditionally inside migrate(), so
        opening ANY existing DB with one bad tag made the whole server fail
        to start.
        """
        empty_and_populated = self._conn.execute(
            "SELECT NOT EXISTS (SELECT 1 FROM memory_tags LIMIT 1) "
            "AND EXISTS (SELECT 1 FROM memories LIMIT 1)").fetchone()[0]
        if not empty_and_populated:
            return
        try:
            self._conn.execute(
                "INSERT OR IGNORE INTO memory_tags(memory_id, tag) "
                "SELECT m.id, trim(je.value) FROM memories m, "
                f"json_each({_tags_json_array_sql('m.tags')}) je "
                "WHERE trim(je.value) != ''")
        except Exception:
            # The SQL sanitizer covers the characters a tag written through
            # an older tether could hold, but not everything a hand-edited or
            # synced row might (SQLite's replace() cannot remove a NUL, for
            # one). One such row must not stop the server starting: redo the
            # backfill row by row with the Python sanitizer instead.
            self._conn.execute("DELETE FROM memory_tags")
            for mid, tags in self._conn.execute(
                    "SELECT id, tags FROM memories").fetchall():
                for tag in dict.fromkeys(_parse_tags(tags or "")):
                    self._conn.execute(
                        "INSERT OR IGNORE INTO memory_tags(memory_id, tag) "
                        "VALUES (?, ?)", (mid, tag))

    def _drop_unscoped_fts_update_trigger(self) -> None:
        """Drop a `memories_au` trigger created before it was scoped to
        `UPDATE OF title, body, tags`, so the CREATE TRIGGER IF NOT EXISTS
        that follows installs the scoped one (IF NOT EXISTS would otherwise
        leave the old definition in place forever).

        The unscoped trigger re-indexed a row in FTS on EVERY update of
        `memories` - forget()'s valid_to, link()'s links, each embedding
        written by a backfill, the wholesale `embedding=NULL` on a model
        change - though none of those touch the three indexed columns. The
        index content is identical either way, so nothing needs rebuilding.
        """
        row = self._conn.execute(
            "SELECT sql FROM sqlite_master WHERE type='trigger' "
            "AND name='memories_au'").fetchone()
        if row is not None and "UPDATE OF" not in (row[0] or "").upper():
            self._conn.execute("DROP TRIGGER memories_au")

    def _table_exists(self, name) -> bool:
        return self._conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name=?",
            (name,)).fetchone() is not None

    def _fts_tokenizer_mismatch(self) -> bool:
        """True when the existing memories_fts table was created with a
        different tokenizer than this Store is configured for (#90)."""
        row = self._conn.execute(
            "SELECT sql FROM sqlite_master WHERE type='table' AND name='memories_fts'"
        ).fetchone()
        has_porter = bool(row and row[0] and "porter" in row[0].lower())
        return has_porter != self._stemming

    def _ensure_embedding_column(self) -> None:
        cols = {r[1] for r in self._conn.execute(
            "PRAGMA table_info(memories)").fetchall()}
        if "embedding" not in cols:
            self._conn.execute("ALTER TABLE memories ADD COLUMN embedding BLOB")

    def _ensure_consolidation_columns(self) -> None:
        cols = {r[1] for r in self._conn.execute(
            "PRAGMA table_info(memories)").fetchall()}
        adds = [
            ("author", "ALTER TABLE memories ADD COLUMN author TEXT NOT NULL DEFAULT ''"),
            ("valid_from", "ALTER TABLE memories ADD COLUMN valid_from TEXT"),
            ("valid_to", "ALTER TABLE memories ADD COLUMN valid_to TEXT"),
            ("superseded_by", "ALTER TABLE memories ADD COLUMN superseded_by INTEGER"),
        ]
        for name, ddl in adds:
            if name not in cols:
                self._conn.execute(ddl)
        # heal any row missing valid_from (legacy or a NULL'd column)
        self._conn.execute(
            "UPDATE memories SET valid_from = created_at WHERE valid_from IS NULL")

    def _ensure_dedup_unique_index(self) -> None:
        """Make idx_memories_dedup a partial UNIQUE index on
        (type, title_norm) WHERE valid_to IS NULL, so remember()'s upsert can
        rely on `INSERT ... ON CONFLICT` for true cross-connection atomicity
        (#41) instead of a racy probe-SELECT-then-INSERT.

        Sets self._has_unique_dedup_index so remember() knows which upsert
        strategy is safe to use. Must run after _ensure_consolidation_columns
        (needs the valid_to column) and requires only executescript-level DDL,
        so it can't live in _SCHEMA: it degrades instead of crashing when a
        live DB already has duplicate CURRENT rows for some (type,
        title_norm) - only reachable via the very race this fix closes - by
        warning and keeping the plain index, so remember() falls back to a
        BEGIN IMMEDIATE-guarded probe instead of the DB constraint.
        """
        row = self._conn.execute(
            "SELECT sql FROM sqlite_master WHERE type='index' "
            "AND name='idx_memories_dedup'").fetchone()
        if row is not None and row[0] and "UNIQUE" not in row[0].upper():
            # Upgrading from a pre-#41 plain index: drop it so the CREATE
            # UNIQUE INDEX below (which is IF NOT EXISTS, so a same-named
            # index would otherwise be left alone) actually takes effect.
            self._conn.execute("DROP INDEX idx_memories_dedup")
            row = None
        if row is not None:
            self._has_unique_dedup_index = True
            return
        try:
            self._conn.execute(
                "CREATE UNIQUE INDEX IF NOT EXISTS idx_memories_dedup "
                "ON memories(type, title_norm) WHERE valid_to IS NULL")
            self._has_unique_dedup_index = True
        except Exception:
            warnings.warn(
                "tether: duplicate current memories already exist for some "
                "(type, title) - could not create the unique dedup index "
                "(#41). remember() will fall back to a locking upsert until "
                "the duplicates are resolved by hand.",
                RuntimeWarning, stacklevel=2)
            self._conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_memories_dedup "
                "ON memories(type, title_norm)")
            self._has_unique_dedup_index = False

    def _meta_get(self, key):
        row = self._conn.execute(
            "SELECT value FROM meta WHERE key=?", (key,)).fetchone()
        return row[0] if row else None

    def _meta_set(self, key, value):
        self._conn.execute(
            "INSERT INTO meta(key, value) VALUES(?, ?) "
            "ON CONFLICT(key) DO UPDATE SET value=excluded.value",
            (key, str(value)))

    def _embed_or_none(self, title, body):
        """Embed title+body, or None if there is no embedder / it fails.
        Embedding must never break a write, so any error degrades to None."""
        if self._embedder is None:
            return None
        try:
            return _pack(self._embedder.embed(_embed_text(title, body)))
        except Exception:
            return None

    def _embedding_meta_key(self, name: str) -> str:
        """Per-device meta key for embedding-model tracking (#45). `meta` rows
        sync like any other data, so a global key made two devices running
        different TETHER_EMBEDDING_MODEL values fight over it forever - each
        boot/sync seeing the other's model name as a "mismatch" and re-wiping.
        Scoping by author/device id means a device only ever compares against
        the value IT wrote, so it converges after its own first backfill."""
        scope = self._author or self._device_id
        return f"{name}:{scope}" if scope else name

    @_locked
    def backfill_embeddings(self, batch=200) -> int:
        """Embed rows lacking a vector. If the active model/dims differ from
        what produced the stored vectors (per this device - see
        _embedding_meta_key), clear them all first so the store never mixes
        incompatible embeddings. Returns rows embedded. No-op (returns 0)
        without an embedder; never raises.

        Wiring the semantic graph afterward (#101/#102) is scaled to what
        actually changed rather than always re-wiring the whole store:
        - a wipe (model/dims changed) means every vector is new, so the
          whole store is re-wired via backfill_semantic, same as before.
        - no wipe but some rows were freshly embedded (e.g. a resumed/
          interrupted prior run, or new rows written with no embedder
          available at the time) means only THOSE rows need wiring - one
          on_remember() per row embedded this call, not a full re-wire.
        - no wipe and nothing embedded (the common warm-restart case) means
          the semantic graph is already fully wired - do nothing. This is
          what #101 was about: every boot used to pay a full backfill_semantic
          (a matrix multiply + argsort + upserts per row) for no reason.

        Whichever of the above ran, the connection is committed before
        returning (#102) so the caller never sits holding an open write
        transaction across the WAL - previously nothing committed after the
        wholesale wiring call, so a second process (CLI, another server on
        the same DB file) could hit "database is locked" until some
        unrelated later write happened to commit.
        """
        if self._embedder is None:
            return 0
        try:
            model_key = self._embedding_meta_key("embedding_model")
            dims_key = self._embedding_meta_key("embedding_dims")
            prev_model = self._meta_get(model_key)
            prev_dims = self._meta_get(dims_key)
            wiped = (prev_model != self._embedder.name
                     or prev_dims != str(self._embedder.dims))
            if wiped:
                self._conn.execute("UPDATE memories SET embedding=NULL")
                self._meta_set(model_key, self._embedder.name)
                self._meta_set(dims_key, self._embedder.dims)
                self._commit()
            done = 0
            embedded = []   # (mid, blob) for rows actually embedded this run
            while True:
                rows = self._conn.execute(
                    "SELECT id, title, body, type, valid_to FROM memories "
                    "WHERE embedding IS NULL LIMIT ?", (batch,)).fetchall()
                if not rows:
                    break
                for mid, title, body, type_, valid_to in rows:
                    blob = self._embed_or_none(title, body)
                    if blob is None:
                        # embedder broke mid-run: stop, leave the rest for later
                        self._invalidate_embedding_cache()
                        self._commit()
                        return done
                    self._conn.execute(
                        "UPDATE memories SET embedding=? WHERE id=?", (blob, mid))
                    # Keep the incremental cache current (#81) so the
                    # _embedding_matrix() call below (own-connection commits
                    # don't bump PRAGMA data_version, so a pre-existing cache
                    # wouldn't otherwise notice these rows) reflects every row
                    # embedded this run, not just rows visible before we started.
                    # Archived rows (forgotten, consolidated away) get their
                    # vector back too, but only CURRENT rows belong in the
                    # cache and the graph: putting an archived one in made it
                    # a semantic candidate and a neighbour until restart.
                    if valid_to is None:
                        self._cache_put(mid, blob, type_)
                        embedded.append((mid, blob))
                    done += 1
                self._commit()
            catch_up = bool(self._graph.enabled
                            and self._meta_get(_UNWIRED_SEMANTIC))
            if wiped or catch_up:
                # Either vectors just changed wholesale, or memories were
                # embedded while the graph was disabled (_note_unwired) and
                # it is enabled now. Both mean every current memory needs
                # (re-)wiring; anything cached may be stale.
                if catch_up:        # before the scan, as in migrate()
                    self._conn.execute(
                        "DELETE FROM meta WHERE key=?", (_UNWIRED_SEMANTIC,))
                self._invalidate_embedding_cache()
                self._graph.backfill_semantic(matrix=self._embedding_matrix())
            elif done > 0:
                # Only the rows embedded this run are new; the incremental
                # cache (_cache_put, above) already reflects them, so
                # _embedding_matrix() here is a cache hit, not a rescan.
                shared = self._embedding_matrix()
                for mid, blob in embedded:
                    # A row with no vector until now is either new or was
                    # rewritten while no embedder was available; in the
                    # second case its old neighbours are stale, so replace.
                    self._graph.on_remember(mid, blob, matrix=shared, replace=True)
            # else: wiped is False and done == 0 - nothing changed, nothing to wire.
            self._commit()
            return done
        except Exception:
            return 0

    @_locked
    def remember(self, type, title, body, tags=None, links=None,
                 crystallizes=None, _any_title_length=False,
                 _exact_tags=False) -> dict:
        raw_title = title
        # Everything about the REQUEST is checked here, before the write
        # wrapper: a bad argument is the caller's mistake and must come back
        # as a message, never be mistaken for a failed connection.
        if type not in VALID_TYPES:
            raise AgentError(f"type must be one of {VALID_TYPES}, got {type!r}")
        if not isinstance(title, str) or not isinstance(body, str):
            raise AgentError("title and body must be strings")
        title = _clean_title(title)
        if not title:
            raise AgentError("title must not be empty")
        body = _scrub(body)
        if isinstance(tags, (set, frozenset)):
            tags = sorted(tags, key=str)
        if tags is not None and not isinstance(tags, (str, list, tuple)):
            raise AgentError("tags must be a comma-separated string or a list")
        if links is not None and not isinstance(links, (list, tuple)):
            raise AgentError("links must be a list of memory ids")
        if crystallizes is not None and not isinstance(crystallizes, (list, tuple)):
            raise AgentError("crystallizes must be a list of memory ids")
        if self._crystallize and crystallizes and not self._graph.enabled:
            raise AgentError(
                "Cannot save a principle without its source links. "
                "Set TETHER_ASSOC=1 and restart, or omit crystallizes to save a plain memory.")
        return self._write_with_replica_fallback(
            lambda: self._remember_impl(type, title, body, tags, links,
                                        crystallizes, _any_title_length,
                                        _exact_tags, _norm(_scrub(raw_title))))

    def _remember_impl(self, type, title, body, tags, links, crystallizes,
                       any_title_length=False, exact_tags=False,
                       legacy_norm=None) -> dict:
        now = _now()
        norm = _norm(title)
        tags_s = _tags_to_str(tags)
        # #92: stamp the current project on work-related memories unless the
        # caller already said which project (any proj: tag is respected).
        if (self._project and type in _PROJECT_TAGGED_TYPES
                and not exact_tags and not _has_project_tag(tags_s)):
            tags_s = _tags_to_str([*_parse_tags(tags_s), _project_tag(self._project)])
        incoming_links = links or []
        emb = self._embed_or_none(title, body)

        # The partial unique index (#41) makes the upsert itself the source
        # of truth: this probe SELECT is only an optimization (to decide
        # "created" vs "updated", whether to run the consolidate check, and
        # - below - which ids are already linked), never a correctness
        # requirement for the row itself, because the INSERT uses ON
        # CONFLICT to resolve atomically even if another connection
        # created/removed the row in between. The fallback path (no unique
        # index available - #41's degraded mode) brackets this same probe
        # and the INSERT/UPDATE in one BEGIN IMMEDIATE instead.
        if not self._has_unique_dedup_index:
            self._conn.execute("BEGIN IMMEDIATE")
        existing = self._conn.execute(
            "SELECT id, links, title, body FROM memories "
            "WHERE type=? AND title_norm=? AND valid_to IS NULL",
            (type, norm)).fetchone()
        if existing is None and legacy_norm not in (None, norm):
            # A row whose title was written before titles were cleaned (and
            # arrived after migrate()'s one-time clean-up - synced from a
            # device on an older version, say) sits under the old key. Adopt
            # it under the cleaned one, so this is an update, not a twin.
            try:
                moved = self._conn.execute(
                    "UPDATE memories SET title=?, title_norm=? "
                    "WHERE type=? AND title_norm=? AND valid_to IS NULL",
                    (title, norm, type, legacy_norm)).rowcount
            except Exception:
                moved = 0
            if moved:
                existing = self._conn.execute(
                    "SELECT id, links, title, body FROM memories "
                    "WHERE type=? AND title_norm=? AND valid_to IS NULL",
                    (type, norm)).fetchone()
        # Did the text the vector is computed from change? Only then are the
        # memory's semantic neighbours out of date.
        text_changed = existing is not None and (
            existing[2] != title or existing[3] != body)

        # #103 / #130: validate `links=` BEFORE the upsert, not after. The
        # upsert SQL writes its links argument straight into `mid`'s OWN
        # `links` column (unioned via SQL on the ON-CONFLICT path, merged via
        # _merge_links on the locked path) - so passing raw `incoming_links`
        # through and only validating afterward (the pre-#130 shape) meant a
        # nonexistent id was reported in `dropped_links` for the caller to
        # see, yet still ended up persisted in `mid`'s own column regardless.
        # Filtering here means only ids that (a) resolve to a real memory and
        # (b) aren't `mid` itself ever reach the upsert or the OTHER side's
        # wiring below - the same exclusions the old post-upsert loop applied
        # to the wiring, now applied before anything is written at all.
        # `existing[0]` gives us `mid` for the self-link check even before
        # the upsert on an UPDATE; on a CREATE, `mid` doesn't exist as a
        # resolvable id yet, so a self-link there is already impossible to
        # pass validation and needs no separate check.
        # The title cap applies to NEW memories only. A memory that already
        # has a longer title (written before the cap existed) must stay
        # updatable, and import must restore a backup as it was - a cap there
        # would silently drop the record and every link to it.
        if (existing is None and not any_title_length
                and len(title) > _TITLE_MAX_CHARS):
            raise AgentError(
                f"title is {len(title)} characters; keep it under "
                f"{_TITLE_MAX_CHARS} and put the detail in the body")
        self_id = existing[0] if existing is not None else None
        valid_links, dropped_links = self._valid_link_ids(incoming_links, self_id)

        if self._has_unique_dedup_index:
            mid, action = self._upsert_via_conflict(
                type, title, norm, body, tags_s, valid_links, now, emb, existing)
        else:
            mid, action = self._upsert_locked(
                type, title, norm, body, tags_s, valid_links, now, emb, existing)

        # Wire the OTHER side (union into its links, create the edge) - the
        # same way link() does, now in this same transaction rather than
        # waiting for the next migrate() to replay the JSON. `valid_links` is
        # already validated, so no id here can be dropped at this point;
        # `other == mid` stays as a defensive no-op (unreachable in practice,
        # since a self-link was already excluded above using `existing[0]`
        # on update, and is unvalidatable - hence never in valid_links - on
        # create, where `mid` doesn't exist until the upsert just above).
        if valid_links:
            # `existing` (the pre-upsert probe row) tells us which ids were
            # already linked before this call, purely to skip re-doing work
            # that's already been done - on_link/the union SQL are idempotent,
            # so getting this wrong costs nothing but a redundant write.
            already_linked = ({x for x in _loads_links(existing[1]) if _is_id(x)}
                              if existing else set())
            for other in valid_links:
                if other == mid or other in already_linked:
                    continue
                self._conn.execute(self._LINK_UNION_SQL, (mid, now, other))
                self._graph.on_link(mid, other)

        # Share one matrix across the whole write (#61). The upsert above
        # already patched this row into the cache (#81), so this is a cache
        # hit that includes `mid` - on_remember excludes `mid` itself, so the
        # row costs nothing but also never triggers a rescan. Before #81 the
        # cache was dropped here and every remember re-read the whole store.
        shared = (self._embedding_matrix()
                  if emb is not None and self._graph.enabled else None)
        # A rewrite replaces the memory's semantic neighbours rather than
        # adding to them: its old ones described text that is gone. Only when
        # the text really changed AND there is a new vector to place - a
        # tags-only update, or one with no embedder, must leave them be.
        self._graph.on_remember(mid, emb, matrix=shared,
                                replace=text_changed and emb is not None)
        # With the graph off nothing above was wired: leave a marker so the
        # next start with it on catches up (a rewrite counts even without a
        # vector - its old neighbours are stale either way).
        self._note_unwired(links=bool(valid_links),
                           semantic=emb is not None or text_changed)
        dropped_crystallizes = []
        if self._crystallize and crystallizes:
            valid, dropped_crystallizes = self._valid_crystallize_sources(
                mid, crystallizes)
            if valid:
                self._graph.on_crystallize(mid, valid)
        self._commit()
        self._sync()
        self._maybe_forget()
        result = {"id": mid, "action": action}
        if dropped_links:
            result["dropped_links"] = dropped_links
        if dropped_crystallizes:
            result["dropped_crystallizes"] = dropped_crystallizes
        return result

    def _valid_crystallize_sources(self, mid, crystallizes) -> tuple:
        """Filter `crystallizes` down to ids `on_crystallize` may safely wire:
        real ints (bool excluded - it's an int subclass), not the principle's
        own id, and a CURRENT row in `memories`. SQLite's column affinity
        would otherwise silently store a non-integer in the INTEGER src/dst
        columns of `edges` (#106). Returns (valid_ids, dropped_values) - the
        second list is the original values, so a bad type is reported back
        instead of vanishing quietly."""
        candidates, dropped = [], []
        for x in crystallizes:
            if _is_id(x) and x != mid:
                candidates.append(x)
            else:
                dropped.append(x)
        if candidates:
            ph = ",".join("?" for _ in candidates)
            existing = {r[0] for r in self._conn.execute(
                f"SELECT id FROM memories WHERE id IN ({ph}) "
                f"AND valid_to IS NULL", tuple(candidates)).fetchall()}
        else:
            existing = set()
        valid = [x for x in candidates if x in existing]
        dropped += [x for x in candidates if x not in existing]
        return valid, dropped

    def _valid_link_ids(self, links, self_id=None) -> tuple:
        """(valid, dropped) for a `links=` argument: `valid` are the distinct
        ids of CURRENT memories other than `self_id`, in the order given;
        `dropped` is everything else, reported back to the caller.

        Ids are read with _as_id. Matching on `WHERE id = ?` alone
        let SQLite's type affinity resolve '1', ' 1', 1.0 and True to memory
        1 and store each spelling in the `links` column; it also accepted a
        forgotten memory's id, and an unhashable item (a dict, a nested
        list) raised from inside the write."""
        candidates, dropped, given = [], [], {}
        for raw in links:
            x = _as_id(raw)
            if x is None:
                dropped.append(raw)
            elif x != self_id and x not in given:   # a self-link is just ignored
                given[x] = raw                  # report a drop as it was sent
                candidates.append(x)
        current = set()
        for k in range(0, len(candidates), 500):
            chunk = candidates[k:k + 500]
            ph = ",".join("?" for _ in chunk)
            current.update(r[0] for r in self._conn.execute(
                f"SELECT id FROM memories WHERE id IN ({ph}) "
                "AND valid_to IS NULL", tuple(chunk)).fetchall())
        valid = [x for x in candidates if x in current]
        dropped += [given[x] for x in candidates if x not in current]
        return valid, dropped

    def _current_id(self, x):
        """`x` if it is the id of a current memory; AgentError otherwise."""
        mid = _as_id(x)
        if mid is None or self._conn.execute(
                "SELECT 1 FROM memories WHERE id=? AND valid_to IS NULL",
                (mid,)).fetchone() is None:
            raise AgentError(f"no memory with id {x!r}")
        return mid

    def _memories_seq(self):
        """The last id AUTOINCREMENT handed out for `memories` (None before the
        first ever insert). Per-table, unlike last_insert_rowid() (#85)."""
        row = self._conn.execute(
            "SELECT seq FROM sqlite_sequence WHERE name='memories'").fetchone()
        return row[0] if row else None

    def _merge_links(self, existing_links_json, incoming_links) -> str:
        """#47: union the incoming links with the row's current links rather
        than replacing - re-remembering a memory without re-passing `links`
        must never wipe links recorded by an earlier call (or by link())."""
        existing_links = _loads_links(existing_links_json)
        return json.dumps(_dedupe_links(existing_links + incoming_links))

    def _archive_previous(self, mid, title, body, tags_s, now) -> None:
        """Keep the version an update to memory `mid` is about to overwrite.

        remember() upserts in place, which used to destroy the old content
        outright: forget() is reversible and purge is admin-only, yet any
        re-remember of a title (matched ignoring case and spacing) erased
        what was there with nothing to go back to. The old title, body and
        tags are copied to `memory_versions` first; the live row keeps its
        id, which is what links, edges and the agent's own citations refer
        to. `tether history` lists the versions and `tether revert` puts one
        back.

        Written against the row as it is at this moment, and a no-op when
        the update changes none of the three. The newest _VERSIONS_KEPT are
        kept per memory.
        """
        cur = self._conn.execute(
            "INSERT INTO memory_versions(memory_id, title, body, tags, "
            "updated_at, replaced_at) "
            "SELECT id, title, body, tags, updated_at, ? FROM memories "
            "WHERE id=? AND valid_to IS NULL "
            "AND (title <> ? OR body <> ? OR tags <> ?)",
            (now, mid, title, body, tags_s))
        if cur.rowcount > 0:
            self._conn.execute(
                "DELETE FROM memory_versions WHERE memory_id=? AND id NOT IN ("
                "    SELECT id FROM memory_versions WHERE memory_id=? "
                "    ORDER BY id DESC LIMIT ?)", (mid, mid, _VERSIONS_KEPT))

    # On an update, keep the stored vector when this write brought none (no
    # embedder - every `tether import` - or it failed) and the text it was
    # computed from is unchanged. It used to be overwritten with NULL, which
    # dropped the memory out of semantic recall until the next server start.
    _KEEP_EMBEDDING_SQL = (
        "CASE WHEN {new} IS NOT NULL THEN {new} "
        "WHEN memories.title = {title} AND memories.body = {body} "
        "THEN memories.embedding END")

    def _stored_embedding(self, mid, emb):
        """The vector the row holds after an upsert: `emb` if this write had
        one, otherwise whatever _KEEP_EMBEDDING_SQL left in place."""
        if emb is not None or self._emb_cache is None:
            return emb                  # nothing to look up, or no cache to feed
        row = self._conn.execute(
            "SELECT embedding FROM memories WHERE id=?", (mid,)).fetchone()
        return row[0] if row else None

    def _upsert_via_conflict(self, type, title, norm, body, tags_s,
                              incoming_links, now, emb, existing) -> tuple:
        """Atomic upsert via a partial-unique-index ON CONFLICT target (#41).
        Safe even if `existing` is stale (raced by a concurrent writer since
        the probe SELECT): the DB resolves the real conflict, not us.

        The links merge itself must happen inside this same statement rather
        than in Python from `existing` - `existing` can be stale under a
        genuine race (two connections both probe a brand-new title, both see
        no row, both pass different `links`). Merging from that stale
        snapshot would make the losing side's DO UPDATE branch *replace*
        rather than merge the winner's links, reintroducing #47's clobber
        inside the exact race #41 exists to close. SQLite evaluates
        `memories.links` in the SET clause against the row's true current
        value at conflict time, so unioning it with `excluded.links` here is
        correct regardless of who actually won the race.
        """
        links_s = json.dumps(incoming_links)
        superseded = (self._find_near_duplicate(type, emb)
                      if (existing is None and self._consolidate) else None)
        if existing is not None:
            # Only when the probe found the memory: a create has nothing to
            # keep, and this way it costs a create no extra statement. (If
            # another connection created the row since the probe, that one
            # overwrite goes unversioned - the upsert itself is still right.)
            self._archive_previous(existing[0], title, body, tags_s, now)
        # Snapshot the memories table's AUTOINCREMENT counter so we can ask
        # the DB which branch of the upsert actually ran (see the action=
        # line below). Read immediately before the INSERT - everything above
        # leaves `memories` alone, so nothing can have moved it since.
        seq_before = self._memories_seq()
        self._conn.execute(
            "INSERT INTO memories(type, title, title_norm, body, tags, links, "
            "created_at, updated_at, device_id, embedding, author, valid_from) "
            "VALUES (?,?,?,?,?,?,?,?,?,?,?,?) "
            "ON CONFLICT(type, title_norm) WHERE valid_to IS NULL DO UPDATE SET "
            "title=excluded.title, body=excluded.body, tags=excluded.tags, "
            "links=(SELECT json_group_array(value) FROM ("
            "    SELECT value FROM json_each(CASE WHEN json_valid(memories.links) "
            "        THEN memories.links ELSE '[]' END) "
            "    UNION SELECT value FROM json_each(excluded.links))), "
            "updated_at=excluded.updated_at, device_id=excluded.device_id, "
            "author=excluded.author, embedding=" + self._KEEP_EMBEDDING_SQL.format(
                new="excluded.embedding", title="excluded.title",
                body="excluded.body"),
            (type, title, norm, body, tags_s, links_s, now, now,
             self._device_id, emb, self._author, now))
        # Re-resolve the row: lastrowid doesn't advance on the DO UPDATE branch,
        # so it can't identify the row on its own.
        mid, = self._conn.execute(
            "SELECT id FROM memories "
            "WHERE type=? AND title_norm=? AND valid_to IS NULL",
            (type, norm)).fetchone()
        # Which branch ran? This used to be `created_at == now`, which quietly
        # assumed the clock ticks between two writes. It doesn't always:
        # datetime.now() has ~15.6ms resolution on Windows before Python 3.13,
        # so two remembers inside one tick share a timestamp and an UPDATE
        # reported itself as "created" (caught by the Windows CI job added in
        # #68; reproducible anywhere by freezing the clock). The data was right,
        # but `action` is an agent-facing signal - it's how a caller tells "I
        # made a new memory" from "I refined an existing one".
        #
        # Asking the DB what it did beats inferring it from wall-clock time.
        # #68 first asked via last_insert_rowid(), but that is connection-wide
        # across ALL tables (#85): recall() inserts session_members/edges/meta
        # rows, and whenever one of those happened to take the same rowid as
        # the next memory id, a genuine create compared equal and reported
        # "updated". sqlite_sequence.seq for `memories` advances only when a
        # row is really inserted into memories, and AUTOINCREMENT never
        # reissues an id, so a genuine insert can't collide with the previous
        # value - and the new id IS the new seq.
        seq_after = self._memories_seq()
        action = ("created" if seq_after != seq_before and seq_after == mid
                  else "updated")
        # Either branch leaves `mid` current, with this vector (#81).
        self._cache_put(mid, self._stored_embedding(mid, emb), type)
        if action == "created" and superseded is not None:
            self._conn.execute(
                "UPDATE memories SET valid_to=?, superseded_by=? WHERE id=?",
                (now, mid, superseded))
            self._graph.unprime(superseded)
            self._cache_drop(superseded)
            action = "consolidated"
        return mid, action

    def _upsert_locked(self, type, title, norm, body, tags_s,
                        incoming_links, now, emb, existing) -> tuple:
        """Upsert under an already-open BEGIN IMMEDIATE transaction: `existing`
        was probed inside that same transaction, so no other writer could
        have interleaved since - a plain branch on it is safe here."""
        if existing is not None:
            mid, existing_links_json = existing[0], existing[1]
            links_s = self._merge_links(existing_links_json, incoming_links)
            self._archive_previous(mid, title, body, tags_s, now)
            self._conn.execute(
                "UPDATE memories SET embedding=" + self._KEEP_EMBEDDING_SQL.format(
                    new="?", title="?", body="?")
                + ", title=?, body=?, tags=?, links=?, updated_at=?, "
                "device_id=?, author=? WHERE id=?",
                (emb, emb, title, body, title, body, tags_s, links_s, now,
                 self._device_id, self._author, mid))
            self._cache_put(mid, self._stored_embedding(mid, emb), type)
            return mid, "updated"
        links_s = json.dumps(incoming_links)
        superseded = self._find_near_duplicate(type, emb) if self._consolidate else None
        cur = self._conn.execute(
            "INSERT INTO memories(type, title, title_norm, body, tags, links, "
            "created_at, updated_at, device_id, embedding, author, valid_from) "
            "VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
            (type, title, norm, body, tags_s, links_s, now, now,
             self._device_id, emb, self._author, now))
        mid = cur.lastrowid
        action = "created"
        self._cache_put(mid, emb, type)
        if superseded is not None:
            self._conn.execute(
                "UPDATE memories SET valid_to=?, superseded_by=? WHERE id=?",
                (now, mid, superseded))
            self._graph.unprime(superseded)
            self._cache_drop(superseded)
            action = "consolidated"
        return mid, action

    def _maybe_forget(self) -> None:
        """Amortized trigger: every forget_interval writes, run one bounded
        sweep. No-op (and no meta writes) when forgetting is disabled."""
        if not self._forget:
            return
        try:
            n = int(self._meta_get("forget_counter") or 0) + 1
            if n >= self._forget_interval:
                self._meta_set("forget_counter", 0)
                self._commit()
                self._run_forgetting_sweep()
            else:
                self._meta_set("forget_counter", n)
                self._commit()
        except Exception:
            return

    def _maybe_sweep_sessions(self) -> None:
        """Amortized trigger: on this process's first recall, and every
        session_sweep_interval recalls after that, sweep session_members for
        sessions abandoned longer than the sweep horizon (#48). Independent
        of any specific session being active. No-op when the graph is
        disabled.

        The recall counter lives in memory. It used to be a `meta` row
        written and committed on every recall - a second commit per recall
        for a number nothing else reads. A stdio server is a new process per
        agent session and may never reach the interval, so the counter starts
        "due": each process sweeps once early instead of relying on a count
        carried over from the last one. Commits only when rows were removed.
        """
        if not self._graph.enabled:
            return
        try:
            self._recalls_since_sweep += 1
            if self._recalls_since_sweep < self._session_sweep_interval:
                return
            self._recalls_since_sweep = 0
            if self._graph.sweep_stale_session_members():
                self._commit()
        except Exception:
            return

    def _run_forgetting_sweep(self) -> int:
        """Soft-archive old + behaviorally-isolated memories (opt-in, bounded,
        reversible). Returns the number archived. Never raises."""
        if not self._forget:
            return 0
        try:
            deg = self._graph.degree_map()          # behavioral, {} if unavailable
            if not any(v > 0 for v in deg.values()):
                return 0                            # no live behavioral graph -> refuse
            count = self._conn.execute(
                "SELECT COUNT(*) FROM memories WHERE valid_to IS NULL").fetchone()[0]
            if count < 2 * self._boot_index_cap:
                return 0                            # store-size floor
            now = _now()
            rows = self._conn.execute(
                "SELECT id, updated_at FROM memories WHERE valid_to IS NULL "
                "ORDER BY updated_at ASC, id ASC").fetchall()   # oldest first
            archived = 0
            for mid, updated_at in rows:
                if archived >= self._forget_max_per_sweep:
                    break
                if _age_days(updated_at, now) <= self._forget_age_days:
                    break                           # rest are younger (ordered) -> done
                if deg.get(mid, 0.0) > 0:
                    continue                        # behaviorally connected -> keep
                self._conn.execute(
                    "UPDATE memories SET valid_to=? WHERE id=?", (now, mid))
                self._graph.unprime(mid)
                self._cache_drop(mid)
                archived += 1
            if archived:
                self._commit()
            return archived
        except Exception:
            return 0

    def _find_near_duplicate(self, type, emb):
        """Id of the most-similar CURRENT same-type memory whose cosine
        similarity to `emb` meets the dedup threshold, or None. Degrades to
        None (no consolidation) whenever semantic support is unavailable."""
        if emb is None or self._embedder is None:
            return None
        try:
            import numpy as np

            ids, mat, types = self._embedding_matrix()
            if mat is None:
                return None
            q = np.frombuffer(emb, dtype="<f4")
            sims = mat @ q                       # both unit-norm, so dot == cosine
            mask = np.asarray(types) == type
            if not mask.any():
                return None
            # np.argmax returns the FIRST index attaining the max, matching the
            # old loop's strict `sim > best_sim` (so a tie keeps the earlier,
            # lower-id row - ids is sorted ascending).
            masked = np.where(mask, sims, -np.inf)
            i = int(masked.argmax())
            return ids[i] if masked[i] >= self._dedup_threshold else None
        except Exception:
            return None

    def _fts_ids(self, query, type=None, limit=200, bm=None):
        """Ids matching the query, best bm25 first. When `bm` is a dict it is
        filled with {id: bm25 score}, larger = better (FTS5's `rank` negated)."""
        match = _fts_query(query)
        if match is None:
            return []
        sql = ("SELECT m.id, rank FROM memories_fts f JOIN memories m ON m.id = f.rowid "
               "WHERE memories_fts MATCH ? AND m.valid_to IS NULL")
        params = [match]
        if type is not None:
            sql += " AND m.type = ?"
            params.append(type)
        # secondary sort by recency: bm25 ties must not be broken by SQLite's
        # arbitrary row-scan order (that artificial tiebreak is a full RRF
        # rank apart, which swamps the gentle recency weight applied later)
        sql += " ORDER BY rank, m.updated_at DESC LIMIT ?"
        params.append(limit)
        rows = self._conn.execute(sql, tuple(params)).fetchall()
        if bm is not None:
            bm.update((r[0], -r[1]) for r in rows)
        return [r[0] for r in rows]

    def _vector_ids(self, query, type=None, limit=200, cos=None):
        """Ids ranked by cosine similarity to the query, or [] when semantic
        recall is unavailable (no embedder / no numpy / no stored vectors).
        Never raises - any failure degrades to keyword-only recall. When `cos`
        is a dict it is filled with {id: cosine} for the ids returned."""
        if self._embedder is None or not query.strip():
            return []
        try:
            import numpy as np

            q = np.asarray(self._embedder.embed(query), dtype=np.float32)
            # a zero-magnitude query vector carries no directional signal;
            # ranking every row by it would just return the store in arbitrary
            # order, so semantic search contributes nothing here.
            if not np.any(q):
                return []
            all_ids, mat, all_types = self._embedding_matrix()
            if mat is None:
                return []
            # stored vectors and q are unit-normalized, so dot == cosine
            sims = mat @ q
            if type is not None:
                # #107: mask out non-matching rows in the similarity vector
                # instead of copying a filtered slice of `mat` - masked rows
                # sit at -inf, well below `_seed_floor` (a cosine in [0,1], so
                # -inf >= floor is always False), so they drop out of the
                # floor filter below exactly as if they had been excluded.
                sims = np.where(np.asarray(all_types) == type, sims, -np.inf)
            ids = all_ids
            # #15: only genuinely-similar rows seed the walk. Rows below the
            # floor are left for the graph to reach by edge, not seeded as
            # near-tied noise. (floor 0 -> pre-#15 behavior: keep the whole store.)
            order = [i for i in np.argsort(-sims)[:limit]
                     if sims[i] >= self._seed_floor]
            if cos is not None:
                cos.update((ids[i], float(sims[i])) for i in order)
            return [ids[i] for i in order]
        except Exception:
            return []

    def _hydrate(self, ids) -> list:
        if not ids:
            return []
        placeholders = ",".join("?" for _ in ids)
        rows = self._conn.execute(
            f"SELECT id, type, title, body, tags, updated_at FROM memories "
            f"WHERE id IN ({placeholders}) AND valid_to IS NULL", tuple(ids)).fetchall()
        by_id = {r[0]: {"id": r[0], "type": r[1], "title": r[2],
                        "body": r[3], "tags": r[4], "updated_at": r[5]}
                 for r in rows}
        return [by_id[i] for i in ids if i in by_id]

    def _seed_scores(self, query, type, bm=None, cos=None) -> dict:
        """The v0.2 hybrid recall scoring (FTS5 + semantic RRF, gentle recency,
        optional decay) as a {id: score} map - the seeds an associative walk
        starts from. `bm` and `cos`, when dicts, receive each arm's raw
        strength per id: the fused score is rank-based, so it cannot say how
        good a match is, only where it placed.
        """
        fts_ids = self._fts_ids(query, type, bm=bm)
        vec_ids = self._vector_ids(query, type, cos=cos)
        lists = [fts_ids] + ([vec_ids] if vec_ids else [])
        scores = _rrf_scores(lists)
        if not scores:
            return {}
        # gentle recency signal: breaks ties, never overrides a strong match
        recency = _rrf_scores([self._recency_order(list(scores))])
        for mid, s in recency.items():
            scores[mid] += _RECENCY_WEIGHT * s
        # #92/#111: same-project hits edge out otherwise-equal hits from
        # elsewhere - an indexed memory_tags lookup scoped to just the seed
        # ids, rather than pulling every seed's raw tags into Python.
        if self._project:
            matching = self._ids_matching_tags(
                list(scores), [_project_tag(self._project)])
            for mid in matching:
                scores[mid] += _PROJECT_BONUS
        # optional exponential time-decay
        if self._decay_half_life_days:
            now = _now()
            updated = self._updated_at_of(list(scores))
            for mid in list(scores):
                scores[mid] *= _decay_factor(
                    _age_days(updated[mid], now), self._decay_half_life_days)
        return scores

    def _above_relevance_floor(self, seeds, bm, cos) -> dict:
        """Drop the direct hits that are far weaker than the best one.

        Keyword recall OR-joins the query's words, so a memory sharing one
        common word with the query is a hit; ranking puts it last, but
        nothing used to stop it filling the result. A hit is kept when its
        bm25 score is at least `relevance_floor` x the best hit's, or when
        the vector arm found it at cosine >= _SEMANTIC_KEEP.

        Relative, not absolute: bm25 scores are only comparable within one
        query, and the best hit always passes, so the floor never empties a
        result. When nothing matched by keyword there is no score to be
        relative to and the vector hits stand as they are.

        Measured on 68 real queries against a 318-memory store, graded by
        hand: at 0.4 this kept 97% of the exact matches and 68% of the
        related ones while dropping 61% of the irrelevant hits, and a
        default 20-hit result shrank to 12. Cosine was tried as the signal
        and does not separate relevant from irrelevant for this model."""
        top = max((bm.get(m, 0.0) for m in seeds), default=0.0)
        if top <= 0.0:
            return seeds
        cut = self._relevance_floor * top
        return {m: s for m, s in seeds.items()
                if bm.get(m, 0.0) >= cut or cos.get(m, 0.0) >= _SEMANTIC_KEEP}

    def _ids_matching_tags(self, ids, tag_list) -> set:
        """Subset of `ids` whose stored tags are a superset of `tag_list`
        (#111), via an indexed lookup against memory_tags scoped to just
        these candidate ids - the query-shaped replacement for pulling every
        candidate's tags into Python with _tags_of_many + _tags_match.
        Duplicate tags in `tag_list` are deduped first so repeating a
        required tag can't inflate the count below and produce a false
        exclusion (memory_tags has at most one row per (memory_id, tag))."""
        if not ids:
            return set()
        required = list(dict.fromkeys(tag_list))
        if not required:
            return set(ids)
        id_ph = ",".join("?" for _ in ids)
        tag_ph = ",".join("?" for _ in required)
        rows = self._conn.execute(
            f"SELECT memory_id FROM memory_tags WHERE memory_id IN ({id_ph}) "
            f"AND tag IN ({tag_ph}) GROUP BY memory_id HAVING COUNT(*) = ?",
            (*ids, *required, len(required))).fetchall()
        return {r[0] for r in rows}

    def _recall_by_tags(self, type, tag_list, limit) -> list:
        """Exact-match tag retrieval, bypassing ranked search and the
        associative graph entirely: every current memory whose tags are a
        superset of `tag_list`, newest first within `limit` - deterministic,
        not subject to FTS/semantic ranking dropping a real match (#50).

        #111: uses the memory_tags index instead of pulling (id, tags) for
        every current row and filtering in Python - this used to be a full
        table scan on every tag-only recall call."""
        required = list(dict.fromkeys(tag_list))
        tag_ph = ",".join("?" for _ in required)
        # Driven FROM the tag index: the grouped subquery finds the ids
        # carrying every required tag via idx_memory_tags_tag, and only those
        # are joined to `memories`. The earlier shape probed memory_tags once
        # per current memory, so it still walked the whole store - slowest of
        # all when the tag matched nothing.
        sql = ("SELECT m.id FROM (SELECT memory_id FROM memory_tags "
               f"WHERE tag IN ({tag_ph}) GROUP BY memory_id "
               "HAVING COUNT(*) = ?) x "
               "JOIN memories m ON m.id = x.memory_id "
               "WHERE m.valid_to IS NULL")
        params = [*required, len(required)]
        if type is not None:
            sql += " AND m.type = ?"
            params.append(type)
        sql += " ORDER BY m.updated_at DESC, m.id DESC LIMIT ?"
        params.append(limit)
        ids = [r[0] for r in self._conn.execute(sql, tuple(params)).fetchall()]
        return self._hydrate(ids)

    @_locked
    def history(self, id) -> list:
        """Earlier versions of memory `id` that an update replaced, newest
        first: [{version, title, body, tags, updated_at, replaced_at}].
        `revert(id, version)` puts one back."""
        id = _as_id(id)
        if id is None:
            return []
        rows = self._conn.execute(
            "SELECT id, title, body, tags, updated_at, replaced_at "
            "FROM memory_versions WHERE memory_id=? ORDER BY id DESC",
            (id,)).fetchall()
        return [{"version": r[0], "title": r[1], "body": r[2], "tags": r[3],
                 "updated_at": r[4], "replaced_at": r[5]} for r in rows]

    @_locked
    def revert(self, id, version) -> dict:
        """Put an earlier version's title, body and tags back on memory `id`.

        It is an ordinary update of the same memory - same id, so links,
        edges and citations still point at it - and what it replaces is kept
        as a version in turn, so a revert can itself be undone."""
        mid, vid = _as_id(id), _as_id(version)
        row = None if mid is None else self._conn.execute(
            "SELECT type, title_norm FROM memories WHERE id=? AND valid_to IS NULL",
            (mid,)).fetchone()
        if row is None:
            raise AgentError(f"no current memory with id {id!r}")
        old = None if vid is None else self._conn.execute(
            "SELECT title, body, tags FROM memory_versions "
            "WHERE id=? AND memory_id=?", (vid, mid)).fetchone()
        if old is None:
            raise AgentError(f"memory #{mid} has no version {version!r}")
        # The write goes through remember(), which finds its row by title:
        # make sure that is THIS row before anything is written. (A version
        # only ever differs from its memory in case and spacing, so this
        # holds unless the table was edited by hand.)
        if _norm(_clean_title(old[0])) != row[1]:
            raise AgentError(
                f"version {vid} of memory #{mid} has a different title; "
                "it cannot be put back on this memory")
        self.remember(row[0], old[0], old[1], tags=old[2],
                      _any_title_length=True, _exact_tags=True)
        return {"reverted": mid, "version": vid}

    @_locked
    def stats(self) -> dict:
        """Counts for the status resource. A locked Store method because the
        server used to run these two queries on the connection directly,
        outside the lock: on another thread's shared connection that both
        failed itself and made concurrent boot-index reads come back wrong
        ("no memories yet" for a full store)."""
        memories = self._conn.execute(
            "SELECT COUNT(*) FROM memories WHERE valid_to IS NULL").fetchone()[0]
        edges = self._conn.execute("SELECT COUNT(*) FROM edges").fetchone()[0]
        return {"memory_count": memories, "edge_count": edges}

    @_locked
    def get(self, id) -> dict:
        """One memory, whole - the fetch half of snippet-plus-fetch (#30).
        Returns None when the id doesn't exist or is no longer current."""
        id = _as_id(id)
        if id is None:
            return None
        self._maybe_sync_for_read()
        hits = self._hydrate([id])
        return hits[0] if hits else None

    def _excerpt_hits(self, hits, query, full) -> list:
        """Replace each hit's body with a relevance-centered excerpt (#30).

        Keeps the `body` key rather than renaming it to `excerpt`: a caller
        doing hit["body"] keeps working, it just gets the part that matters
        instead of tens of KB. `truncated` and `body_chars` are added only when
        text was actually cut, so a hit that fits is byte-identical to before
        and the agent can tell when there is more to fetch.
        """
        if full or not self._excerpt_chars:
            return hits
        for h in hits:
            text, cut = _excerpt(h["body"], query, self._excerpt_chars)
            if cut:
                h["body_chars"] = len(h["body"])
                h["truncated"] = True
            h["body"] = text
        return hits

    @_locked
    def recall(self, query, type=None, limit=20, budget=None, session=None,
               tags=None, full=False) -> list:
        if query is None:
            query = ""
        if not isinstance(query, str):
            raise AgentError("query must be a string")
        query = _scrub(query)
        if type is not None and type not in VALID_TYPES:
            raise AgentError(f"type must be one of {VALID_TYPES}, got {type!r}")
        try:
            # A negative limit is not "no limit": Python's [:-1] dropped the
            # last hit and SQL's LIMIT -1 returned everything.
            limit = 20 if limit is None else min(max(0, int(limit)), _LIMIT_MAX)
            if budget is not None:
                budget = min(max(0, int(budget)), _BUDGET_MAX)
        except (TypeError, ValueError, OverflowError):
            raise AgentError("limit and budget must be integers") from None
        if isinstance(tags, (set, frozenset)):
            tags = sorted(tags, key=str)
        if tags is not None and not isinstance(tags, (str, list, tuple)):
            raise AgentError("tags must be a comma-separated string or a list")
        tag_list = list(dict.fromkeys(_parse_tags(tags)))
        if len(tag_list) > _TAG_FILTER_MAX:
            raise AgentError(f"at most {_TAG_FILTER_MAX} tags can be filtered on")
        if session is not None:
            session = _scrub(str(session))[:_SESSION_MAX_CHARS]
        if limit == 0:
            return []
        self._maybe_sync_for_read()      # #62: a read-only device pulls too
        if not query or not query.strip():
            if not tag_list:
                return []
            return self._excerpt_hits(
                self._recall_by_tags(type, tag_list, limit), query, full)
        bm, cos = {}, {}
        seeds = self._seed_scores(query, type, bm, cos)
        if tag_list:
            # #111: an indexed memory_tags lookup scoped to just the seed
            # ids, replacing the old _tags_of_many + _tags_match combination
            # (which pulled every seed's raw tags into Python to filter).
            matching = self._ids_matching_tags(list(seeds), tag_list)
            seeds = {mid: s for mid, s in seeds.items() if mid in matching}
        # After the tag filter, so the floor is relative to the best hit in
        # the set actually being searched.
        if self._relevance_floor:
            seeds = self._above_relevance_floor(seeds, bm, cos)
        # #124 follow-up (#126): gate on `seeds` here, before anything below
        # can write. resolve_session() below used to write two `meta` rows
        # (session bookkeeping - it is in-memory now) whether or not the
        # recall matched anything, and this used to gate AFTER that write
        # instead of before it, so a no-hit query left that write's
        # transaction open - never committed,
        # since the early return skipped the _commit() at the end of this
        # method - holding the WAL write lock until some unrelated later
        # call happened to commit or roll back. Nothing between here and
        # that write path needs `seeds` to be non-empty: the graph-disabled
        # branch below has its own trivial empty-seeds result, and the
        # associative path's `sid`/`activated`/session_activation() are only
        # needed to build the result this same emptiness would discard - so
        # hoisting the check costs nothing and closes the leak. (a query
        # with no real hits must still never surface a session's primed
        # context on its own - #46 - which this preserves: the check is on
        # `seeds` before priming exists at all, not after.)
        if not seeds:
            return []
        if not self._graph.enabled:
            order = [mid for mid, _ in sorted(
                seeds.items(), key=lambda kv: (-kv[1], kv[0]))][:limit]
            return self._excerpt_hits(
                self._hydrate(order), query, full)   # v0.2 shape, no `via`
        # associative path: seed -> prime -> spread -> two-tier rank -> learn -> receipts
        if budget is None:
            budget = self._recall_budget
        sid = self._graph.resolve_session(session)
        # `seeds` stays the immutable v0.2 result (the protected tier); prime a copy
        # so priming/spread never reorder the seed tier.
        activated = dict(seeds)
        # budget=0 is documented as "direct matches only", so it primes
        # nothing. Otherwise session members that are not themselves seeds
        # may ride along - but only if they pass the same `type` filter the
        # seeds did; they used to come back from recall(type="user") whatever
        # their type, labelled as direct matches.
        primed = self._graph.session_activation(sid) if budget > 0 else {}
        extra = [m for m in primed if m not in seeds]
        if extra and type is not None:
            allowed = set()
            for k in range(0, len(extra), 500):
                chunk = extra[k:k + 500]
                ph = ",".join("?" for _ in chunk)
                allowed.update(r[0] for r in self._conn.execute(
                    f"SELECT id FROM memories WHERE id IN ({ph}) AND type = ? "
                    "AND valid_to IS NULL", (*chunk, type)).fetchall())
            primed = {m: a for m, a in primed.items() if m in seeds or m in allowed}
        for mid, a in primed.items():
            activated[mid] = activated.get(mid, 0.0) + _PRIMING_WEIGHT * a
        activation, receipts = self._graph.spread(activated, budget, type)
        # protect-head / re-rank-tail. The #15 seed floor bounds `seeds` to
        # genuinely-relevant hits, so the head is the real direct matches. Lock
        # that head in exact v0.2 order (a direct hit can't be demoted -> no #25
        # regression), then re-rank everything below it by spread activation,
        # which surfaces connected-but-weakly-matched memories (reached by edge,
        # now below the floor as seeds) into the slots the direct hits didn't
        # claim. HEAD is the protected-prefix size.
        seed_order = [m for m, _ in sorted(
            seeds.items(), key=lambda kv: (-kv[1], kv[0]))]
        head = seed_order[:self._protect_head]
        head_set = set(head)
        if self._assoc_max is None:
            direct_tail = []
            tail = sorted((m for m in activation if m not in head_set),
                          key=lambda m: (-activation[m], m))
        else:
            # Activation is not on a seed score's scale: an edge of weight
            # above 1 amplifies, so a graph-reached memory routinely carries
            # many times the best seed's activation and, ranked on it,
            # outranks direct matches and fills whatever `limit` leaves.
            # Measured on 68 real queries those additions were relevant 21%
            # of the time against 72% for direct matches. So: every direct
            # match first, in its own order, then a bounded number of
            # graph-reached (or session-primed) memories.
            direct_tail = seed_order[self._protect_head:]
            tail = sorted((m for m in activation if m not in seeds),
                          key=lambda m: (-activation[m], m))
        if tag_list:
            # a tag filter must hold for the whole result, not just the seed
            # tier - otherwise associative spread could hand back a hit the
            # filter was supposed to exclude. #111: indexed lookup scoped to
            # just the tail ids, in place of _tags_of_many + _tags_match.
            matching_tail = self._ids_matching_tags(tail, tag_list)
            tail = [m for m in tail if m in matching_tail]
        if self._assoc_max is not None:
            tail = tail[:self._assoc_max]
        order = (head + direct_tail + tail)[:limit]
        # B1: learn from what the query was ABOUT (the direct-hit head), not
        # from everything the recall returned. Spread- and priming-surfaced
        # tail members consume session activation but never produce it —
        # otherwise any member that once enters the session is re-surfaced by
        # priming into the next result list, re-bumped, and re-wired: a
        # feedback loop that wires spurious cross-task cliques at cap weight
        # (measured on the bench corpus: 80 spurious vs 36 true edges).
        # HEBBIAN_LEARN_FROM_HEAD is a knob (default True == the above): False
        # reverts to learning from the full returned order (pre-B1 behavior).
        # Read as a module attribute (not imported by value) so a test can
        # flip it at runtime via monkeypatch.
        learn_ids = head if graph.HEBBIAN_LEARN_FROM_HEAD else order
        self._graph.touch_session(sid, learn_ids)
        self._commit()
        self._maybe_sweep_sessions()
        hits = self._hydrate(order)
        for h in hits:
            r = receipts.get(h["id"])
            if h["id"] in seeds:
                h["via"] = {"seed": True}
            elif r is not None:
                h["via"] = {"path": [{"from": r["from"], "kind": r["kind"], "w": r["w"]}],
                            "hops": r["hops"]}
            else:
                # here only because an earlier recall in this session surfaced it
                h["via"] = {"primed": True}
        return self._excerpt_hits(hits, query, full)

    def _recency_order(self, ids):
        if not ids:
            return []
        ph = ",".join("?" for _ in ids)
        return [r[0] for r in self._conn.execute(
            f"SELECT id FROM memories WHERE id IN ({ph}) "
            f"ORDER BY updated_at DESC, id DESC", tuple(ids)).fetchall()]

    def _updated_at_of(self, ids):
        if not ids:
            return {}
        ph = ",".join("?" for _ in ids)
        return {r[0]: r[1] for r in self._conn.execute(
            f"SELECT id, updated_at FROM memories WHERE id IN ({ph})", tuple(ids)).fetchall()}

    def _links_of(self, mid) -> list:
        row = self._conn.execute("SELECT links FROM memories WHERE id=?", (mid,)).fetchone()
        if row is None:
            raise AgentError(f"no memory with id {mid}")
        return _loads_links(row[0])

    # #38: union the new id into links inside the statement itself, rather than
    # SELECT-ing the list into Python, appending, and writing it back. The old
    # read-modify-write ran its SELECT outside any transaction (sqlite3 only
    # opens one on the first DML), so two concurrent link() calls touching the
    # same memory could both read the same "before" list and the later UPDATE
    # would clobber the earlier one's addition - the reproduction in #38 left
    # every node with 1 of its 3 expected links. Computing the union in SQL
    # makes each UPDATE self-contained: it reads the row's true current value
    # at write time, under the row lock, so there is no window to lose.
    _LINK_UNION_SQL = (
        "UPDATE memories SET links = ("
        "    SELECT json_group_array(value) FROM ("
        "        SELECT value FROM json_each(CASE WHEN json_valid(memories.links)"
        "            THEN memories.links ELSE '[]' END)"
        "        UNION SELECT ?))"
        ", updated_at = ? WHERE id = ?")

    @_locked
    def link(self, id_a, id_b) -> dict:
        # Validate ids outside the retry wrapper: a bad id raises ValueError
        # here, which must surface as-is rather than be mistaken for a replica
        # write failure and trigger a needless degrade.
        # Both must be current memories: linking to a forgotten one "worked"
        # and bumped its timestamp, and a memory linked to itself stored its
        # own id in its own links.
        id_a = self._current_id(id_a)
        id_b = self._current_id(id_b)
        if id_a == id_b:
            raise AgentError("cannot link a memory to itself")
        return self._write_with_replica_fallback(
            lambda: self._link_impl(id_a, id_b))

    def _link_impl(self, id_a, id_b) -> dict:
        now = _now()
        self._conn.execute(self._LINK_UNION_SQL, (id_b, now, id_a))
        self._conn.execute(self._LINK_UNION_SQL, (id_a, now, id_b))
        self._graph.on_link(id_a, id_b)
        self._note_unwired(links=True)
        self._commit()
        self._sync()
        return {"linked": [id_a, id_b]}

    @_locked
    def dismiss_cluster(self, id_a, id_b) -> dict:
        """Reflection control, not a memory operation. Refuses when
        crystallization is off (#65): dismissals are persistent rows in
        crystallize_dismissed, so a stray call against a store that isn't
        crystallizing would silently suppress a candidate later, whenever the
        feature does get enabled. Nothing else in tether consumes the table,
        so writing it while disabled is pure future damage."""
        if not self._crystallize:
            raise AgentError(
                "crystallization is not enabled (set TETHER_CRYSTALLIZE=1); "
                "dismiss_cluster has nothing to dismiss")
        id_a, id_b = _as_id(id_a), _as_id(id_b)
        if id_a is None or id_b is None:
            raise AgentError("dismiss_cluster takes two integer memory ids")
        self._graph.dismiss_peak(id_a, id_b)
        self._commit()                # so crystallization_candidates() notices
        return {"dismissed": [id_a, id_b]}

    @_locked
    def forget(self, id) -> dict:
        if _as_id(id) is None:
            raise AgentError(f"id must be an integer memory id, got {id!r}")
        id = _as_id(id)
        return self._write_with_replica_fallback(lambda: self._forget_impl(id))

    def _forget_impl(self, id) -> dict:
        """Soft-delete: mark the memory no longer current via the same
        valid_to machinery consolidation and forgetting-by-disconnection
        already use. Reversible (clear valid_to to restore) and, like the
        forgetting sweep, keeps edges intact rather than tearing down the
        usage graph. Excluded from recall/boot_index like any other
        no-longer-current row. Use purge() for a real, non-reversible delete."""
        now = _now()
        cur = self._conn.execute(
            "UPDATE memories SET valid_to=? WHERE id=? AND valid_to IS NULL",
            (now, id))
        if cur.rowcount > 0:
            self._graph.unprime(id)          # #42: don't let it linger as primed context
            self._cache_drop(id)
        self._commit()
        self._sync()
        return {"forgotten": id, "existed": cur.rowcount > 0}

    @_locked
    def restore(self, id) -> dict:
        """Un-forget: clear valid_to so a soft-deleted memory is current again.

        forget(), consolidation and the forgetting sweep all promise to be
        reversible, but nothing exposed the reversal (#64) - so in practice a
        soft-deleted memory was only recoverable by hand-editing the DB. This
        is that reversal, kept CLI-only for the same reason purge is: it is an
        operator action, not something an agent should reach for.
        """
        if _as_id(id) is None:
            raise AgentError(f"id must be an integer memory id, got {id!r}")
        id = _as_id(id)
        return self._write_with_replica_fallback(lambda: self._restore_impl(id))

    def _restore_impl(self, id) -> dict:
        row = self._conn.execute(
            "SELECT type, title_norm, valid_to FROM memories WHERE id=?",
            (id,)).fetchone()
        if row is None:
            return {"restored": id, "existed": False, "action": "missing"}
        type_, norm, valid_to = row
        if valid_to is None:
            return {"restored": id, "existed": True, "action": "already-current"}
        # A newer memory may have taken over this (type, title) while the row
        # was archived. Restoring would then put two current rows on one dedup
        # key - which the #41 partial unique index rejects anyway, but with an
        # opaque IntegrityError. Check first so the operator gets a message
        # that names the blocking id and what to do about it.
        clash = self._conn.execute(
            "SELECT id FROM memories WHERE type=? AND title_norm=? "
            "AND valid_to IS NULL AND id != ?", (type_, norm, id)).fetchone()
        if clash is not None:
            raise AgentError(
                f"cannot restore #{id}: memory #{clash[0]} is already the "
                f"current {type_!r} titled {norm!r}. forget #{clash[0]} first, "
                f"or edit one of the titles.")
        self._conn.execute(
            "UPDATE memories SET valid_to=NULL, superseded_by=NULL WHERE id=?",
            (id,))
        emb, = self._conn.execute(
            "SELECT embedding FROM memories WHERE id=?", (id,)).fetchone()
        self._cache_put(id, emb, type_)      # back in the current set (#81)
        self._commit()
        self._sync()
        return {"restored": id, "existed": True, "action": "restored"}

    @_locked
    def import_records(self, records) -> dict:
        """Replay exported records through the normal write path.

        Deliberately NOT raw INSERTs: going through remember()/link() means
        upsert-on-(type,title), consolidation, embedding and graph wiring all
        apply, so importing into a non-empty store MERGES rather than
        duplicating or clobbering. The consequence is that ids are not
        preserved - an id in the file may map to a different id here - so
        links are remapped through the (type, title) identity in a second
        pass, and any link pointing outside the file is dropped rather than
        silently pointed at the wrong memory.
        """
        created = updated = skipped = 0
        skipped_titles = []
        id_map = {}
        for rec in records:
            try:
                type_ = rec["type"]
                title = rec["title"]
            except (TypeError, KeyError):
                skipped += 1
                continue
            # #104: coerce rather than trust the shape of imported data. A
            # non-string title used to sail past this guard (str(title).strip()
            # was only PROBED here, never assigned) and then blow up inside
            # remember()'s _norm() with an AttributeError, mid-transaction.
            if title is None:
                title = ""
            elif not isinstance(title, str):
                title = str(title)
            if type_ not in VALID_TYPES or not title.strip():
                skipped += 1
                continue
            # A `"body": null` value passes a `rec.get("body", "")` probe (the
            # key IS present) and then hits the `body NOT NULL` column
            # constraint inside remember(). Collapse only None/missing here -
            # any other falsy-but-valid text (e.g. "") is left alone.
            body = rec.get("body")
            if body is None:
                body = ""
            # A non-string, non-list-of-strings `tags` value raises TypeError
            # inside _tags_to_str() mid-transaction; catch it up front instead.
            tags = rec.get("tags", "")
            if tags and not isinstance(tags, str) and not (
                    isinstance(tags, list)
                    and all(isinstance(t, str) for t in tags)):
                skipped += 1
                continue
            try:
                res = self.remember(type_, title, body, tags=tags,
                                    _any_title_length=True)
            except Exception:
                # One bad record must not abort the whole import; the rollback
                # in _write_with_replica_fallback (#104) guarantees the store
                # is still writable for the next record in this loop.
                skipped += 1
                skipped_titles.append(_clean_title(title)[:80])
                continue
            if _is_id(rec.get("id")):
                id_map[rec["id"]] = res["id"]
            if res["action"] == "created":
                created += 1
            else:
                updated += 1

        linked = dropped_links = 0
        seen_pairs = set()
        for rec in records:
            if not isinstance(rec, dict) or not _is_id(rec.get("id")):
                continue
            src = id_map.get(rec["id"])
            if src is None:
                continue
            old_links = rec.get("links")
            if not isinstance(old_links, (list, tuple)):
                continue                    # a hand-edited file; nothing to remap
            for old_dst in old_links:
                new_dst = id_map.get(old_dst) if _is_id(old_dst) else None
                if new_dst is None:
                    dropped_links += 1      # points outside the file: unresolvable
                    continue
                pair = (src, new_dst) if src < new_dst else (new_dst, src)
                if pair in seen_pairs or src == new_dst:
                    continue
                seen_pairs.add(pair)
                try:
                    self.link(src, new_dst)
                    linked += 1
                except Exception:
                    dropped_links += 1
        report = {"created": created, "updated": updated, "skipped": skipped,
                  "linked": linked, "dropped_links": dropped_links}
        if skipped_titles:
            report["skipped_titles"] = skipped_titles   # which ones, not just how many
        return report

    @_locked
    def purge(self, id) -> dict:
        """Permanent, non-reversible delete - bypasses valid_to entirely.
        Deliberately NOT exposed as a default MCP tool argument (#49); reserved
        for an explicit admin path (the CLI) so an agent can't trigger it by
        hallucinating a flag."""
        if _as_id(id) is None:
            raise AgentError(f"id must be an integer memory id, got {id!r}")
        id = _as_id(id)
        return self._write_with_replica_fallback(lambda: self._purge_impl(id))

    def _purge_impl(self, id) -> dict:
        cur = self._conn.execute("DELETE FROM memories WHERE id=?", (id,))
        # A permanent delete means the content is gone, earlier versions too.
        self._conn.execute("DELETE FROM memory_versions WHERE memory_id=?", (id,))
        self._graph.on_forget(id)
        self._cache_drop(id)
        self._commit()
        self._sync()
        return {"purged": id, "existed": cur.rowcount > 0}

    @_locked
    def export_all(self) -> list:
        """Dump every CURRENT memory as a plain dict - a backup/export path
        independent of the DB file itself (#49). Excludes the embedding
        vector: it's derived data, cheaply recomputed by backfill_embeddings.
        Earlier versions (history()) are not exported either; a copy of the
        database file is the backup that carries them."""
        rows = self._conn.execute(
            "SELECT id, type, title, body, tags, links, created_at, updated_at, "
            "device_id, author FROM memories WHERE valid_to IS NULL ORDER BY id ASC"
        ).fetchall()
        cols = ("id", "type", "title", "body", "tags", "links", "created_at",
                "updated_at", "device_id", "author")
        out = []
        for row in rows:
            d = dict(zip(cols, row))
            d["links"] = _loads_links(d["links"])
            out.append(d)
        return out

    @_locked
    def boot_index(self) -> str:
        self._maybe_sync_for_read()      # #62: the session-start read pulls too
        # #112: this is the auto-loaded MCP resource, so it used to re-scan
        # every current memory (and, above boot_index_cap, every behavioral
        # edge) at the start of EVERY session. Memoized on a cheap change
        # signature - self._project is fixed for the life of the process, so
        # it doesn't need to be part of the cache key.
        sig = self._store_signature()
        if sig == self._boot_sig:
            return self._boot_cache
        result = self._boot_index_impl()
        self._boot_sig = sig
        self._boot_cache = result
        return result

    _INDEX_COLS = "m.id, m.type, m.title, m.updated_at"

    def _boot_index_impl(self) -> str:
        """Build the index from only the rows it will print.

        This used to load every current memory (id, type, title, tags) and
        pick in Python - 34 ms at 8,000 memories, paid on the first read of
        every session, to print 50 lines. Each part is now its own bounded
        query: a count, the project's newest memories via the tag index, the
        newest few of everything else via idx_memories_updated, and (when
        curating) just the hub candidates that can make the cut.
        """
        total = self._conn.execute(
            "SELECT COUNT(*) FROM memories WHERE valid_to IS NULL").fetchone()[0]
        if not total:
            return "(no memories yet)"
        cap = self._boot_index_cap
        prefix = ""
        shown_ids = set()
        if self._project:
            # #92: lead with this project's memories - the thing the agent is
            # most likely to need in the first message of a session - and
            # curate the rest of the store into whatever budget remains.
            shown = self._conn.execute(
                f"SELECT {self._INDEX_COLS} FROM memory_tags t "
                "JOIN memories m ON m.id = t.memory_id "
                "WHERE t.tag = ? AND m.valid_to IS NULL "
                "ORDER BY m.updated_at DESC, m.id DESC LIMIT ?",
                (_project_tag(self._project),
                 total if total <= cap else max(1, cap // 2))).fetchall()
            if shown:
                shown_ids = {r[0] for r in shown}
                prefix = "\n".join(
                    [f"# This project ({_clean_title(self._project)})",
                     *(_index_line(i, t, title) for i, t, title, *_ in shown)])
                cap = max(0, cap - len(shown))
                if total == len(shown) or cap == 0:
                    return prefix
                prefix += "\n# Everything else\n"
        # The newest `cap` memories outside the project slice: everything the
        # non-curated paths print, and the recency side of the curated one.
        rows = [r for r in self._conn.execute(
            f"SELECT {self._INDEX_COLS} FROM memories m WHERE m.valid_to IS NULL "
            "ORDER BY m.updated_at DESC, m.id DESC LIMIT ?",
            (cap + len(shown_ids),)).fetchall() if r[0] not in shown_ids][:cap]
        if total - len(shown_ids) <= cap:
            body = "\n".join(_index_line(i, t, title) for i, t, title, *_ in rows)
            return prefix + body
        body = None
        if self._graph.enabled and cap > 0:
            try:
                body = self._curated_index(
                    rows, self._graph.degree_map(), cap, shown_ids)
            except Exception:
                body = None               # curation failure -> capped fallback below
        if body is None:
            # No graph (or curation failed): still apply the cap, just without
            # hub-curation - a size cap must never depend on graph state (#52).
            body = self._recency_capped_index(rows, cap)
        return prefix + body

    def _recency_capped_index(self, rows, cap) -> str:
        return "\n".join(_index_line(i, t, title) for i, t, title, *_ in rows[:cap])

    def _index_rows(self, ids) -> dict:
        """{id: (id, type, title, updated_at)} for the current memories among
        `ids`, fetched in chunks that stay under SQLite's parameter limit."""
        ids = list(ids)
        out = {}
        for k in range(0, len(ids), 500):
            chunk = ids[k:k + 500]
            ph = ",".join("?" for _ in chunk)
            for r in self._conn.execute(
                    f"SELECT {self._INDEX_COLS} FROM memories m "
                    f"WHERE m.id IN ({ph}) AND m.valid_to IS NULL",
                    tuple(chunk)).fetchall():
                out[r[0]] = r
        return out

    def _curated_index(self, rows, deg, cap, exclude=frozenset()) -> str:
        # rows: the newest `cap` (id, type, title, updated_at) outside
        # `exclude`, newest first. `exclude` is the "# This project" slice:
        # `deg` covers every current memory, but those are already printed.
        # (Before the guard, a project memory with any link raised KeyError
        # in the sort key below, which the caller's except turned into a
        # silent fall back to the recency list - so hub curation never ran
        # for a store that used projects and links together.)
        info = {r[0]: r for r in rows}
        newest = [r[0] for r in rows]
        reserve = max(1, cap // 4)
        recent = newest[:reserve]
        recent_set = set(recent)
        want = cap - reserve
        candidates = [mid for mid in deg
                      if deg[mid] > 0 and mid not in exclude
                      and mid not in recent_set]
        if len(candidates) > want > 0:
            # Only memories at or above the `want`-th highest degree can be
            # picked (ties at the cutoff are settled by updated_at below), so
            # there is no need to look up the rest.
            floor = sorted((deg[mid] for mid in candidates), reverse=True)[want - 1]
            candidates = [mid for mid in candidates if deg[mid] >= floor]
        info.update(self._index_rows(mid for mid in candidates if mid not in info))
        hubs = sorted(
            (mid for mid in candidates if mid in info),
            key=lambda mid: (deg[mid], info[mid][3], mid), reverse=True,
        )[:max(0, want)]                 # degree desc, then updated_at desc, then id desc
        chosen = set(hubs) | recent_set
        for mid in newest:                               # fill remaining budget with recency
            if len(chosen) >= cap:
                break
            if mid not in chosen:
                recent.append(mid)
                chosen.add(mid)

        def line(mid):
            _, t, title, _ = info[mid]
            return _index_line(mid, t, title)

        if not hubs:
            return "\n".join(line(mid) for mid in recent)
        parts = ["# Load-bearing"] + [line(mid) for mid in hubs]
        parts += ["# Recent"] + [line(mid) for mid in recent]
        return "\n".join(parts)

    @_locked
    def crystallization_candidates(self) -> list:
        """Read-time derived view of principle candidates. [] when disabled.
        Process-memoized on a cheap graph signature (adjustment C) so repeated
        reads in one reflection pass don't recompute. Never raises.

        The signature MUST include the dismissed-set count: dismiss_cluster writes
        to crystallize_dismissed, NOT edges, so an edges-only signature would keep
        serving a dismissed candidate from cache for the life of the process
        (dismissal silently no-ops). Naming a principle self-invalidates because it
        adds crystallized edges."""
        if not self._crystallize:
            return []
        try:
            from . import crystallize
            # Every commit here (and any from another connection) changes
            # this, so the view follows forget/restore/updates too - not only
            # edge changes, which is all the old edge-count signature saw: a
            # forgotten memory stayed listed as a cluster member.
            sig = self._store_signature()
            if sig != self._cryst_sig:
                self._cryst_cache = crystallize.candidates(self._conn, self._embedder)
                self._cryst_sig = sig
            return self._cryst_cache
        except Exception:
            return []
