"""End-to-end test over the real MCP stdio transport (what an agent uses)."""

import asyncio
import json
import os
import sqlite3
import sys
from contextlib import closing

import pytest
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

EXPECTED_TOOLS = {"remember", "recall", "link", "forget"}


def _text(result):
    return "".join(c.text for c in result.content
                   if getattr(c, "type", "") == "text")


def _is_error(result):
    """The flag as sent on the wire: the attribute is `isError` on mcp 1.x and
    `is_error` on 2.x, but both serialize to `isError`."""
    return result.model_dump(by_alias=True)["isError"]


def _ok(result):
    """The payload of a call that succeeded by both signals. Tests expecting an
    empty answer need this: `.get("results", []) == []` also accepts an
    {"error": ...} payload."""
    payload = json.loads(_text(result))
    assert _is_error(result) is False, payload
    assert "error" not in payload
    return payload


def _failed(result):
    """The message of a call that failed by both signals."""
    payload = json.loads(_text(result))
    assert _is_error(result) is True, payload
    assert set(payload) == {"error"}
    return payload["error"]


def test_server_imports_against_installed_mcp_major():
    """#69: mcp 2.0 renamed FastMCP -> MCPServer and moved it to
    mcp.server.mcpserver with no back-compat alias, which broke every fresh
    install (`mcp>=1.0` is unbounded). server.py carries an import shim; this
    asserts it resolved against whatever mcp major is actually installed and
    produced a usable server object, rather than the module merely importing.
    """
    from tether import server

    assert server.mcp is not None
    # the decorators must have bound to a real server: constructor + @tool()
    # + @resource() + run() are the whole surface tether depends on.
    for attr in ("tool", "resource", "run"):
        assert callable(getattr(server.mcp, attr)), f"mcp.{attr} missing"
    for verb in EXPECTED_TOOLS:
        assert callable(getattr(server, verb)), f"{verb} not defined"


def test_optional_tool_params_advertise_null_in_schema():
    """A param defaulting to None must say so in its JSON schema.

    Before the implicit-Optional cleanup these were annotated `type: str = None`,
    which made the SDK emit {"type": "string", "default": null} — a schema whose
    own default violates the type it declares. A strict client validating
    defaults can reject that. Each such param should now be a null-accepting
    union instead.
    """
    from tether import server

    async def get_schemas():
        tools = await server.mcp.list_tools()
        return {t.name: (getattr(t, "input_schema", None)
                         or getattr(t, "inputSchema")) for t in tools}

    schemas = asyncio.run(get_schemas())
    optional_params = [("recall", "type"), ("recall", "budget"),
                       ("recall", "session"), ("recall", "tags"),
                       ("remember", "links"), ("remember", "crystallizes")]
    for tool, param in optional_params:
        prop = schemas[tool]["properties"][param]
        assert prop.get("default", "missing") is None, f"{tool}.{param} default"
        variants = prop.get("anyOf") or prop.get("oneOf") or [prop]
        assert any(v.get("type") == "null" for v in variants), (
            f"{tool}.{param} defaults to null but its schema does not "
            f"accept null: {prop}")


def test_mcp_stdio_roundtrip(tmp_path):
    env = dict(os.environ, TETHER_DB=str(tmp_path / "mem.db"),
               TETHER_DEVICE_ID="ci")
    env.pop("TETHER_SYNC_URL", None)
    env.pop("TETHER_SYNC_TOKEN", None)
    env["TETHER_SEMANTIC"] = "0"  # keyword-only: no model download in CI
    params = StdioServerParameters(
        command=sys.executable, args=["-m", "tether.server"], env=env)

    async def run():
        async with stdio_client(params) as (read, write):
            async with ClientSession(read, write) as session:
                await session.initialize()

                tools = {t.name for t in (await session.list_tools()).tools}
                assert EXPECTED_TOOLS <= tools

                created = _ok(await session.call_tool(
                    "remember",
                    {"type": "user", "title": "Prefers TDD",
                     "body": "Tests first, evidence before done.",
                     "tags": "blog-journal,proj:tether"}))
                assert created["action"] == "created"

                recall_result = _ok(await session.call_tool(
                    "recall", {"query": "tests"}))
                hits = recall_result["results"]
                assert any(h["title"] == "Prefers TDD" for h in hits)

                # #50: exact tag filter, standalone (no query)
                tag_result = _ok(await session.call_tool(
                    "recall", {"tags": "blog-journal,proj:tether"}))
                tag_hits = tag_result["results"]
                assert any(h["title"] == "Prefers TDD" for h in tag_hits)

                # a superstring tag must not match ("proj:tether" != "proj:tether2")
                no_match = _ok(await session.call_tool(
                    "recall", {"tags": "proj:tether2"}))
                assert no_match["results"] == []

                # boot index resource reflects the write
                res = await session.read_resource("tether://memory-index")
                text = "".join(getattr(c, "text", "") for c in res.contents)
                assert "Prefers TDD" in text

    asyncio.run(run())


def test_server_wires_semantic_recall(monkeypatch, tmp_path):
    pytest.importorskip("numpy")
    from tether import server

    class Fake:
        name = "fake-3d"
        dims = 3
        _AXES = [("car", "automobile", "drive"),
                 ("pizza", "food"), ("python", "test")]

        def embed(self, text):
            import math
            t = text.lower()
            v = [float(sum(w in t for w in ax)) for ax in self._AXES]
            n = math.sqrt(sum(x * x for x in v))
            return [x / n for x in v] if n else v

    monkeypatch.setenv("TETHER_DB", str(tmp_path / "m.db"))
    monkeypatch.delenv("TETHER_SEMANTIC", raising=False)
    monkeypatch.delenv("TETHER_SYNC_URL", raising=False)
    monkeypatch.delenv("TETHER_SYNC_TOKEN", raising=False)
    monkeypatch.setattr("tether.embed.get_embedder", lambda *a, **k: Fake())

    server._store = None  # reset the lazy singleton
    try:
        store = server._get_store()
        store.remember("user", "Commute", "I love my car")
        hits = store.recall("automobile")     # synonym, keyword would miss
        assert hits and hits[0]["title"] == "Commute"
    finally:
        server._store = None


def test_server_consolidation_defaults_off(monkeypatch, tmp_path):
    from tether import server
    monkeypatch.setenv("TETHER_DB", str(tmp_path / "m.db"))
    monkeypatch.delenv("TETHER_CONSOLIDATE", raising=False)
    monkeypatch.setenv("TETHER_SEMANTIC", "0")  # keep it hermetic
    monkeypatch.delenv("TETHER_SYNC_URL", raising=False)
    monkeypatch.delenv("TETHER_SYNC_TOKEN", raising=False)

    server._store = None
    try:
        store = server._get_store()
        assert store._consolidate is False
        assert store._decay_half_life_days is None
        assert store._author  # falls back to device id, never empty
    finally:
        server._store = None


def test_status_reports_the_project_from_claude_project_dir(monkeypatch, tmp_path):
    """#92: the server picks the project up from the env Claude Code sets."""
    import json

    from tether import server
    monkeypatch.setenv("TETHER_DB", str(tmp_path / "m.db"))
    monkeypatch.setenv("TETHER_SEMANTIC", "0")
    monkeypatch.delenv("TETHER_SYNC_URL", raising=False)
    monkeypatch.delenv("TETHER_SYNC_TOKEN", raising=False)
    monkeypatch.delenv("TETHER_PROJECT", raising=False)
    monkeypatch.setenv("CLAUDE_PROJECT_DIR", str(tmp_path / "myrepo"))
    server._store = None
    try:
        store = server._get_store()
        assert store._project == "myrepo"
        assert json.loads(server.status())["project"] == "myrepo"
        store.remember("project", "Runner", "pytest")
        assert server.memory_index().startswith("# This project (myrepo)")
    finally:
        server._store = None


def test_get_store_builds_one_store_under_parallel_first_calls(monkeypatch, tmp_path):
    """#83: tool calls run on worker threads, so two first calls raced the
    lazy init and could each build a store (two connections, two migrates).
    The init is now guarded: however many threads arrive first, one Store."""
    import threading

    from tether import server
    monkeypatch.setenv("TETHER_DB", str(tmp_path / "m.db"))
    monkeypatch.setenv("TETHER_SEMANTIC", "0")
    monkeypatch.delenv("TETHER_SYNC_URL", raising=False)
    monkeypatch.delenv("TETHER_SYNC_TOKEN", raising=False)

    server._store = None
    seen = []
    gate = threading.Barrier(4)

    def first_call():
        gate.wait()                       # all four arrive together
        seen.append(id(server._get_store()))

    try:
        threads = [threading.Thread(target=first_call) for _ in range(4)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        assert len(set(seen)) == 1, "parallel first calls built more than one store"
    finally:
        server._store = None


@pytest.mark.skipif(os.environ.get("TETHER_TEST_REAL_MODEL") != "1",
                    reason="set TETHER_TEST_REAL_MODEL=1 to run the real model over stdio")
def test_mcp_roundtrip_with_real_semantic(tmp_path):
    """Opt-in: exercise the REAL Model2Vec embedder through the full MCP stdio
    transport (the seam the hermetic tests skip). Off by default so CI stays
    fast and offline."""
    pytest.importorskip("model2vec")
    pytest.importorskip("numpy")
    env = dict(os.environ, TETHER_DB=str(tmp_path / "mem.db"),
               TETHER_DEVICE_ID="ci", TETHER_SEMANTIC="1")
    env.pop("TETHER_SYNC_URL", None)
    env.pop("TETHER_SYNC_TOKEN", None)
    params = StdioServerParameters(
        command=sys.executable, args=["-m", "tether.server"], env=env)

    async def run():
        async with stdio_client(params) as (read, write):
            async with ClientSession(read, write) as session:
                await session.initialize()
                await session.call_tool(
                    "remember",
                    {"type": "user", "title": "Commute",
                     "body": "I love my car and driving to work"})
                recall_result = json.loads(_text(await session.call_tool(
                    "recall", {"query": "automobile"})))  # synonym keyword misses
                hits = recall_result.get("results", [])
                assert any(h["title"] == "Commute" for h in hits)

    asyncio.run(run())


def test_server_recall_budget_session(monkeypatch, tmp_path):
    pytest.importorskip("numpy")
    from tether import server

    class Fake:
        name = "fake-3d"
        dims = 3
        _AXES = [("car", "automobile", "drive"), ("pizza", "food"), ("python", "test")]

        def embed(self, text):
            import math
            t = text.lower()
            v = [float(sum(w in t for w in ax)) for ax in self._AXES]
            n = math.sqrt(sum(x * x for x in v))
            return [x / n for x in v] if n else v

    monkeypatch.setenv("TETHER_DB", str(tmp_path / "m.db"))
    monkeypatch.delenv("TETHER_ASSOC", raising=False)
    monkeypatch.delenv("TETHER_SEMANTIC", raising=False)
    monkeypatch.delenv("TETHER_SYNC_URL", raising=False)
    monkeypatch.delenv("TETHER_SYNC_TOKEN", raising=False)
    monkeypatch.setattr("tether.embed.get_embedder", lambda *a, **k: Fake())
    server._store = None
    try:
        s = server._get_store()
        assert s._graph.enabled is True
        a = s.remember("user", "Auth", "we switched to JWT tokens")["id"]
        b = s.remember("project", "Why", "rationale")["id"]
        s.link(a, b)
        hits = s.recall("JWT tokens", budget=8, session="sess-1")
        assert any(h["id"] == b for h in hits)     # reached via the explicit edge
    finally:
        server._store = None


def test_mcp_forget_is_soft_delete(tmp_path):
    env = dict(os.environ, TETHER_DB=str(tmp_path / "mem.db"),
               TETHER_DEVICE_ID="ci")
    env.pop("TETHER_SYNC_URL", None)
    env.pop("TETHER_SYNC_TOKEN", None)
    env["TETHER_SEMANTIC"] = "0"
    params = StdioServerParameters(
        command=sys.executable, args=["-m", "tether.server"], env=env)

    async def run():
        async with stdio_client(params) as (read, write):
            async with ClientSession(read, write) as session:
                await session.initialize()
                created = _ok(await session.call_tool(
                    "remember", {"type": "user", "title": "A", "body": "b"}))
                mid = created["id"]

                forgotten = _ok(await session.call_tool(
                    "forget", {"id": mid}))
                assert forgotten == {"forgotten": mid, "existed": True}

                recall_result = _ok(await session.call_tool(
                    "recall", {"query": "A"}))
                assert recall_result["results"] == []

                res = await session.read_resource("tether://status")
                status = json.loads(
                    "".join(getattr(c, "text", "") for c in res.contents))
                # soft-deleted, not gone: memory_count excludes it (valid_to set)
                assert status["memory_count"] == 0

    asyncio.run(run())


def test_server_wires_forget_config(monkeypatch, tmp_path):
    from tether import server
    monkeypatch.setenv("TETHER_DB", str(tmp_path / "m.db"))
    monkeypatch.setenv("TETHER_SEMANTIC", "0")     # no embedder needed
    monkeypatch.setenv("TETHER_FORGET", "1")
    monkeypatch.setenv("TETHER_BOOT_INDEX_CAP", "7")
    server._store = None
    try:
        s = server._get_store()
        assert s._forget is True
        assert s._boot_index_cap == 7
    finally:
        server._store = None


def test_server_wires_relevance_floor(monkeypatch, tmp_path):
    from tether import server
    monkeypatch.setenv("TETHER_DB", str(tmp_path / "m.db"))
    monkeypatch.setenv("TETHER_SEMANTIC", "0")
    for value, expected in ((None, 0.4), ("0", 0.0), ("0.6", 0.6)):
        if value is None:
            monkeypatch.delenv("TETHER_RELEVANCE_FLOOR", raising=False)
        else:
            monkeypatch.setenv("TETHER_RELEVANCE_FLOOR", value)
        server._store = None
        try:
            assert server._get_store()._relevance_floor == expected
        finally:
            server._store = None


def test_server_wires_assoc_max(monkeypatch, tmp_path):
    from tether import server
    monkeypatch.setenv("TETHER_DB", str(tmp_path / "m.db"))
    monkeypatch.setenv("TETHER_SEMANTIC", "0")
    for value, expected in ((None, 3), ("0", 0), ("off", None)):
        if value is None:
            monkeypatch.delenv("TETHER_ASSOC_MAX", raising=False)
        else:
            monkeypatch.setenv("TETHER_ASSOC_MAX", value)
        server._store = None
        try:
            assert server._get_store()._assoc_max == expected
        finally:
            server._store = None


def test_mcp_status_resource(tmp_path):
    env = dict(os.environ, TETHER_DB=str(tmp_path / "mem.db"),
               TETHER_DEVICE_ID="ci")
    env.pop("TETHER_SYNC_URL", None)
    env.pop("TETHER_SYNC_TOKEN", None)
    env["TETHER_SEMANTIC"] = "0"  # keyword-only: no model download in CI
    params = StdioServerParameters(
        command=sys.executable, args=["-m", "tether.server"], env=env)

    async def run():
        async with stdio_client(params) as (read, write):
            async with ClientSession(read, write) as session:
                await session.initialize()
                await session.call_tool(
                    "remember", {"type": "user", "title": "A", "body": "b"})

                res = await session.read_resource("tether://status")
                text = "".join(getattr(c, "text", "") for c in res.contents)
                data = json.loads(text)
                assert data["semantic_enabled"] is False
                assert data["embedding_model"] is None
                assert data["sync_mode"] == "local"
                assert data["memory_count"] == 1
                assert data["edge_count"] == 0
                assert "db_path" not in data  # #106: agent has no use for it

    asyncio.run(run())


def test_status_resource_reports_semantic_and_sync_config(monkeypatch, tmp_path):
    pytest.importorskip("numpy")
    from tether import server

    class Fake:
        name = "fake-3d"
        dims = 3

        def embed(self, text):
            return [1.0, 0.0, 0.0]

    monkeypatch.setenv("TETHER_DB", str(tmp_path / "m.db"))
    monkeypatch.delenv("TETHER_SEMANTIC", raising=False)
    monkeypatch.delenv("TETHER_SYNC_URL", raising=False)
    monkeypatch.delenv("TETHER_SYNC_TOKEN", raising=False)
    monkeypatch.setattr("tether.embed.get_embedder", lambda *a, **k: Fake())

    server._store = None
    server._sync_mode = None
    try:
        data = json.loads(server.status())
        assert data["semantic_enabled"] is True
        assert data["embedding_model"] == "fake-3d"
        assert data["sync_mode"] == "local"
        assert data["memory_count"] == 0
        assert "db_path" not in data  # #106: agent has no use for it
    finally:
        server._store = None
        server._sync_mode = None


def test_status_resource_reports_degraded_sync(monkeypatch, tmp_path):
    from tether import server, sync

    def boom(*a, **k):
        raise RuntimeError("cannot reach turso")
    monkeypatch.setattr(sync, "_open_replica", boom)

    monkeypatch.setenv("TETHER_DB", str(tmp_path / "m.db"))
    monkeypatch.setenv("TETHER_SEMANTIC", "0")
    monkeypatch.setenv("TETHER_SYNC_URL", "libsql://x.turso.io")
    monkeypatch.setenv("TETHER_SYNC_TOKEN", "tok")

    server._store = None
    server._sync_mode = None
    try:
        data = json.loads(server.status())
        assert data["sync_mode"] == "degraded"
    finally:
        server._store = None
        server._sync_mode = None


def _surface(tmp_path, **extra_env):
    """Tool names + resource URIs an agent is actually offered, over real stdio."""
    env = dict(os.environ, TETHER_DB=str(tmp_path / "mem.db"),
               TETHER_DEVICE_ID="ci", TETHER_SEMANTIC="0", **extra_env)
    env.pop("TETHER_SYNC_URL", None)
    env.pop("TETHER_SYNC_TOKEN", None)
    params = StdioServerParameters(
        command=sys.executable, args=["-m", "tether.server"], env=env)

    async def run():
        async with stdio_client(params) as (read, write):
            async with ClientSession(read, write) as session:
                await session.initialize()
                tools = {t.name for t in (await session.list_tools()).tools}
                resources = {str(r.uri)
                             for r in (await session.list_resources()).resources}
                return tools, resources

    return asyncio.run(run())


def test_crystallization_surface_hidden_by_default(tmp_path):
    """#65: with TETHER_CRYSTALLIZE off (the default), the agent must be offered
    exactly the four memory verbs - not a fifth tool it can only misuse and a
    resource that can only return an empty list."""
    tools, resources = _surface(tmp_path)

    assert tools == EXPECTED_TOOLS, f"expected only the four verbs, got {tools}"
    assert "dismiss_cluster" not in tools
    assert not any("crystallization" in u for u in resources), resources


def test_crystallization_surface_appears_when_enabled(tmp_path):
    """...and the same surface DOES appear once the feature is on, so the gate
    hides the tool rather than removing it."""
    tools, resources = _surface(tmp_path, TETHER_CRYSTALLIZE="1")

    assert "dismiss_cluster" in tools
    assert EXPECTED_TOOLS <= tools
    assert any("crystallization" in u for u in resources), resources


def test_dismiss_cluster_refuses_when_crystallization_off(tmp_path):
    """Defense in depth: hiding the tool stops an agent being *offered* it, but
    the store must also refuse the write. crystallize_dismissed rows are
    persistent and nothing else consumes them, so a stray dismissal against a
    non-crystallizing store would silently suppress a candidate later, whenever
    the feature does get enabled."""
    import sqlite3

    from tether.store import Store

    conn = sqlite3.connect(":memory:")
    s = Store(conn, "d", lambda *a, **k: None, assoc=True)   # crystallize off
    s.migrate()
    with pytest.raises(ValueError, match="crystallization is not enabled"):
        s.dismiss_cluster(1, 2)
    n = conn.execute("SELECT COUNT(*) FROM crystallize_dismissed").fetchone()[0]
    assert n == 0, "a refused dismissal must not leave a row behind"


def test_mcp_crystallization_resource(tmp_path):
    """Test that the tether://crystallization resource is wired and returns valid JSON."""
    env = dict(os.environ, TETHER_DB=str(tmp_path / "mem.db"),
               TETHER_DEVICE_ID="ci", TETHER_CRYSTALLIZE="1")
    env.pop("TETHER_SYNC_URL", None)
    env.pop("TETHER_SYNC_TOKEN", None)
    env["TETHER_SEMANTIC"] = "0"  # keyword-only: no model download in CI
    params = StdioServerParameters(
        command=sys.executable, args=["-m", "tether.server"], env=env)

    async def run():
        async with stdio_client(params) as (read, write):
            async with ClientSession(read, write) as session:
                await session.initialize()

                # read the crystallization resource
                res = await session.read_resource("tether://crystallization")
                text = "".join(getattr(c, "text", "") for c in res.contents)
                # parse as JSON and assert it has the expected shape
                data = json.loads(text)
                assert isinstance(data, dict)
                assert "candidates" in data
                assert isinstance(data["candidates"], list)

    asyncio.run(run())


def test_mcp_recall_excerpts_then_fetches_whole(tmp_path):
    """#30 end-to-end over stdio: a search returns a marked excerpt, and
    recall(id=N) - an overload rather than a fifth verb - returns that memory
    whole. This is the contract an agent actually sees."""
    long_body = ("preamble. " + "filler. " * 300
                 + " the DISTINCTIVE detail sits here. " + "tail. " * 300)
    env = dict(os.environ, TETHER_DB=str(tmp_path / "mem.db"),
               TETHER_DEVICE_ID="ci", TETHER_SEMANTIC="0")
    env.pop("TETHER_SYNC_URL", None)
    env.pop("TETHER_SYNC_TOKEN", None)
    params = StdioServerParameters(
        command=sys.executable, args=["-m", "tether.server"], env=env)

    async def run():
        async with stdio_client(params) as (read, write):
            async with ClientSession(read, write) as session:
                await session.initialize()
                await session.call_tool("remember", {
                    "type": "project", "title": "Big", "body": long_body})

                found = json.loads(_text(await session.call_tool(
                    "recall", {"query": "distinctive"})))["results"]
                assert found, "excerpted recall lost the hit entirely"
                hit = found[0]
                assert hit["truncated"] is True
                assert hit["body_chars"] == len(long_body)
                assert len(hit["body"]) < len(long_body) / 5
                assert "DISTINCTIVE" in hit["body"]

                whole = json.loads(_text(await session.call_tool(
                    "recall", {"id": hit["id"]})))["results"]
                assert whole[0]["body"] == long_body
                assert "truncated" not in whole[0]

    asyncio.run(run())


def _hermetic_env(monkeypatch, tmp_path):
    monkeypatch.setenv("TETHER_DB", str(tmp_path / "m.db"))
    monkeypatch.delenv("TETHER_SYNC_URL", raising=False)
    monkeypatch.delenv("TETHER_SYNC_TOKEN", raising=False)
    monkeypatch.delenv("TETHER_PROJECT", raising=False)
    monkeypatch.delenv("CLAUDE_PROJECT_DIR", raising=False)


def test_memory_index_footer_says_semantic_off_when_no_embedder(monkeypatch, tmp_path):
    """Degrade-never hides a missing [semantic] extra perfectly: every recall
    silently runs keyword-only and nothing an agent reads says so. The boot
    index is the one resource auto-loaded each session, so it carries a
    one-line footer stating what is actually active - derived from whether an
    embedder object loaded, not from config."""
    from tether import server

    _hermetic_env(monkeypatch, tmp_path)
    monkeypatch.delenv("TETHER_SEMANTIC", raising=False)
    monkeypatch.setattr("tether.embed.get_embedder", lambda *a, **k: None)  # extra missing
    server._store = None
    try:
        index = server.memory_index()
        footer = index.splitlines()[-1]
        assert footer.startswith("# tether: semantic off")
        assert "tether-memory[semantic]" in footer     # says how to fix it
        assert "sync local" in footer
        assert index.splitlines()[0] == "(no memories yet)"  # footer, not header
    finally:
        server._store = None


def test_memory_index_footer_distinguishes_config_off_from_extra_missing(monkeypatch, tmp_path):
    from tether import server

    _hermetic_env(monkeypatch, tmp_path)
    monkeypatch.setenv("TETHER_SEMANTIC", "0")
    server._store = None
    try:
        footer = server.memory_index().splitlines()[-1]
        assert footer.startswith("# tether: semantic off (TETHER_SEMANTIC=0)")
    finally:
        server._store = None


def test_memory_index_footer_names_the_loaded_model(monkeypatch, tmp_path):
    from tether import server

    class Fake:
        name = "fake/model-1"
        dims = 4

        def embed(self, texts):
            import numpy as np
            return np.zeros((len(texts), self.dims), dtype=np.float32)

    _hermetic_env(monkeypatch, tmp_path)
    monkeypatch.delenv("TETHER_SEMANTIC", raising=False)
    monkeypatch.setattr("tether.embed.get_embedder", lambda *a, **k: Fake())
    server._store = None
    try:
        server.remember("project", "t", "b")
        lines = server.memory_index().splitlines()
        assert lines[0] == "[project] #1 t"
        assert lines[-1] == "# tether: semantic on (fake/model-1) | sync local"
    finally:
        server._store = None


def test_remember_masks_raw_exception_text(monkeypatch, tmp_path):
    """#106: an incidental exception (sqlite/libsql internals, OS errors, ...)
    must never reach the agent verbatim - it can carry absolute file paths
    and SQL fragments. The tool should mask it with a generic message and log
    the real one to stderr instead."""
    from tether import server

    _hermetic_env(monkeypatch, tmp_path)
    monkeypatch.setenv("TETHER_SEMANTIC", "0")
    server._store = None

    def boom(self, *a, **k):
        raise sqlite3.OperationalError(
            "unable to open database file /home/someuser/secret/memory.db")

    from tether.store import Store
    monkeypatch.setattr(Store, "remember", boom)
    try:
        result = server.remember("user", "t", "b")
        assert "error" in result
        assert "/home/someuser" not in result["error"]
        assert "database file" not in result["error"]
        assert "OperationalError" in result["error"]
    finally:
        server._store = None


def test_remember_passes_through_deliberate_valueerror(monkeypatch, tmp_path):
    """#106: Store raises ValueError specifically for agent-facing messages
    (bad type, bad id, disabled feature, ...) - those must come through
    unmasked, verbatim."""
    from tether import server

    _hermetic_env(monkeypatch, tmp_path)
    monkeypatch.setenv("TETHER_SEMANTIC", "0")
    server._store = None
    try:
        result = server.remember("bogus", "t", "b")
        assert "error" in result
        assert "type must be one of" in result["error"]
        assert "bogus" in result["error"]
    finally:
        server._store = None


def test_status_resource_has_no_db_path_key(monkeypatch, tmp_path):
    """#106: the agent has no legitimate use for the absolute DB path."""
    from tether import server

    _hermetic_env(monkeypatch, tmp_path)
    monkeypatch.setenv("TETHER_SEMANTIC", "0")
    server._store = None
    try:
        data = json.loads(server.status())
        assert "db_path" not in data
    finally:
        server._store = None


def test_status_and_index_stay_correct_under_concurrent_calls(tmp_path, monkeypatch):
    # status() used to query the shared connection outside the store lock:
    # it errored itself and made concurrent index reads come back wrong.
    import threading

    from tether import server

    for var in ("TETHER_SYNC_URL", "TETHER_SYNC_TOKEN", "TETHER_PROJECT",
                "CLAUDE_PROJECT_DIR"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("TETHER_DB", str(tmp_path / "m.db"))
    monkeypatch.setenv("TETHER_SEMANTIC", "0")
    server._store = None
    try:
        st = server._get_store()
        for i in range(20):
            st.remember("user", f"T{i}", "body")
        wrong, stop = [], threading.Event()

        def read_status():
            while not stop.is_set():
                r = server.status()
                if '"memory_count": 20' not in r:
                    wrong.append(r)

        readers = [threading.Thread(target=read_status) for _ in range(2)]
        for t in readers:
            t.start()
        try:
            for i in range(300):
                st.remember("user", f"T{i % 20}", f"body {i}")
                index = server.memory_index()
                if index.count("\n") < 20:
                    wrong.append(index)
        finally:
            stop.set()
            for t in readers:
                t.join()
        assert wrong == []
    finally:
        server._store = None


def test_err_passes_only_agent_errors_through():
    import json as _j

    from tether import server
    from tether.store import AgentError

    assert server._err(AgentError("no memory with id 7")) == {"error": "no memory with id 7"}
    for internal in (ValueError("unterminated string near /home/me/memory.db"),
                     _j.JSONDecodeError("Expecting value", "doc", 0),
                     UnicodeEncodeError("utf-8", "\ud83d", 0, 1, "surrogates not allowed")):
        msg = server._err(internal)["error"]
        assert msg.endswith("operation failed; see server log")
        assert "memory.db" not in msg and "Expecting" not in msg


def _call_tools(calls, **extra_env):
    """Results of `calls` ((tool, arguments) pairs) made in one stdio session."""
    env = dict(os.environ, TETHER_DEVICE_ID="ci", TETHER_SEMANTIC="0", **extra_env)
    env.pop("TETHER_SYNC_URL", None)
    env.pop("TETHER_SYNC_TOKEN", None)
    params = StdioServerParameters(
        command=sys.executable, args=["-m", "tether.server"], env=env)

    async def run():
        async with stdio_client(params) as (read, write):
            async with ClientSession(read, write) as session:
                await session.initialize()
                return [await session.call_tool(name, args) for name, args in calls]

    return asyncio.run(run())


@pytest.mark.parametrize("crystallize", [0, 1])
@pytest.mark.parametrize("assoc", [0, 1])
def test_crystallization_source_links_survive_restart(tmp_path, crystallize, assoc):
    """#184: a named cluster needs its source ids even after the server exits."""
    from tether.store import Store

    db = tmp_path / "mem.db"
    with closing(sqlite3.connect(db)) as conn:
        s = Store(conn, "ci", lambda *a, **k: None, assoc=True, crystallize=True)
        s.migrate()
        ids = [s.remember("project", f"note {i}", "body")["id"] for i in range(3)]
        s.link(ids[0], ids[1])
        s.link(ids[1], ids[2])
        assert [c["member_ids"] for c in s.crystallization_candidates()] == [ids]

    result, = _call_tools([
        ("remember", {"type": "reference", "title": "principle", "body": "summary",
                      "crystallizes": ids}),
    ], TETHER_DB=str(db), TETHER_CRYSTALLIZE=str(crystallize), TETHER_ASSOC=str(assoc))

    # Re-enable both features to see whether the cluster really was named.
    with closing(sqlite3.connect(db)) as conn:
        s = Store(conn, "ci", lambda *a, **k: None, assoc=True, crystallize=True)
        s.migrate()
        rows = conn.execute("SELECT id FROM memories WHERE title='principle'").fetchall()
        if crystallize and not assoc:
            assert "TETHER_ASSOC" in _failed(result)
            assert rows == []
            expected = []
        else:
            saved = _ok(result)
            assert saved["action"] == "created"
            assert rows == [(saved["id"],)]
            expected = [(saved["id"], i) for i in ids] if crystallize else []
        edges = conn.execute(
            "SELECT src, dst FROM edges WHERE kind='crystallized' ORDER BY dst").fetchall()
        assert edges == expected
        members = [c["member_ids"] for c in s.crystallization_candidates()]
        assert members == ([] if expected else [ids])


def test_rejected_calls_set_the_mcp_error_flag(tmp_path):
    """#171: a refused call returned {"error": ...} with `isError: false`, so a
    client relying on protocol status took a failed save for a successful one.
    The actionable message must still arrive verbatim, as JSON."""
    bad_type, bad_query, bad_link, after = _call_tools([
        ("remember", {"type": "incorrect", "title": "t", "body": "b"}),
        ("recall", {"query": "t", "type": "incorrect"}),
        ("link", {"id_a": 98, "id_b": 99}),
        ("recall", {"query": "t"}),
    ], TETHER_DB=str(tmp_path / "mem.db"))

    for result in (bad_type, bad_query):
        message = _failed(result)
        assert message.startswith("type must be one of")
        assert "'incorrect'" in message
    assert _failed(bad_link) == "no memory with id 98"
    assert _ok(after)["results"] == []      # the refused save stored nothing


def test_internal_failures_set_the_flag_without_leaking(tmp_path):
    """#171 + #106: an unusable database fails every verb, `recall` included -
    never an empty result - and says nothing about paths or SQL."""
    db = tmp_path / "private-dir"
    db.mkdir()                              # a directory can't be opened as a DB
    results = _call_tools([
        ("remember", {"type": "user", "title": "t", "body": "b"}),
        ("recall", {"query": "t"}),
        ("recall", {"id": 1}),
        ("link", {"id_a": 1, "id_b": 2}),
        ("forget", {"id": 1}),
        ("dismiss_cluster", {"id_a": 1, "id_b": 2}),
    ], TETHER_DB=str(db), TETHER_CRYSTALLIZE="1")

    for result in results:
        assert _failed(result) == "OperationalError: operation failed; see server log"


def test_negative_answers_are_not_errors(tmp_path):
    """#171: finding nothing is a successful answer, and so is a memory whose
    own text talks about errors."""
    no_hits, no_id, not_there, saved, found = _call_tools([
        ("recall", {"query": "nothing"}),
        ("recall", {"id": 99}),
        ("forget", {"id": 99}),
        ("remember", {"type": "user", "title": "error", "body": '{"error": "x"}'}),
        ("recall", {"query": "error"}),
    ], TETHER_DB=str(tmp_path / "mem.db"))

    assert _ok(no_hits) == {"results": []}
    assert _ok(no_id) == {"results": []}
    assert _ok(not_there) == {"forgotten": 99, "existed": False}
    assert _ok(saved)["action"] == "created"
    assert [h["title"] for h in _ok(found)["results"]] == ["error"]
