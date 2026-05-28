"""Route scenesmith's OpenAI usage through ChatGPT-Pro OAuth.

When OPENAI_API_KEY is unset, scenesmith would 401. This bootstrap points
every OpenAI client (the openai-agents Runner *and* any directly-constructed
`openai.OpenAI` / `openai.AsyncOpenAI`, e.g. VLMService) at
chatgpt.com/backend-api/codex using OAuth tokens from
`python -m models.chatgpt login`.

Adaptations vs the standard api.openai.com Responses API, applied at the
httpx transport layer for both sync and async clients:

1.  Force `store=False` + `stream=True` (the chatgpt endpoint rejects
    store=True and only speaks SSE).
2.  Strip request fields the codex endpoint rejects (`service_tier`).
3.  Strip prior `reasoning` items from `input` — with store=False their
    `rs_*` ids aren't resolvable on the next turn (404).
4.  When the caller expects a non-streaming Response, buffer the SSE,
    collect `response.output_item.done` items, and stitch them into the
    `response.completed` payload so the SDK parses one JSON Response.

Import and call `bootstrap()` before constructing any OpenAI client.
"""
from __future__ import annotations

import json
import sys
import time

import httpx
import openai
from openai import AsyncOpenAI, OpenAI

sys.path.insert(0, "/workspace")
from models import chatgpt as cg  # noqa: E402

from agents import set_default_openai_client  # noqa: E402

OAUTH_BASE_URL = "https://chatgpt.com/backend-api/codex"

_bootstrapped = False


def _rewrite_request_body(raw: bytes) -> bytes | None:
    """Apply codex-endpoint adaptations to a /responses JSON body.
    Returns new bytes, or None if not rewritable."""
    try:
        body = json.loads(raw)
    except json.JSONDecodeError:
        return None
    if not isinstance(body, dict):
        return None
    body["stream"] = True
    body["store"] = False
    body.pop("service_tier", None)  # codex endpoint rejects this
    # codex endpoint 400s on empty/missing instructions; VLMService omits it.
    if not body.get("instructions"):
        body["instructions"] = "You are a helpful assistant."
    inp = body.get("input")
    if isinstance(inp, list):
        body["input"] = [
            it for it in inp
            if not (isinstance(it, dict) and it.get("type") == "reasoning")
        ]
    return json.dumps(body).encode()


def _aggregate_sse(body_bytes: bytes) -> dict | None:
    """Turn an SSE Responses stream into a single `response.completed`
    payload with `output` populated from `response.output_item.done`."""
    items: list[dict] = []
    completed: dict | None = None
    event: str | None = None
    data_buf: list[str] = []

    def flush() -> None:
        nonlocal event, completed
        if data_buf and event:
            try:
                payload = json.loads("\n".join(data_buf))
            except json.JSONDecodeError:
                payload = None
            if payload:
                if event == "response.output_item.done":
                    item = payload.get("item")
                    if item:
                        items.append(item)
                elif event == "response.completed":
                    completed = payload.get("response") or payload
        event = None
        data_buf.clear()

    for line in body_bytes.decode("utf-8", errors="replace").splitlines():
        if not line:
            flush()
            continue
        if line.startswith(":"):
            continue
        if line.startswith("event:"):
            event = line[6:].strip()
        elif line.startswith("data:"):
            data_buf.append(line[5:].lstrip())
    flush()

    if completed is not None:
        completed["output"] = items
    return completed


def _prepare(request: httpx.Request) -> tuple[httpx.Request, bool, bool]:
    """Returns (possibly-rewritten request, is_responses, wanted_stream)."""
    is_responses = request.method == "POST" and request.url.path.endswith("/responses")
    wanted_stream = False
    if is_responses and request.content:
        try:
            wanted_stream = bool(json.loads(request.content).get("stream", False))
        except json.JSONDecodeError:
            pass
        new_content = _rewrite_request_body(request.content)
        if new_content is not None:
            headers = dict(request.headers)
            headers["content-length"] = str(len(new_content))
            headers["accept"] = "text/event-stream"
            request = httpx.Request(
                request.method, request.url, headers=headers,
                content=new_content, extensions=request.extensions,
            )
    return request, is_responses, wanted_stream


def _finalize(resp: httpx.Response, body_bytes: bytes) -> httpx.Response:
    if resp.status_code >= 400:
        return httpx.Response(resp.status_code, content=body_bytes, headers={"content-type": "application/json"})
    completed = _aggregate_sse(body_bytes)
    if completed is None:
        return httpx.Response(
            502,
            content=json.dumps({"error": {"message": "OAuth transport: no response.completed in SSE",
                                          "raw": body_bytes.decode("utf-8", "replace")[:2000]}}).encode(),
            headers={"content-type": "application/json"},
        )
    return httpx.Response(200, content=json.dumps(completed).encode(),
                          headers={"content-type": "application/json"})


class _OAuthAsyncTransport(httpx.AsyncHTTPTransport):
    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        request, is_responses, wanted_stream = _prepare(request)
        resp = await super().handle_async_request(request)
        if not is_responses or wanted_stream:
            return resp
        body_bytes = await resp.aread()
        await resp.aclose()
        return _finalize(resp, body_bytes)


class _OAuthSyncTransport(httpx.HTTPTransport):
    def handle_request(self, request: httpx.Request) -> httpx.Response:
        request, is_responses, wanted_stream = _prepare(request)
        resp = super().handle_request(request)
        if not is_responses or wanted_stream:
            return resp
        body_bytes = resp.read()
        resp.close()
        return _finalize(resp, body_bytes)


def _tokens() -> cg._Tokens:
    t = cg._resolve_tokens()
    if t.refresh_token and (time.time() - t.last_refresh) > cg._REFRESH_BEFORE_S:
        t = cg._refresh(t)
    return t


def _headers(t: cg._Tokens) -> dict:
    return {
        "Originator": "scenesmith",
        "OpenAI-Beta": "responses=v1",
        "chatgpt-account-id": t.account_id or "",
    }


def make_async_client() -> AsyncOpenAI:
    t = _tokens()
    return AsyncOpenAI(
        api_key=t.access_token, base_url=OAUTH_BASE_URL, default_headers=_headers(t),
        http_client=httpx.AsyncClient(transport=_OAuthAsyncTransport(), timeout=httpx.Timeout(600.0)),
        max_retries=2,
    )


def make_sync_client() -> OpenAI:
    t = _tokens()
    return OpenAI(
        api_key=t.access_token, base_url=OAUTH_BASE_URL, default_headers=_headers(t),
        http_client=httpx.Client(transport=_OAuthSyncTransport(), timeout=httpx.Timeout(600.0)),
        max_retries=2,
    )


def bootstrap() -> AsyncOpenAI:
    """Install OAuth routing for openai-agents and direct OpenAI clients. Idempotent."""
    global _bootstrapped
    import os

    client = make_async_client()
    set_default_openai_client(client, use_for_tracing=False)
    os.environ.setdefault("OPENAI_API_KEY", "oauth-bootstrap-placeholder")
    os.environ["OPENAI_AGENTS_DISABLE_TRACING"] = "1"

    # Route directly-constructed clients (VLMService etc.) through OAuth too.
    # Only override when the caller didn't pass an explicit real api_key/base_url.
    if not _bootstrapped:
        _orig_sync_init = OpenAI.__init__
        _orig_async_init = AsyncOpenAI.__init__

        def _sync_init(self, *args, **kwargs):
            if not kwargs.get("base_url") and kwargs.get("api_key") in (None, "oauth-bootstrap-placeholder"):
                t = _tokens()
                kwargs.setdefault("api_key", t.access_token)
                kwargs["base_url"] = OAUTH_BASE_URL
                kwargs["default_headers"] = {**_headers(t), **(kwargs.get("default_headers") or {})}
                kwargs.setdefault("http_client",
                                  httpx.Client(transport=_OAuthSyncTransport(), timeout=httpx.Timeout(600.0)))
            _orig_sync_init(self, *args, **kwargs)

        def _async_init(self, *args, **kwargs):
            if not kwargs.get("base_url") and kwargs.get("api_key") in (None, "oauth-bootstrap-placeholder"):
                t = _tokens()
                kwargs.setdefault("api_key", t.access_token)
                kwargs["base_url"] = OAUTH_BASE_URL
                kwargs["default_headers"] = {**_headers(t), **(kwargs.get("default_headers") or {})}
                kwargs.setdefault("http_client",
                                  httpx.AsyncClient(transport=_OAuthAsyncTransport(), timeout=httpx.Timeout(600.0)))
            _orig_async_init(self, *args, **kwargs)

        OpenAI.__init__ = _sync_init
        AsyncOpenAI.__init__ = _async_init

    _bootstrapped = True
    return client


if __name__ == "__main__":
    import asyncio
    bootstrap()
    # async path (agents Runner)
    c = make_async_client()
    async def _a():
        r = await c.responses.create(model="gpt-5.2", instructions="Be terse.",
                                     input=[{"role": "user", "content": "Reply exactly: async ok"}], stream=False)
        print(r.output_text)
    asyncio.run(_a())
    # sync path (VLMService) — constructed with no args, should auto-route
    s = OpenAI()
    r = s.responses.create(model="gpt-5.2", input=[{"role": "user", "content": "Reply exactly: sync ok"}],
                           reasoning={"effort": "low"}, text={"verbosity": "low"})
    print(r.output_text)
