"""Small synchronous vLLM client. A worker owns one stream at a time."""

from __future__ import annotations

import http.client
import json
import time
from dataclasses import dataclass
from functools import lru_cache
from urllib.parse import urlsplit


@dataclass
class Completion:
    ids: list[int]
    ttft_ms: float
    tpot_ms: float | None
    cached_tokens: int | None
    finish_reason: str


def _events(lines):
    """Process vLLM's single-line SSE data records including the end marker."""
    for line in lines:
        if not line.startswith(b"data:"):
            continue
        payload = line[5:].strip()
        if payload == b"[DONE]":
            return
        event = json.loads(payload)
        if "error" in event:
            raise RuntimeError(str(event["error"])[:300])
        yield event
    raise RuntimeError("stream ended before [DONE]")


def parse_stream(lines, start: float, prompt: list[int], budget: int,
                 fixed_length: bool, details_enabled: bool) -> Completion:
    ids, usage = [], {}
    first = last = finish = None
    for event in _events(lines):
        if event.get("usage"):
            usage = event["usage"]
        for choice in event.get("choices", []):
            echoed = choice.get("prompt_token_ids")
            if echoed is not None and echoed != prompt:
                raise ValueError("server changed the prompt token IDs")
            chunk = choice.get("token_ids")
            if chunk:
                last = time.perf_counter()
                if first is None:
                    first = last
                ids.extend(chunk)
            if choice.get("finish_reason"):
                finish = choice["finish_reason"]
    if not ids or finish not in ("stop", "length"):
        raise ValueError(f"missing token IDs or invalid finish_reason={finish!r}")
    if usage.get("prompt_tokens") != len(prompt) or usage.get("completion_tokens") != len(ids):
        raise ValueError("streamed IDs disagree with final usage")
    if len(ids) > budget or (fixed_length and len(ids) != budget):
        raise ValueError(f"expected {budget} output tokens, got {len(ids)}")
    # 0.12.0 omits the entire details object for zero hits even when enabled.
    details = usage.get("prompt_tokens_details") or {}
    cached = details.get("cached_tokens", 0 if details_enabled else None)
    if cached is not None and not 0 <= cached <= len(prompt):
        raise ValueError("invalid cached token count")
    tpot = (last - first) * 1000 / (len(ids) - 1) if len(ids) > 1 else None
    return Completion(ids, (first - start) * 1000, tpot, cached, finish)


class Client:
    def __init__(self, url: str, model: str | None = None, timeout: float = 120,
                 api_key: str | None = None, details_enabled: bool = False):
        self.url = url.rstrip("/")
        parts = urlsplit(self.url)
        if (parts.scheme not in ("http", "https") or not parts.hostname or parts.username
                or parts.password or parts.query or parts.fragment):
            raise ValueError("supply an http(s) service root without credentials or query")
        self.connection_cls = (http.client.HTTPSConnection if parts.scheme == "https"
                               else http.client.HTTPConnection)
        self._host = parts.netloc
        self._path = parts.path
        self.timeout = timeout
        self.details = details_enabled
        self._headers = {"Content-Type": "application/json"}
        if api_key:
            self._headers["Authorization"] = "Bearer " + api_key
        models = self._json("/v1/models")["data"]
        if not models:
            raise RuntimeError("no model served")
        selected = next((m for m in models if model is None or m["id"] == model), None)
        if not selected:
            raise ValueError(f"model {model!r} missing from /v1/models")
        self.model = selected["id"]
        self.max_context = selected.get("max_model_len")
        self.version = self._json("/version").get("version")

    def _request(self, conn, route: str, payload: dict | None):
        data = json.dumps(payload).encode() if payload is not None else None
        conn.request("POST" if data else "GET", self._path + route, data, self._headers)
        response = conn.getresponse()
        if response.status != 200:
            msg = response.read(400).decode("utf-8", "replace")
            raise RuntimeError(f"{route} HTTP {response.status} {msg}")
        return response

    def _json(self, route: str, payload: dict | None = None) -> dict:
        conn = self.connection_cls(self._host, timeout=self.timeout)
        try:
            return json.load(self._request(conn, route, payload))
        finally:
            conn.close()

    @lru_cache(maxsize=4096)
    def encode(self, text: str) -> list[int]:
        return self._json("/tokenize", {"model": self.model, "prompt": text,
                                        "add_special_tokens": False})["tokens"]

    def complete(self, prompt: list[int], budget: int, seed: int, salt: str,
                 fixed_length: bool = True) -> Completion:
        request = {
            "model": self.model, "prompt": prompt, "max_tokens": budget,
            "temperature": 0.8, "top_p": 0.95, "seed": seed, "cache_salt": salt,
            "ignore_eos": fixed_length, "stream": True, "return_token_ids": True,
            "add_special_tokens": False, "stream_options": {"include_usage": True},
        }
        conn = self.connection_cls(self._host, timeout=self.timeout)
        try:
            start = time.perf_counter()
            response = self._request(conn, "/v1/completions", request)
            return parse_stream(response, start, prompt, budget, fixed_length, self.details)
        finally:
            conn.close()
