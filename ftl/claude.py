"""Thin wrapper over the Anthropic SDK used by the Claude baseline and the
Claude-backed data generator.

Conventions:
* zero-arg ``AsyncAnthropic()`` (reads ``ANTHROPIC_API_KEY`` or an
  ``ant auth login`` profile);
* adaptive thinking + ``output_config.effort`` (no ``budget_tokens``, no
  sampling parameters, no assistant prefill, no forced tool choice);
* JSON via ``output_config.format`` (JSON-schema structured output);
* server-side refusal fallback (``fallbacks="default"`` on the beta endpoint),
  and ``stop_reason`` is checked before content is read.

The client is injected so tests use :class:`FakeAnthropic` and never need a key.
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any

from ftl.settings import Effort

FALLBACK_BETA = "server-side-fallback-2026-07-01"


@dataclass
class ClaudeResult:
    data: dict[str, Any] | None
    raw_text: str
    stop_reason: str | None
    input_tokens: int
    output_tokens: int
    latency_s: float
    model: str


def make_client() -> Any:
    from anthropic import AsyncAnthropic

    return AsyncAnthropic()


async def structured_call(
    client: Any,
    *,
    model: str,
    effort: Effort,
    max_tokens: int,
    system: str,
    user: str,
    schema: dict[str, Any],
) -> ClaudeResult:
    start = time.perf_counter()
    response = await client.beta.messages.create(
        model=model,
        max_tokens=max_tokens,
        thinking={"type": "adaptive"},
        output_config={"effort": effort, "format": {"type": "json_schema", "schema": schema}},
        betas=[FALLBACK_BETA],
        fallbacks="default",
        system=system,
        messages=[{"role": "user", "content": user}],
    )
    latency = time.perf_counter() - start
    usage = response.usage
    base = {
        "stop_reason": response.stop_reason,
        "input_tokens": int(getattr(usage, "input_tokens", 0) or 0),
        "output_tokens": int(getattr(usage, "output_tokens", 0) or 0),
        "latency_s": latency,
        "model": str(getattr(response, "model", model)),
    }
    # A refusal (whole fallback chain declined) or truncation means there is no
    # trustworthy JSON - check before touching the content.
    if response.stop_reason in ("refusal", "max_tokens"):
        return ClaudeResult(data=None, raw_text="", **base)
    text = "".join(b.text for b in response.content if getattr(b, "type", None) == "text")
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        parsed = None
    return ClaudeResult(data=parsed if isinstance(parsed, dict) else None, raw_text=text, **base)


# --------------------------------------------------------------------------- fakes


class FakeAnthropic:
    """Offline stand-in for ``AsyncAnthropic`` exposing ``client.beta.messages.create``.

    ``responder(system, user) -> (text, stop_reason)`` decides the reply. Every
    call's kwargs are recorded in ``calls`` so tests can assert on the request
    shape (e.g. that no sampling parameters are sent).
    """

    def __init__(self, responder: Callable[[str, str], tuple[str, str]]) -> None:
        self.calls: list[dict[str, Any]] = []
        self._responder = responder
        self.beta = SimpleNamespace(messages=SimpleNamespace(create=self._create))

    async def _create(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        user = kwargs["messages"][-1]["content"]
        text, stop = self._responder(kwargs.get("system", ""), user)
        content = [] if stop == "refusal" else [SimpleNamespace(type="text", text=text)]
        return SimpleNamespace(
            model=kwargs["model"],
            stop_reason=stop,
            content=content,
            usage=SimpleNamespace(input_tokens=len((kwargs.get("system", "") + user).split()),
                                  output_tokens=len(text.split())),
        )
