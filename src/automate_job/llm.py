"""LLM client with validated structured output.

One client covers Ollama, vLLM and hosted providers, because they all expose the OpenAI
`/chat/completions` shape. Every reply is validated against a Pydantic schema; an invalid reply
is sent back to the model together with the validation error, once, before giving up.
"""

from __future__ import annotations

import json
import re
import time
from typing import Protocol, TypeVar

import httpx
from pydantic import BaseModel, ValidationError

from .config import Settings
from .observability import Tracer, TraceRecord

T = TypeVar("T", bound=BaseModel)


class LLMError(RuntimeError):
    pass


class LLMClient(Protocol):
    model: str

    def complete_json(self, *, system: str, user: str, schema: type[T], step: str) -> T: ...


_THINK = re.compile(r"<think>.*?(?:</think>|$)", re.DOTALL)


def json_shape(schema: type[BaseModel]) -> str:
    """A filled-in example of the expected JSON, plus one line per described field.

    Small models given a raw JSON Schema (with $defs and $ref) sometimes return the schema
    itself instead of data. An example of the shape is far easier to follow.
    """
    root = schema.model_json_schema()
    defs = root.get("$defs", {})
    notes: list[str] = []

    def build(node: dict, name: str = "") -> object:
        if "$ref" in node:
            node = defs[node["$ref"].split("/")[-1]]
        if "anyOf" in node:
            options = [o for o in node["anyOf"] if o.get("type") != "null"]
            node = options[0] if options else {"type": "string"}
        if name and node.get("description"):
            notes.append(f"- {name}: {node['description']}")
        if "enum" in node:
            return " | ".join(str(v) for v in node["enum"])
        kind = node.get("type")
        if kind == "object" or "properties" in node:
            return {key: build(value, key) for key, value in node.get("properties", {}).items()}
        if kind == "array":
            return [build(node.get("items", {}))]
        return {"integer": 0, "number": 0.0, "boolean": True}.get(kind, "...")

    example = json.dumps(build(root), ensure_ascii=False, indent=1)
    if notes:
        example += "\nFields:\n" + "\n".join(dict.fromkeys(notes))
    return example


def _wrap_single_item(schema: type[BaseModel], data: str) -> str:
    """Accept a bare item where a one-field wrapper with a list was asked for.

    Asked for {"assessments": [...]} about a single requirement, small models often return
    just the one assessment object. When the schema is exactly one list field and the reply
    is an object without that field, it is wrapped. Anything else is left to validation.
    """
    fields = schema.model_fields
    if len(fields) != 1:
        return data
    ((name, field),) = fields.items()
    if getattr(field.annotation, "__origin__", None) is not list:
        return data
    try:
        parsed = json.loads(data)
    except ValueError:
        return data
    if isinstance(parsed, list):
        return json.dumps({name: parsed})
    if isinstance(parsed, dict) and name not in parsed and parsed:
        return json.dumps({name: [parsed]})
    return data


def _check_not_schema(data: str) -> None:
    """Reject the common small-model failure of echoing the schema back."""
    try:
        parsed = json.loads(data)
    except ValueError:
        return  # validation will report it
    if isinstance(parsed, dict) and ("$defs" in parsed or {"properties", "type"} <= parsed.keys()):
        raise LLMError(
            "You returned a schema description instead of the data. Return the actual answer, "
            "filled in, following the example."
        )


def extract_json(content: str) -> str:
    """Pull the JSON object out of a reply that may be wrapped in prose, code fences or a
    reasoning block (`<think>...</think>`, emitted by some local models)."""
    content = _THINK.sub("", content)
    brace, bracket = content.find("{"), content.find("[")
    if bracket != -1 and (brace == -1 or bracket < brace):
        start, end = bracket, content.rfind("]")  # a bare list, wrapped later if allowed
    else:
        start, end = brace, content.rfind("}")
    if start == -1 or end <= start:
        raise LLMError("The model reply contains no JSON object.")
    return content[start : end + 1]


class OpenAICompatClient:
    def __init__(
        self,
        base_url: str,
        model: str,
        api_key: str = "",
        tracer: Tracer | None = None,
        price_in_per_mtok: float = 0.0,
        price_out_per_mtok: float = 0.0,
        timeout: float = 180.0,
        max_retries: int = 1,
        temperature: float = 0.0,
        top_p: float | None = None,
        presence_penalty: float | None = None,
        max_tokens: int | None = None,
        prompt_suffix: str = "",
        reasoning_effort: str | None = None,
        json_mode: str = "json_object",
        max_rate_limit_retries: int = 2,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self.model = model
        self.prompt_suffix = prompt_suffix
        # "json_object" asks the server for JSON mode; "none" relies on the prompt alone (the
        # reply is validated either way). Providers that reject the field get "none"
        # automatically, see _post.
        if json_mode not in {"json_object", "none"}:
            raise ValueError(f"json_mode must be 'json_object' or 'none', got {json_mode!r}")
        self.json_mode = json_mode
        self.max_rate_limit_retries = max_rate_limit_retries
        self._sleep = time.sleep
        # Sampling. Greedy decoding (temperature 0) is the most reproducible, but some small
        # models loop on it, so it is configurable (Qwen3 explicitly advises against it).
        self.sampling: dict = {"temperature": temperature}
        if top_p is not None:
            self.sampling["top_p"] = top_p
        if presence_penalty is not None:
            self.sampling["presence_penalty"] = presence_penalty
        if max_tokens is not None:
            self.sampling["max_tokens"] = max_tokens
        if reasoning_effort:
            self.sampling["reasoning_effort"] = reasoning_effort
        self.tracer = tracer or Tracer()
        self.price_in = price_in_per_mtok
        self.price_out = price_out_per_mtok
        self.max_retries = max_retries
        headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
        self._http = httpx.Client(
            base_url=base_url.rstrip("/"), headers=headers, timeout=timeout, transport=transport
        )

    def _post(self, messages: list[dict]) -> httpx.Response:
        """POST with two provider quirks handled: rate limits and an unsupported JSON mode."""
        rate_limited = 0
        while True:
            payload = {"model": self.model, "messages": messages, **self.sampling}
            if self.json_mode == "json_object":
                payload["response_format"] = {"type": "json_object"}
            response = self._http.post("/chat/completions", json=payload)

            if response.status_code in (429, 503) and rate_limited < self.max_rate_limit_retries:
                rate_limited += 1
                retry_after = response.headers.get("retry-after", "")
                wait = float(retry_after) if retry_after.isdigit() else 2.0 * rate_limited
                self._sleep(min(wait, 30.0))
                continue
            if (
                response.status_code == 400
                and self.json_mode == "json_object"
                and "response_format" in response.text.lower()
            ):
                self.json_mode = "none"  # remembered for the rest of the run
                continue
            return response

    def _chat(self, messages: list[dict], step: str) -> str:
        started = time.perf_counter()
        prompt_tokens = completion_tokens = 0
        ok = False
        try:
            response = self._post(messages)
            response.raise_for_status()
            body = response.json()
            usage = body.get("usage") or {}
            prompt_tokens = int(usage.get("prompt_tokens", 0))
            completion_tokens = int(usage.get("completion_tokens", 0))
            content = body["choices"][0]["message"]["content"]
            if not content:
                choice = body["choices"][0]
                message = choice.get("message") or {}
                # Ollama and others return reasoning in a separate field; its size tells a
                # long reasoning block apart from a reply that never started.
                reasoning = message.get("reasoning") or message.get("reasoning_content") or ""
                raise LLMError(
                    f"LLM call failed at step {step!r}: empty reply "
                    f"(finish_reason={choice.get('finish_reason')!r}, reasoning field: "
                    f"{len(reasoning)} chars, completion tokens: {completion_tokens}). "
                    "A long reasoning field means the model reasoned until the token limit: "
                    "turn reasoning off or raise the max tokens. Reasoning tail: "
                    f"{' '.join(reasoning.split())[-200:]!r}"
                )
            ok = True
            return content
        except httpx.HTTPStatusError as exc:
            # The server's own explanation (Ollama: out of memory, model not found, runner
            # crashed...) is in the body, not in the status line.
            detail = " ".join(exc.response.text.split())[:500]
            raise LLMError(
                f"LLM call failed at step {step!r}: HTTP {exc.response.status_code} from "
                f"{exc.request.url}. Server said: {detail or '(empty body)'}"
            ) from exc
        except (httpx.HTTPError, KeyError, IndexError, ValueError) as exc:
            raise LLMError(f"LLM call failed at step {step!r}: {exc!r}") from exc
        finally:
            cost = (prompt_tokens * self.price_in + completion_tokens * self.price_out) / 1e6
            self.tracer.record(
                TraceRecord(
                    kind="llm",
                    step=step,
                    model=self.model,
                    latency_ms=round((time.perf_counter() - started) * 1000, 2),
                    prompt_tokens=prompt_tokens,
                    completion_tokens=completion_tokens,
                    cost_usd=cost,
                    ok=ok,
                )
            )

    def complete_json(self, *, system: str, user: str, schema: type[T], step: str) -> T:
        shape = json_shape(schema)
        messages = [
            {
                "role": "system",
                "content": f"{system}\n\nReply with a single JSON object and nothing else. "
                "It must have exactly this shape, with your answer in place of the example "
                "values (a list may have any number of items; where options are separated by "
                f"' | ', pick exactly one):\n{shape}"
                + (f"\n{self.prompt_suffix}" if self.prompt_suffix else ""),
            },
            {"role": "user", "content": user},
        ]
        last_error: Exception | None = None
        for attempt in range(self.max_retries + 1):
            try:
                content = self._chat(messages, step)
            except LLMError as exc:
                # A failed generation (for example a repetition loop the server aborted) can
                # succeed on a second sample when temperature > 0. With greedy decoding the
                # retry would repeat the same output, so it is not attempted.
                if attempt == self.max_retries or self.sampling["temperature"] == 0:
                    raise
                last_error = exc
                continue
            try:
                data = extract_json(content)
                _check_not_schema(data)
                return schema.model_validate_json(_wrap_single_item(schema, data))
            except (ValidationError, LLMError) as exc:
                last_error = exc
                messages = messages + [
                    {"role": "assistant", "content": content},
                    {
                        "role": "user",
                        "content": f"That reply was rejected: {exc}\n"
                        "Reply again with corrected JSON only.",
                    },
                ]
        raise LLMError(f"Invalid structured output at step {step!r}: {last_error}")


def build_critic(settings: Settings, tracer: Tracer) -> LLMClient | None:
    """A separate reviewer model, or None to let the generator's model review its own work.

    Its sampling is configured separately from the generator's: a hosted reviewer usually
    wants different settings (Gemini 3, for example, should stay at temperature 1.0).
    """
    base_url = settings.critic_base_url or settings.llm_base_url
    if not settings.critic_model or not base_url:
        return None
    return OpenAICompatClient(
        base_url=base_url,
        model=settings.critic_model,
        api_key=settings.critic_api_key if settings.critic_base_url else settings.llm_api_key,
        tracer=tracer,
        price_in_per_mtok=settings.critic_price_in_per_mtok,
        price_out_per_mtok=settings.critic_price_out_per_mtok,
        temperature=settings.critic_temperature,
        max_tokens=settings.critic_max_tokens,
        reasoning_effort=settings.critic_reasoning_effort,
        json_mode=settings.critic_json_mode,
    )


def build_llm(settings: Settings, tracer: Tracer) -> LLMClient | None:
    if not settings.llm_base_url or not settings.llm_model:
        return None
    return OpenAICompatClient(
        base_url=settings.llm_base_url,
        model=settings.llm_model,
        api_key=settings.llm_api_key,
        tracer=tracer,
        price_in_per_mtok=settings.price_in_per_mtok,
        price_out_per_mtok=settings.price_out_per_mtok,
        temperature=settings.llm_temperature,
        top_p=settings.llm_top_p,
        presence_penalty=settings.llm_presence_penalty,
        max_tokens=settings.llm_max_tokens,
        prompt_suffix=settings.llm_prompt_suffix,
        json_mode=settings.llm_json_mode,
    )
