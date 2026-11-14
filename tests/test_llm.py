import json

import httpx
import pytest
from pydantic import BaseModel

from automate_job.llm import LLMError, OpenAICompatClient, extract_json
from automate_job.observability import Tracer


class Answer(BaseModel):
    value: int


def _client(replies: list[str], tracer: Tracer, status: int = 200) -> OpenAICompatClient:
    requests: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(json.loads(request.content))
        assert request.url.path == "/v1/chat/completions"
        body = {
            "choices": [{"message": {"content": replies.pop(0)}}],
            "usage": {"prompt_tokens": 1000, "completion_tokens": 500},
        }
        return httpx.Response(status, json=body)

    client = OpenAICompatClient(
        "http://llm.test/v1",
        "test-model",
        tracer=tracer,
        price_in_per_mtok=1.0,
        price_out_per_mtok=2.0,
        transport=httpx.MockTransport(handler),
    )
    client.requests = requests  # type: ignore[attr-defined]
    return client


def test_valid_reply_is_parsed_and_traced():
    tracer = Tracer()
    client = _client(['```json\n{"value": 7}\n```'], tracer)
    assert client.complete_json(system="s", user="u", schema=Answer, step="assess").value == 7
    (record,) = tracer.records
    assert (record.step, record.model, record.ok) == ("assess", "test-model", True)
    assert (record.prompt_tokens, record.completion_tokens) == (1000, 500)
    assert record.cost_usd == pytest.approx(0.002)  # 1000 * $1/M + 500 * $2/M
    assert '"value"' in client.requests[0]["messages"][0]["content"]  # schema is in the prompt


def test_invalid_reply_is_retried_with_the_validation_error():
    tracer = Tracer()
    client = _client(['{"value": "many"}', '{"value": 3}'], tracer)
    assert client.complete_json(system="s", user="u", schema=Answer, step="x").value == 3
    retry_messages = client.requests[1]["messages"]
    assert retry_messages[-2] == {"role": "assistant", "content": '{"value": "many"}'}
    assert "rejected" in retry_messages[-1]["content"]
    assert tracer.summary()["llm_calls"] == 2


def test_gives_up_after_retries():
    client = _client(["not json", "still not json"], Tracer())
    with pytest.raises(LLMError, match="Invalid structured output"):
        client.complete_json(system="s", user="u", schema=Answer, step="x")


def test_http_error_becomes_llm_error_and_is_traced_as_failure():
    tracer = Tracer()
    client = _client(["{}"], tracer, status=500)
    with pytest.raises(LLMError, match="LLM call failed"):
        client.complete_json(system="s", user="u", schema=Answer, step="x")
    assert tracer.summary()["llm_errors"] == 1


def test_extract_json_handles_prose_around_the_object():
    assert extract_json('Sure! {"a": {"b": 1}} Hope it helps') == '{"a": {"b": 1}}'
    with pytest.raises(LLMError):
        extract_json("no braces here")


def test_tracer_writes_jsonl(tmp_path):
    path = tmp_path / "traces" / "run.jsonl"
    client = _client(['{"value": 1}'], Tracer(str(path)))
    client.complete_json(system="s", user="u", schema=Answer, step="assess")
    (line,) = path.read_text().splitlines()
    assert json.loads(line)["step"] == "assess"


def test_server_error_message_includes_the_response_body():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(500, json={"error": {"message": "model requires more system memory"}})

    client = OpenAICompatClient("http://llm.test/v1", "m", transport=httpx.MockTransport(handler))
    with pytest.raises(LLMError, match="HTTP 500.*requires more system memory"):
        client.complete_json(system="s", user="u", schema=Answer, step="assess")


def test_sampling_settings_and_prompt_suffix_are_sent():
    sent: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        sent.append(json.loads(request.content))
        return httpx.Response(200, json={"choices": [{"message": {"content": '{"value": 1}'}}]})

    client = OpenAICompatClient(
        "http://llm.test/v1",
        "m",
        temperature=0.7,
        top_p=0.8,
        presence_penalty=1.5,
        max_tokens=512,
        prompt_suffix="/no_think",
        transport=httpx.MockTransport(handler),
    )
    client.complete_json(system="s", user="u", schema=Answer, step="x")
    body = sent[0]
    assert (body["temperature"], body["top_p"], body["presence_penalty"]) == (0.7, 0.8, 1.5)
    assert body["max_tokens"] == 512
    assert body["messages"][0]["content"].endswith("\n/no_think")


def test_reasoning_block_is_ignored():
    content = '<think>maybe {"value": 9}? no.</think>\n{"value": 4}'
    assert extract_json(content) == '{"value": 4}'
    with pytest.raises(LLMError):  # an unfinished reasoning block holds no answer
        extract_json('<think>never closed {"value": 9}')


def _flaky(temperature: float) -> tuple[OpenAICompatClient, list[int]]:
    calls: list[int] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(1)
        if len(calls) == 1:
            return httpx.Response(
                500, json={"error": {"message": "prediction aborted, token repeat limit reached"}}
            )
        return httpx.Response(200, json={"choices": [{"message": {"content": '{"value": 2}'}}]})

    client = OpenAICompatClient(
        "http://llm.test/v1", "m", temperature=temperature, transport=httpx.MockTransport(handler)
    )
    return client, calls


def test_aborted_generation_is_resampled_when_sampling_is_random():
    client, calls = _flaky(0.7)
    assert client.complete_json(system="s", user="u", schema=Answer, step="x").value == 2
    assert len(calls) == 2


def test_aborted_generation_is_not_retried_with_greedy_decoding():
    client, calls = _flaky(0.0)
    with pytest.raises(LLMError, match="token repeat limit"):
        client.complete_json(system="s", user="u", schema=Answer, step="x")
    assert len(calls) == 1


def _scripted(responses: list[httpx.Response], **kwargs) -> tuple[OpenAICompatClient, list[dict]]:
    sent: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        sent.append(json.loads(request.content))
        return responses.pop(0)

    client = OpenAICompatClient(
        "http://llm.test/v1", "m", transport=httpx.MockTransport(handler), **kwargs
    )
    client._sleep = lambda seconds: None
    return client, sent


def _ok(content: str = '{"value": 5}') -> httpx.Response:
    return httpx.Response(200, json={"choices": [{"message": {"content": content}}]})


def test_rate_limit_is_retried_with_backoff():
    client, sent = _scripted([httpx.Response(429, headers={"retry-after": "3"}, json={}), _ok()])
    waits: list[float] = []
    client._sleep = waits.append
    assert client.complete_json(system="s", user="u", schema=Answer, step="critic").value == 5
    assert waits == [3.0] and len(sent) == 2


def test_rate_limit_gives_up_after_the_allowed_retries():
    client, _ = _scripted([httpx.Response(429, json={})] * 3)
    with pytest.raises(LLMError, match="HTTP 429"):
        client.complete_json(system="s", user="u", schema=Answer, step="critic")


def test_rejected_json_mode_is_dropped_and_remembered():
    rejected = httpx.Response(400, json={"error": {"message": "Invalid response_format"}})
    client, sent = _scripted([rejected, _ok(), _ok()])
    client.complete_json(system="s", user="u", schema=Answer, step="critic")
    client.complete_json(system="s", user="u", schema=Answer, step="critic")
    assert "response_format" in sent[0]
    assert "response_format" not in sent[1] and "response_format" not in sent[2]
    assert client.json_mode == "none"


def test_reasoning_effort_is_sent_and_empty_reply_is_explained():
    empty = httpx.Response(
        200, json={"choices": [{"message": {"content": None}, "finish_reason": "length"}]}
    )
    client, sent = _scripted([empty], reasoning_effort="low")
    with pytest.raises(LLMError, match="empty reply.*length"):
        client.complete_json(system="s", user="u", schema=Answer, step="critic")
    assert sent[0]["reasoning_effort"] == "low"


def test_prompt_shows_an_example_shape_not_a_json_schema():
    from automate_job.assess import _AssessmentList
    from automate_job.llm import json_shape

    shape = json_shape(_AssessmentList)
    assert "$defs" not in shape and "$ref" not in shape
    assert '"status": "met | partial | missing"' in shape
    assert '"quote": "..."' in shape
    assert "- quote: Excerpt copied verbatim from the chunk." in shape


def test_echoed_schema_is_rejected_with_a_clear_message():
    schema_echo = json.dumps({"$defs": {"X": {}}, "properties": {}, "type": "object"})
    client = _client([schema_echo, '{"value": 6}'], Tracer())
    assert client.complete_json(system="s", user="u", schema=Answer, step="assess").value == 6
    assert "schema description instead of the data" in client.requests[1]["messages"][-1]["content"]
