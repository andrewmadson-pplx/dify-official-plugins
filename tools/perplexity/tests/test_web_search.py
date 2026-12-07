import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import requests
import yaml
from dify_plugin.entities.tool import ToolRuntime
from dify_plugin.errors.tool import ToolProviderCredentialValidationError

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from provider.perplexity import PerplexityProvider
from tools.perplexity_search import PerplexityAITool
from tools.perplexity_web_search import PerplexityWebSearchTool


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    monkeypatch.setattr("socket.socket.connect", lambda *a, **k: pytest.fail("Unexpected network"))


@pytest.fixture
def transport(monkeypatch):
    calls = []
    handler = SimpleNamespace(
        status=200,
        body={"results": [{"title": "Title", "url": "https://example.test", "snippet": "Snippet", "date": "2026-11-01"}]},
    )

    def send(session, request, **kwargs):
        calls.append((request, json.loads(request.body)))
        response = requests.Response()
        response.status_code = handler.status
        response._content = json.dumps(handler.body).encode()
        response.request = request
        response.headers["Content-Type"] = "application/json"
        return response

    monkeypatch.setattr(requests.Session, "send", send)
    return calls, handler


def invoke(params, tool=PerplexityWebSearchTool):
    runtime = ToolRuntime(credentials={"perplexity_api_key": "test-key"}, user_id=None, session_id=None)
    return list(tool(runtime=runtime, session=None).invoke(params.copy()))


def test_request_and_results(transport):
    calls, _ = transport
    messages = invoke(
        {
            "query": "q",
            "max_results": 5,
            "search_recency_filter": "week",
            "search_domain_filter": "example.com, -spam.test,",
            "country": "us",
        }
    )
    request, body = calls[-1]
    assert request.url == "https://api.perplexity.ai/search"
    assert request.headers["Authorization"] == "Bearer test-key"
    assert request.headers["X-Pplx-Integration"] == "dify"
    assert body == {
        "query": "q",
        "max_results": 5,
        "search_recency_filter": "week",
        "search_domain_filter": ["example.com", "-spam.test"],
        "country": "US",
    }
    result = messages[0].message.json_object["results"][0]
    assert result["url"] == "https://example.test"
    assert result["snippet"] == "Snippet"
    assert result["last_updated"] is None
    assert "https://example.test" in messages[1].message.text


def test_defaults_omit_optional_filters(transport):
    calls, _ = transport
    invoke({"query": "q", "search_domain_filter": "", "country": ""})
    assert calls[-1][1] == {"query": "q", "max_results": 10}


def test_http_error_raises(transport):
    _, handler = transport
    handler.status, handler.body = 401, {"error": "invalid key"}
    with pytest.raises(requests.HTTPError):
        invoke({"query": "q"})


@pytest.mark.parametrize("status", [200, 401])
def test_credential_validation(transport, status):
    calls, handler = transport
    handler.status = status
    provider = PerplexityProvider()
    if status == 200:
        provider._validate_credentials({"perplexity_api_key": "test-key"})
    else:
        with pytest.raises(ToolProviderCredentialValidationError):
            provider._validate_credentials({"perplexity_api_key": "bad"})
    assert calls[-1][0].url == "https://api.perplexity.ai/search"
    assert calls[-1][1] == {"query": "Perplexity", "max_results": 1}


def test_yaml_registered():
    provider = yaml.safe_load((ROOT / "provider/perplexity.yaml").read_text())
    assert "tools/perplexity_web_search.yaml" in provider["tools"]
    tool = yaml.safe_load((ROOT / "tools/perplexity_web_search.yaml").read_text())
    names = [p["name"] for p in tool["parameters"]]
    assert names == ["query", "max_results", "search_recency_filter", "search_domain_filter", "country"]
    answer = yaml.safe_load((ROOT / "tools/perplexity_search.yaml").read_text())
    names = [p["name"] for p in answer["parameters"]]
    assert names == [
        "query", "effort", "model_id", "max_tokens", "temperature", "top_p", "search_domain_filter", "search_recency_filter"
    ]


AGENT_RESPONSE = {
    "output": [
        {"type": "search_results", "results": [{"id": 1, "url": "https://example.test/a"}, {"id": 2, "url": "https://example.test/b"}]},
        {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "Answer [web:1]"}]},
    ]
}


def test_answer_defaults_to_effort(transport):
    calls, handler = transport
    handler.body = AGENT_RESPONSE
    messages = invoke({"query": "q", "model": "sonar", "search_domain_filter": ""}, PerplexityAITool)
    request, body = calls[-1]
    assert request.url == "https://api.perplexity.ai/v1/responses"
    assert request.headers["X-Pplx-Integration"] == "dify"
    assert body == {
        "input": "q",
        "max_output_tokens": 4096,
        "temperature": 0.7,
        "top_p": 1,
        "effort": "low",
    }
    assert messages[0].message.json_object == {
        "content": "Answer [web:1]",
        "role": "assistant",
        "citations": ["https://example.test/a", "https://example.test/b"],
    }


def test_answer_model_id_and_filters(transport):
    calls, handler = transport
    handler.body = AGENT_RESPONSE
    invoke(
        {
            "query": "q",
            "effort": "medium",
            "model_id": " openai/gpt-5.4-mini ",
            "max_tokens": 400,
            "search_recency_filter": "hour",
            "search_domain_filter": "example.com, -spam.test",
        },
        PerplexityAITool,
    )
    body = calls[-1][1]
    assert body["model"] == "openai/gpt-5.4-mini"
    assert body["instructions"] == "Be precise and concise."
    assert "effort" not in body
    assert body["max_output_tokens"] == 400
    assert body["tools"] == [
        {
            "type": "web_search",
            "filters": {"search_recency_filter": "hour", "search_domain_filter": ["example.com", "-spam.test"]},
        }
    ]


def test_answer_without_message(transport):
    _, handler = transport
    handler.body = {"output": []}
    messages = invoke({"query": "q"}, PerplexityAITool)
    assert messages[0].message.json_object["content"] == "Unable to get a valid response"
