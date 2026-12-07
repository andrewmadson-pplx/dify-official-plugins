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


def invoke(params):
    runtime = ToolRuntime(credentials={"perplexity_api_key": "test-key"}, user_id=None, session_id=None)
    return list(PerplexityWebSearchTool(runtime=runtime, session=None).invoke(params.copy()))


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
    models = next(p for p in answer["parameters"] if p["name"] == "model")
    assert "sonar-reasoning" not in [o["value"] for o in models["options"]]
