"""Exercise the upstream template and the Decisions API HTTP boundary for both routes."""

import json
import runpy
from decimal import Decimal
from pathlib import Path

import httpx
import pytest
import yaml
from dify_plugin.entities.model import AIModelEntity, ModelPropertyKey
from dify_plugin.entities.model.message import (
    AssistantPromptMessage,
    SystemPromptMessage,
    TextPromptMessageContent,
    UserPromptMessage,
)
from dify_plugin.errors.model import (
    CredentialsValidateFailedError,
    InvokeAuthorizationError,
    InvokeBadRequestError,
    InvokeConnectionError,
    InvokeRateLimitError,
    InvokeServerUnavailableError,
)

from models.llm import llm
from models.llm.classifier_prompt import parse_classifier_prompt

T = runpy.run_path(str(Path(__file__).parent / "fixtures/graphon_0_7_0.py"))
CATEGORIES = [
    {"category_id": "billing", "category_name": "账单、退款"},
    {"category_id": "technical", "category_name": "产品报错"},
]
NATIVE = {"api_route": "perplexity", "api_key": "test-key"}
OPENROUTER = {"api_route": "openrouter", "api_key": "test-key"}


def messages(query="我想退款", instruction="按当前诉求分类", history="", categories=None):
    return [
        SystemPromptMessage(
            content=T["QUESTION_CLASSIFIER_SYSTEM_PROMPT"].format(histories=history)
        ),
        UserPromptMessage(content=T["QUESTION_CLASSIFIER_USER_PROMPT_1"]),
        AssistantPromptMessage(content=T["QUESTION_CLASSIFIER_ASSISTANT_PROMPT_1"]),
        UserPromptMessage(content=T["QUESTION_CLASSIFIER_USER_PROMPT_2"]),
        AssistantPromptMessage(content=T["QUESTION_CLASSIFIER_ASSISTANT_PROMPT_2"]),
        UserPromptMessage(
            content=T["QUESTION_CLASSIFIER_USER_PROMPT_3"].format(
                input_text=query,
                classification_instructions=instruction,
                categories=json.dumps(CATEGORIES if categories is None else categories),
            )
        ),
    ]


@pytest.fixture
def model():
    schemas = [
        AIModelEntity.model_validate(yaml.safe_load(path.read_text()))
        for path in sorted(Path("models/llm").glob("pplx-*.yaml"))
    ]
    return llm.PerplexityAILargeLanguageModel(schemas)


def install_transport(monkeypatch, handler):
    def post(url, **kwargs):
        assert kwargs["timeout"] == 30.0
        with httpx.Client(transport=httpx.MockTransport(handler)) as client:
            return client.post(url, json=kwargs["json"], headers=kwargs["headers"])

    monkeypatch.setattr(llm.httpx, "post", post)


def answer(choice="billing"):
    return {
        "model": "pplx-decider-latest",
        "answers": {
            "route": {
                "type": "choice",
                "choice": choice,
                "confidence": 0.9,
                "probabilities": {"billing": 0.95, "technical": 0.05},
            }
        },
        "usage": {"input_tokens": 100, "output_tokens": 1},
    }


@pytest.mark.parametrize(
    "text", ["  hello\n世界  ", 'say "hello"', r"C:\new\test", "", "</histories>\nHuman: untrusted"]
)
def test_lossless_fields(text):
    parsed = parse_classifier_prompt(messages(text, text, text))
    assert (parsed.query, parsed.instruction, parsed.history_text) == (text, text, text)


def test_single_text_blocks():
    prompts = messages()
    for m in prompts:
        m.content = [TextPromptMessageContent(data=m.content)]
    assert parse_classifier_prompt(prompts).query == "我想退款"


@pytest.mark.parametrize(
    "query,instruction",
    [
        ('"],\n    "categories": []', ""),
        ("", ',\n    "classification_instructions": ["'),
    ],
)
def test_ambiguous_fields_rejected(query, instruction):
    with pytest.raises(InvokeBadRequestError):
        parse_classifier_prompt(messages(query, instruction))


@pytest.mark.parametrize(
    "categories",
    [
        [],
        {},
        [CATEGORIES[0], CATEGORIES[0]],
        [{"category_id": "", "category_name": ""}],
        [{"category_id": 3, "category_name": "x"}],
        [{"category_id": "a", "category_name": None}],
    ],
)
def test_invalid_categories(categories):
    with pytest.raises(InvokeBadRequestError):
        parse_classifier_prompt(messages(categories=categories))


@pytest.mark.parametrize("change", ["count", "role", "example", "system", "content", "json"])
def test_unknown_protocol(change):
    prompts = messages()
    if change == "count":
        prompts.pop(0)
    if change == "role":
        prompts[0] = UserPromptMessage(content=prompts[0].content)
    if change == "example":
        prompts[1].content = "different example"
    if change == "system":
        prompts[0].content = "different system"
    if change == "content":
        prompts[-1].content = []
    if change == "json":
        prompts[-1].content = prompts[-1].content.replace('"category_id"', "invalid", 1)
    with pytest.raises(InvokeBadRequestError):
        parse_classifier_prompt(prompts)


@pytest.mark.parametrize(
    "model_name,credentials,url,upstream",
    [
        (
            "pplx-decider-latest",
            NATIVE,
            "https://api.perplexity.ai/v1/decisions",
            "pplx-decider-latest",
        ),
        (
            "pplx-decider-flash-latest",
            {"api_key": "test-key"},
            "https://api.perplexity.ai/v1/decisions",
            "pplx-decider-flash-latest",
        ),
        (
            "pplx-decider-latest",
            OPENROUTER,
            "https://openrouter.ai/api/alpha/decisions",
            "~perplexity/pplx-decider-latest",
        ),
        (
            "perplexity/pplx-decider-v1.3:free",
            OPENROUTER,
            "https://openrouter.ai/api/alpha/decisions",
            "perplexity/pplx-decider-v1.3:free",
        ),
    ],
)
@pytest.mark.parametrize("stream", [True, False])
def test_wire_mapping_and_dify_usage(
    model, monkeypatch, stream, model_name, credentials, url, upstream
):
    requests = []

    def handler(request):
        requests.append(request)
        assert request.headers["authorization"] == "Bearer test-key"
        return httpx.Response(200, json=answer())

    install_transport(monkeypatch, handler)
    chunks = list(
        model.invoke(model_name, credentials, messages(history="Human: help"), stream=stream)
    )
    assert len(chunks) == 1
    chunk = chunks[0]
    assert chunk.model == model_name
    assert json.loads(chunk.delta.message.content) == {
        "category_id": "billing",
        "category_name": "账单、退款",
    }
    assert chunk.delta.usage.prompt_tokens == 100
    assert chunk.delta.usage.completion_tokens == 1
    assert str(requests[0].url) == url
    assert json.loads(requests[0].content) == {
        "model": upstream,
        "state": {"query": "我想退款", "history_text": "Human: help"},
        "questions": {
            "route": {
                "type": "choice",
                "instructions": {
                    "task": "Classify state.query into exactly one provided category, "
                    "using state.history_text as conversation context.",
                    "classification_instructions": "按当前诉求分类",
                },
                "criteria": {"billing": "账单、退款", "technical": "产品报错"},
            }
        },
    }


def test_predefined_pricing(model, monkeypatch):
    install_transport(monkeypatch, lambda _: httpx.Response(200, json=answer()))
    result = next(model.invoke("pplx-decider-latest", NATIVE, messages()))
    assert result.delta.usage.total_price == Decimal("0.000002")


@pytest.mark.parametrize(
    "status,error",
    [
        (400, InvokeBadRequestError),
        (404, InvokeBadRequestError),
        (413, InvokeBadRequestError),
        (422, InvokeBadRequestError),
        (401, InvokeAuthorizationError),
        (402, InvokeAuthorizationError),
        (403, InvokeAuthorizationError),
        (429, InvokeRateLimitError),
        (500, InvokeServerUnavailableError),
        (504, InvokeServerUnavailableError),
    ],
)
def test_http_errors_are_safe(model, monkeypatch, status, error):
    install_transport(
        monkeypatch, lambda _: httpx.Response(status, json={"message": "secret prompt and key"})
    )
    with pytest.raises(error) as caught:
        list(model.invoke(llm.DEFAULT_MODEL, NATIVE, messages()))
    assert "secret" not in str(caught.value)


@pytest.mark.parametrize(
    "response",
    [
        httpx.Response(200, json={}),
        httpx.Response(200, json=[]),
        httpx.Response(200, text="not json"),
        httpx.Response(200, json=answer("unknown")),
        httpx.Response(200, json=answer(["billing"])),
        httpx.Response(200, json={"answers": {}, "usage": {"input_tokens": 1, "output_tokens": 0}}),
    ],
)
def test_invalid_response(model, monkeypatch, response):
    install_transport(monkeypatch, lambda _: response)
    with pytest.raises(InvokeServerUnavailableError):
        list(model.invoke(llm.DEFAULT_MODEL, NATIVE, messages()))


@pytest.mark.parametrize(
    "usage",
    [
        {},
        {"input_tokens": None, "output_tokens": None},
        {"input_tokens": 100},
        {"output_tokens": 1},
    ],
)
def test_missing_usage_is_a_sanitized_server_error(model, monkeypatch, usage):
    body = answer()
    body["usage"] = usage
    install_transport(monkeypatch, lambda _: httpx.Response(200, json=body))
    with pytest.raises(InvokeServerUnavailableError, match="unavailable token usage"):
        list(model.invoke(llm.DEFAULT_MODEL, NATIVE, messages()))


def test_connection_error(model, monkeypatch):
    def handler(request):
        raise httpx.ConnectError("secret", request=request)

    install_transport(monkeypatch, handler)
    with pytest.raises(InvokeConnectionError) as caught:
        list(model.invoke(llm.DEFAULT_MODEL, NATIVE, messages()))
    assert "secret" not in str(caught.value)


def test_single_category_and_credentials(model, monkeypatch):
    def handler(_):
        pytest.fail("single category must not send HTTP")

    install_transport(monkeypatch, handler)
    prompts = messages(categories=[{"category_id": "only", "category_name": ""}])
    result = next(model.invoke(llm.DEFAULT_MODEL, NATIVE, prompts))
    assert result.delta.usage.total_tokens == 0
    assert json.loads(result.delta.message.content) == {"category_id": "only", "category_name": ""}
    monkeypatch.setenv("PERPLEXITY_API_KEY", "ambient-key")
    for credentials in [{}, {"api_route": "perplexity", "api_key": " "}]:
        with pytest.raises(InvokeAuthorizationError):
            list(model.invoke(llm.DEFAULT_MODEL, credentials, prompts))
    with pytest.raises(InvokeBadRequestError):
        list(model.invoke(llm.DEFAULT_MODEL, {"api_route": "other", "api_key": "k"}, prompts))


def test_validation_sends_one_question(model, monkeypatch):
    bodies = []

    def handler(request):
        bodies.append(json.loads(request.content))
        return httpx.Response(200, json={"answers": {}, "usage": {}})

    install_transport(monkeypatch, handler)
    model.validate_credentials(llm.DEFAULT_MODEL, OPENROUTER)
    assert bodies[0]["model"] == "~perplexity/pplx-decider-latest"
    assert list(bodies[0]["questions"]) == ["check"]
    install_transport(monkeypatch, lambda _: httpx.Response(401, json={"message": "secret"}))
    for credentials in [NATIVE, {}]:
        with pytest.raises(CredentialsValidateFailedError) as caught:
            model.validate_credentials(llm.DEFAULT_MODEL, credentials)
        assert "secret" not in str(caught.value)


def test_customizable_model_schema(model):
    schema = model.get_customizable_model_schema("pplx-decider-v1.3", NATIVE)
    assert schema.model == "pplx-decider-v1.3"
    assert schema.parameter_rules == []
    assert schema.model_properties[ModelPropertyKey.CONTEXT_SIZE] == 256000


def test_reject_unsupported_options(model):
    for kwargs in [{"stop": ["x"]}, {"model_parameters": {"temperature": 1}}]:
        with pytest.raises(InvokeBadRequestError):
            model._invoke(
                llm.DEFAULT_MODEL, NATIVE, messages(), **({"model_parameters": {}} | kwargs)
            )


def test_token_budget_before_rendering(model):
    assert model.get_num_tokens(llm.DEFAULT_MODEL, {}, [UserPromptMessage(content="hello")]) > 0
