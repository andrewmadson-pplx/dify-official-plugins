"""Adapt the known Dify classifier protocol to one Decisions API choice question.

No node identity is supplied by Dify: this validates a message protocol, not the
caller. Credentials and clients belong to one invocation, never global state.
"""

import json

import httpx
from dify_plugin import LargeLanguageModel
from dify_plugin.entities import I18nObject
from dify_plugin.entities.model import (
    AIModelEntity,
    FetchFrom,
    ModelPropertyKey,
    ModelType,
)
from dify_plugin.entities.model.llm import LLMMode, LLMResult
from dify_plugin.entities.model.message import (
    AssistantPromptMessage,
    PromptMessage,
    PromptMessageTool,
)
from dify_plugin.errors.model import (
    CredentialsValidateFailedError,
    InvokeAuthorizationError,
    InvokeBadRequestError,
    InvokeConnectionError,
    InvokeError,
    InvokeRateLimitError,
    InvokeServerUnavailableError,
)

from models.llm.classifier_prompt import message_text, parse_classifier_prompt

DEFAULT_MODEL = "pplx-decider-latest"
# Predefined models are aliases, so each route serves its current version.
ROUTES = {
    "perplexity": (
        "https://api.perplexity.ai/v1/decisions",
        {
            "pplx-decider-latest": "pplx-decider-latest",
            "pplx-decider-flash-latest": "pplx-decider-flash-latest",
        },
    ),
    "openrouter": (
        "https://openrouter.ai/api/alpha/decisions",
        {
            "pplx-decider-latest": "~perplexity/pplx-decider-latest",
            "pplx-decider-flash-latest": "~perplexity/pplx-decider-flash-latest",
        },
    ),
}
STATUS_ERRORS = {
    400: InvokeBadRequestError,
    404: InvokeBadRequestError,
    413: InvokeBadRequestError,
    422: InvokeBadRequestError,
    401: InvokeAuthorizationError,
    402: InvokeAuthorizationError,
    403: InvokeAuthorizationError,
    429: InvokeRateLimitError,
}


def route_for(model: str, credentials: dict) -> tuple[str, str, str]:
    """Return URL, upstream model and key; custom model IDs are sent as entered."""
    route = credentials.get("api_route") or "perplexity"
    if route not in ROUTES:
        raise InvokeBadRequestError("Unsupported Decisions API route")
    key = credentials.get("api_key")
    if not isinstance(key, str) or not key.strip():
        raise InvokeAuthorizationError("Decisions API key is required")
    if not isinstance(model, str) or not model.strip():
        raise InvokeBadRequestError("Decisions model ID is required")
    url, aliases = ROUTES[route]
    return url, aliases.get(model, model.strip()), key.strip()


def decide(model: str, credentials: dict, body: dict) -> dict:
    """POST one request and discard upstream bodies before Dify sees errors."""
    url, upstream_model, key = route_for(model, credentials)
    try:
        response = httpx.post(
            url,
            json={"model": upstream_model, **body},
            headers={"Authorization": f"Bearer {key}"},
            timeout=30.0,
        )
    except httpx.HTTPError:
        raise InvokeConnectionError("Decisions API connection failed or timed out") from None
    if response.status_code != 200:
        error_type = STATUS_ERRORS.get(response.status_code, InvokeServerUnavailableError)
        raise error_type(f"Decisions API HTTP {response.status_code}")
    try:
        data = response.json()
    except ValueError:
        raise InvokeServerUnavailableError("Decisions API returned an invalid response") from None
    if not isinstance(data, dict):
        raise InvokeServerUnavailableError("Decisions API returned an invalid response")
    return data


class PerplexityAILargeLanguageModel(LargeLanguageModel):
    """Text-only classifier adapter; the Decisions API never streams text."""

    def _invoke(
        self,
        model: str,
        credentials: dict,
        prompt_messages: list[PromptMessage],
        model_parameters: dict,
        tools: list[PromptMessageTool] | None = None,
        stop: list[str] | None = None,
        stream: bool = True,
        user: str | None = None,
    ) -> LLMResult:
        if tools or stop or model_parameters:
            raise InvokeBadRequestError(
                "Classifier does not support tools, stop or model parameters"
            )
        parsed = parse_classifier_prompt(prompt_messages)
        # Even the local single-category path requires explicit credentials.
        route_for(model, credentials)
        if len(parsed.categories) == 1:
            choice = next(iter(parsed.categories))
            input_tokens = output_tokens = 0
        else:
            data = decide(
                model,
                credentials,
                {
                    "state": {"query": parsed.query, "history_text": parsed.history_text},
                    "questions": {
                        "route": {
                            "type": "choice",
                            "instructions": {
                                "task": "Classify state.query into exactly one provided category, "
                                "using state.history_text as conversation context.",
                                "classification_instructions": parsed.instruction,
                            },
                            "criteria": parsed.categories,
                        }
                    },
                },
            )
            answer = (data.get("answers") or {}).get("route")
            choice = answer.get("choice") if isinstance(answer, dict) else None
            if not isinstance(choice, str) or choice not in parsed.categories:
                raise InvokeServerUnavailableError("Decisions API returned an invalid category")
            usage = data.get("usage") or {}
            input_tokens = usage.get("input_tokens")
            output_tokens = usage.get("output_tokens")
            # Never invent billable usage.
            if not isinstance(input_tokens, int) or not isinstance(output_tokens, int):
                raise InvokeServerUnavailableError("Decisions API returned unavailable token usage")
        return LLMResult(
            model=model,
            prompt_messages=prompt_messages,
            message=AssistantPromptMessage(
                content=json.dumps(
                    {"category_id": choice, "category_name": parsed.categories[choice]},
                    ensure_ascii=False,
                )
            ),
            usage=self._calc_response_usage(model, credentials, input_tokens, output_tokens),
        )

    def get_num_tokens(
        self,
        model: str,
        credentials: dict,
        prompt_messages: list[PromptMessage],
        tools: list[PromptMessageTool] | None = None,
    ) -> int:
        """Offline budget estimate, not Decisions API billing or a length limit.

        Dify calls this before final rendering; do not require a complete template.
        """
        return self._get_num_tokens_by_gpt2("\n".join(message_text(m) for m in prompt_messages))

    def validate_credentials(self, model: str, credentials: dict) -> None:
        """Send one short question so the key, route and model ID are all checked."""
        try:
            decide(
                model,
                credentials,
                {
                    "state": "Dify credential check",
                    "questions": {"check": {"type": "noul", "instructions": "Is this text?"}},
                },
            )
        except InvokeError:
            raise CredentialsValidateFailedError(
                "Decisions API credential validation failed"
            ) from None

    def get_customizable_model_schema(self, model: str, credentials: dict) -> AIModelEntity:
        return AIModelEntity(
            model=model,
            label=I18nObject(en_US=model),
            model_type=ModelType.LLM,
            fetch_from=FetchFrom.CUSTOMIZABLE_MODEL,
            model_properties={
                ModelPropertyKey.MODE: LLMMode.CHAT.value,
                ModelPropertyKey.CONTEXT_SIZE: 256000,
            },
            parameter_rules=[],
        )

    @property
    def _invoke_error_mapping(self) -> dict[type[InvokeError], list[type[Exception]]]:
        # Errors are sanitized before reaching the SDK wrapper, which formats str(error).
        return {
            kind: [kind]
            for kind in (
                InvokeAuthorizationError,
                InvokeBadRequestError,
                InvokeConnectionError,
                InvokeRateLimitError,
                InvokeServerUnavailableError,
            )
        }
