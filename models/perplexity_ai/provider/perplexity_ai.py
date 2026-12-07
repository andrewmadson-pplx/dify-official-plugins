"""Perplexity provider: validate the configured route and key through the default model."""

from dify_plugin import ModelProvider
from dify_plugin.entities.model import ModelType

from models.llm.llm import DEFAULT_MODEL


class PerplexityAIProvider(ModelProvider):
    def validate_provider_credentials(self, credentials: dict) -> None:
        self.get_model_instance(ModelType.LLM).validate_credentials(DEFAULT_MODEL, credentials)
