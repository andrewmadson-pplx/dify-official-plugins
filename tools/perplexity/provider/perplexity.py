from typing import Any
import requests
from dify_plugin.errors.tool import ToolProviderCredentialValidationError
from tools.perplexity_web_search import PERPLEXITY_SEARCH_API_URL
from dify_plugin import ToolProvider


class PerplexityProvider(ToolProvider):
    def _validate_credentials(self, credentials: dict[str, Any]) -> None:
        headers = {
            "Authorization": f"Bearer {credentials.get('perplexity_api_key')}",
            "Content-Type": "application/json",
            "X-Pplx-Integration": "dify",
        }
        payload = {"query": "Perplexity", "max_results": 1}
        try:
            response = requests.post(PERPLEXITY_SEARCH_API_URL, json=payload, headers=headers, timeout=30)
            response.raise_for_status()
        except requests.RequestException as e:
            raise ToolProviderCredentialValidationError(f"Failed to validate Perplexity API key: {str(e)}")
        if response.status_code != 200:
            raise ToolProviderCredentialValidationError(
                f"Perplexity API key is invalid. Status code: {response.status_code}"
            )
