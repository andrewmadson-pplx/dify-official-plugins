import json
from typing import Any, Generator

import requests
from dify_plugin import Tool
from dify_plugin.entities.tool import ToolInvokeMessage

PERPLEXITY_SEARCH_API_URL = "https://api.perplexity.ai/search"


def build_search_payload(tool_parameters: dict[str, Any]) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "query": tool_parameters["query"],
        "max_results": int(tool_parameters.get("max_results") or 10),
    }
    if tool_parameters.get("search_recency_filter"):
        payload["search_recency_filter"] = tool_parameters["search_recency_filter"]
    domains = [d.strip() for d in (tool_parameters.get("search_domain_filter") or "").split(",") if d.strip()]
    if domains:
        payload["search_domain_filter"] = domains
    if tool_parameters.get("country"):
        payload["country"] = tool_parameters["country"].strip().upper()
    return payload


class PerplexityWebSearchTool(Tool):
    def _invoke(self, tool_parameters: dict[str, Any]) -> Generator[ToolInvokeMessage, None, None]:
        headers = {
            "Authorization": f"Bearer {self.runtime.credentials['perplexity_api_key']}",
            "Content-Type": "application/json",
            "X-Pplx-Integration": "dify",
        }
        response = requests.post(
            PERPLEXITY_SEARCH_API_URL,
            json=build_search_payload(tool_parameters),
            headers=headers,
            timeout=60,
        )
        response.raise_for_status()
        results = [
            {
                "title": item.get("title", ""),
                "url": item.get("url", ""),
                "snippet": item.get("snippet", ""),
                "date": item.get("date"),
                "last_updated": item.get("last_updated"),
            }
            for item in response.json().get("results") or []
        ]
        yield self.create_json_message({"results": results})
        yield self.create_text_message(json.dumps(results, ensure_ascii=False, indent=2))
