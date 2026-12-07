import json
from typing import Any, Generator

import requests
from dify_plugin import Tool
from dify_plugin.entities.tool import ToolInvokeMessage

PERPLEXITY_AGENT_API_URL = "https://api.perplexity.ai/v1/responses"


def build_agent_payload(tool_parameters: dict[str, Any]) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "input": tool_parameters["query"],
        "max_output_tokens": int(tool_parameters.get("max_tokens") or 4096),
        "temperature": tool_parameters.get("temperature", 0.7),
        "top_p": tool_parameters.get("top_p", 1),
    }
    model = (tool_parameters.get("model_id") or "").strip()
    if model:
        payload["model"] = model
        payload["instructions"] = "Be precise and concise."
    else:
        payload["effort"] = tool_parameters.get("effort") or "low"
    filters: dict[str, Any] = {}
    if tool_parameters.get("search_recency_filter"):
        filters["search_recency_filter"] = tool_parameters["search_recency_filter"]
    domains = [d.strip() for d in (tool_parameters.get("search_domain_filter") or "").split(",") if d.strip()]
    if domains:
        filters["search_domain_filter"] = domains
    if model or filters:
        web_search: dict[str, Any] = {"type": "web_search"}
        if filters:
            web_search["filters"] = filters
        payload["tools"] = [web_search]
    return payload


class PerplexityAITool(Tool):
    def _parse_response(self, response: dict) -> dict:
        """Parse the response from the Perplexity Agent API"""
        content = []
        citations = []
        for item in response.get("output") or []:
            if item.get("type") == "message":
                content += [part.get("text", "") for part in item.get("content") or [] if part.get("type") == "output_text"]
            elif item.get("type") == "search_results":
                citations += [result["url"] for result in item.get("results") or [] if result.get("url")]
        if not content:
            return {"content": "Unable to get a valid response", "role": "assistant", "citations": []}
        return {"content": "".join(content), "role": "assistant", "citations": citations}

    def _invoke(
        self, tool_parameters: dict[str, Any]
    ) -> Generator[ToolInvokeMessage, None, None]:
        headers = {
            "Authorization": f"Bearer {self.runtime.credentials['perplexity_api_key']}",
            "Content-Type": "application/json",
            "X-Pplx-Integration": "dify",
        }
        response = requests.post(
            url=PERPLEXITY_AGENT_API_URL,
            json=build_agent_payload(tool_parameters),
            headers=headers,
            timeout=300,
        )
        response.raise_for_status()
        valuable_res = self._parse_response(response.json())
        for resp in [
            self.create_json_message(valuable_res),
            self.create_text_message(json.dumps(valuable_res, ensure_ascii=False, indent=2)),
        ]:
            yield resp
