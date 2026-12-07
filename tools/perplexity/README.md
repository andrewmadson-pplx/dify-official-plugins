# Perplexity

## Overview

Perplexity is an AI-based search engine that can understand complex queries and provide accurate, relevant real-time answers. Here are the steps to configure and use the Perplexity Search tool in Dify.

## Configuration

### 1. Apply for Perplexity API Key

Please apply for an API Key at [Perplexity](https://www.perplexity.ai/settings/api), and ensure that your account has sufficient Credits.

### 2. Fill in the configuration in Dify

In the Dify navigation page, click on Tools > Perplexity > Go to authorize to fill in the API Key.

![](./_assets/perplexity_1.png)

### 3. Using the tool

You can use the Perplexity Search tool in the following application types:

#### Chatflow / Workflow applications

![](./_assets/perplexity_2.png)

Both Chatflow and Workflow applications support adding `Perplexity Search` tool nodes. Pass the user's input content through variables to the "Query" box in the Perplexity tool node, adjust the built-in parameters of the Perplexity tool as needed, and finally select the output content of the Perplexity tool node in the response box of the "End" node.

#### Agent applications

![](path_to_agent_application_image.png)

Add the `Perplexity Search` tool in the Agent application, then enter relevant commands to invoke this tool.

`Perplexity Search` calls the [Perplexity Agent API](https://docs.perplexity.ai/docs/agent-api/quickstart) and returns an answer with its citation URLs.

Optional settings:

- **Effort**: fast, low or medium. `low` is the default. Higher effort searches more and takes longer.
- **Model ID**: a model from the [Agent API model list](https://docs.perplexity.ai/docs/agent-api/models), such as `openai/gpt-5.4-mini`. When set, it replaces Effort and the tool adds web search.
- **Search Recency Filter**: hour, day, week, month or year.
- **Search Domain Filter**: domains, separated by commas. Prefix a domain with `-` to exclude it.

### 4. Perplexity Web Search

The `Perplexity Web Search` tool calls the [Perplexity Search API](https://docs.perplexity.ai/api-reference/search-post) and returns ranked web results with a title, URL, snippet and dates for each result. Use it when your workflow or agent needs raw search results instead of a generated answer.

Optional settings:

- **Max Results**: 1 to 20 results, 10 by default.
- **Search Recency Filter**: hour, day, week, month or year.
- **Search Domain Filter**: domains or URLs, separated by commas. Prefix a domain with `-` to exclude it.
- **Country**: a two-letter ISO 3166-1 code, such as `US`.
