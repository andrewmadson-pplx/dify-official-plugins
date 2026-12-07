# Perplexity

Use a Decisions API decision model in an existing Dify Question Classifier node. Configure the provider with an API route and its API key, then select a model; category IDs and workflow branches stay unchanged.

## Models and routes

- `pplx-decider-latest` is the default. `pplx-decider-flash-latest` suits high-volume routing with clear categories.
- To use another model ID, add it as a custom model, for example `pplx-decider-v1.3`. Custom model IDs are sent unchanged.
- The **Perplexity** route (default) sends requests to `https://api.perplexity.ai/v1/decisions` with a Perplexity API key.
- The **OpenRouter** route sends requests to `https://openrouter.ai/api/alpha/decisions` with an OpenRouter API key. The predefined models map to OpenRouter's `~perplexity/pplx-decider-latest` and `~perplexity/pplx-decider-flash-latest` aliases, so OpenRouter selects the version they serve. Enter an OpenRouter model ID such as `perplexity/pplx-decider-v1.3:free` as a custom model to select a version.

## Compatibility

This adapter accepts only the six-message text Chat template from **Graphon 0.7.0** (Dify reference revision `336dd0b8c0`), with plain strings or single text blocks. Other templates, Completion mode, images, tool calls, stop sequences and model parameters are unsupported. The interface supplies no trusted node identity: a caller reproducing the same protocol is indistinguishable from the classifier.

The query and instruction are preserved verbatim. Categories are decoded as JSON; repeated field delimiters and invalid or duplicate IDs fail before any request. Each request sends one `choice` question with the categories as criteria. Unknown response IDs and service failures raise errors rather than selecting the first category. A single category is returned locally with zero usage.

The decision model receives only the query, history, custom instructions and category IDs and names, not the fixed classification examples. The response contains `category_id` and `category_name`; confidence and probabilities are not exposed. GPT-2 token counting is only a local budget estimate. Predefined model prices follow the Decisions API input price; output tokens are free. Credential validation sends one short question, which uses a few input tokens. Requests use a 30-second HTTP timeout and no retries.

## Development

Requires Python 3.12 or newer; the plugin runner uses Python 3.12.

```sh
uv sync --frozen
uv run pytest
uv run ruff check .
uv run ruff format --check .
```

After dependency changes, run `uv lock`. Regenerate the optional compatibility file using `uv export --frozen --no-dev --no-hashes --format requirements-txt --output-file requirements.txt`. Package from the parent directory with `dify plugin package perplexity_ai`.

No credentials belong in source control. The runtime requires the Dify provider or model credential and does not read `PERPLEXITY_API_KEY`. No deployed Dify instance is needed for the local transport-level tests; full workflow deployment must be verified in the target Dify installation.
