# Privacy

This plugin sends the classifier query, rendered conversation history, classification instructions and category IDs and names to the Decisions API on the configured route: `https://api.perplexity.ai` with a Perplexity API key, or `https://openrouter.ai` with an OpenRouter API key. Credential validation sends one fixed test question to the same route. Single-category classifications do not send data upstream.

The plugin does not persist requests or API keys and does not log prompt contents or upstream error bodies. Dify manages configured credentials and workflow records; the policies of Perplexity and, on the OpenRouter route, OpenRouter govern data sent to their APIs. This plugin does not add a retention policy on behalf of any service.
