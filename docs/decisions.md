# Design decisions

All assumptions in Section 0 of the delivery plan (Q1–Q14) were accepted on 2026-12-19.

| # | Question | Decision |
|---|---|---|
| Q1 | When does verification happen? | Verify first, on every new conversation, before the supervisor runs. |
| Q2 | Must preferences survive a restart? | Yes. Store keyed by customer ID; SQLite file backend selected by `MEMORY_BACKEND`, in-memory for tests. |
| Q3 | 25 or 28+ tests? | Target 35+ tests. |
| Q4 | Price sort order? | Highest price first, then track name, then TrackId. |
| Q5 | Retry limit on failed verification? | Unlimited by default; cap configurable with `VERIFY_MAX_ATTEMPTS` (0 = off). |
| Q6 | What is "escalation"? | A clear "can't help with that" message pointing to human support. No live hand-off. |
| Q7 | "What rock albums do you have?" | Genre tool returns tracks with album and artist; the agent summarises albums and quotes the total. |
| Q8 | Phone matching | Digits only, exact match. More than one match counts as a failure. |
| Q9 | Which LLM? | OpenAI, `gpt-4o-mini`, temperature 0, all from environment variables. Changed on 2026-12-21 to Azure OpenAI `gpt-4o`, see [below](#model-change-azure-openai-gpt-4o-2026-12-21). |
| Q10 | Chinook download URL | The raw.githubusercontent.com file, set in `CHINOOK_SQL_URL`. |
| Q11 | Hosting | Dockerfile and public repo only; hosted demo optional. |
| Q12 | Claude fallback | Optional extension. App must work with only `OPENAI_API_KEY`. |
| Q13 | LangSmith tracing default | Off (`LANGSMITH_TRACING=false`). |
| Q14 | PII in traces and logs | Masked everywhere. |

## Prompt and behaviour changes found by live testing

Each change came from running the real model (`scripts/eval_routing.py`, `scripts/eval_flow.py`,
`scripts/eval_e2e.py`) and fixing what failed. The offline tests cannot catch these, because they use scripted models.

| Date | Found by | Problem seen | Change |
|---|---|---|---|
| 2026-12-19 | Routing eval | "I love jazz and AC/DC" also triggered an invoice handoff "in case" | Supervisor rules 2 and 4: taste statements go only to the music agent; transfer only for what was asked |
| 2026-12-19 | Routing eval | Answers added `$` signs that are not in the data | Grounding rule 2 and the tool-results guide: no currency symbol or unit the tool did not return |
| 2026-12-19 | Routing eval | A preference statement got a general answer with no tool call | Music agent "PREFERENCE STATEMENTS" section: look up each stated preference |
| 2026-12-20 | Flow eval | A new conversation with only an email address got spending data nobody asked for (seen once; 0 of 16 repeats after the fix) | Supervisor rule 9: after verification, answer the earlier request; if there was none, just offer help |
| 2026-12-20 | E2E eval (E7) | "Show me my recent purchases" was once answered with tracks sorted by price | Invoice prompt: the price tool is only for price questions; "recent", "latest" and "last" go to the invoice list (newest first) |
| 2026-12-20 | Design review | With Q1 (verify first), an off-topic first message would get only "please verify" | Verification prompt now also says what the assistant can help with |
| 2026-12-20 | UI check | Gradio's built-in clear icon emptied the screen but kept the conversation | Clear icon now starts a new conversation, the same as the button |
| 2026-12-20 | UI check | Gradio sent usage analytics to a third party on start | `analytics_enabled=False` |

## Extension: model fallback, tracing and step log (2026-12-20)

Where the build differs from section 10 of the delivery plan, and why.

| Plan | Built | Reason |
|---|---|---|
| A wrapper chat model or tools bound first | `ResilientChatModel`, a chat model with `bind_tools()` | LangGraph and langgraph-supervisor call `bind_tools()` themselves, which LangChain's fallback chain lacks |
| `temperature` for both providers | Claude gets `effort=low` instead | `claude-sonnet-5-5` rejects a temperature |
| Structured output through tool calling | `json_schema` for both providers | `claude-sonnet-5-5` rejects a forced tool choice |
| `LLM_MAX_TOKENS=1024` | `4096` | Claude's thinking counts towards the limit, so 1024 could cut off answers |
| One leading system message | Also drops Claude's thinking blocks, and adds a short user turn for Claude when the history ends with an assistant message | Agents share one history under different prompts. After verification the last message is ours, which Claude rejects |
| `hide_inputs` / `hide_outputs` = mask | LangSmith `anonymizer` = mask | It also covers error text and metadata |
| Tracing switched on by LangChain's environment variables | The variables are read, then automatic tracing is turned off | LangChain's own tracer would send unmasked data |
| `src/app_service.py` `run_support_query()` | `send_message()` in `src/graph/runner.py` | It was already the single entry point for the UI and the evals |
| `cost_usd` in the log | Left out | It needs a price table that goes out of date. LangSmith estimates cost |

## Model change: Azure OpenAI gpt-4o (2026-12-21)

| Step | What happened | Decision |
|---|---|---|
| 1 | The OpenAI project hit its enforced spend limit (HTTP 429), so every chat reply failed | Move to Azure OpenAI rather than wait on billing |
| 2 | Azure no longer allows new `gpt-4o-mini` deployments (version 2024-07-18 is deprecating) | Deploy `gpt-4o` (2024-11-20, Global Standard, East US 2) |
| 3 | The new deployment started at 1K tokens per minute; one customer message needs several thousand | Raised to 30K tokens per minute |
| 4 | At 30K, the back-to-back E2E scenarios still hit the per-minute limit | `LLM_MAX_RETRIES=8` in `.env`. Waits grow up to 10 s, about a minute in all, which is how long Azure's token budget takes to refill |

**No code changes were needed.** The app already passes `OPENAI_BASE_URL` to the OpenAI client, and Azure's `/openai/v1/` endpoint uses the same API:

```
OPENAI_API_KEY=<Azure resource key>
OPENAI_MODEL=gpt-4o                  # the Azure deployment name, not the model family
OPENAI_BASE_URL=https://<resource>.services.ai.azure.com/openai/v1/
```

**Effects:**
- `gpt-4o` passed all 21 checks (E1-E20 and the SQL check) on the first run, with the same prompts.
- It costs roughly 15 times more per token than `gpt-4o-mini`.
- With the Claude fallback on, 8 retries delay the switch to Claude by up to a minute. Use 2-3 retries when the fallback is on and the primary has a higher limit.
- The code default for `OPENAI_MODEL` is still `gpt-4o-mini`, so a plain OpenAI key works without other settings. The sample replies in the README come from the earlier `gpt-4o-mini` run.

Reports: [e2e_report.md](e2e_report.md) (scenarios E1-E20: one run on `gpt-4o`, three on `gpt-4o-mini`) and [routing_report.md](routing_report.md).

## Help-center RAG with hybrid search (2026-12-24)

Store policies (refunds, formats, downloads, payment, privacy, support hours) are not in Chinook, so they were answered by nobody: the supervisor refused them as off-topic. A third specialist, the **help agent**, now answers them from seven help articles with retrieval-augmented generation.

| Decision | Choice | Why |
|---|---|---|
| Content | Seven short Markdown articles in `src/rag/docs/`, written for the project and consistent with Chinook (five media types, 0.99 / 1.99 prices, support reps) | Chinook has no text documents. Shipping them in `src/` puts them in the Docker image. |
| Chunking | One chunk per `##` section, title and heading indexed with the text; sections over 1,200 characters split at paragraphs | Sections are self-contained answers; the heading carries most of the meaning. |
| Vector store | ChromaDB, persistent in `CHROMA_DIR`, cosine distance | Embedded (no server), persists across restarts. A fingerprint of articles + model triggers a rebuild only when something changed. |
| Embedding model | `all-MiniLM-L6-v2` locally by default; `EMBEDDING_PROVIDER=openai` for an OpenAI/Azure model | The Azure resource has no embedding deployment, and a local model needs no key and costs nothing. The model is baked into the Docker image. |
| Keyword search | BM25 in memory (own ~50-line implementation, light stemming, stopwords) | Catches exact terms the embedding model handles poorly (FLAC, AAC, PayPal). No extra dependency for 31 chunks. |
| Fusion | Reciprocal Rank Fusion, k = 60, equal weights (configurable) | Merges rankings without calibrating BM25 scores against cosine distances. |
| Relevance cut-off | Vector matches with cosine distance > 0.8 are dropped | Measured: relevant questions scored ≤ 0.74, unrelated ones (weather, football) ≥ 0.93. Without a cut-off, every question "finds" something. |
| Routing | New `transfer_to_help_agent`; verification still comes first | Keeps the single "verify first" rule (Q1). |
| Tracing | `rag.retrieve` retriever run with the passages as documents; child runs for vector search, keyword search and fusion | So LangSmith shows exactly what each answer was based on. |
| Dependency pin | `tokenizers<1` | tokenizers 1.0 removed a method ChromaDB's ONNX model calls (`enable_truncation`). |

Problems found by live testing, and the fix:

| Problem | Fix |
|---|---|
| The help agent replied "I've transferred you to a specialist" without searching, and the supervisor then **invented a refund policy** ("7 days") to fill the gap. | Help prompt: "you are the specialist", and the first action is always a search. Supervisor prompt: never state a store policy the help agent didn't give; keep its "(Source: ...)" notes. After the fix, every policy question searched and answered from the articles. |
| The greeting listed only the catalog and the account. | It now mentions store policies too. |
