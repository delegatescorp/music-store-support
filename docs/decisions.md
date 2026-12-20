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
| Q9 | Which LLM? | OpenAI, `gpt-4o-mini`, temperature 0, all from environment variables. |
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

Reports: [e2e_report.md](e2e_report.md) (scenarios E1-E20, three runs) and [routing_report.md](routing_report.md).
