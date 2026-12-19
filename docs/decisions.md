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
