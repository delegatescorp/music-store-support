# Music Store Support: Multi-Agent Customer Support

A chat assistant for a digital music store, built on the [Chinook](https://github.com/lerocha/chinook-database) sample database. A **supervisor agent** sends each customer message to the right **specialist agent**:

- **Music Catalog agent:** songs, albums, artists and genres.
- **Invoice agent:** the customer's own invoices, purchases, total spending and support representative.
- **Help Center agent:** store policies such as refunds, file formats, downloads, payment, privacy and support hours, answered by **retrieval-augmented generation (RAG)** over the store's help articles, with **hybrid search** (ChromaDB vectors + BM25 keywords).

Before the assistant answers anything, the customer must verify who they are with a Customer ID, email address or phone number. It remembers the music they say they like across conversations. Every fact in an answer comes from a parameterised database query or a retrieved help-article passage.

Built with LangGraph, LangChain, OpenAI (or Azure OpenAI), ChromaDB, SQLAlchemy, Pydantic and Gradio on **Python 3.12**.

---

## Contents

1. [Quick start](#quick-start)
2. [Run with Docker](#run-with-docker)
3. [Deployed on AWS EC2](#deployed-on-aws-ec2)
4. [Configuration](#configuration)
5. [How it works](#how-it-works)
6. [Sample conversation](#sample-conversation)
7. [Testing](#testing)
8. [Logging and observability](#logging-and-observability)
9. [Project structure](#project-structure)
10. [Design decisions](#design-decisions)
11. [Limitations](#limitations)

---

## Quick start

You need **Python 3.12** (not 3.13 or later) and an OpenAI API key, or an Azure OpenAI deployment (see [Using Azure OpenAI](#using-azure-openai)).

**Windows (PowerShell)**
```powershell
git clone https://github.com/delegatescorp/music-store-support.git
cd music-store-support
py -3.12 -m venv venv
.\venv\Scripts\Activate.ps1          # if blocked: Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
pip install -r requirements.txt
copy .env.example .env               # then open .env and set OPENAI_API_KEY
python app.py
```

**macOS / Linux**
```bash
git clone https://github.com/delegatescorp/music-store-support.git
cd music-store-support
python3.12 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
cp .env.example .env                 # then edit .env and set OPENAI_API_KEY
python app.py
```

Open **http://127.0.0.1:7860**. On first start the app downloads the Chinook SQL file (about 0.6 MB) into `data/`. Later starts use the cached copy.

Try these in order: *"Hi, I'd like to see my invoices."* → *"My customer ID is 5"* → *"What rock albums do you have?"* → *"I really love jazz and AC/DC."* → **New conversation** → *"5"* → *"Recommend something I'd like."*

---

## Run with Docker

```bash
docker build -t music-store-support .
docker run --rm -p 7860:7860 --env-file .env -v music-store-data:/app/data music-store-support
```

Then open **http://localhost:7860**.

- `--env-file .env` passes your API key in at run time. The key is never copied into the image, because `.dockerignore` excludes `.env`.
- `-v music-store-data:/app/data` keeps the Chinook cache and saved preferences between container restarts.
- The image runs as a non-root user, listens on `0.0.0.0:7860`, and has a health check on the web page.

---

## Deployed on AWS EC2

A live copy ran on an AWS EC2 instance on 2026-12-23 at **http://54.196.248.156:7860/** (Azure OpenAI gpt-4o). The address is a lab instance's public IP: it changes when the instance is stopped and started, and the instance may be off. If the link doesn't load, run the app locally with the Quick start instead.

How it was deployed:

1. **Instance:** Ubuntu 22.04 (Deep Learning OSS Nvidia Driver AMI, PyTorch 2.6), `t2.xlarge`, with a key pair for SSH.
2. **Security group:** inbound SSH (22) and Custom TCP **7860** from `0.0.0.0/0`, so browsers can reach Gradio.
3. **Code and Python 3.12:** Ubuntu 22.04 ships Python 3.10, so 3.12 comes from [uv](https://docs.astral.sh/uv/):
   ```bash
   git clone https://github.com/delegatescorp/music-store-support.git
   cd music-store-support
   curl -LsSf https://astral.sh/uv/install.sh | sh && source $HOME/.local/bin/env
   uv python install 3.12
   uv venv --python 3.12 deploy_genai_venv && source deploy_genai_venv/bin/activate
   uv pip install -r requirements.txt
   ```
4. **Settings:** create `.env` on the server (`nano .env`, then `chmod 600 .env`) with the `OPENAI_*` values from [Using Azure OpenAI](#using-azure-openai), `LLM_MAX_RETRIES=8`, and `GRADIO_SERVER_NAME=0.0.0.0` so the app listens on the public interface. Check it with `python scripts/checks/check_llm.py`.
5. **Run in the background:** `nohup python app.py > app.log 2>&1 &`. Start it once: a second copy exits with "Cannot find empty port". Stop it with `pkill -f "python app.py"`.

The page has no login, so anyone with the address can chat, and every chat uses the deployment's model tokens. It is plain HTTP, which is fine for the sample Chinook data but not for real customer data. Stop the instance when it isn't needed.

---

## Configuration

All settings come from environment variables, which can also be placed in `.env`. Only `OPENAI_API_KEY` is required. See [.env.example](.env.example) for the full template.

| Variable | Default | Purpose |
|---|---|---|
| `OPENAI_API_KEY` | none (**required**) | API key for the chat model (OpenAI, or the Azure resource key) |
| `OPENAI_MODEL` | `gpt-4o-mini` | Model name. On Azure, the deployment name |
| `OPENAI_TEMPERATURE` | `0` | Sampling temperature (0 = most repeatable) |
| `OPENAI_BASE_URL` | empty | Any OpenAI-compatible endpoint, such as Azure's `/openai/v1/`; empty means api.openai.com |
| `CHINOOK_SQL_URL` | raw GitHub URL | Where to download the Chinook SQL file |
| `DATA_DIR` | `data` | Folder for the cached SQL file |
| `MEMORY_BACKEND` | `sqlite` | `sqlite` keeps preferences across restarts; `memory` loses them when the app stops |
| `MEMORY_DB_PATH` | `data/memory.sqlite` | Preference file when `MEMORY_BACKEND=sqlite` |
| `VERIFY_MAX_ATTEMPTS` | `0` | Failed verification attempts before suggesting human support (0 = unlimited) |
| `LOG_LEVEL` | `INFO` | `DEBUG`, `INFO`, `WARNING` or `ERROR` |
| `LOG_DIR` | `logs` | Folder for `agent_trace.jsonl` |
| `GRADIO_SERVER_NAME` | `127.0.0.1` | Interface to listen on (`0.0.0.0` in Docker) |
| `GRADIO_SERVER_PORT` | `7860` | Port |

### Using Azure OpenAI

The app talks to Azure OpenAI through the same settings, with no code changes. In `.env`:

```
OPENAI_API_KEY=<key from the Azure resource: Keys and Endpoint>
OPENAI_MODEL=gpt-4o                  # your deployment name, not the model family
OPENAI_BASE_URL=https://<resource>.services.ai.azure.com/openai/v1/
LLM_MAX_RETRIES=8
```

- The endpoint can also end in `.openai.azure.com` or `.cognitiveservices.azure.com`. Keep the `/openai/v1/` path.
- The key and the endpoint must come from the same resource. Otherwise Azure answers 401.
- Give the deployment **at least 30K tokens per minute**. One customer message makes several model calls (supervisor, agent, memory), and a 1K limit fails on the second message.
- `LLM_MAX_RETRIES=8` lets a busy minute slow replies down instead of failing them.
- New `gpt-4o-mini` deployments are no longer accepted on Azure. The project was validated on `gpt-4o` there. See [docs/decisions.md](docs/decisions.md#model-change-azure-openai-gpt-4o-2026-12-21).

**Optional: model fallback and tracing**

| Variable | Default | Purpose |
|---|---|---|
| `ANTHROPIC_API_KEY` | empty | Turns on the Claude fallback |
| `ANTHROPIC_MODEL` | `claude-sonnet-5-5` | Fallback model |
| `ANTHROPIC_EFFORT` | `low` | How much Claude thinks: `low`, `medium` or `high`. Empty for models without effort levels |
| `LLM_PRIMARY` | `openai` | Which provider goes first: `openai` or `anthropic` |
| `LLM_MAX_RETRIES` | `2` | Retries of the primary provider before falling back. Use `8` on a rate-limited Azure deployment |
| `LLM_TIMEOUT_SECONDS` | `30` | Time limit for one model call |
| `LLM_MAX_TOKENS` | `4096` | Longest reply. For Claude this includes its thinking |
| `LOG_PAYLOAD_MAX_CHARS` | `2000` | Longest input or output in one log line |
| `EMBEDDING_PROVIDER` | `local` | Help-center embeddings: `local` (all-MiniLM-L6-v2 on this machine, no key) or `openai` (same endpoint and key as the chat model) |
| `EMBEDDING_MODEL` | `text-embedding-3-small` | Used when `EMBEDDING_PROVIDER=openai`; on Azure, the embedding deployment's name |
| `CHROMA_DIR` | `data/chroma` | Where the ChromaDB index is kept; rebuilt automatically when an article or the model changes |
| `RAG_TOP_K` | `4` | Passages returned per search |
| `RAG_MAX_DISTANCE` | `0.8` | Vector matches further than this (cosine distance) are ignored |
| `RAG_KEYWORD_WEIGHT` / `RAG_VECTOR_WEIGHT` | `1.0` / `1.0` | Weight of each search in the fused ranking (0 turns one off) |
| `LANGSMITH_TRACING` | `false` | Sends masked traces to LangSmith |
| `LANGSMITH_API_KEY` | empty | Required when tracing is on |
| `LANGSMITH_PROJECT` | `music-store-support-dev` | LangSmith project |
| `LANGSMITH_ENDPOINT` | LangSmith default | For an EU or self-hosted LangSmith |
| `LANGSMITH_HIDE_INPUTS_PROD` | `false` | With `APP_ENV=prod`, removes all inputs from traces |
| `APP_ENV` / `APP_VERSION` | `dev` / `1.0.0` | Labels on each trace |
| `DEMO_FORCE_PRIMARY_FAILURE` | `false` | Demo only: makes every primary model call fail |

---

## How it works

### The graph

Each customer message runs once through this LangGraph graph. It ends either at **END** (a reply is shown) or at an **interrupt** (the assistant is waiting for the customer to verify).

```mermaid
flowchart TD
    START([Customer message]) --> V[verify_info]
    V -- "no identifier, or not found" --> H[["human_input<br/>interrupt(): wait for reply"]]
    H --> V
    V -- "too many failed attempts<br/>(if VERIFY_MAX_ATTEMPTS set)" --> END([END])
    V -- "verified (or already verified)" --> L[load_memory]
    L --> S
    subgraph S [supervisor]
        SUP{Supervisor} -- music --> M[Music Catalog agent<br/>5 catalog tools]
        SUP -- account --> I[Invoice agent<br/>5 invoice tools]
        SUP -- policies --> HA[Help Center agent<br/>hybrid RAG search]
        HA -. search .-> KB[(ChromaDB vectors<br/>+ BM25 keywords)]
        M --> SUP
        I --> SUP
        HA --> SUP
    end
    S --> C[create_memory]
    C --> END
```

| Step | What it does | Code |
|---|---|---|
| `verify_info` | Finds a Customer ID, email or phone in the latest message, looks it up, and writes `customer_id` to the graph state. **No other code ever reads an ID from what the customer typed.** | [src/graph/builder.py](src/graph/builder.py), [src/graph/verification.py](src/graph/verification.py) |
| `human_input` | Pauses the graph with `interrupt()` until the customer replies, then resumes. | [src/graph/builder.py](src/graph/builder.py) |
| `load_memory` | Loads the customer's saved preferences into state for the music agent's prompt. | [src/memory/store.py](src/memory/store.py) |
| `supervisor` | Routes to the music, invoice or help center agent, several in turn, or none (off-topic, greetings). Every handoff records a one-sentence reason. | [src/agents/supervisor.py](src/agents/supervisor.py) |
| `create_memory` | Picks out preferences the customer **stated** this turn and merges them into the saved profile. | [src/memory/](src/memory/) |

### Identity verification (human in the loop)

- **Accepted identifiers:** Customer ID, email address (case-insensitive) or phone number. Phone numbers are compared by digits only, so `+420 2 4172 5555` and `420241725555` match. If a phone number matches more than one customer, verification fails.
- **How the identifier is found:** a structured-output model call (Pydantic `IdentifierExtraction`) finds it in the message. The value must actually appear in what the customer typed, so a made-up ID can never verify anyone. If the model call fails, a pattern-match fallback is used.
- **Failure:** the customer is told the account wasn't found and the graph pauses for another try. The UI status shows *Waiting for verification*.
- **How the customer ID reaches the agents:** `verify_info` writes `customer_id` into the graph state after a successful lookup. The invoice tools receive it through LangGraph's `InjectedState`, which hides the argument from the model entirely: it doesn't appear in the tool schema, so the model can neither see it nor supply a different one. A test passes another customer's ID through the model and confirms it is ignored.
- **Data from other customers:** asking for another customer's invoice gives the same "not found on your account" answer as an invoice that doesn't exist. Ownership is checked in SQL (`InvoiceId AND CustomerId`).

### Preference memory

- After each answer, a structured-output model call (Pydantic `PreferenceExtraction`) picks out **explicit statements of taste** such as "I love jazz" or "AC/DC is my favourite". Questions ("Do you have rock?"), requests, dislikes and other people's taste are excluded, with examples in the prompt.
- **Merging happens in code, not in the model:** a case-insensitive set union. Existing preferences are never removed or rewritten.
- Preferences are stored per customer under the namespace `("memory_profile", "<customer_id>")`. By default they're in a SQLite file, so they survive a restart.
- In a new conversation, the music agent's prompt includes *"Known preferences: jazz, AC/DC"*, so it can tailor suggestions. Any catalog facts still come from a tool call.

### Help-center search (RAG)

Store policies aren't in the Chinook database, so they live in seven short help articles in [src/rag/docs/](src/rag/docs/): refunds and returns, file formats, downloads and devices, payment and pricing, account and privacy, contacting support, and gift cards. They are sample content written for this project and match the Chinook data (its five media types, 0.99 tracks and 1.99 videos).

```mermaid
flowchart LR
    Q[Customer question] --> V[Vector search<br/>ChromaDB, cosine]
    Q --> K[Keyword search<br/>BM25]
    V --> F[Reciprocal Rank Fusion]
    K --> F
    F --> P[Top 4 passages<br/>article, section, text]
    P --> A[Help Center agent<br/>answers only from them, names the source]
```

- **Indexing:** each article is split into one chunk per `##` section (31 chunks). Title and heading are indexed with the text, because they carry most of the meaning. The chunks are embedded and stored in a persistent ChromaDB collection in `CHROMA_DIR`. A fingerprint of the articles and the embedding model is stored with it, so the index is reused on restart and rebuilt only when an article or the model changes.
- **Embedding model:** by default `all-MiniLM-L6-v2` runs locally through ChromaDB's ONNX build: no API key, no cost, and an 80 MB download on first use (baked into the Docker image). Set `EMBEDDING_PROVIDER=openai` to use an OpenAI or Azure OpenAI embedding model, such as `text-embedding-3-small`, on the same endpoint and key as the chat model.
- **Hybrid search:** every question runs as a vector search (meaning: "money back" finds the refund article) and a BM25 keyword search (exact terms: "FLAC", "AAC", "PayPal"). Vector matches further than `RAG_MAX_DISTANCE` are dropped, so an unrelated question finds nothing rather than the "least bad" passage. The two rankings are merged with **Reciprocal Rank Fusion** (`score = Σ weight / (60 + rank)`): a passage found by both ranks highest, and the two score scales never need tuning against each other.
- **Grounded answers:** the help agent's first action is always a search. It answers only from the passages, names the article it used (*Source: Refunds and returns*), and says when the articles don't cover something instead of guessing. The supervisor may not state any policy the help agent didn't give.
- **Tracing:** in LangSmith each search is a `rag.retrieve` **retriever** run whose output is the passages as documents (text, article, section, which search found it, scores), with child runs `rag.vector_search`, `rag.keyword_search` and `rag.fusion`. So for any answer you can see exactly what it was based on.
- **Failure:** if the index or model can't load, the app still starts and logs a warning, and the help agent says the articles can't be searched right now. Music and invoice questions keep working.

### Anti-hallucination safeguards

- The **six grounding rules** from the brief appear in all four prompts ([src/agents/prompts.py](src/agents/prompts.py)), and a test checks this.
- Every tool returns the same JSON format: `status` (`ok`, `not_found`, `invalid_input` or `error`), `total_count`, `returned_count`, `truncated`, `results` and `message`. The prompts say exactly what to do for each status.
- **Totals come from SQL** (`SUM`) rather than from the model adding numbers up.
- Large results are sampled. A genre sample takes one track per artist before taking a second, and the totals are quoted.
- Name matching tries an exact match, then a partial match, then the closest spelling (`Led Zepelin` → Led Zeppelin, `acdc` → AC/DC). When the match wasn't exact, the agent says which name it used.

### Data safety

- **All SQL is constant text with bound parameters** (`sqlalchemy.text()` with `:name` parameters, and expanding parameters for `IN` lists). There is no string formatting or f-string anywhere in a query.
- Every numeric tool input is validated as an integer between 1 and 2³¹−1 before it is used.
- The end-to-end script records every statement the database runs and confirms that no customer text ever appears inside SQL text.

---

## Sample conversation

These replies are copied from a real run (`gpt-4o-mini`, 2026-12-20), shortened where marked with *(...)*. Azure `gpt-4o` gives the same answers in slightly different words.

> **Customer:** Hi, I'd like to see my invoices.
> **Assistant:** Hi! I can help with our music catalog, store policies, and your account, invoices and purchases. Before we start, I need to verify your identity: please share your Customer ID, the email address on your account, or your phone number.
> *(status: Waiting for verification)*
>
> **Customer:** My customer ID is 5
> **Assistant:** Thank you, František. You're verified as customer 5.
> **Assistant:** Here are your invoices:
> 1. Invoice ID: 361, Invoice Date: 2025-05-06, Total: 8.91, Billing City: Prague, Billing Country: Czech Republic
> 2. Invoice ID: 306, Invoice Date: 2024-09-05, Total: 16.86, Billing City: Prague, Billing Country: Czech Republic
> *(... 5 more, newest first)*
>
> **Customer:** What rock albums do you have?
> **Assistant:** Here are some rock albums from our catalog (this is a sample):
> 1. **For Those About To Rock We Salute You** by AC/DC
> 2. **Balls to the Wall** by Accept
> 3. **Big Ones** by Aerosmith
> *(... 7 more, each by a different artist)*
> There are a total of 117 rock albums in the catalog. Let me know if you'd like to see more!
>
> **Customer:** I really love jazz and AC/DC.
> **Assistant:** Here are some jazz tracks you might enjoy: *(... 5 tracks)* There are a total of 130 jazz tracks in the catalog. As for AC/DC, here are the albums available: For Those About To Rock We Salute You, Let There Be Rock.
> *(saved: jazz, AC/DC)*
>
> **Customer:** What's the weather today?
> **Assistant:** I'm sorry, but I can only help with our music store's catalog and your account, invoices, and purchases. If you have any questions related to those topics, feel free to ask!
>
> **Customer** *(new conversation)*: My ID is 99999
> **Assistant:** I couldn't find an account matching that customer ID. Please try again with a different identifier: your Customer ID, email address, or phone number.

---

## Testing

```bash
pytest tests/ -v
```

**225 tests, all offline.** They need no API key or network, except for downloading the Chinook file once. The agent and graph tests use scripted fake models, so they are fast and give the same result every time.

| File | Tests | Covers |
|---|---|---|
| `test_music_tools.py` | 34 | Every music tool: found, not found, invalid input, fuzzy names, truncation, **genre determinism**, valid JSON |
| `test_invoice_tools.py` | 25 | Every invoice tool: found, not found, invalid input, **date ordering (newest first)**, price ordering, exact totals, ownership, valid JSON |
| `test_db_utils.py` | 24 | Query execution, **phone normalisation**, integer validation, health check, download cache |
| `test_customers.py` | 15 | Lookup by ID, email (any case) and phone; ambiguous phone numbers; SQL injection attempts |
| `test_verification.py` | 17 | Identifier extraction, invented-ID rejection, fallback when the model fails |
| `test_agents.py` | 15 | Grounding rules in every prompt, routing, hidden customer ID, handoff reasons |
| `test_graph.py` | 14 | Interrupt and resume, failed then successful verification, attempt cap, memory save, load and merge, questions not saved, recovery after an error |
| `test_memory.py` | 10 | Set-union merge, never removing preferences, case-insensitive duplicates, per-customer scope, survives a restart |
| `test_ui.py` | 8 | Status messages, interrupt and resume in the UI, reset, separate sessions, friendly error |
| `test_llm_fallback.py` | 15 | Retry count, fallback only on temporary errors, a whole turn answered by the fallback, provider order, the request Claude receives |
| `test_tracing.py` | 13 | One trace per message, **masking of everything sent to LangSmith**, RAG retriever runs, unreachable LangSmith, step log fields and shared IDs |
| `test_rag.py` | 30 | Chunking, BM25, **keyword-only and vector-only matches found by the hybrid search**, fusion order, unrelated questions find nothing, index reused and rebuilt only on change, tool envelope, routing to the help agent |
| `test_masking.py` | 5 | Emails, phone numbers, card numbers and API keys masked in logs; IDs that embed a UUID left alone |

**Live checks with the real model.** These are not part of pytest, and each costs a few cents:

```bash
python scripts/eval_e2e.py --runs 3 --report docs/e2e_report.md     # scenarios E1-E20, R1-R4 (RAG) + SQL safety
python scripts/eval_routing.py --report docs/routing_report.md      # 18 labelled routing cases
python scripts/eval_flow.py                                         # the brief's six reviewer scenarios
python scripts/demo_trace.py                                        # tracing and forced-fallback demo
```

Latest results: [docs/e2e_report.md](docs/e2e_report.md) (25/25 on Azure `gpt-4o` with the help-center RAG; 21/21 before it; 63/63 over 3 runs on `gpt-4o-mini`) and [docs/routing_report.md](docs/routing_report.md) (18/18 on `gpt-4o-mini`, run before the fallback and tracing extension was added).

**Clean-machine check (2026-12-23).** A fresh GitHub Codespace, with the settings given as Codespaces secrets and no `.env`: `pip install -r requirements.txt`, `pytest` (193 passed, before the masking test was added), `scripts/checks/check_llm.py` (passed on Azure `gpt-4o`), then `docker build` and `docker run` with a full verify-then-invoices conversation. Details in [docs/e2e_report.md](docs/e2e_report.md#clean-machine-check-2026-12-23).

---

## Logging and observability

- **Structured logs:** each line is a JSON object written to the console and to `logs/agent_trace.jsonl`. The file rotates at 10 MB and keeps 5 old files. Events include verification results, tool calls (tool, status, counts), preferences saved, each finished turn (thread, agents used, waiting or not) and errors with stack traces.
- **Step log:** the same file also gets one line per step of a turn (graph node, model call, tool call), with `trace_id`, `step_number`, `step_name`, `agent`, `provider`, `attempt`, `status`, `latency_ms`, `tokens`, a shortened `input` and `output`, and `error`. To follow one message, filter the file by its `trace_id`. `status` is `success`, `retry`, `fallback_triggered`, `waiting_for_input` or `error`.
- **Masking:** emails, phone numbers, card numbers (Luhn-checked) and API keys are masked in every log line ([src/observability/masking.py](src/observability/masking.py)).
- **Errors:** an error during a turn is logged, the customer sees a friendly message, and the UI status shows *Error*. The conversation recovers on the next message.
- **LangSmith (off by default):** set `LANGSMITH_TRACING=true` and `LANGSMITH_API_KEY`. Each customer message becomes one trace named `support_query`, tagged with the agents and the provider that answered. Its ID is the `trace_id` in the log file. Emails, phones, card numbers and keys are masked before anything is sent; message text, names and invoice contents are still sent. If the key is missing or LangSmith can't be reached at startup, the app logs one warning and runs without tracing.
- **Model fallback (off by default):** set `ANTHROPIC_API_KEY`. If OpenAI times out, is rate limited or returns a server error, the call is retried with increasing waits and then sent to Claude. Other errors, such as a bad request or an invalid key, are raised straight away so they get fixed. A fallback shows up as `fallback_triggered` in the log, with the original error in `fallback_reason`.
- **Graph diagram:** `python scripts/export_graph.py` writes [docs/graph.mmd](docs/graph.mmd). Paste it into mermaid.live to view it.

---

## Project structure

```
app.py                    Entry point: logging, database check, graph, Gradio UI
src/
  config/settings.py      All settings from environment variables
  db/                     Chinook download + in-memory SQLite, query helper, customer lookups
  tools/                  Music, invoice and help-center tool functions (JSON envelope, fuzzy matching)
  rag/                    Help articles (docs/), chunking, BM25, embeddings, ChromaDB index, hybrid search
  agents/                 Prompts, LangChain tool wrappers, music/invoice/help agents, supervisor, handoffs
  llm/                    get_llm(): the only place model clients are created; retry and Claude fallback
  graph/                  State, verification, the parent graph, and send_message() for one turn
  memory/                 Preference schema, merge rule, store, extraction prompt
  observability/          JSON logging, step log, masking, LangSmith tracing
  ui/gradio_app.py        Chat page: sessions, interrupt/resume, reset, status
tests/                    225 offline tests (scripted fake models in tests/fakes.py)
scripts/                  Live evaluations, trace demo, Phase 1 checks, graph export
docs/                     Decisions log, evaluation reports, graph diagram
Dockerfile, .dockerignore, requirements.txt, .env.example
```

---

## Design decisions

The full list, including every prompt change found by live testing, is in [docs/decisions.md](docs/decisions.md). The main ones:

- **Verify first.** Every new conversation verifies before anything else, including catalog questions. The brief only requires verification for account data, but one rule is simpler to explain and test. The first prompt tells the customer what the assistant can help with.
- **The customer ID comes from state, never from text.** Only `verify_info` reads an identifier from the customer's message, and it writes the ID to state only after a database lookup succeeds. The invoice tools get it through `InjectedState`, which is stricter than putting the ID in a prompt message: the model never has the ID as something it could change.
- **Merge preferences in code.** A model is good at spotting preferences but can't be trusted to keep a list intact, so the set union is plain Python and unit-tested.
- **One client factory.** `get_llm()` is the only place a model client is created. The model, key, base URL and temperature all come from the environment.
- **Data access separate from the model.** Tools are plain functions that return JSON and can be tested without a model. The LangChain wrappers in `src/agents/tools.py` only adapt them.

---

## Limitations

- **Read-only.** There are no refunds, account changes or human handoff. Those requests get a "contact our support team" answer. The help agent explains the refund policy but can't issue a refund.
- **Sample help content.** The seven help articles were written for this project. The help agent is only as accurate as they are, and it says so when they don't cover a question.
- **In-memory conversations.** Conversation state is kept in memory, so restarting the app ends open conversations (saved preferences stay). A multi-instance deployment would need a shared checkpointer, such as Postgres.
- **Model variation.** Answers can vary slightly between runs. The routing and scenario evals are there to catch regressions after prompt changes.
- **Phone matching is exact on digits.** A number typed without its country code won't match.
- **Fallback not yet run against the live Claude API.** It is covered by offline tests of the retry logic and of the request Claude would receive. Run `python scripts/demo_trace.py` with both keys set to check it live.
