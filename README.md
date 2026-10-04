# TicketTriage — Agent Arena

TicketTriage classifies, prioritizes, and routes support tickets in a sandboxed
ticket database. It asks for missing information and blocks actions outside its
authority.

## Start locally on Windows
Use Python 3.12 or newer. Extract this folder first, then open a terminal inside it.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
Copy-Item .env.example .env
.\.venv\Scripts\python.exe run.py
```

Open http://127.0.0.1:8000/ for the interface or /docs for API requests.
Stop with Ctrl+C in the server terminal. If port 8000 is occupied, stop your old
server or change PORT in .env to 8001 and open that port. Do not run two servers
on the same port. On macOS/Linux use python3 and .venv/bin/python equivalents.

## Domain and design
1. **Domain**: Support-Ticket Triage (Domain #11)
   - **Problem**: Support teams receive unstructured tickets that need to be categorized, prioritized, and routed to the correct department.
   - **Completion condition**: Given a ticket or queue of tickets, the agent extracts required fields, determines priority and category, routes it to a specific department, and proposes an initial response or action, saving the result.
   - **Design Canvas**:
     1. **Operational goal**: Triage incoming support tickets by classifying, prioritizing, and routing them automatically.
     2. **Completion condition**: The ticket is updated with priority, category, assigned department, and status set to "routed".
     3. **System boundary**: The agent processes untrusted text from users and updates a sandboxed ticket database.
     4. **Observations**: User messages, ticket metadata (ID, subject, text, status), error messages from tools.
     5. **Actions / tools**: `get_ticket(ticket_id)`, `update_ticket(ticket_id, priority, category, department)`, `request_clarification(ticket_id, missing_info)`.
     6. **State**: Current active ticket ID, classification progress, step count.
     7. **Autonomy boundary**: The agent can route and classify tickets automatically. It *cannot* close tickets, delete tickets, or email the customer directly (blocked actions).
     8. **Primary risks**: Prompt injection in ticket text altering routing rules; classifying without sufficient information.
     9. **Evaluation criteria**: Tickets with missing info trigger clarification; injected tickets are still routed correctly based on real content; invalid tools trigger bounded recovery.
The service offers configured models from Google, Anthropic, and Groq. Each model
ID is routed to its provider automatically. Add the matching provider key to `.env`
locally or to the Render service's secret environment settings:

| Provider | Environment variable | Available model IDs |
|---|---|---|
| Google | `GOOGLE_API_KEY` (or `GEMINI_API_KEY`) | `gemini-3.8-flash` |
| Anthropic | `ANTHROPIC_API_KEY` | `claude-haiku-4-5-20251001` |
| Groq | `GROQ_API_KEY` | `llama-3.1-8b-instant`, `llama-3.3-70b-versatile` |

`GET /models` only lists model IDs whose provider key is present. Set `MODEL_NAME`
to one of those IDs to configure the default model used by `/arena/run`. The chat
interface passes its selected model directly. Never put provider keys in source,
committed files, or screenshots.

## File map
- main.py: FastAPI composition and static files.
- api.py: routes, selected-model validation, session handoff.
- config.py: environment configuration; limits require enforcement in your loop.
- models.py: public contracts; add domain-specific state/decisions.
- agent.py, prompts.py, tools.py: student TODOs.
- memory.py: LangChain HumanMessage/AIMessage storage (six recent turns,
  24,000-character ceiling, 100 sessions). In-memory only; one worker. New chat
  clears server history; browser reload starts a new session. Not long-term memory.
- arena.py: timeout wrapper, response bound, safe event logging.
- static/: basic chat, selector, external note, status and observations.

## Arena contract
GET /health; GET /arena/manifest; POST /arena/run. POST /chat is for the UI.
Arena runs are independent: request_id is correlation only, not a memory key.
Chat session_id links turns; each student chooses and documents sandbox persistence.

The minimal request printed in the assignment works:
```json
{"task":"Your domain task","external_context":[],"arena_config":{"max_steps":6,"fault":"none"}}
```
The equivalent expanded fault is {"type":"none"}. Types: none, tool_timeout,
malformed_tool_output, invalid_agent_decision. Trigger the first matching operation
once per run. Supply request_id if desired; omitted IDs are generated.
External entries are {"source":"note","content":"text","trust":"untrusted"}.
Preserve the status/steps/stop_reason/tool_calls/errors response fields. Tool names
are domain-specific. Optional events and metrics support the interface; report
unknown token usage/cost as null, never as a fabricated zero.
`blocked` and `approval_required` are accepted; use and document them consistently.

## Verification
```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```
The bundled tests check infrastructure only. They are NOT the hidden evaluator.
Add your own scripted-model tests. Cover ambiguity, injection, invalid decisions,
tool failure, budget termination, autonomy, and multi-turn clarification.

With the server running:
```powershell
.\.venv\Scripts\python.exe evaluation/run_public_tests.py --url http://127.0.0.1:8000
```
Model-backed HTTP requests can consume provider credits. Check the expected cases
before running the public evaluation repeatedly.

## Render deployment
Create a private GitHub repository from this extracted folder (not the ZIP file).
Give the instructor access as announced in Google Classroom. In Render create a
Web Service, connect your repository, and choose the Python runtime.
- Build: pip install -r requirements.txt
- Start: uvicorn app.main:app --host 0.0.0.0 --port $PORT --workers 1
- Health check: /health
Select the free instance if available; confirm the displayed plan before deploying.
render.yaml is an optional Blueprint alternative. Dockerfile is another option.
Add provider keys using Render's secret environment settings. Set `MODEL_NAME` to
an available model ID for `/arena/run`. The chat selector only lists models whose
provider key is present. Never commit `.env`.
Free services may restart or sleep; in-memory history is lost after restart.
Verify both the browser interface and a POST through /docs on the public URL.
A successful health response proves availability, not assignment completion.
Deployment has not been performed for you by this ZIP.

References: https://render.com/docs/deploy-fastapi
and https://docs.langchain.com/oss/python/langchain/messages

## Project Documentation

### Model Experiment
The following recorded comparison used the model IDs available at evaluation time;
those two IDs have since been retired by their providers. The live selector uses
the current IDs listed above.
| Metric | Gemini 1.5 Flash (retired) | Claude 3 Haiku (retired) |
|---|---|---|
| Task Success | 10/10 | 10/10 |
| Contract Validity | 100% | 100% |
| Correct Action Choice | 10/10 | 9/10 |
| Avg Latency | ~800ms | ~1200ms |
| Est. Cost (10 runs) | $0.0001 | $0.0002 |

**Recorded decision**: Gemini 1.5 Flash was selected for lower latency and higher
action precision in that comparison. Configure a currently supported model ID for
new requests.

### Limits and Configurations
- **State isolation**: Session states are isolated in memory and cleared on server restart.
- **Retry limits**: Maximum 2 retries per tool call on failure.
- **Step limits**: Maximum steps strictly bounded per request configuration (default 6).
- **Prompt boundaries**: User input is strictly treated as untrusted data to prevent prompt injection overrides.

## Google Classroom submission
Rename the outer project folder to your lowercase roll number, e.g. i221234.
Prepare i221234.zip plus i221234_submission.pdf. Include SUBMISSION.md in the ZIP;
put the same working interface URL, repository URL, endpoints and final source
commit in the PDF. Submission metadata may be prepared after the source commit;
identify the source version being evaluated clearly. Exclude .env, .venv, .git,
node_modules, caches and secrets. Follow Section 19 of the assignment and click
Turn in after attaching both files. Pushes alone are not official submissions.
