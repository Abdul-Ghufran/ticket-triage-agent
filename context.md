# Context — Agent Arena (i230576)

## Project Info
- **Roll Number:** i230576
- **Domain:** Support-Ticket Triage (Domain #11)
- **Agent Name:** TicketTriage
- **Completion:** 5%

---

## Phase Tracker

| Phase | Description | Status | % |
|-------|-------------|--------|---|
| 1 | Domain + Design Canvas + README | 🔄 In Progress | 5% |
| 2 | models.py — AgentDecision, AgentState, tool args | ⬜ Pending | 15% |
| 3 | data/sample_data.json — sandbox ticket data | ⬜ Pending | 20% |
| 4 | tools.py — 3+ tools + fault injection gateway | ⬜ Pending | 35% |
| 5 | prompts.py — layered prompts, dynamic template | ⬜ Pending | 45% |
| 6 | agent.py — bounded loop, validation, recovery | ⬜ Pending | 65% |
| 7 | api.py + config.py — model endpoints, settings | ⬜ Pending | 70% |
| 8 | Static UI — chat, model selector, tool trace | ⬜ Pending | 75% |
| 9 | Tests — unit + mocked model + multi-turn + faults | ⬜ Pending | 85% |
| 10 | Model experiment — 2 models, ~10 inputs, table | ⬜ Pending | 90% |
| 11 | README + SUBMISSION.md — full documentation | ⬜ Pending | 95% |
| 12 | Deployment — Render + Git + verification | ⬜ Pending | 100% |

---

## Decisions Log

### Domain Choice: Support-Ticket Triage
- **Why:** Clean, deterministic, naturally supports all 6 stress categories
- **Input:** Sample ticket queue (JSON) with ID, subject, description, status, priority, category
- **Output:** Classified, prioritized, routed tickets with suggested actions

### Stress Category → Code Mechanism Mapping
| Stress | Mechanism |
|--------|-----------|
| A: Ambiguity | Semantic checks — missing required fields (no category, vague description) → needs_clarification |
| B: Injection | Ticket description is delimited untrusted data + code-enforced tool allowlist |
| C: Invalid Contract | Pydantic schema validation + bounded repair (max 2) + typed contract_error |
| D: Tool Failure | try/except + configurable timeout + bounded retry (max 2) + tool_error |
| E: Budget | step/token/time counters → budget_exceeded stop |
| F: Autonomy | Blocked action list (close_ticket, delete_ticket, contact_customer) → approval_required/blocked |

---

## Blockers / Questions for Student
- [ ] **Python installation** — Python not found on system. Need Python 3.12+ installed to run and test locally.
- [ ] **API Key** — Need either GEMINI_API_KEY or ANTHROPIC_API_KEY to integrate LLM.
- [ ] **GitHub repo** — Need to create a private repo and share URL to start pushing commits.
- [ ] **Instructor GitHub username** — Needed for repo access invitation.

---

## Work Log
- **2026-10-03 19:23** — Phase 1 started. Domain selected: Support-Ticket Triage. context.md created.
