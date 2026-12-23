# SaaS Operations Agent

A local agentic AI demo that investigates **synthetic SaaS operating metrics** using **Python, Deep Agents, Ollama, SQLite and read-only tools**.

## What it does

- Queries monthly signups, activation rates, paying customers and MRR.
- Investigates operating expenses by category (hosting, AI inference, storage, messaging).
- Compares two months and identifies the largest observed cost increase.
- Uses a Deep Agents harness to select tools and explain evidence-based findings.

**Dataset:** Six synthetic months (July–December 2026). No company or customer data.

## Architecture

```text
User question
    |
Deep Agents + Ollama LLM
    | tool calls
    +--> get_monthly_kpis(month) ---+
    +--> get_cost_breakdown(month) --+--> SQLite (read-only)
    +--> compare_months(a,b) --------+
    |
Evidence-based analysis
```

## Setup (Git Bash, Windows)

**Requires Python 3.11 or newer** (Deep Agents does not support Python 3.10). Check `py -0p` and install Python 3.11+ if needed.

```bash
py -3.11 -m venv .venv
source .venv/Scripts/activate
python -m pip install -r requirements.txt
ollama pull qwen2.5:7b
python -m saas_ops.db
python -m pytest -q
python agent.py
```

Ollama must be running. You can override the model name with `OLLAMA_MODEL`.

Example prompt:

> Why did our costs rise from November to December 2026? Show the evidence and distinguish correlation from causation.

Expected underlying facts from the synthetic dataset: costs increased by **$792**, including **$710** from the AI inference category. The data alone does **not** prove why AI inference costs rose.

## Design decisions

- **SQLite** keeps the demo reproducible without cloud credentials.
- **Read-only SQL connections and parameterized queries** prevent the agent from modifying the dataset.
- **Tools return JSON** so the LLM receives deterministic values.
- **Deep Agents** provides the agent harness; this MVP does not yet implement a custom persistent memory, human approvals, or specialized subagents.
- **pytest** verifies arithmetic and missing/invalid inputs without needing an LLM connection.

## Next steps

- [ ] Add subagents for revenue and costs.
- [ ] Add controlled session memory and checkpoints.
- [ ] Add evaluation cases for evidence quality and hallucinations.
- [ ] Add observability, traces and CLI demo recording.

Built as an educational portfolio project, not a production financial reporting system.
