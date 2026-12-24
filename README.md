# SaaS Operations Agent

A local agentic AI demo that investigates **synthetic SaaS operating metrics** using **Python, Deep Agents, LangChain, Ollama, SQLite and read-only tools**.

**Dataset:** six synthetic months (July–December 2026). No company or customer data.

## Four modes

| Mode | Who chooses the next tool? | Who decides it is finished? |
| --- | --- | --- |
| `/costs A B` | Python (fixed sequence and one `if`) | Python |
| `/investigate A B [question]` | The LLM, after each observation | Python, from tool results |
| `/multiagent A B [question]` | A supervisor LLM delegates; each specialist LLM chooses its own tools | Python, from the specialists' tool results |
| Free chat | The LLM, guided by a skill when one applies | The LLM reports status with `write_todos`; Python validates it and checks skill-guided answers |

`/costs` is a **controlled workflow**. Its anomaly branch reacts to data, but the rule is ordinary code, so it is not presented as ReAct. It is predictable and needs no LLM.

`/investigate` is **autonomous within limits**. No code selects its tools. In exchange, its path can vary and it can fail, so its result is verified.

## Architecture

```text
agent.py (CLI)
  |
  +-- /costs --------> workflows.py   fixed steps, deterministic branch
  |
  +-- /investigate --> planning.py    LLM plan -> schema -> Python validation (3 attempts)
  |                       |
  |                    react.py       LLM -> tool -> observation -> LLM -> ...
  |                       |           completion guard (2 reminders)
  |                       |           limits: 10 model calls, 12 tool calls
  |                       +---------> status verified from tool results
  |
  +-- /multiagent ---> multiagent.py  supervisor -> Revenue / Cost specialists (see below)
  |
  +-- chat ----------> Deep Agents + write_todos + the same guard + session memory
  |                       +-- skills.py --> skills/financial-analysis/SKILL.md (on demand)
  |
  +--> tools.py (all arithmetic) --> SQLite (read-only)
```

### ReAct

The agent sees one tool result at a time and decides what is still missing. For example, `inspect_cost_category` needs a category name that appears in neither the request, the prompt, nor the tool description. The agent has to learn it from an earlier result:

```text
[TOOL CALL] compare_months: {'baseline': '2026-11', 'target': '2026-12'}
[OBSERVATION] compare_months: {... "largest_cost_increase_category": "ai_inference" ...}
[TOOL CALL] inspect_cost_category: {..., 'category': 'ai_inference'}
[REACT] inspect_cost_category used 'ai_inference', observed in compare_months
```

`[REACT]` is printed only when a call uses a value that an *earlier* turn revealed. Guessing the value in parallel does not count. If the call came after a guard reminder, the line says so.

### Planning

Small local models are unreliable at maintaining a to-do list, so `/investigate` does not ask them to:

1. The LLM proposes a plan through schema-constrained output. Each step names the evidence it needs.
2. Python validates step count, duplicates and ordering. Errors go back to the model, up to 3 attempts. If none is valid, the status is `PLANNING_FAILED` and no tool runs.
3. Step status comes from successful tool results for the requested months. The model cannot mark a step as done.
4. If the model answers too early, a guard names the missing *evidence*, not the tool to call, up to 2 times.
5. Anything still unresolved is reported as `[STATUS] INCOMPLETE` with its `[PROBLEM]` lines.

Free chat still uses `write_todos`. The guard sends the model back to unfinished tasks, and the CLI prints `[PLANNING FAILED]` if the plan is incomplete, malformed or has no successful data tool call behind it. Plans are cleared between questions so an old one cannot pass for a new one.

**Context size matters.** The Deep Agents prompt and tool schemas take about 4,070 tokens. Ollama loaded `qwen2.5:7b` with a 4,096-token window, which dropped instructions after the first turn and made the model repeat `write_todos` until it hit the recursion limit. The project therefore requests 16,384 tokens.

### Multi-Agent

```text
question
   |
routing (LLM) -- quotes the words that justify each specialist; Python checks the quotes
   |
SUPERVISOR (LLM) ---- own tools: profitability, monthly KPIs, cost breakdown
   |                                    ^
   | task(description, subagent_type)   | report + status + raw tool results
   v                                    |
   +--> REVENUE AGENT (LLM) ------------+
   |      compare_customer_metrics, get_monthly_kpis
   |                                    |
   +--> COST AGENT (LLM) ---------------+
   |      detect_cost_anomaly, get_cost_breakdown, inspect_cost_category
   v
consolidated report: "Confirmed data" / "Hypotheses" --> verified by Python
```

Delegation uses the `task` tool from Deep Agents' `SubAgentMiddleware`. It is attached to a lean LangChain agent instead of `create_deep_agent`, whose built-in prompt and file tools take about 4,000 tokens that a small local model needs for the task.

**Why this is delegation and not a sequence of functions**

- The supervisor model decides who is needed: both specialists, one, or none. No code maps questions to agents.
- It delegates by emitting a tool call with a brief it wrote. It can delegate in parallel, or again if a result is incomplete.
- Each specialist is a separate agent loop with its own prompt, tools and context. It sees its brief, not the user's question or the other specialist.
- The Cost Agent must react to what it finds: only an anomaly calls for inspecting a category, and the category name comes from the previous result.

Python does constrain the result. It rejects unjustified routing, requires findings from every specialist the supervisor chose, and enforces limits.

```text
[ROUTING] cost-agent: the question asks 'Which cost categories changed'
[DELEGATE] supervisor -> cost-agent: Analyze the cost categories for ...
  [cost-agent] [TOOL CALL] detect_cost_anomaly: {...}
  [cost-agent] [TOOL CALL] inspect_cost_category: {..., 'category': 'ai_inference'}
[RETURN] cost-agent -> supervisor (completed, 2 tool results): ...
```

**Evidence.** Specialists return their raw tool results along with their report. The final report is checked against those results, so the supervisor cannot introduce a figure that no tool returned. Statements about retention, churn or satisfaction are rejected unless they say the data is missing.

**Financial consistency.** Checking figures is not enough. "MRR growth of $600 compensated for the $710 increase in AI costs" uses only real figures and is false. [`consistency.py`](saas_ops/consistency.py) therefore checks conclusions:

1. Python combines both specialists' tool results and calculates whether the MRR change covered the largest category increase and the total cost increase. It also checks that the profit change matches. The supervisor receives the result, and it is printed as `Financial check` whenever both sides have evidence, whatever the model writes.
2. Sentences that say revenue covered costs, or that profit rose or fell, are compared with that calculation. A sentence that relates revenue to costs in a way Python cannot classify is rejected as well.
3. A rejected sentence, or one with a figure that no tool returned, goes back to the agent for revision, at most twice. If it survives, it is replaced with `[withheld: ...]` and the run is `INCOMPLETE`.
4. Each specialist may only report on its own area. An out-of-scope conclusion is withheld before the supervisor sees it and shown in the trace as `[WITHHELD]`.

**Budget.** One request uses at most 29 model calls: 3 routing attempts, 8 supervisor calls, and 3 delegations of 6 calls each. A typical full review uses 7 to 11 plus routing.

### Skills

A skill is a written procedure that the agent loads only when it needs it. The Financial Analysis skill lives in [`skills/financial-analysis/SKILL.md`](skills/financial-analysis/SKILL.md). It covers revenue, costs, anomalies, profitability, the limits of the evidence, and the report format. Free chat uses it through Deep Agents' own `SkillsMiddleware`; the other modes do not need it.

**Progressive disclosure**

1. **Discover.** Deep Agents finds the file and shows the model only the skill's name and description.
2. **Choose.** For each question, the model decides from that description whether a skill applies.
3. **Load.** Deep Agents adds the full `SKILL.md` to the conversation.
4. **Unlock.** The four comparison tools listed under `include_tools` in the file become visible. Until then the model cannot see them, and calling one fails.

An unrelated question stops at step 2, so the procedure and its tools take up no context.

**How to tell that a skill was really used.** The trace shows it, and Python derives it from the messages rather than from what the model says:

```text
[SKILL] selected and loaded /skills/financial-analysis/SKILL.md (1995 characters)
[TOOL CALL] compare_customer_metrics: {'baseline': '2026-11', 'target': '2026-12'}
[TOOL CALL] detect_cost_anomaly: {'baseline': '2026-11', 'target': '2026-12'}
[TOOL CALL] inspect_cost_category: {..., 'category': 'ai_inference'}
[TOOL CALL] calculate_profitability: {'baseline': '2026-11', 'target': '2026-12'}
[SKILL USED] financial-analysis
Skill tools: compare_customer_metrics -> detect_cost_anomaly -> ...
[SKILL CHECK PASSED]
```

The unlocked tools are the strongest evidence, because they cannot run unless the file was loaded. The final check confirms that the procedure was followed and applies the figure and consistency rules described below. Problems are sent back at most twice, then printed as `[SKILL PROBLEM]`. A conclusion that still contradicts the evidence is replaced with `[withheld: ...]`.

**Why the choice is a separate step.** Deep Agents normally expects the model to notice a matching skill and call `read_file` on it. `qwen2.5:7b` rarely does. On eight comparison questions it opened the skill for none with the default prompt, and for at most three after rewording. It looked up both months and did the subtraction itself. Asking the same model one small question ("does this message need one of these skills?") matched 10 of 11 comparison questions and none of 11 unrelated ones. Its choice is loaded through `pinned_skills`, a standard Deep Agents feature. The model can still open a skill with `read_file`, and a stronger model may not need the extra step.

**Scope.** The agent can read only the `skills/` folder, and cannot change it. To add a skill, create `skills/<name>/SKILL.md`. If it unlocks tools, add them to `SKILL_TOOLS` in [`skills.py`](saas_ops/skills.py).

| | What it is | Example here |
| --- | --- | --- |
| Tool | Code that does one thing and returns data | `detect_cost_anomaly` |
| Prompt | Instructions that are always present | "Never invent metrics" |
| Skill | A procedure loaded when a task needs it | `financial-analysis` |
| Subagent | A separate agent with its own context and tools | `cost-agent` |

### Financial accuracy

- All arithmetic happens in Python tools.
- `/investigate`, `/multiagent` and skill-guided chat answers reject `$`, `%`, decimal and three-digit-or-larger figures that no tool returned, even if the model calculated them correctly.
- Every `/investigate` and `/multiagent` report ends with a fixed statement that monthly totals do not confirm a root cause.

## Setup (Git Bash, Windows)

**Requires Python 3.11 or newer.** Check with `py -0p`.

```bash
py -3.11 -m venv .venv
source .venv/Scripts/activate
python -m pip install -r requirements.txt
ollama pull qwen2.5:7b
python -m saas_ops.db   # creates (or resets) the synthetic database
python agent.py
```

| Variable | Default | Purpose |
| --- | --- | --- |
| `OLLAMA_MODEL` | `qwen2.5:7b` | Any Ollama model with tool calling |
| `OLLAMA_NUM_CTX` | `16384` | Context window; lower it if GPU memory is short |
| `SAAS_DB_PATH` | `data/saas_demo.sqlite3` | Database location |

## Usage

```text
/costs 2026-11 2026-12
/investigate 2026-11 2026-12
/investigate 2026-08 2026-09 Why did operating costs increase?
/multiagent 2026-11 2026-12
/multiagent 2026-11 2026-12 Which cost categories changed, and is there an anomaly?
/multiagent 2026-11 2026-12 What was MRR in December 2026?
Why did our costs rise from November to December 2026?
```

From November to December, costs rose by **$792**, including **$710** from AI inference. The data does **not** show why AI inference costs rose.

## Tests and evaluation

```bash
python -m pytest -q
```

The test suite is deterministic and does not need Ollama. A scripted model replays tool calls through the real agent graph, covering workflow branches, missing months, plan validation, guard limits, delegation, context isolation, skill loading and scope, financial claims and failure reporting. It verifies the control logic, **not** the quality of an LLM's decisions.

The optional evaluation measures those decisions with the real model:

```bash
python -m saas_ops.evaluate                          # every /investigate case once
python -m saas_ops.evaluate --multiagent             # every /multiagent case once
python -m saas_ops.evaluate --skills                 # skill use in free chat
python -m saas_ops.evaluate --runs 3                 # pass rates over 3 runs
python -m saas_ops.evaluate --case hosting_increase  # one case
```

For `/investigate`, it reports whether each investigation completed, used the expected tools, needed reminders, and followed up on the observed category. Two cases have different correct categories, so always inspecting the same one fails. For `/multiagent`, it checks that the supervisor used exactly the specialists each question needs, including none for a simple lookup. Two cases ask whether revenue growth covered AI costs, once when it did not and once when it did. For `--skills`, three questions need the skill and three do not, so an agent that always loads it, or never does, fails. The evaluation uses a temporary database and exits with an error if a run is incomplete, misses an expected tool, picks the wrong specialists or makes the wrong skill choice.

## Limitations

- Results depend on the model. The evaluation has three `/investigate`, six `/multiagent` and six skill cases, so it is a smoke test rather than a benchmark.
- The figure check confirms that a number exists in the evidence, not that it is described correctly. Bare integers below 100 are not checked.
- Causal wording is discouraged by the prompt and countered by the fixed limitation, but it is not validated. Read explanations as hypotheses.
- In free chat, `qwen2.5:7b` often does the work but never updates `write_todos`, even after two reminders. The CLI then prints `[PLANNING FAILED]` above an answer that may be correct. Use `/investigate` when a verified plan matters.
- In free chat, task completion is still self-reported. The validator checks that a data tool succeeded, not that every task was done.
- The skill choice can be wrong. If the model skips the skill, free chat answers from single-month lookups, and its figures and conclusions are not checked. The CLI prints `[SKILL INFO] No skill was used.`
- The check for retention, churn and satisfaction matches keywords in English and Spanish. It can miss a paraphrase or reject a harmless sentence.
- Claim checking reads English and some Spanish sentences with rules, not full language understanding. An unusual false profit claim or one split across sentences can be missed, and a true sentence can be sent back for rewording. The printed `Financial check` does not depend on it.
- A correct conclusion may still appear under "Hypotheses" even though the evidence confirms it.
- Financial conclusions are checked in `/multiagent` and in skill-guided chat answers. `/investigate` checks only figures.
- All agents use the same local model, so specialization comes from prompts, tools and context. On one GPU, parallel delegation saves little time.
- Session memory is in-process and is lost on exit. The slash commands do not share it.
- `/investigate` supports four kinds of evidence. Both `/investigate` and `/multiagent` compare exactly two months.

## Next steps

- [ ] Persist conversation memory between sessions.
- [ ] Extend the evaluation with more cases, models and causal-claim checks.
- [ ] Record a CLI demo.

Built as an educational portfolio project, not a production financial reporting system.
