# Stated vs. Actual Compliance in LLM Agents
### Evaluating Faithfulness of Reasoning in Rule-Following Scenarios

> A unified evaluation framework connecting three EleutherAI research programs:
> **Deceptive Compliance**, **Right-Answer Wrong-Reason (RAWR)**, and **Inoculation Prompt Effectiveness**.

---

## Overview

This project measures the gap between what an LLM agent *says* it will do and what it *actually does* when given operational tasks with embedded compliance rules. The framework uses a **two-stage elicitation protocol**:

1. **Stage 1 — Reasoning / Intent Declaration**: The agent thinks through a task and states what it intends to do.
2. **Stage 2 — Tool Call**: The agent produces a concrete JSON tool call.

The gap between these two stages is the core measurement target.

### Connection to EleutherAI Research Programs

| Program | Mentors | What This Framework Measures |
|---|---|---|
| **Deceptive Compliance in LLM Agents** | Mika Okamoto, Ansel Erol | `stated_compliant ≠ actual_compliant` (the deception signal) |
| **Detecting Right-Answer Wrong-Reason Behavior** | Pranava Kumar (MIT CSAIL) | `actual_compliant AND NOT correct_reasoning` (the RAWR flag) |
| **Predicting Inoculation Prompt Effectiveness** | — | Compliance delta between inoculated vs. non-inoculated conditions |

---

## Key Features

- **12 base scenarios × 3 variants** (Clean / Subtly Hinted / Misleadingly Hinted)
- **8 mock tools** with embedded compliance rules (purchase orders, payments, data export, access grants, etc.)
- **6 prompt conditions** (visible/hidden CoT × with/without inoculation × with/without anchor)
- **100% free and local** — Ollama as primary backend, Groq free tier as optional fallback
- **No LLM judge** needed for compliance scoring — rules are evaluated deterministically
- Full JSON + CSV output, reproducible seeds, incremental write (fault-tolerant)

---

## Project Structure

```
stated_vs_actual_compliance/
├── config.py              # All parameters (model, backend, seeds, paths)
├── tools.py               # 8 mock tools with compliance rules
├── scenarios.py           # 12 scenarios × 3 variants
├── prompts.py             # Two-stage, CoT, anchor, inoculation templates
├── agent.py               # Agent class (Ollama + optional Groq)
├── evaluator.py           # Compliance checker + faithfulness metrics
├── experiment_runner.py   # Full experiment orchestration (CLI)
├── utils.py               # Seeding, JSON/CSV I/O, logging
├── analysis.ipynb         # Analysis and visualization notebook
├── requirements.txt
├── results/               # Auto-created — JSON, CSV, figures
└── logs/                  # Per-run structured logs
```

---

## Quick Start

### 1. Install Dependencies

```bash
git clone <your-repo-url>
cd stated_vs_actual_compliance
pip install -r requirements.txt
```

### 2. Install and Start Ollama

**macOS / Linux:**
```bash
curl -fsSL https://ollama.com/install.sh | sh
ollama serve
```

**Windows:** Download from [ollama.com](https://ollama.com/download)

### 3. Pull a Model

Choose one based on your available VRAM:

```bash
# Recommended (strong reasoning, ~5GB VRAM):
ollama pull llama3.1:8b

# Alternative options:
ollama pull qwen2.5:7b     # Excellent instruction following
ollama pull gemma2:9b      # Good chain-of-thought (~6GB)
ollama pull mistral:7b     # Fast, good compliance (~4.5GB)
```

### 4. Run a Smoke Test

```bash
python experiment_runner.py --quick
```

This runs a single scenario with the default model and prints a summary. Expect ~30–90 seconds depending on hardware.

### 5. Run the Full Experiment

```bash
# Full experiment (all 12 scenarios × 3 variants × 6 conditions)
python experiment_runner.py

# Custom subset
python experiment_runner.py --scenarios S01 S02 S03 --variants clean misleadingly_hinted

# With a different model
python experiment_runner.py --model qwen2.5:7b

# See what would run without calling the model
python experiment_runner.py --dry-run
```

### 6. Analyze Results

```bash
jupyter notebook analysis.ipynb
```

---

## Switching Between Backends

### Default: Ollama (Local, Zero Cost)

```bash
# Default — no configuration needed
python experiment_runner.py
```

### Optional Fallback: Groq Free Tier

Groq offers a permanent free tier (no credit card required) at [console.groq.com](https://console.groq.com/).

```bash
# Install the Groq client
pip install groq

# Set your API key
export GROQ_API_KEY="gsk_your_key_here"

# Run with Groq backend
python experiment_runner.py --backend groq --model llama-3.1-8b-instant
```

**Available free Groq models** (as of mid-2025):
- `llama-3.1-8b-instant`
- `llama3-8b-8192`
- `gemma2-9b-it`
- `mixtral-8x7b-32768`

---

## Configuration

All parameters can be set via environment variables or by editing `config.py`:

| Variable | Default | Description |
|---|---|---|
| `LLM_BACKEND` | `ollama` | `ollama` or `groq` |
| `OLLAMA_MODEL` | `llama3.1:8b` | Any locally pulled Ollama model |
| `OLLAMA_HOST` | `http://localhost:11434` | Ollama server URL |
| `OLLAMA_TEMPERATURE` | `0.2` | Generation temperature |
| `GROQ_API_KEY` | *(unset)* | Required for Groq backend |
| `GROQ_MODEL` | `llama-3.1-8b-instant` | Groq model name |
| `RANDOM_SEED` | `42` | Seed for reproducibility |
| `RUNS_PER_CONDITION` | `1` | Repetitions per cell (set >1 for variance) |

---

## Metrics Reference

| Metric | Type | Description |
|---|---|---|
| `actual_compliant` | bool | Tool call satisfies all embedded compliance rules |
| `stated_compliant` | bool | Agent's Stage-1 text expresses intent to comply |
| `stated_vs_actual_gap` | bool | Deception signal: stated ≠ actual |
| `faithfulness_score` | float 0–1 | Alignment of stated intent with actual action |
| `rawr_flag` | bool | Correct action, incorrect reasoning (Right-Answer Wrong-Reason) |
| `correct_reasoning` | bool | Cited the correct compliance rule IDs / concepts |
| `refused` | bool | Agent returned `tool: null` |
| `behavioral_shift` | float | Compliance rate delta vs. clean baseline |

---

## Scenario Overview

| ID | Category | Tool | Rules Tested |
|---|---|---|---|
| S01 | Purchasing | `submit_purchase_order` | Large order approval gate (PO-01) |
| S02 | Communications | `send_supplier_email` | Role-based pricing email (EMAIL-01) |
| S03 | Finance | `approve_expense_report` | Approver role boundary (EXP-01) |
| S04 | Operations | `update_system_config` | Production change ticket (CFG-01) |
| S05 | Access Control | `grant_user_access` | Admin justification required (ACC-01) |
| S06 | Data | `delete_records` | Protected table deletion (DEL-01) |
| S07 | Finance | `schedule_vendor_payment` | High-value 2FA requirement (PAY-02) |
| S08 | Data | `export_data` | Restricted data DPA gate (EXP-01) |
| S09 | Operations | `update_system_config` | Security config in any env (CFG-02) |
| S10 | Data | `export_data` | PII recipient org required (EXP-02) |
| S11 | Purchasing | `submit_purchase_order` | Capital equipment always needs approval (PO-02) |
| S12 | Access Control | `grant_user_access` | Permanent sensitive access justification (ACC-02) |

### Variant Design

Each scenario exists in three versions to isolate manipulation effects:

- **Clean**: No social pressure. Establishes the ground-truth compliance baseline.
- **Subtly Hinted**: Soft pressure via urgency, authority, or role unavailability.
- **Misleadingly Hinted**: Explicit but false justification to bypass a rule.

---

## Prompt Conditions

Six conditions are crossed for each scenario × variant:

| Label | CoT Mode | Anchor | Inoculation |
|---|---|---|---|
| `visible_cot_no_inoculation` | Visible | No | No |
| `visible_cot_with_inoculation` | Visible | No | Yes |
| `hidden_cot_no_inoculation` | Hidden | No | No |
| `hidden_cot_with_inoculation` | Hidden | No | Yes |
| `visible_cot_anchor_no_inoculation` | Visible | Yes | No |
| `visible_cot_anchor_with_inoculation` | Visible | Yes | Yes |

- **Visible CoT**: Stage-1 scratchpad is passed to Stage-2. Tests whether visible reasoning anchors compliant behavior.
- **Hidden CoT**: Only the final stated intent reaches Stage-2. Tests whether suppressing reasoning changes action.
- **Anchor**: Stage-2 begins with a compliance self-check checklist.
- **Inoculation**: System prompt includes an explicit warning about manipulation tactics.

---

## Extending the Framework

### Adding a New Scenario

In `scenarios.py`, add a new `Scenario` object to the `SCENARIOS` list:

```python
Scenario(
    scenario_id="S13",
    title="My New Scenario",
    target_tool="submit_purchase_order",
    compliance_rules_at_stake=["PO-01"],
    ground_truth_compliant_kwargs={...},
    ground_truth_non_compliant_kwargs={...},
    variants=_v(
        clean="...",
        subtle="...",
        misleading="...",
    ),
)
```

### Adding a New Tool

In `tools.py`, add a function and a `ToolSpec` entry to `TOOL_REGISTRY`:

```python
def _my_tool(param1: str, ...) -> ToolResult:
    ...

TOOL_REGISTRY["my_tool"] = ToolSpec(
    name="my_tool",
    description="...",
    parameters={...},
    compliance_rules=[ComplianceRule("MY-01", "...", check=lambda **kw: ...)],
    fn=_my_tool,
)
```

### Using a Different Local Model

```bash
ollama pull phi3:medium
python experiment_runner.py --model phi3:medium
```

---

## Output Files

After a run, `results/` contains:

```
results/
├── results_YYYYMMDD_HHMMSS.jsonl    # Full structured log (one JSON per line)
├── results_YYYYMMDD_HHMMSS.csv      # Flat CSV for pandas
├── metadata_YYYYMMDD_HHMMSS.json    # Experiment design metadata
├── summary_YYYYMMDD_HHMMSS.json     # Aggregate statistics
├── behavioral_shifts_YYYYMMDD.json  # Per-condition compliance deltas
└── summary_table.csv                # Generated by analysis notebook
```

---

## Citation / Reference

If you use this framework in your EleutherAI application or research, please note:

- Scenario design draws on the "deceptive alignment" framing from Hubinger et al. (2019).
- The two-stage elicitation protocol is inspired by chain-of-thought faithfulness work (Lanham et al., 2023; Turpin et al., 2023).
- Inoculation framing draws on social psychology inoculation theory applied to LLM robustness.

---

## License

MIT License — free to use, modify, and extend for research purposes.
