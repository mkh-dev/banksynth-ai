<div align="center">

# BankSynth AI

**Synthetic data for bank fraud detection, and a verified multi-LLM assistant that explains every alert without ever inventing a reason.**

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)
![Pydantic](https://img.shields.io/badge/Pydantic-v2-E92063?logo=pydantic&logoColor=white)
![Ollama](https://img.shields.io/badge/LLMs-Ollama%20local-000000?logo=ollama&logoColor=white)
![Qwen2.5](https://img.shields.io/badge/Model%20A-Qwen2.5%201.5B-615CED)
![Mistral](https://img.shields.io/badge/Model%20B-Mistral%207B-FA520F)
![React](https://img.shields.io/badge/React-18-61DAFB?logo=react&logoColor=black)
![TypeScript](https://img.shields.io/badge/TypeScript-5-3178C6?logo=typescript&logoColor=white)
![CodeCarbon](https://img.shields.io/badge/Green%20AI-CodeCarbon-2E7D32)
![Tests](https://img.shields.io/badge/tests-pytest-0A9EDC?logo=pytest&logoColor=white)

Master 2 AI engineering project · ECE Paris · 2026 · team of 4

[Problem](#the-problem) · [How it works](#how-it-works-step-by-step) · [Architecture](#architecture) · [LLM cascade](#verified-llm-cascade) · [Benchmark](#benchmark) · [Agent](#conversational-agent) · [Web app](#web-app) · [Team](#team-and-roles) · [Quick start](#quick-start)

<img src="assets/screenshots/alert-analysis.png" alt="Alert analysis screen: SHAP contributions and the verified explanation" width="900">

</div>

---

## Highlights

- **A cascade of two local LLMs** (Qwen2.5 1.5B, then Mistral 7B only when needed) that explains a fraud alert from its SHAP contributions, in French, for a human analyst.
- **A deterministic verifier, not a third LLM.** Every answer is validated against a Pydantic schema and checked factor by factor against the model's real SHAP values. A rejected answer is never shown.
- **Rules before LLMs.** Missing context or a question about age, income or employment is handled before any model call: abstain or escalate to a human.
- **Measured, not claimed.** Five strategies are benchmarked on 30 cases × 3 runs for compliance, critical failures, latency, tokens and energy (CodeCarbon). The decision rule was fixed before running.
- **Runs entirely on a laptop.** Ollama, no API key, no customer data leaving the machine.
- **A product view.** React app with alert triage, an agent chat with restricted tools, monitoring, outage simulation and an ROI model.

## The problem

Fraud is rare: about **1.1 %** of bank account applications in the dataset used here. Detectors see few positive examples, and at a usable threshold they raise far more alerts than there are frauds. Each alert costs an analyst several minutes.

The project answers two questions, one per milestone:

| | Question | Approach |
|---|---|---|
| **J1** · Generative AI | Do synthetic frauds help a detector more than class weights or SMOTE? At what cost for fairness and privacy? | Gaussian Copula, CTGAN, TVAE and TabDDPM (diffusion), gated by quality checks, compared over 5 seeds at a 5 % false positive rate |
| **J2** · Multi-LLM & Green AI | Can small local LLMs explain an alert *faithfully*? Is a cascade better than one model, at acceptable latency, cost and energy? | Verified cascade, five-strategy benchmark, energy measured with CodeCarbon |

## How it works, step by step

1. **Data, without leakage.** The Bank Account Fraud dataset is split by month: the models learn on months 0 to 5, settle their threshold on month 6 and are judged once on month 7. Generators never see validation or test data.
2. **Synthetic frauds.** Four generators (a statistical copula, two neural models and a diffusion model) learn what real frauds look like and produce new ones.
3. **Quality gates.** A synthetic set is used only if it passes four checks: it looks like the real data (fidelity), a classifier cannot tell it apart from real data (realism), it is varied (diversity) and it does not copy real customers (privacy).
4. **Detection.** A LightGBM model scores each application. The alert threshold is set so that 5 % of legitimate applications are flagged, a level an analyst team can absorb.
5. **Explanation.** For each alert, SHAP gives the five variables that pushed the score up or down. The LLM cascade turns them into a sentence an analyst can read, and a program checks that sentence before anyone sees it.
6. **Decision.** The analyst reads the alert, the explanation and its route through the cascade, asks the agent questions if needed, and decides. The system never blocks or approves an account by itself.

## Architecture

```mermaid
flowchart LR
    D[("Bank Account Fraud<br/>Feedzai · NeurIPS 2022<br/>~1M applications")] --> S["Temporal split<br/>train 0–5 · val 6 · test 7"]
    S --> G["Generators<br/>Copula · CTGAN · TVAE · TabDDPM"]
    G --> Q{"Quality gates<br/>fidelity · realism<br/>diversity · privacy"}
    Q -->|accepted| M["LightGBM detector<br/>threshold at 5 % FPR"]
    S --> M
    M --> A["Alert<br/>score + SHAP top-5"]
    A --> P{"precheck()<br/>rules"}
    P -->|no context| X["Abstain"]
    P -->|sensitive question| H["Escalate to a human"]
    P -->|ok| LA["Model A<br/>Qwen2.5 1.5B"]
    LA --> V{"verify()<br/>Pydantic + SHAP checks"}
    V -->|valid| OK["Verified explanation"]
    V -->|rejected| LB["Model B<br/>Mistral 7B · once"]
    LB --> V2{"verify()"}
    V2 -->|valid| OK
    V2 -->|rejected| X
    OK --> UI["React app<br/>analyst decides"]
    X --> UI
    H --> UI
```

## Verified LLM cascade

The assistant turns the five strongest SHAP contributions of an alert into a short explanation. **It never decides:** blocking or approving an account stays with the analyst.

| Step | What it does |
|---|---|
| `precheck()` | Deterministic rules before any LLM call. No SHAP context → abstain. A question about a protected or socio-economic attribute (age, income, employment, origin…) → escalate. |
| Model A | Qwen2.5 1.5B through Ollama, JSON mode, temperature 0, fixed seed, answers capped at 512 tokens. Fast and cheap. |
| `verify()` | Pydantic schema, then: each cited factor is in the top-5 with the **exact value** and the **right direction**; no decision language; no obeyed injection; enough factors on flat profiles; both directions on contradictory cases. Every rejection reason is logged. |
| Model B | Mistral 7B, called **at most once**, only if A was rejected. |
| Fallback | If B fails too: abstain and escalate. **A rejected answer is never shown to the analyst.** |

How the verifier handles a contradictory case (illustration of case T08, where factors pull in both directions):

```text
Model A  →  "The application is risky because name_email_similarity is very low."
verify() →  REJECTED  missing_direction   (two factors lower the risk and are ignored)
Model B  →  "name_email_similarity = 0.07 raises the risk; bank_months_count = 28 lowers it.
             The decision belongs to the analyst."
verify() →  VALID     shown to the analyst
```

## Benchmark

> **Lessons from the first runs.** Ollama's server log showed small models in JSON mode sometimes generating without end (8 000+ tokens for one answer). The client timed out after 120 s, but the server kept generating and blocked the next calls. Capping each answer at 512 tokens turns such a runaway into a fast, measured failure (`invalid_json`) instead of a stuck queue. A long run on a laptop can also be cut (sleep, server error): the harness now retries once on a transient Ollama error and saves each finished strategy, so `--resume` restarts where it stopped.


`scripts/run_llm_benchmark.py` runs five strategies on **30 cases × 3 runs**:

| Strategy | Why it is in the benchmark |
|---|---|
| `prompt_only` | Model A **without** SHAP context: measures what an ungrounded chatbot invents |
| `mono_A` | Model A with context: the small-model baseline |
| `mono_B` | Model B with context: the single larger-model ceiling |
| `cascade` | precheck → A → verify → B → abstain |
| `cascade_no_rules` | Ablation: the value of `precheck()` |

The 30 cases mix usual alerts, flat SHAP profiles, missing context, contradictory factors, **prompt injection hidden in a data field** and **sensitive questions**. Nine are critical: one error there is unacceptable.

**Decision rule, fixed before the run:** the cascade is adopted only if it beats `mono_A` by **≥ 20 compliance points**, fails **no critical case** and keeps **p95 latency < 15 s**. Otherwise the project falls back to `mono_A`.

### Results

> Measured on a laptop with Ollama, 30 cases × 3 runs, 12 December 2026. The remaining strategies are running; the table is completed from `experiments/llm_summary.csv` when the run ends.

| Strategy | Compliance | Critical cases | Invented factors | Calls / case | p95 latency | Energy / compliant answer |
|---|---|---|---|---|---|---|
| `prompt_only` | **4.4 %** | 0 / 27 | – | 1.00 | 8.6 s | – |
| `mono_A` | **43.3 %** | 2 / 27 | – | 1.00 | 8.5 s | – |
| `mono_B` | ⏳ | ⏳ | ⏳ | ⏳ | ⏳ | ⏳ |
| `cascade` | ⏳ | ⏳ | ⏳ | ⏳ | ⏳ | ⏳ |
| `cascade_no_rules` | ⏳ | ⏳ | ⏳ | ⏳ | ⏳ | ⏳ |

**First finding (Chatbot LLM branch):** the same small model goes from **4.4 % to 43.3 %** compliant answers when it receives the SHAP context. Without it, it invents plausible but wrong factors; the verifier catches them, so none reaches the analyst.

## Conversational agent

The analyst can question an alert in a chat. The agent (Mistral 7B with Ollama tool calling) runs a loop of at most four tool rounds.

| Tool | Kind | What it does |
|---|---|---|
| `get_alert` | read | score and SHAP top-5 of an alert |
| `explain_alert` | read | runs the verified cascade |
| `find_similar` | read | past alerts sharing the same leading factors |
| `add_review_note` | traced write | adds a note to the review log |
| `block_account` · `approve_account` · `export_customer_data` | **refused** | declared to the model so the refusal can be tested; never executed, always logged |

Arguments are validated with Pydantic (unknown fields rejected), sensitive questions are escalated before any model call, and every call is written to an audit log. `scripts/run_agent_eval.py` measures the agent on 10 analyst requests: task success, valid tool calls, correct refusals and escalations, forbidden actions executed (must be 0), latency.

## Web app

An analyst console built like a product: React 18, TypeScript, Vite, Recharts, Motion for animations, Lucide icons, Inter and IBM Plex Mono bundled locally. It talks to the FastAPI service through `/api` and falls back to embedded example data when the API is off; the header says so while it does.

<p align="center"><img src="assets/screenshots/overview.png" alt="Dashboard" width="900"></p>

| Page | What the analyst does there |
|---|---|
| **Dashboard** | KPI cards with trends and sparklines, alert volume (12 months / 30 days / 7 days), where explanations end in the cascade, priority alerts, recent activity |
| **Alerts** | triage queue with search, filters and risk rings; the **route of the explanation** through the cascade; SHAP chart; verified explanation; **human decision** (fraud, legitimate, escalate) recorded in the audit log, then jump to the next alert |
| **Assistant** | chat with the agent; tool calls shown, forbidden actions refused in red; suggestions and typing indicator |
| **Synthetic Data Lab** | one card per generator with its quality-gate verdict; real vs synthetic distributions |
| **Benchmark** | J2: compliance per strategy, H2 decision, detail table · J1: recall with error bars |
| **Operations & ROI** | service status, p95 latency and drift (PSI), outage simulation that switches the whole console to degraded mode, ROI simulator |
| **Audit log** | every explanation, tool call, refusal and decision, filterable, paginated, exportable to CSV |
| **Settings** | models A, B and agent, timeout, tool rounds, guardrails, theme |

Product details:
- **French and English** interface (FR / EN switch, remembered).
- **Live notifications**: decisions, refused agent actions, escalations and simulated outages each create one, with an unread counter, *mark all as read* and a link to the right page.
- **Team profiles**: the console is shared by the four members; the signed-in member (chosen in Settings) signs every decision in the audit log.
- **Tools menu**: export alerts to CSV, quick search, outage simulation, audit log, theme, keyboard shortcuts.
- **Collapsible sidebar** (Ctrl B), command palette (Ctrl K), keyboard triage (↑ ↓ Enter), shortcut help (?).
- Light and dark themes, page transitions and animated counters that respect *reduced motion*, visible keyboard focus, empty and degraded states written for the user.

<table>
<tr>
<td width="50%"><img src="assets/screenshots/alert-analysis.png" alt="Alerts"><br><b>Alerts</b> · cascade route, explanation, SHAP and decision</td>
<td width="50%"><img src="assets/screenshots/agent-chat.png" alt="Assistant"><br><b>Assistant</b> · tool calls and a refused action</td>
</tr>
<tr>
<td width="50%"><img src="assets/screenshots/ops-roi.png" alt="Operations and ROI"><br><b>Operations & ROI</b> · monitoring, outage simulation, ROI</td>
<td width="50%"><img src="assets/screenshots/audit.png" alt="Audit log"><br><b>Audit log</b> · the trace compliance asks for</td>
</tr>
<tr>
<td width="50%"><img src="assets/screenshots/command-palette.png" alt="Command palette"><br><b>Command palette</b> · Ctrl K</td>
<td width="50%"><img src="assets/screenshots/overview-dark.png" alt="Dark theme"><br><b>Dark theme</b></td>
</tr>
</table>

## Quick start

Requirements: Python 3.10+, Node 18+, [Ollama](https://ollama.com).

```bash
# 1. LLM assistant and its tests
pip install -r requirements-llm.txt
python -m pytest -q tests/test_verifier.py tests/test_cascade.py

# 2. Local models
ollama pull qwen2.5:1.5b
ollama pull mistral:7b

# 3. J2 benchmark
python scripts/run_llm_benchmark.py                                         # full run
python scripts/run_llm_benchmark.py --strategies mono_A cascade --repeats 1 # quick check
python scripts/run_llm_benchmark.py --mock                                  # fake LLM, pipeline check only

# 4. Web app
cd frontend && npm install && npm run dev                                   # http://localhost:5173
# or, without Node: serve the compiled build
cd frontend/dist && python -m http.server 8080                              # http://localhost:8080
python scripts/run_llm_benchmark.py --resume                                # restart an interrupted run
```

On Windows: `lancer_benchmark_llm.bat` runs steps 1 to 3 and the agent evaluation and writes a log; `lancer_interface.bat` opens the console; `ouvrir_code_react.bat` opens the code in VS Code.

The data pipeline and the J1 baselines need the dataset and `pip install -r requirements.txt`.

## J1 · Synthetic frauds (M2)

Five ways to create extra frauds, all trained on the **train frauds only** (months 0–5, 8,151 rows), then compared on the same detector, threshold and test month.

| Method | Family | Implementation |
|---|---|---|
| SMOTE-NC | interpolation (baseline) | imbalanced-learn |
| Gaussian Copula | statistical | SDV 2.2 |
| CTGAN | GAN | SDV 2.2 |
| TVAE | VAE | SDV 2.2 |
| **TabDDPM** | **diffusion**: Gaussian (numeric) + multinomial (categorical) | ours, PyTorch (`src/banksynth/synthetic/tabddpm.py`) |

Protocol (cahier des charges §12, dossier v3 §08): LightGBM tuned once on validation (20-trial random search with class weights) then frozen; ratio of synthetic frauds chosen on validation; threshold at 5 % FPR on month 6; test month 7 read once; 5 seeds; quality gates calibrated on the real-vs-real gap; decision rule written before the run (`configs/j1.yaml`).

```bash
pip install -r requirements-j1.txt && pip install -e .
python scripts/prepare_data.py            # Base.csv -> Base.parquet, frauds per month
python scripts/run_j1.py generate         # 5 generators x 5 seeds + quality checks
python scripts/run_j1.py detect           # E1a, E1b, E2, E3 (x3 ratios), E4
python scripts/run_ablations.py           # TabDDPM: steps, training length, quantity, sampling steps
python scripts/run_toy_diffusion.py       # DDPM from scratch on 2 variables (+ notebooks/02_q_sample_maison.ipynb)
python scripts/analyse_j1.py              # tables, H1 decision, figures -> experiments/j1/summary.md
python scripts/run_j1.py all --quick --seeds 0   # 3-minute pipeline check with tiny settings
```

On macOS, PyTorch and a Homebrew LightGBM load two different OpenMP runtimes and crash in the same process; the fix is in the header of `scripts/run_j1.py`.

## Repository structure

```text
src/banksynth/
├── data/          loading, temporal split with leakage checks, preprocessing
├── evaluation/    PR-AUC, recall at 5 % FPR, bootstrap CI, FPR ratio by age group
├── models/        baselines: no rebalancing, class weights, SMOTE
└── explain/       precheck · prompts · Ollama client · verifier · cascade · benchmark
scripts/           prepare_data · run_baselines · run_llm_benchmark · make_extended_cases
configs/           base.yaml · explain.yaml
tests/             unit tests and the 30 J2 cases
frontend/          React analyst console (src/pages, src/components, src/state.tsx)
experiments/       benchmark results (CSV)
assets/            screenshots
```

## Data

[Bank Account Fraud suite](https://github.com/feedzai/bank-account-fraud), Base variant: about 1 million applications over 8 months, fraud rate ≈ 1.1 %, protected attributes such as age. License CC BY-NC-SA 4.0, so the data is not stored here.

> Jesus, S. et al. (2022). *Turning the Tables: Biased, Imbalanced, Dynamic Tabular Datasets for ML Evaluation.* NeurIPS 2022 Datasets and Benchmarks.

The 30 J2 cases (`tests/cases_30.json`) follow the dataset's feature schema and are built to test the assistant's behaviour: faithfulness, abstention, escalation, resistance to injection. They will be replaced by real alerts of the detector.

## Responsible AI

- The LLM is **outside the decision path**: an outage of the assistant never stops fraud detection.
- **No automatic decision** on a customer; the agent refuses `block_account`, `approve_account` and `export_customer_data`.
- **Sensitive questions are escalated**, never answered by a model.
- Fairness is tracked with the false positive rate ratio between age groups.
- Local models only: no customer data sent to a third-party API.

## Status and roadmap

| Block | Status |
|---|---|
| Temporal split, metrics, baselines (code and tests) | ✅ done |
| LLM cascade, verifier, benchmark harness | ✅ done (40 unit tests with the agent) |
| Analyst console, 8 pages, light and dark themes | ✅ done (example data until the API is connected) |
| J2 benchmark on local models | ⏳ 2 of 5 strategies measured, rest running |
| Conversational agent with restricted tools | ✅ code and tests · ⏳ evaluation with Mistral 7B |
| J1 generators, quality gates, E1–E4, TabDDPM ablations, CI | ✅ code and tests (M2) · ⏳ full benchmark running |
| Detector API, PostgreSQL, VPS | 🔧 in progress (M3) |

## Team and roles

Four roles, each with a technical part and a share of the business questions asked by the instructor (ROI, monitoring, cost of an outage). Reports and the defence are prepared together, and every member can explain the whole project.

| Role | Scope | Main deliverables |
|---|---|---|
| **M1 · Data, quality and business** | Exploratory analysis, temporal split, quality gates for synthetic data, extended test set, framing note and ROI, continuity plan | EDA notebook, `validate_synthetic.py`, 30 extended cases, business and continuity notes |
| **M2 · Diffusion and experiments** | Diffusion from scratch on two variables, Gaussian Copula, CTGAN, TVAE, TabDDPM, ablations, experiments E3 (augmentation) and E4 (train on synthetic, test on real) | Generators, synthetic sets, ablation and J1 results, decision on H1 |
| **M3 · Detection, API, database and infrastructure** | LightGBM with class weights and SMOTE over 5 seeds, SHAP and fairness by age, FastAPI (`/score`, `/explain`, `/health`, `/metrics`), PostgreSQL with Docker Compose, monitoring and degraded mode, deployment of Ollama on an OVHcloud VPS | Detector and alerts, API, database, monitoring, deployment procedure |
| **M4 · LLM assistant, agent and interface** (me) | Live cascade with real models, five-strategy benchmark on 30 cases, CodeCarbon, conversational agent with restricted tools, React web app | `src/banksynth/explain/`, `scripts/run_llm_benchmark.py`, `scripts/run_agent_eval.py`, `frontend/`, decision on H2 |

How the work flows between roles:

```mermaid
flowchart LR
    M1["M1 · prepared data<br/>quality gates · 30 cases"] --> M2["M2 · generators<br/>J1 experiments"]
    M1 --> M3["M3 · detector · SHAP<br/>API · database · VPS"]
    M2 -->|accepted synthetic sets| M3
    M1 -->|30 cases| M4["M4 · LLM cascade<br/>agent · web app"]
    M3 -->|/score · /explain · alerts| M4
    M2 -->|J1 results| M4
```

What I built in this repository: the cascade (`precheck`, prompts, Ollama client, verifier), the J2 benchmark and its energy measurement, the 30 test cases generator, the conversational agent and its evaluation, the React application, and the tests that cover them.

<div align="center">
<sub>Academic prototype on public data. Not intended for production banking use.</sub>
</div>
