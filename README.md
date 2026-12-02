<div align="center">
  <h1>Beyond TRIAGE-FHIR</h1>
  <h3>Teaching a Small Model to Answer Clinical Questions over FHIR EHRs by Fine-Tuning on Teacher Trajectories</h3>

  [![Python 3.12](https://img.shields.io/badge/python-3.12-blue.svg)](https://www.python.org/downloads/) [![FHIR R4](https://img.shields.io/badge/FHIR-R4-orange.svg)](https://hl7.org/fhir/R4/) [![Synthea](https://img.shields.io/badge/data-Synthea_v4.0.0-2E8B57.svg)](https://github.com/synthetichealth/synthea) [![Student](https://img.shields.io/badge/student-Qwen3--8B-1F6FEB.svg)](https://huggingface.co/Qwen/Qwen3-8B) [![Teacher](https://img.shields.io/badge/teacher-Claude_Sonnet_5.5-6B46C1.svg)](https://www.anthropic.com/) [![LoRA](https://img.shields.io/badge/PEFT-LoRA-yellow.svg)](https://github.com/huggingface/peft)
  <p align="center">

  🎓 Yale CPSC 4880 Final Project
  </p>
  <p align="center">
  Beyond TRIAGE-FHIR asks whether a small, open model can learn to do chart review over FHIR records by imitating a stronger one. Claude Sonnet 5.5 solves questions in a live FHIR environment, and Qwen3-8B is fine-tuned on the verified trajectories. Fine-tuning lifts grounded accuracy from <b>9.5% to 60.1%</b> while halving tool calls.
  </p>
  <p align="center">
  <b>Builds on:</b> <a href="https://github.com/yundichen79/triage-fhir">TRIAGE-FHIR</a>, a tri-agent clinical QA system over FHIR-native EHR data, in which a query agent, a verification agent and a reasoning agent answer questions with an audit trace citing exact FHIR resource IDs.
  </p>
</div>

---

## 📖 Table of Contents

- [Overview](#-overview)
- [Benchmark](#%EF%B8%8F-benchmark)
- [Agent Environment](#-agent-environment)
- [Method](#-method)
- [Results](#-results)
- [Setup](#%EF%B8%8F-setup)
- [Reproducing the Pipeline](#-reproducing-the-pipeline)
- [Limitations](#%EF%B8%8F-limitations)
- [Repository Structure](#-repository-structure)

---

## 🌟 Overview

[TRIAGE-FHIR](https://github.com/yundichen79/triage-fhir) answers clinical questions with a fixed three-agent workflow built on a frontier model. That works, but it is expensive and depends on a closed model. This project asks a different question:

> **Does supervised fine-tuning (SFT) on teacher trajectories make a small tool-using model better or more efficient at chart-review questions?**

To answer it, we built:

1. **A verifiable benchmark:** 1,202 chart-review questions over 200 synthetic patients, with rule-computed answers and the exact FHIR resources each answer must cite.
2. **A shared agent environment** in which every system searches a live HAPI FHIR server with the same tools and budgets.
3. **Teacher trajectories:** Claude Sonnet 5.5 solves training questions in that environment. Only answers that are correct and fully cited are kept.
4. **Two SFT variants** of Qwen3-8B, which differ only in how the teacher's mistakes are handled: **clean** removes them, while **recovery** keeps them in context and trains on the fix.

### 🏗️ Pipeline

```
 Synthea (200 synthetic patients, FHIR R4)
        │
        ▼
 Question generator + rule-based oracle ──► 1,202 questions, answers, required evidence
        │                                    split by patient: 899 / 145 / 158
        ▼
 ┌────────────────────────────────────────────────────────────┐
 │  Student environment (live HAPI FHIR server)               │
 │  tools: search_fhir · read_fhir · next_page · calculate ·  │
 │         finish   │  budget: 24 turns, 48 calls, 16K tokens │
 └───────┬──────────────────────────────┬─────────────────────┘
         │ train questions              │ validation / test questions
         ▼                              ▼
 Teacher: Claude Sonnet 5.5       Zero-shot Qwen3-8B
 306 verified trajectories        SFT Qwen3-8B (clean / recovery)
         │                              ▲
         ▼                              │
 One example per turn ──► LoRA fine-tuning of Qwen3-8B
 (clean / recovery)
```

---

## 🗂️ Benchmark

### 👥 Cohort

**200 synthetic Massachusetts patients** generated with [Synthea](https://github.com/synthetichealth/synthea) v4.0.0 as FHIR R4 bundles with complete histories. Seeds, exporter settings and file checksums are recorded in [`configs/`](configs/), so the cohort can be regenerated exactly. All questions use a fixed record cutoff of **2026-10-02 UTC**.

### ❓ Questions

The benchmark has **1,202 questions across 14 chart-review families**. Questions come from templates, not from an LLM. Every answer is computed by deterministic rules with explicit time windows, units and supporting resource references, and then recomputed over HTTP against a live FHIR server. Questions with no matching record, such as "no follow-up visit", are included on purpose, so an agent must tell a real absence from a failed search.

| Split | Patients | Questions |
| --- | ---: | ---: |
| Train | 151 | 899 |
| Validation | 22 | 145 |
| Test | 27 | 158 |

All of a patient's questions are in the same split, so test patients are never seen in training.

### 📶 Difficulty levels

Difficulty is defined by how many dependent operations a question chains, not by how long the answer is:

| Level | What it requires | Example | Families | Questions |
| --- | --- | --- | --- | ---: |
| **Simple** | Select one encounter or report, then read its linked records | *"Blood pressure at the latest ambulatory visit?"* | `cbc_panel`, `inpatient_conditions`, `inpatient_medications`, `outpatient_bp` | 499 |
| **Intermediate** | Add a hop, a time window or a comparison: follow references between resources, compare two reports or two medication sets | *"Which conditions was each drug ordered for?"* | `admission_medication_comparison`, `cbc_change`, `discharge_followup`, `medication_indications`, `preadmission_treated_conditions`, `procedure_indications` | 548 |
| **Complex** | Anchor a longitudinal review, search conditionally for a follow-up that may not exist, then compare across time or encounters | *"Readmitted after the first stay? When, and with which conditions?"* | `followup_medication_comparison`, `glycemic_followup`, `renal_followup`, `subsequent_admission` | 155 |

The [question catalog](data/README.md) has the full wording of every family, the interpretation rules (time, units, missing data) and the answer fields.

---

## 🧪 Agent Environment

Every system, whether teacher, zero-shot or fine-tuned, answers in the same environment ([`student/`](student/)). The model receives the question, the patient reference and a public answer schema. Ground truth never reaches it.

| Tool | Description |
| --- | --- |
| `search_fhir` | Patient-scoped FHIR search with codes, dates, statuses, encounter references and sorting |
| `read_fhir` | Read a resource whose reference has already been seen |
| `next_page` | Follow a search's pagination cursor |
| `calculate` | Exact decimal arithmetic, such as changes and elapsed days |
| `finish` | Submit the structured answer, citing retrieved resources |

**Budgets:** 24 turns, 48 tool calls and a 16,384-token transcript per episode.

**Guard rails:**
- Invalid searches return corrective errors rather than misleading empty results.
- The same failing action repeated four times ends the episode.
- Search results are compacted to at most 20 resources per page. Every ID and reference is kept.

Qwen3-8B uses native tool calling with thinking disabled.

### 🎯 Scoring

- **Correct:** the structured answer matches the oracle. Codes are matched by system and code, timestamps and units are normalized, and lists are compared without order.
- **Grounded** (the main metric): correct, and every required resource was retrieved and cited.
- **Effort:** tool calls, input tokens and wall-clock time per question.

---

## 🧠 Method

### 👩‍🏫 1. Teacher trajectories

Claude Sonnet 5.5 (high effort, via Claude Code) solves training questions through the unchanged student environment, so every trajectory is already in the student's format. Each question runs in a fresh, isolated process, and the teacher never sees scores or labels ([teacher guide](teacher/README.md)).

| | |
| --- | --- |
| Training questions attempted | 318 of 899 |
| Grounded trajectories kept | **306**: 142 simple, 126 intermediate, 38 complex |
| Mean tool calls per trajectory | 3.9 |

### 🧹 2. SFT data: clean vs recovery

Each assistant turn becomes one training example. The input is everything the model has seen so far, and the target is its next tool call. Loss is on the target only, so the model never learns to generate tool results.

Even the teacher makes mistakes: **110 of the 306 trajectories** contain a failed action, such as a malformed call or an invalid search, followed by a fix. We build two training sets from the same trajectories:

| Variant | How mistakes are handled | Train / dev examples |
| --- | --- | ---: |
| **Clean** | Failed actions and their error messages are deleted. The model only sees perfect paths. | 1,098 / 81 |
| **Recovery** | The conversation is kept as recorded. Failed turns stay in context but are never trained on; the corrected turn after them is. | 1,091 / 80 |

```
Clean      Search ──► [ removed ] ──────────────────► Fixed search ──► Finish
Recovery   Search ──► Failed call + error (context) ─► Fixed search ──► Finish
```

The question is whether a model that will make its own errors at test time benefits from seeing how mistakes are fixed.

### 🔥 3. LoRA fine-tuning

Both variants use identical settings ([`sft/train.py`](sft/train.py)):

| Setting | Value |
| --- | --- |
| Base model | Qwen3-8B, frozen in bf16 |
| LoRA | rank 16, α 32, dropout 0.05, on all attention and MLP projections (43.6M trainable parameters, about 0.5%) |
| Optimizer | AdamW, peak LR 1e-4, cosine schedule with 3% warmup, gradient clip 1.0 |
| Batch / epochs | 16 examples per step, 2 epochs (138 steps) |
| Hardware | One 48 GB GPU (A40 or L40S), about 6.5 hours per run |

<details>
<summary><b>Training objective</b></summary>

Each example is a prompt $x$ (instructions, tools, question, earlier calls and results) and a completion $y$ (the teacher's turn in Qwen's `<tool_call>` format). Every adapted weight matrix gets a low-rank update

$$W' = W + \frac{\alpha}{r}\, B A, \qquad A \in \mathbb{R}^{r \times d_{in}},\; B \in \mathbb{R}^{d_{out} \times r}$$

and the loss is next-token cross-entropy on completion tokens only:

$$\mathcal{L}_i(\theta) = -\sum_{t=1}^{n_i} \log p_\theta\!\left(y^{(i)}_t \,\middle|\, x^{(i)}, y^{(i)}_{<t}\right)$$

averaged over all completion tokens in a batch. Prompts are long (median about 4,200 tokens) and completions short (about 100), so the model learns which tool to call, with which codes and filters, which IDs to follow from earlier results, and what to submit.

</details>

The data variant and epoch are chosen by **grounded accuracy on the validation split**, not by training loss. The selected model is recovery data, epoch 2.

---

## 📊 Results

Each system is run once on the 158 test questions (temperature 0.7, seed 4880). Confidence intervals are 95% patient-level bootstrap intervals of paired differences.

| System | Grounded | Macro over families | Submitted an answer | Tool calls / question | Input tokens / question |
| --- | ---: | ---: | ---: | ---: | ---: |
| Zero-shot Qwen3-8B | 9.5% | 8.8% | 45 / 158 | 7.8 | 55.6K |
| SFT, clean | 57.6% | 30.6% | 146 / 158 | 4.2 | 23.1K |
| **SFT, recovery** | **60.1%** | **40.8%** | 146 / 158 | 4.2 | 23.4K |

| Comparison (grounded) | Difference | 95% CI |
| --- | ---: | --- |
| SFT recovery vs zero-shot | **+50.6 points** | +43.7 to +58.0 |
| SFT clean vs zero-shot | +48.1 points | +40.4 to +57.6 |
| SFT recovery vs SFT clean | +2.5 points | −2.7 to +7.6 |

<p align="center">
  <img src="docs/figures/1-test-accuracy.png" width="48%" alt="Test grounded accuracy">
  <img src="docs/figures/3-test-by-difficulty.png" width="48%" alt="Test grounded accuracy by difficulty">
</p>

### 💡 Key findings

- **SFT improves grounded accuracy by about 50 points.** The recovery model solved every question zero-shot solved, plus 80 more.
- **SFT halves the effort:** 4.2 instead of 7.8 tool calls, and 58% fewer input tokens. Effort now grows with difficulty (about 3 calls on simple questions, about 5 on harder ones).
- **SFT fixes protocol failures.** Zero-shot submits an answer in only 45 of 158 test episodes. The rest end from repeated invalid searches or from running out of context. After SFT, 146 episodes submit an answer.
- **Recovery vs clean is not significant overall.** Recovery's higher macro accuracy comes from a handful of questions in small families.
- **Complex questions remain hard:** 3 of 18 for the best model. `cbc_change`, `discharge_followup` and `subsequent_admission` stay at or near zero for every system.

| Grounded by difficulty | Simple (66) | Intermediate (74) | Complex (18) |
| --- | ---: | ---: | ---: |
| Zero-shot | 12 | 1 | 2 |
| SFT clean | 61 | 28 | 2 |
| SFT recovery | 61 | 31 | 3 |

<details>
<summary><b>More figures</b></summary>

| | |
| :---: | :---: |
| ![Paired differences](docs/figures/2-test-paired-differences.png) | ![By family](docs/figures/4-test-by-family.png) |
| Paired differences | Grounded accuracy by family |
| ![Effort](docs/figures/5-test-effort.png) | ![Outcomes](docs/figures/6-test-outcomes.png) |
| Tool calls and tokens | How episodes ended |
| ![Validation selection](docs/figures/7-validation-selection.png) | ![Training curves](docs/figures/8-training-curves.png) |
| Validation model selection | Training and dev loss |

</details>

All figures are produced by [`notebooks/results.ipynb`](notebooks/results.ipynb).

---

## ⚙️ Setup

### 📋 Requirements

- **Python 3.12.** Dataset generation and validation use only the standard library.
- **Java**, to run Synthea.
- **[Apptainer](https://apptainer.org/)**, to run the HAPI FHIR v8.8.0 + PostgreSQL backend.
- **One 48 GB GPU** (A40 or L40S) for running and training Qwen3-8B.
- **Claude Code** with a claude.ai login, only if you regenerate teacher trajectories.

The `scripts/*.sbatch` launchers target a Slurm cluster (Yale Bouchet). On another cluster, adjust the `#SBATCH` headers; the Python entry points run anywhere.

### 📦 Install the model environment

```bash
git clone https://github.com/yundichen79/beyond-triage-fhir.git
cd beyond-triage-fhir
bash scripts/prepare_model.sh    # creates .venv, installs torch/transformers/peft, caches Qwen3-8B
```

---

## 🚀 Reproducing the Pipeline

Run all commands from the repository root.

### 🏭 1. Build the benchmark

```bash
python3 -m dataset.cohort download              # pinned Synthea and HAPI artifacts
sbatch scripts/generate_cohort.sbatch 1         # 200 patients from configs/cohort.json
python3 -m dataset.questions --output data/processed/cohort-200 --replace
python3 -m dataset.validate --dataset data/processed/cohort-200
```

### ✅ 2. Verify answers on a live FHIR server

```bash
python3 -m dataset.live prepare
sbatch scripts/verify_live_fhir.sbatch          # imports every chart, recomputes every answer over HTTP
```

### 🤖 3. Evaluate the zero-shot baseline

```bash
sbatch scripts/run_student.sbatch --split test --output outputs/zero-shot-test.jsonl
python3 -m student.run summarize --output outputs/zero-shot-test.jsonl
```

### 📝 4. Generate teacher trajectories

```bash
sbatch scripts/run_teacher_batch.sbatch \
  --teacher claude --teacher-model claude-sonnet-5-5 --reasoning-effort high \
  --sessions outputs/teacher-sessions/<run> --output outputs/teacher-batches/<run>
python3 -m teacher.collect --runs outputs/teacher-batches/<run> --output outputs/teacher-corpus/<corpus>
```

See the [teacher guide](teacher/README.md) for isolation, usage limits and resuming.

### 🏋️ 5. Build SFT data and train

```bash
python3 -m sft.data --corpus outputs/teacher-corpus/<corpus> \
  --output outputs/sft-data/<variant> [--mode recovery]
sbatch scripts/train_sft.sbatch --data outputs/sft-data/<variant> --output outputs/sft-runs/<run>
```

Use `--dry-run` to check the data without a GPU, and `--smoke` to run 2 training steps first.

### 📈 6. Evaluate a fine-tuned model

```bash
sbatch scripts/run_student.sbatch --split validation --adapter outputs/sft-runs/<run>/epoch-2 \
  --output outputs/sft-validation.jsonl
```

Choose the variant and epoch on validation, then run the chosen adapter once on `--split test`.

### 🧪 Tests

```bash
python3 -m unittest discover -s tests -q
```

---

## ⚠️ Limitations

- **Synthetic, template-based data.** 14 question templates over Synthea patients do not establish performance on real EHRs or free-form clinical questions.
- **One sampled run per system.** Run-to-run variance is not yet estimated.
- **Partial teacher corpus.** Trajectories cover 318 of 899 training questions, and some families have very few: `followup_medication_comparison` has 1, `admission_medication_comparison` 3, `glycemic_followup` 4.
- **Known issues in `followup_medication_comparison`.** Its question does not ask for elapsed days rounded to one decimal, but its label is rounded. Its evidence rule is too strict when there is no follow-up. The family is left unchanged so the benchmark stays fixed.
- **Fixed-workflow baseline outstanding.** Porting the TRIAGE-FHIR workflow into the same environment, for a three-way comparison, is future work.
- **AI-generated training data.** All trajectories come from Claude Sonnet 5.5. The teacher's identity is taken from the requested model name, not a returned fingerprint.

---

## 🧱 Repository Structure

```
beyond-triage-fhir/
├── configs/           # Synthea, cohort and HAPI settings; frozen question selections
├── dataset/           # Cohort generation, question templates, answer oracle, validation, live verification
│   ├── questions.py   #   14 question families
│   ├── oracle.py      #   deterministic answers and required evidence
│   └── live.py        #   recompute every answer against a live HAPI FHIR server
├── student/           # Agent environment shared by all systems
│   ├── agent.py       #   agent loop and budgets
│   ├── tools.py       #   FHIR tools
│   ├── contract.py    #   public answer schemas
│   ├── scoring.py     #   correctness and evidence scoring
│   └── run.py         #   evaluation runner
├── teacher/           # Teacher trajectory generation and corpus collection (see teacher/README.md)
├── sft/
│   ├── data.py        #   trajectories → per-turn examples (clean / recovery)
│   └── train.py       #   LoRA fine-tuning
├── notebooks/
│   └── results.ipynb  # Result tables and figures
├── docs/figures/      # Figures used in this README
├── scripts/           # Model setup and Slurm launchers
├── tests/             # Offline regression tests
├── data/              # Cohort and processed questions (data files not in Git; see data/README.md)
└── outputs/           # Runs, teacher batches, corpora, SFT data and adapters (not in Git)
```
