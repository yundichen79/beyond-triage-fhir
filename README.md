<div align="center">
  <h1>Beyond TRIAGE-FHIR</h1>
  <h3>Teaching a Small Model to Answer Clinical Questions over FHIR EHRs by Fine-Tuning on Teacher Trajectories</h3>

  [![Python 3.12](https://img.shields.io/badge/python-3.12-blue.svg)](https://www.python.org/downloads/) [![FHIR R4](https://img.shields.io/badge/FHIR-R4-orange.svg)](https://hl7.org/fhir/R4/) [![Student](https://img.shields.io/badge/student-Qwen3--8B-1F6FEB.svg)](https://huggingface.co/Qwen/Qwen3-8B) [![Teacher](https://img.shields.io/badge/teacher-Claude_Sonnet_5.5-6B46C1.svg)](https://www.anthropic.com/) [![LoRA](https://img.shields.io/badge/PEFT-LoRA-yellow.svg)](https://github.com/huggingface/peft)
  <p align="center">

  🎓 Yale CPSC 5880 Final Project
  </p>
  <p align="center">
  Can a small, open model learn to do chart review over FHIR records by imitating a stronger one? Claude Sonnet 5.5 solves questions in a live FHIR environment, and Qwen3-8B is fine-tuned on its verified trajectories. Fine-tuning lifts grounded accuracy from <b>9.5% to 60.1%</b> while halving tool calls.
  </p>
  <p align="center">
  <b>Builds on:</b> <a href="https://github.com/yundichen79/triage-fhir">TRIAGE-FHIR</a>, a tri-agent clinical QA system over FHIR-native EHR data.
  </p>
</div>

---

## 📖 Table of Contents

- [Overview](#-overview)
- [Benchmark](#%EF%B8%8F-benchmark)
- [Method](#-method)
- [Results](#-results)
- [Quick Start](#-quick-start)
- [Limitations](#%EF%B8%8F-limitations)
- [Repository Structure](#-repository-structure)

---

## 🌟 Overview

[TRIAGE-FHIR](https://github.com/yundichen79/triage-fhir) answers clinical questions with a fixed multi-agent workflow on a frontier model. Here we ask:

> **Does supervised fine-tuning (SFT) on teacher trajectories make a small tool-using model better or more efficient at chart-review questions?**

```
 Synthea patients ──► 1,202 questions with rule-computed answers
                                │
          ┌─────────────────────┴─────────────────────┐
          ▼ train                                     ▼ validation / test
 Teacher (Claude Sonnet 5.5)                 Zero-shot Qwen3-8B
 solves questions on a live FHIR server      SFT Qwen3-8B (clean / recovery)
          │                                           ▲
          └──► 306 verified trajectories ──► LoRA ────┘
```

Every system answers in the same environment: a live HAPI FHIR server, the same five tools (`search_fhir`, `read_fhir`, `next_page`, `calculate`, `finish`) and the same budget of 24 turns, 48 tool calls and 16K tokens.

---

## 🗂️ Benchmark

**200 synthetic patients** generated with [Synthea](https://github.com/synthetichealth/synthea) as FHIR R4 records, and **1,202 questions across 14 chart-review types**. Answers are computed by deterministic rules and verified on a live FHIR server, so we know exactly which records a correct answer must cite. Questions are split by patient: **899 train / 145 validation / 158 test**.

| Level | What it requires | Example |
| --- | --- | --- |
| **Simple** | Find one visit or report and read what is linked to it | *"Blood pressure at the latest visit?"* |
| **Intermediate** | Follow a link to another record, or compare two records | *"Which conditions was each drug ordered for?"* |
| **Complex** | Search for a follow-up that may not exist, then compare across time | *"Readmitted after the first stay? When, and with which conditions?"* |

See the [question catalog](data/README.md) for every question type and its rules.

---

## 🧠 Method

**1. Teacher trajectories.** Claude Sonnet 5.5 solves training questions in the same environment as the student. We keep only the **306 trajectories** that are both correct and fully cited.

**2. Clean vs recovery data.** Each turn becomes one training example: the conversation so far as input, the next tool call as target. Even the teacher makes mistakes: 110 trajectories contain a failed call followed by a fix. We build two training sets that differ only in how those mistakes are handled:

```
Clean      Search ──► [ removed ] ──────────────────► Fixed search ──► Finish
Recovery   Search ──► Failed call + error (context) ─► Fixed search ──► Finish
```

- **Clean** deletes the mistakes, so the model only sees perfect paths.
- **Recovery** keeps each mistake and its error in context. The model is never trained to make the mistake, only on the corrected step that follows.

**3. LoRA fine-tuning** of Qwen3-8B (rank 16, 2 epochs, one 48 GB GPU, about 6.5 hours per run). The variant and epoch are chosen on the validation split.

---

## 📊 Results

On the 158 test questions. *Grounded* = correct answer with all required evidence retrieved and cited.

| System | Grounded | Tool calls / question | Input tokens / question |
| --- | ---: | ---: | ---: |
| Zero-shot Qwen3-8B | 9.5% | 7.8 | 55.6K |
| SFT, clean | 57.6% | 4.2 | 23.1K |
| **SFT, recovery** | **60.1%** | 4.2 | 23.4K |

<p align="center">
  <img src="docs/figures/3-test-by-difficulty.png" width="48%" alt="Test grounded accuracy by difficulty">
  <img src="docs/figures/9-test-tool-calls.png" width="48%" alt="Test tool calls per question by difficulty">
</p>

### 💡 Key findings

- **SFT adds about 50 points** of grounded accuracy (95% CI +43.7 to +58.0) and **halves the effort**.
- **SFT fixes protocol failures.** Zero-shot submits an answer in only 45 of 158 episodes; after SFT, 146 do.
- **Recovery vs clean:** +2.5 points, not statistically significant (95% CI −2.7 to +7.6).
- **Complex questions remain hard:** the best model solves 3 of 18.

By question type, SFT nearly solves single-lookup types (CBC panel, blood pressure, inpatient conditions), while follow-up and time-window types (discharge follow-up, CBC change, renal follow-up) stay at or near zero for every system:

<p align="center">
  <img src="docs/figures/4-test-by-family.png" width="65%" alt="Test grounded accuracy by question family">
</p>

More figures are in [`notebooks/results.ipynb`](notebooks/results.ipynb) and [`docs/figures/`](docs/figures/).

---

## ⚡️ Quick Start

Requires Python 3.12, Java (Synthea), [Apptainer](https://apptainer.org/) (HAPI FHIR) and one 48 GB GPU. The `sbatch` launchers target Yale's Bouchet cluster; adjust the `#SBATCH` headers for other Slurm clusters.

```bash
git clone https://github.com/yundichen79/beyond-triage-fhir.git && cd beyond-triage-fhir
bash scripts/prepare_model.sh                     # Python env + Qwen3-8B

# 1. Build and verify the benchmark
python3 -m dataset.cohort download
sbatch scripts/generate_cohort.sbatch 1
python3 -m dataset.questions --output data/processed/cohort-200 --replace
python3 -m dataset.validate --dataset data/processed/cohort-200

# 2. Generate teacher trajectories (needs Claude Code; see teacher/README.md)
sbatch scripts/run_teacher_batch.sbatch --teacher claude --teacher-model claude-sonnet-5-5 \
  --reasoning-effort high --sessions outputs/teacher-sessions/<run> --output outputs/teacher-batches/<run>
python3 -m teacher.collect --runs outputs/teacher-batches/<run> --output outputs/teacher-corpus/<corpus>

# 3. Build SFT data (clean, or add --mode recovery) and train
python3 -m sft.data --corpus outputs/teacher-corpus/<corpus> --output outputs/sft-data/<variant>
sbatch scripts/train_sft.sbatch --data outputs/sft-data/<variant> --output outputs/sft-runs/<run>

# 4. Evaluate (omit --adapter for zero-shot)
sbatch scripts/run_student.sbatch --split test --adapter outputs/sft-runs/<run>/epoch-2 \
  --output outputs/test.jsonl
python3 -m student.run summarize --output outputs/test.jsonl
```

---

## ⚠️ Limitations

- **Synthetic data** from 14 question templates; results may not transfer to real EHRs.
- **One run per system**, so run-to-run variance is not estimated.
- **Partial teacher corpus:** 306 trajectories from 318 of 899 training questions; some question types have very few.
- **Future work:** run the TRIAGE-FHIR workflow in the same environment for a direct comparison.

---

## 🧱 Repository Structure

```
beyond-triage-fhir/
├── dataset/      # Cohort generation, question templates, rule-based answers, verification
├── student/      # Shared agent environment: tools, budgets, scoring, evaluation runner
├── teacher/      # Teacher trajectory generation (see teacher/README.md)
├── sft/          # SFT data (clean / recovery) and LoRA training
├── configs/      # Synthea, cohort and FHIR server settings
├── scripts/      # Setup and Slurm launchers
├── notebooks/    # Results tables and figures
├── docs/figures/ # Figures used in this README
├── tests/        # Offline tests
└── data/         # Benchmark files (not in Git; see data/README.md)
```
