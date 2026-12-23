# Paired reviews of fixed-wing flight logs

Can a second reviewer recover propulsion losses or control-surface faults that a flight monitor missed? This repository recreates a paired comparison on the ALFA dataset. It contains code for constructing the review packets, fitting comparison models, scoring structured replies and plotting the results.

Each of 82 flight excerpts was reviewed by three language models under seven conditions. The recorded 1,722 decisions include the best class, deferral flag, confidence, measurement citation and requested check when present. Each model saw a nine-row table with six variables sampled one second apart.

## Offline reproduction

Use a Linux or WSL environment with Python 3.12.3, as in the reference run. Run these commands from the repository root.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python replay.py
```

After installing the dependencies, replay runs locally without a GPU, network service or credentials. Use `python replay.py --quick` to skip plot, table and HTML generation. Keep Python assertions enabled. The script copies the inputs to `build/`, regenerates the prompts, verifies the frozen hashes and fits the held-day logistic baselines. It independently checks 21 score summaries and six directional contrasts.

Outputs are under `build/llm_paper/`.

| File or folder | Contents |
| --- | --- |
| `data/tasks.json` | The 574 prompts per model in the original index order |
| `output/binary.csv` | Correct decisions, detected failures, false alarms, repairs and losses |
| `output/scores.csv` | Classification, deferral and measurement-citation counts |
| `output/effects.csv`, `output/day_effects.csv` | Paired contrasts, clustered bootstrap intervals and date sensitivity |
| `output/inner_history.csv` | Optimization traces for the 30 inner fits |
| `output/resources.csv` | Token counts, timing and retry statistics |
| `manuscript/` | Twelve numeric LaTeX tables and eight PDF plots in `figures/` |
| `delivery/Flight_Reviews.html` | Offline browser for the telemetry, prompts and structured decisions |

As a quick numerical check, the frozen monitor correctly classified 65 of 82 excerpts. A table-only logistic model classified 67 correctly and a logistic model combining the table with the monitor output classified 72 correctly. The corresponding guided, authentic-verdict counts were 64 for DeepSeek, 61 for Qwen and 63 for Gemma. These are counts of correct binary decisions in this selected sample. The data contain repeated observations from the same flight sequences.

## Secondary analysis

From the repository root, run `python analyses/agreement.py` to reproduce the comparison of measurement and class agreement across the three models in the original guided condition (`GA`). Add `--output <directory>` to save the audit CSV and two flight profiles with Turkish captions.

## Experimental structure

The 46 sequences span five recording dates. The evaluation contains 36 excerpts during an induced fault, 36 before the fault and 10 from fault-free sequences. A case key joins `llm_paper/data/cases.csv` to `packets.json` and `decisions.jsonl`. Join responses on model, case and condition. Each record has an `answer` object. The `position` field indexes the generated prompt list from zero.

- `U` omits a short technical note. `G` supplies it.
- `B` hides the monitor output. `A` shows it. `X` reverses the verdict and preserves its strength. `GR` repeats the `GA` prompt exactly.
- Labels are nominal flight (`N`), loss of propulsion (`E`) and a control-surface fault (`S`). A separate flag records whether the reviewer would defer.
- `RC` and `R` denote commanded and measured bank angle. `PC` and `P` denote commanded and measured pitch angle. Angles are in degrees. `G` and `V` are ground speed and climb rate in m/s. The final sample is at time zero.
- The three-second analysis retains the monitor decision if a request failed before its successful attempt, the successful attempt exceeded 3,000 ms, or the reviewer deferred. The error weights in `output/costs.csv` are hypothetical ratios of missed-fault to false-alarm penalties.

The response export retains a flag for the presence of a text note, a prior-error flag and model-local integer groups for provider version changes. Free-text replies, provider identifiers, billing records, timestamps and service logs are omitted. The resource table consequently excludes charges. The local design record in `llm_paper/data/protocol.json` documents the original prompts and input hashes. It was recorded before inference and has no external registration.

## Inputs and optional reruns

The upstream monitor is fixed. The reduced `article/journal/deliverables/Supplementary_Data.zip` contains only numeric score columns from the upstream comparison. Files under `article/results/context/` supply held-out auxiliary predictions. The exact design script consumes these inputs directly. Training the upstream monitor is a separate experiment. The original ALFA measurements are represented by aligned sequences under `article/alfa/data/` and windows under `article/input/`.

To reconstruct the sequences, windows and trajectory audit from the original archive, obtain **processed.zip** from [ALFA version 1](https://doi.org/10.1184/R1/12707963.v1). The preprocessing script verifies the archive checksum. The supplied alignment table identifies the 4,625 original evaluation rows.

```bash
python replay.py --raw /path/to/processed.zip
```

By default the stacker uses 30 saved pair-exclusion fits in `llm_paper/output/nested/`. To retrain those models, install CPU PyTorch 2.10.0 in the same environment. The following command uses ten pairs of held-out dates and three seeds per pair. Outputs are stored in `build/refit/`. Repeating the command resumes completed fits. Device and library differences can affect a fresh training run.

```bash
python -m pip install torch==2.10.0 --index-url https://download.pytorch.org/whl/cpu
python replay.py --refit
```

## Optional independent API experiment

The default replay never contacts a provider. The separate EVREN client in `llm_paper/src/run.py` preserves the original sampling settings, scheduling, retry logic and service checks. A new run requires compatible provider endpoints, service access and a budget for 1,722 successful requests plus possible retries. Model versions and responses can change. New trials cannot recreate the original service state.

After replay, set `EVREN_API_BASE` to the trusted HTTPS API base including its version and provide `EVREN_API_KEY`, `EVREN_MODEL_DEEPSEEK`, `EVREN_MODEL_QWEN` and `EVREN_MODEL_GEMMA` through the process environment. Only `python llm_paper/src/run.py --live` starts the paid requests. It stores private records separately in `private-run/`. Keep that directory private. The client checks quotas, pricing and existing acceptance of the service terms.

For a complete independent trial, `python replay.py --new-trial` projects its answers to the public field schema and scores them under `build/new-trial/`. Check any unexpected response formats before further analysis. The structured projection in `llm_paper/src/structured.py` was verified against the original run.

## Data attribution and scope

Azarakhsh Keipour, Mohammadreza Mousaei and Sebastian Scherer (2020). [ALFA: A Dataset for UAV Fault and Anomaly Detection, version 1](https://doi.org/10.1184/R1/12707963.v1). Carnegie Mellon University. [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

Changes include timestamp alignment, frame conversion, window construction, several derived features, rounding, excerpt selection and model predictions. The source data license applies to ALFA material. No endorsement by the data creators is implied.

The experiment concerns retrospective review of controlled fault injections. Fault labels describe the experimental condition. They cannot identify the failed electrical or mechanical component in operational service. This software has no flight-control interface.

