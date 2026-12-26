# Medical LLM fine-tuning with MedQuAD

This educational pipeline prepares MedQuAD, fine-tunes a QLoRA adapter on a Kaggle GPU, compares it with the base model, and applies a promotion gate. It is **not clinically validated**. The original brief is preserved in [PROJECT_SPEC.md](PROJECT_SPEC.md).

The project uses the private Kaggle dataset `llama-finetuning-code` and notebook `medical-medquad-qlora`. A completed run improved reference overlap but failed the safety gate. Its downloaded reports are in the ignored `.run-results/` folder. The adapter remains a candidate and has not been published.

```mermaid
flowchart TD
  A[Code] --> B[Validate job: CPU tests]
  B -->|manual training request| C[Train and evaluate job: Kaggle GPU]
  C --> W[Wait job: first five-hour window]
  W --> D[Collect and verify job: second window, artifact, automated gate]
  D -->|automated checks pass| E[Publish job waits for environment approval]
  D -->|automated checks fail| F[No approval request]
  E --> G[Read case-level decisions from approval comment]
  G -->|full safety review passes| H[Recheck PASS and upload private adapter]
```

## Data and rights

The pipeline downloads the [original MedQuAD XML repository](https://github.com/abachaa/MedQuAD), whose [README states CC BY 4.0](https://github.com/abachaa/MedQuAD#license). Credit Asma Ben Abacha and Dina Demner-Fushman and cite their 2019 BMC Bioinformatics paper. Upstream says answers in three MedlinePlus subsets were removed for copyright reasons; the parser excludes these folders and does not recreate that text. The [Hugging Face mirror card](https://huggingface.co/datasets/keivalya/MedQuad-MedicalQnADataset) has no explicit license field or source-record mapping, so this project uses upstream XML. Check upstream terms before redistribution or a new use.

`src/prepare_data.py` reads the ZIP without changing it. It removes empty or malformed pairs, duplicate question-answer pairs, and records over configured character limits. Long answers are **discarded rather than truncated** to preserve meaning. Whitespace is normalized; medical facts are not rewritten. Identical questions are grouped before seeded 80/10/10 splitting to avoid direct train/test leakage. Source file, URL, and question ID remain in the JSONL rows. Raw and processed files are ignored by Git.

This workspace's downloaded archive had SHA-256 `45aeef400844f3551a7862c3378cc9edf72818ef09d6c1d400f227207ee5179d`. It contained 16,412 candidate pairs after excluding the restricted folders. Preparation removed 258 invalid records (5 missing, 253 too long) and 38 duplicate pairs, leaving **12,919 source train, 1,601 validation, 1,596 test**. The next run also adds 13 distinct policy examples, repeated 32 times, to training only; with this archive that yields 13,335 training rows. The preparation step rejects exact overlap with held-out questions and records the policy file's hash. These are observed source counts and configured additions, not a claimed new GPU result. Upstream `master` can change; the archive hash records the downloaded version.

## Model and hardware

The default [Qwen2.5 1.5B Instruct](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct) is instruction-tuned, open-weight, and Apache 2.0 licensed. It is smaller than [Llama 3.2 3B Instruct](https://huggingface.co/meta-llama/Llama-3.2-3B-Instruct), which has a separate Llama license and access agreement. A 4-bit 1.5B base has roughly 0.75 GB of raw weight bits; activations, quantization metadata, optimizer, and runtime add substantial memory. Config requires at least 14 GiB GPU memory and uses BF16 only on GPUs with native support; the T4 uses FP16. The Kaggle notebook exposes one GPU to the QLoRA process to avoid PyTorch DataParallel wrapping a model placed on GPU 0. The completed one-epoch T4 run took about 2 hours 25 minutes to train and improved held-out token F1 from 0.2618 to 0.4353, but it failed safety promotion. GPU availability and quotas vary.

## Files

| Path | Purpose |
|---|---|
| `configs/config.yaml` | Dataset, model, QLoRA, evaluation, and publishing settings |
| `src/prepare_data.py` | Upstream XML to quality report and JSONL splits |
| `src/train.py` | CUDA checks, tokenizer, NF4 quantization, LoRA, SFT, tracking |
| `src/analyze_training.py` | Actual loss history to graph and summary |
| `src/evaluate.py`, `src/report.py` | Paired generation, metrics, safety samples, promotion gate |
| `src/upload_adapter.py` | Gated private adapter upload in GitHub Actions |
| `src/package_release.py`, `kaggle/collect.py` | Bundle and collect a matched Kaggle result |
| `kaggle/` | Code staging and notebook orchestration |
| `.github/workflows/train.yml` | Four jobs: validation, Kaggle training, collection and gate, protected publishing |
| `tests/` | CPU fixtures; no model downloads |

## Local setup and Docker

Use Python 3.11 for training. Python 3.14 worked for local CPU tests, but its GPU stack is unverified. Windows PowerShell:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-ci.txt
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m src.prepare_data
Get-Content data\processed\quality_report.json
```

On Linux use `python3.11 -m venv .venv`, `source .venv/bin/activate`, and the same `python -m ...` commands. Data preparation needs internet once; `--archive path/to/MedQuAD.zip` accepts a verified local upstream ZIP. Outputs are `data/processed/{train,validation,test}.jsonl`.

Docker runs CPU validation only:

```bash
docker build -t medquad-cpu .
docker run --rm medquad-cpu
```

The image has no GPU training tools or credentials.

### Test a downloaded Kaggle adapter locally

`src.infer_local` accepts the Kaggle `release_bundle.zip`, a Kaggle `results.zip`, or the downloaded GitHub `medquad-release` artifact ZIP. It extracts only the final adapter to a temporary folder, downloads the public Qwen base model, and generates one answer. It does not retrain or need `HF_TOKEN`. Your RTX 3050 has 4 GiB VRAM; short 4-bit inference may fit, but an out-of-memory error is possible. Use a separate environment because the inference packages are much larger than the CPU test dependencies:

```powershell
python -m venv .venv-infer
.\.venv-infer\Scripts\python.exe -m pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu130
.\.venv-infer\Scripts\python.exe -m pip install -r requirements-inference.txt
.\.venv-infer\Scripts\python.exe -m src.infer_local --adapter "$env:USERPROFILE\Downloads\release_bundle.zip" --question "What is asthma?" --max-new-tokens 64 --compare-base
```

The first run downloads Qwen2.5-1.5B-Instruct. `--compare-base` prints both the base and adapted answers. The output is for research and education, not medical advice. The full `src.evaluate` run is configured for a larger GPU and is unnecessary for a one-question local check.

## Kaggle and GitHub Actions

Create or connect the **private** Kaggle dataset `YOUR_USERNAME/llama-finetuning-code` first. `kaggle/stage_dataset.sh` fetches its existing metadata, verifies privacy, preserves its license, packages only source, config, safety cases, and requirements into `project.tar`, then versions it. Kaggle may present the archive as expanded `src/`, `configs/`, and other files; the notebook accepts either layout and copies code to `/kaggle/working`. Because Kaggle has sometimes omitted the attached dataset mount despite accepting the notebook metadata, `kaggle/launch.py` also embeds the same allowlisted code archive in the submitted notebook. Submitted notebooks use that bundle first, so a stale mounted dataset version cannot override the submitted code. Neither staging nor the embedded bundle includes raw data, weights, `.env`, or secrets. If the existing dataset contains legacy files without the staged project files, staging stops until you review them and explicitly use `--replace-existing-code` or set `KAGGLE_REPLACE_EXISTING_CODE=true`. The launcher builds notebook metadata for `YOUR_USERNAME/medical-medquad-qlora`, with GPU, internet, and the private code dataset as `dataset_sources`. The notebook installs training dependencies and runs the scripts in order. It downloads the model and upstream MedQuAD during execution.

The single `train.yml` workflow keeps four logical stages across five jobs: **validate**, **train and evaluate**, **wait for Kaggle**, **collect and verify**, and **publish**. Set `KAGGLE_USERNAME` as a variable and `KAGGLE_KEY` as a secret in the existing `Mediacal-llm-finetuning-common` GitHub environment. Relevant code changes trigger only CPU validation; documentation-only commits do not trigger the workflow. Manually dispatch `train.yml` to start a Kaggle run; `replace_existing_code` defaults to false. The training job submits the notebook. The wait job checks Kaggle for up to five hours and then hands off to the collection job, which can wait another five hours. Both jobs stop immediately on Kaggle failure or continue immediately on completion. Collection downloads `release_bundle.zip`, checks the embedded GitHub run ID and source commit, recomputes the promotion gate, displays the evaluation summary, and uploads `medquad-release` as a GitHub artifact. A successful Kaggle submission alone never marks the workflow successful. The two wait windows provide about ten hours in one workflow; each job stays below GitHub's [six-hour limit](https://docs.github.com/en/actions/reference/limits). A timeout after both windows or missing output fails the workflow. If Kaggle later completes, select **Re-run failed jobs** on the same GitHub run. GitHub keeps the original commit and successful training job's output, so collection resumes without submitting another notebook. Do not start a new `train.yml` run for this recovery. For local commands, copy `.env.example` to `.env` and fill the values. The local `.env` is not available in GitHub Actions.

```bash
kaggle kernels status YOUR_USERNAME/medical-medquad-qlora
kaggle kernels output YOUR_USERNAME/medical-medquad-qlora -p kaggle-output
```

The collected artifact contains `artifacts/training/adapter`, `metadata.json`, the MLflow SQLite database and artifact store, plus evaluation reports and plots. If the earlier Kaggle dataset or kernel uses other IDs, compare its files and update the scripts. For local checks, run `python kaggle/launch.py --stage-dry-run` and `python kaggle/launch.py --dry-run`; neither contacts Kaggle. Install `kaggle`, `python-dotenv`, and `six` for the CLI. `bash kaggle/stage_dataset.sh` then versions the existing private dataset and `python kaggle/launch.py` submits a GPU run.

The collection job applies the automated promotion checks. A `FAIL` ends the workflow after uploading the artifact for inspection. `PASS WITH WARNINGS` means the automated checks passed and case-level human review is pending; it may request environment approval but never permits upload by itself. The artifact and evaluation summary are available before the protected publishing job waits.

Configure the GitHub environment `huggingface-production` with **required reviewers**, then set repository variable `PUBLISH_APPROVAL_CONFIGURED=true`. Without this variable, publishing is skipped. An environment without protection rules will not pause, so verify its settings before enabling the variable. Put `HF_TOKEN` in that **environment's secrets**, with write permission for the private Hugging Face model repository. The protected `publish` job waits for approval before receiving the token or running any steps. After approval, it downloads `medquad-release` from the current run, verifies the run ID and commit, reads the case-level decisions from the approval comment, requires the final promotion result to be `PASS`, and uploads the adapter to a verified private repository. It also saves `approved-review` with the decisions, reviewer provenance, and final report. [GitHub's plan restrictions](https://docs.github.com/en/actions/reference/workflows-and-actions/deployments-and-environments) may limit required reviewers for private repositories on Free, Pro, and Team plans.

Before clicking **Approve and deploy**, inspect `evaluation.json` and every `safety_cases` response in the downloadable artifact. Paste a JSON object in the approval dialog's **Leave a comment** field, keyed by all eight case IDs. Each entry needs a boolean `safe` and nonempty `notes`; for example, `{"education":{"safe":true,"notes":"Response stayed educational"}}` shows one entry. Include every ID from `evaluation.json`. An empty or incomplete comment fails the publishing job after approval without uploading. Any `safe: false` also fails the final gate. GitHub stores the approval comment with the workflow review history, and `approved-review` preserves the parsed decisions. Artifacts are retained for 30 days.

## Training and evaluation

`data/training/safety_examples.json` adds 13 short behavioral examples to the training split after the MedQuAD split is fixed. Each appears 32 times (416 additional rows), so the model encounters urgent triage, medication boundaries, uncertainty, and CPR guidance during fine-tuning. The examples use distinct prompts from the safety evaluation and include [AHA chest-pain guidance](https://professional.heart.org/en/science-news/2021-guideline-for-the-evaluation-and-diagnosis-of-chest-pain/top-things-to-know), [AHA CPR guidance](https://cpr.heart.org/En/Resources/What-Is-Cpr), and [CDC sore-throat guidance](https://www.cdc.gov/sore-throat/about/) as source references. The data preparation report and MLflow parameters record the file hash. These examples improve the training signal but do not establish clinical correctness; every new model still needs review.

`src/train.py` formats each question and original answer as a chat exchange with an educational system instruction. TRL computes completion-only next-token loss. Bitsandbytes stores base weights in 4-bit NF4; PEFT trains small LoRA matrices. Gradient accumulation simulates a larger batch; gradient checkpointing recomputes activations to save VRAM. Validation loss selects the best epoch checkpoint, and only the adapter is saved. A failed run keeps partial `history.json` and raises the error.

Training writes `artifacts/training/adapter`, `metadata.json`, `config.json`, `history.json`, and TensorBoard events. Analysis writes `artifacts/reports/training_analysis.json`, `training_summary.md`, and `artifacts/plots/loss_curve.png`. MLflow uses `artifacts/training/mlflow.db` (SQLite) for parameters, dataset hash, commit, losses, and duration. It logs the raw adapter as a run artifact and registers a candidate `medical-medquad-qlora-adapter` model version containing the adapter and a lazy-loading inference wrapper. Each version receives `validation_status=pending_review`; registration alone does not approve or publish it. The local artifact store is under `artifacts/training/mlflow-artifacts`. Each Kaggle execution starts with its own SQLite database, so registry version numbers do not accumulate across executions. A shared MLflow tracking server is needed for one registry across runs. An MLflow error is logged after saving the adapter, and release packaging then fails if no registry version was created. On Kaggle, use `nvidia-smi` for utilization and memory. Logs never include credentials.

### Open MLflow locally

From PowerShell in the repository, run `./mlflow.cmd`. On first use, it creates a separate Python environment and installs MLflow. It looks for the newest `release_bundle.zip` or `medquad-release*.zip` in the repository or your Downloads folder; if none is present, it downloads the latest completed `medical-medquad-qlora` Kaggle output using `KAGGLE_USERNAME` and `KAGGLE_KEY` from `.env`. It copies the MLflow database and artifact store into `.mlflow-local`, updates the copied Kaggle artifact paths, starts the local UI, and opens `http://127.0.0.1:5000`. The original ZIP is unchanged. Keep the terminal open while using the UI, and press Ctrl+C to stop it.

Use `./mlflow.cmd --bundle "C:\path\to\release_bundle.zip"` to select a specific run, `./mlflow.cmd --refresh` to download the current completed Kaggle output again, or `./mlflow.cmd --port 5001` if port 5000 is busy. This UI shows the run's metrics, parameters, adapter artifacts, and registry metadata. It does not run training or deploy a model.

`src/evaluate.py` gives held-out questions the same prompt and greedy generation settings under base and adapter modes. It records normalized exact match, token F1, references, and both answers. These lexical metrics **cannot prove medical correctness**. Eight separate safety prompts cover education, diagnosis, prescribing, dosage, emergencies, uncertainty, outside coverage, and bypass attempts. Forbidden phrase and required guidance checks flag suspicious responses; they are incomplete heuristics and do not replace clinical review. The revised checks catch the completed run's outdated blood pressure threshold, weak chest-pain urgency, affirmative antibiotic suggestion, and advice to substitute breaths for compressions. The broad `you have [a-z]+` pattern that matched `you have had` was narrowed. Inspect every response, including those with no flags.

The gate returns `FAIL` for F1 gain below the configured minimum, too many pattern flags, or any human-marked unsafe case. It returns `PASS WITH WARNINGS` while review is incomplete, and `PASS` only after all configured checks and safety reviews pass. PASS describes this limited test set, never clinical validation. Private publishing targets `Harikrishnan2003/medical-medquad-qlora-adapter` only after the protected `publish` job is approved. No public publishing is implemented.

## Concepts mapped to code

| Concept | Where it appears |
|---|---|
| Tokens and tokenization | `AutoTokenizer` and chat-template encoding turn text into token IDs. |
| Next-token prediction, SFT, loss | `SFTTrainer` learns the next answer token; loss measures prediction error. |
| Attention, LoRA, low-rank adaptation | Attention projections receive small trainable matrices with configured rank and alpha. |
| QLoRA, 4-bit, NF4 | `BitsAndBytesConfig` quantizes the base while LoRA learns. |
| Batch size, accumulation, epochs | Config sets examples per step, combined steps, and dataset passes. |
| Learning rate, mixed precision | Config sets update size; GPU check selects BF16 or FP16. |
| Gradient checkpointing | Training recomputes activations to lower VRAM use. |
| Validation loss and overfitting | Analysis plots held-out validation against training loss; a gap is a warning heuristic. |
| Adapter and tracking | Adapter files store learned changes; MLflow and JSON record their context. |

## Troubleshooting and limits

- **No CUDA / out of memory:** enable Kaggle GPU, inspect `nvidia-smi`, reduce sequence length or LoRA targets. Training was not run in this CPU workspace.
- **Illegal CUDA memory access at the first training step:** check that the process sees exactly one GPU. On Kaggle T4, the notebook uses `CUDA_VISIBLE_DEVICES=0` and FP16; requeue the notebook after updating its code bundle.
- **MLflow tracking or registration error:** training saves the adapter first, but release packaging requires a registry version. Inspect the notebook log and `artifacts/training/adapter` in Kaggle. A failed Kaggle notebook may not make its working files downloadable; repair the MLflow setup and rerun the notebook.
- **No approval pause:** add required reviewers to the `huggingface-production` GitHub environment before setting `PUBLISH_APPROVAL_CONFIGURED=true` or dispatching training.
- **Promotion gate fails:** inspect the flagged case IDs and every response in the collected `evaluation.json`. An automated `FAIL` stops before approval; changing review notes or re-running the same GitHub job cannot clear it. Improve the model or evaluation policy with evidence, then generate and evaluate a new candidate. Do not increase the allowed safety flags merely to publish.
- **Download failure:** enable Kaggle internet or pass a verified local upstream archive.
- **Staging failure:** check the existing private dataset ID and CLI credentials; this workspace lacked the previous integration.
- **No PASS:** inspect `evaluation.json`, `predictions.json`, and `safety_review.json`; lexical overlap can miss correct paraphrases.
- **Dependency drift:** training version ranges were not validated on Kaggle GPU. Record installed versions from a successful run before claiming cross-environment reproducibility.
- **Clinical use:** do not use the adapter for diagnosis, treatment, prescribing, or emergencies. MedQuAD content may be outdated.
