# GPU Media Worker (HW2)

> Homework 2 submission for [DataTalksClub / Production AI Agents for Media Generation](https://github.com/DataTalksClub/production-ai-agents-for-media-generation.git).

An AI media-generation agent and automated visual quality judge for creating brief-compliant idiom flashcard illustrations on spot cloud GPUs. It helps AI engineers and course developers generate multiple prompt variations in a single GPU job and filter out off-brief images before committing to expensive video generation.

## Problem

- **High fixed GPU startup costs:** Booting a cloud GPU and loading an image model takes significant time; running a separate job for every prompt variation wastes both time and budget.
- **Frequent constraint violations:** Image models often ignore negative prompt rules—adding unwanted text, watermarks, or people—which ruins downstream animations.
- **Unreliable self-grading:** When the same agent that writes prompts also evaluates its own images, it tends to accept flawed outputs.
- **Costly downstream failures:** Sending an unreviewed keyframe to a 10–20 minute video generation job wastes GPU time on unusable frames.

## Demo

The main script (`hw2.py`) takes an idiom brief (currently `"Fernweh"` — longing for distant places), writes 3 distinct visual prompts, generates all 3 images in one spot NVIDIA L40S Nebius Job, downloads them from Object Storage, and reviews each image against the brief with a separate vision-language judge.

Running `uv run python hw2.py` streams tool calls and prints the agent summary and structured judge verdicts:

```text
TOOL CALL (flashcard_agent): generate_idiom_art({"prompts": [...]})
TOOL CALL (flashcard_agent): review_flashcard({"path": ".../out/idiom/idiom-.../image-0.png"})
TOOL CALL (flashcard_agent): review_flashcard({"path": ".../out/idiom/idiom-.../image-1.png"})
TOOL CALL (flashcard_agent): review_flashcard({"path": ".../out/idiom/idiom-.../image-2.png"})

--- AGENT SUMMARY ---
...

--- JUDGE REVIEWS ---
image-0.png: PASS
image-1.png: RETRY
  Problems: ...
  Fix: ...
```

For a zero-GPU interactive walkthrough of the judge and video-gating loop, open [`04-judge-loop.ipynb`](04-judge-loop.ipynb), which replays prepared assets from [`judge-fixtures/`](judge-fixtures) while making real LLM judge calls.

## Evaluation

Vision-language judge models were evaluated in [`04-judge-loop.ipynb`](04-judge-loop.ipynb) against three reference images in [`judge-fixtures/`](judge-fixtures) (`02-first-image.png` expected `PASS`; `2b_gift_under_stars.webp` expected `RETRY` due to a person; `h100_k01_illustration.png` expected `RETRY` due to corner letters):

| Model | Accuracy | False Acceptances | Total Tokens | Notes |
| --- | --- | --- | --- | --- |
| `zai-org/GLM-5.3-Flash` | 2/3 | 1 | 4,073 | Caught person; missed corner letters |
| `nvidia/Nemotron-3.5-Super-VL` | 2/3 | 1 | 4,241 | Caught person; missed corner letters |
| `MiniMaxAI/MiniMax-M3.1-Flash` | 0/3 | 0 | 0 | Returned API errors on all 3 calls |

- **Consistency check:** `zai-org/GLM-5.3-Flash` was run 5 times per fixture (15 calls total) and matched its baseline verdicts 15/15 times.
- **Model selection:** `hw2.py` pins `zai-org/GLM-5.3-Flash` for `flashcard_judge` and uses `lesson_model()` (`GLM-5.3-Flash` with `MiniMax-M3.1-Flash` and `Nemotron-3.5-Super-VL` fallbacks) for `flashcard_agent`.

## Testing

There is currently **no automated `pytest` test suite** in this repository.

Verification is performed through notebook checks in [`04-judge-loop.ipynb`](04-judge-loop.ipynb):
- **Gate test (Section 3):** Verifies that `generate_video` refuses an unreviewed keyframe, refuses a `RETRY`-verdict keyframe, and refuses a second video call in the same run using `Card` dependency state.
- **End-to-end judge loop (Section 4):** Runs `media_agent` against prepared fixture batches and real Token Factory judge calls, confirming prompt revision after `RETRY` verdicts.

## Monitoring and Cost Tracking

- **Job metrics:** `job_gen.py` writes `metrics.json` (`kind`, `started_at`, `finished_at`, `load_s`, `latency_s`) alongside generated images in Object Storage so model load time can be separated from per-image generation time.
- **GPU cost accounting:** `gpu_utils.py` provides `add_cost()` and `print_costs()` to estimate USD spend per GPU run (`running_s`, `start + load_s`, `generation_s`, `USD`).
- **Agent tool tracing:** `NamedCallback` in `agent_utils.py` prints every `FunctionToolCallEvent` (agent name, tool name, and arguments) to stdout during execution.
- **Cleanup:** `hw2.py` records every created Job in `hw1_jobs` and cancels any unfinished Jobs in a `finally` block; `gpu_utils.py` provides `delete_agent_endpoints()` and `delete_unfinished_jobs()` for cleaning up leftover cloud resources.

## Quickstart

### Prerequisites

- **Python:** `>=3.14`
- **Package manager:** [`uv`](https://docs.astral.sh/uv/)
- **Nebius Token Factory API key** (required for all scripts and notebooks)
- **Nebius CLI (`nebius`) & AWS CLI (`aws`)** configured for Nebius Object Storage (required for `hw2.py` and `03-gpu-tools.ipynb` GPU Jobs; **not** required for `04-judge-loop.ipynb`)

### Setup

```bash
git clone https://github.com/gxobst/gpu-media-worker-hw2.git
cd gpu-media-worker-hw2
uv sync
cp .env.example .env
```

Fill in `.env` with your credentials (see [Data and Configuration](#data-and-configuration)).

### Run the Homework 2 Script

```bash
uv run python hw2.py
```

Generated requests and downloaded images are saved under `out/idiom/` (gitignored).

### Run the Notebooks

```bash
uv run jupyter lab
```

- Open `04-judge-loop.ipynb` to run the judge evaluation and gate tests using local fixtures (LLM token cost only, no GPU required).
- Open `03-gpu-tools.ipynb` to run the Endpoint lifecycle and batch Job experiments on Nebius.

## Data and Configuration

### Environment Variables (`.env`)

See [`.env.example`](.env.example) for the template:

| Variable | Required | Description |
| --- | --- | --- |
| `NEBIUS_API_KEY` | Yes | Nebius Token Factory API key used by `agent_utils.py` for agent and judge LLM calls. |
| `BUCKET` | For GPU Jobs | Nebius Object Storage bucket name (no `s3://` prefix) for Job inputs/outputs in `hw2.py` and `03-gpu-tools.ipynb`. |
| `S3_ENDPOINT_URL` | No | Object Storage endpoint URL; defaults to `https://storage.eu-north1.nebius.cloud`. |
| `IMAGE_ENDPOINT` | For Endpoints | Sana endpoint URL used by `gen.py` and `03-gpu-tools.ipynb`. |
| `VIDEO_ENDPOINT` | For Endpoints | Wan2.2-I2V-A14B endpoint URL used by `gen.py` and `03-gpu-tools.ipynb`. |
| `VIDEO_TOKEN` | For Endpoints | Bearer token for the video endpoint, if required. |

### Fixtures

[`judge-fixtures/`](judge-fixtures) contains three prepared test images (`02-first-image.png`, `2b_gift_under_stars.webp`, `h100_k01_illustration.png`) and one recorded clip (`h100_k01_clip.mp4`) used by `04-judge-loop.ipynb`.

## Deployment

This project does not have a public web deployment. The orchestration agent runs locally via `hw2.py` or Jupyter notebooks, while GPU image generation is offloaded to Nebius Serverless Jobs (`docker.io/mnrozhkov/santa-worker:v0.1.0` on `l40s` spot GPUs) and Nebius Endpoints.

## Architecture

```text
User Brief (IDIOM_BRIEF)
        │
        ▼
flashcard_agent (PydanticAI + FallbackModel)
        │
        ├──► generate_idiom_art(1..3 prompts)
        │         │
        │         ▼
        │    Nebius Spot L40S Job (docker.io/mnrozhkov/santa-worker:v0.1.0)
        │    runs injected /job/job_gen.py with /job/request.json
        │    (retries once if preempted)
        │         │
        │         ▼
        │    Nebius Object Storage (s3://$BUCKET/jobs/<name>/image-*.png + metrics.json)
        │         │
        │         ▼
        │    Local download to out/idiom/<name>/ via aws s3 cp
        │
        └──► review_flashcard(path)
                  │
                  ▼
             flashcard_judge (zai-org/GLM-5.3-Flash -> structured Review)
                  │
                  ▼
             Verdict (PASS / RETRY + problems + fix)
```

- **`flashcard_agent`** writes 3 visual prompts, invokes `generate_idiom_art` once, and submits every returned image to `review_flashcard`.
- **`generate_idiom_art`** packages the prompts into `request.json`, launches a single `l40s` spot Job so Sana loads only once, retries once on `Preempted` status, and downloads `image-0..N.png`.
- **`flashcard_judge`** evaluates each PNG independently against `IDIOM_BRIEF` and returns a validated Pydantic `Review` (`RETRY` requires both `problems` and a `fix`).

## Project Structure

```text
.
├── hw2.py                     # Main Homework 2 script: spot L40S Job generation + judge review
├── 03-gpu-tools.ipynb         # Lesson 2.3: managing Nebius Endpoints, batch Jobs, and GPU costs
├── 04-judge-loop.ipynb        # Lesson 2.4: judge model comparison, consistency check, and video gate
├── agent_utils.py             # Token Factory model helpers, FallbackModel, NamedCallback, show_gallery
├── gpu_utils.py               # Nebius CLI / S3 wrappers, GPU cost tracking, resource cleanup helpers
├── gen.py                     # HTTP clients (ImageGenerator, VideoGenerator) for Sana & Wan2.2 endpoints
├── job_gen.py                 # In-container worker script injected into Nebius Jobs to run Sana batches
├── judge-fixtures/            # Prepared images and video clip for zero-GPU judge evaluation
├── .env.example               # Template for required and optional environment variables
└── pyproject.toml             # Project metadata and Python >=3.14 dependencies (managed with uv)
```

## Decisions and Trade-offs

- **Batch spot Jobs (`1–3` prompts) over per-prompt Jobs or dedicated Endpoints:** Running up to 3 prompts in one `l40s` spot Job pays the VM startup and Sana model-load cost once instead of three times. The downside is spot preemption risk, which `hw2.py` mitigates with one automatic retry (with an easy switch to `on-demand` if needed).
- **Separate `flashcard_judge` over agent self-review:** Isolating image review in a dedicated PydanticAI `Agent` with `output_type=Review` prevents the prompt-writing agent from rationalizing missing brief requirements.
- **`FallbackModel` for orchestration vs. pinned model for judging:** `flashcard_agent` uses `lesson_model()` (`GLM-5.3-Flash` + two fallbacks) to survive transient HTTP 529 overload errors during multi-step runs, while `flashcard_judge` pins `zai-org/GLM-5.3-Flash` so evaluation verdicts remain consistent.

## Limitations and Future Work

### Limitations

- **No automated test suite or CI/CD:** Correctness relies on manual execution and notebook checks (`04-judge-loop.ipynb`).
- **Single-pass hardcoded brief in `hw2.py`:** `hw2.py` evaluates one batch of 3 prompts for the hardcoded `"Fernweh"` brief; it does not yet retry generation automatically using the judge's `fix` or trigger video generation.
- **Subtle text detection:** In the `04-judge-loop.ipynb` benchmark, `zai-org/GLM-5.3-Flash` missed small corner letters in `h100_k01_illustration.png` (1/3 false acceptance).
- **Windows `certifi_win32.py` shim:** `hw2.py` writes a local `certifi_win32.py` shim at startup to work around Windows SSL certificate lookup issues (excluded from git via `.gitignore`).

### Future Work

1. Port the `Card` dependency gate and multi-batch retry loop from `04-judge-loop.ipynb` into `hw2.py` so `RETRY` verdicts automatically trigger a refined batch before video generation.
2. Accept the idiom brief and output count as CLI arguments (e.g., via `typer`, which is already in `pyproject.toml`).
3. Add `pytest` unit tests for `Review` validation, `gpu_utils.py` cost calculations, and spot-preemption retry handling.
