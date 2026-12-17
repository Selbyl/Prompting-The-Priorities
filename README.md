# Prompting the Priorities on two RX 6900 XT GPUs

This fork of [LLM-Vulnerability-Prioritization/Prompting-The-Priorities](https://github.com/LLM-Vulnerability-Prioritization/Prompting-The-Priorities) runs the vulnerability-prioritization experiment with **local GGUF files and llama.cpp**. It does not send prompts, responses, or inference telemetry to OpenRouter or another hosted inference provider.

The original repository accompanies _Prompting the Priorities: Evaluating LLMs for Organization-Specific Vulnerability Prioritization_, a workshop paper for the Workshop on AI for Cyber Threat Intelligence (WAITI) at the 2025 Annual Computer Security Applications Conference (ACSAC).

## Ubuntu Server 24.04 LTS setup

Use a fresh x86-64 installation and a regular account with sudo access. This branch uses the kernel amdgpu driver and [Mesa RADV](https://docs.mesa3d.org/drivers/radv.html) with [llama.cpp Vulkan](https://github.com/abetlen/llama-cpp-python#installation). No desktop, NVIDIA packages or ROCm installation is needed. The Windows instructions below apply only to the inherited CUDA path.

One local Ray worker reserves two GPUs and requests a 1:1 layer split for one Qwen2.5-7B-Instruct Q4_K_M model. Per-card allocation can differ. Both cards must be visible as distinct RX 6900 XT devices. This setup tests single-model latency and throughput. It does not run two independent copies or assume a twofold speedup.

### 1. Prepare the server

```bash
sudo apt update
sudo apt install -y git
git clone --branch Ubuntu_RX6900XT_Test --single-branch https://github.com/Selbyl/Prompting-The-Priorities.git
cd Prompting-The-Priorities
bash setup-ubuntu.sh
```

If setup adds your user to the render group, log out of all sessions and reconnect, or reboot. Return to the checkout and run `bash setup-ubuntu.sh` again. The script installs build tools and Vulkan packages, builds llama-cpp-python 0.3.25 in .venv, and checks the driver. Ubuntu's Universe repository must be enabled for the build dependencies. For a private checkout use your usual authenticated Git access.

### 2. Check both cards and test generation

```bash
bash run-radeon.sh check
bash run-radeon.sh download
bash run-radeon.sh smoke
```

The download command fetches both official Qwen GGUF shards (4.68 GB total) at a fixed revision and verifies SHA-256 hashes. Alternatively copy the two original shards into models/ and run the same command to verify existing files. The smoke test needs no dataset. Look for two device UUIDs, positive Vulkan0 and Vulkan1 model buffers, and a generated answer. The worker rejects missing devices, incomplete layer offload and unrecognized placement reports. A successful device check alone does not prove model execution.

If detection fails, inspect `lspci -nnk`, `ls -l /dev/dri/render*`, `id` and `vulkaninfo --summary`. Check that both cards use amdgpu and the account can access both render nodes. The launcher selects only Mesa's Radeon ICD. A headless session may report missing display surface information. If allocation fails, check available VRAM on each card. Reducing context can exclude long prompts and changes comparability.

### 3. Replay the same archived prompts

Transfer your original tab-delimited LLM-QUERY-RESPONSES.csv to the server. The example below assumes it is in the repository root. For a different location pass the quoted absolute CSV path after prepare, pilot or full.

```bash
bash run-radeon.sh prepare
bash run-radeon.sh pilot
# Optional full run after validating the pilot
bash run-radeon.sh full
```

Use `tmux new -s radeon` before a long run over SSH. Detach with Ctrl+B then D and reconnect with `tmux attach -t radeon`. Each launch starts a fresh run. To monitor both cards from a second shell, run `watch -n 1 'grep . /sys/class/drm/card*/device/gpu_busy_percent /sys/class/drm/card*/device/mem_info_vram_used'`.

The Ubuntu launcher reuses time_4090.py for the same sampling, generation settings and weighted estimate. The explicit configs/dual-radeon.json selects Vulkan and a 98,304-token context. Its placeholder cutoff is unused for archive replay. Compare weighted_hours, valid responses and gpu_placement in file_dumps_pilot_*/timing.json. The two GPU identifiers and model buffer sizes are also recorded in inference telemetry. Use the same archive and generation settings for the Windows comparison. No Radeon throughput has been measured on this branch yet.

## Windows CUDA timing pilot

Double-click **Run 4090 Pilot.cmd** to time a sample of archived prompts on one local model. The launcher uses `%LOCALAPPDATA%\PTP-Models\venv` first and falls back to the repository's `.venv`. See [Installation](#installation) for the CUDA build. The RTX 4090 pilot used Python 3.11 and the [llama-cpp-python 0.3.25 CUDA 13.0 Windows wheel](https://github.com/abetlen/llama-cpp-python/releases/tag/v0.3.25-cu130).

1. Place both [Qwen2.5-7B-Instruct Q4_K_M GGUF shards](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct-GGUF/tree/bb5d59e06d9551d752d08b292a50eb208b07ab1f) in `%LOCALAPPDATA%\PTP-Models`. Keep their original filenames. The preset uses 98,304 context tokens. Its cutoff date is an unused placeholder because the prompts are already selected. For another GGUF, pass `--config configs/local.json` with one model and one replica.
2. Put the tab-delimited `LLM-QUERY-RESPONSES.csv` in the checkout root, pass `--csv`, or create the ignored `configs/pilot.local.json` with a local path such as `{"csv":"D:/Data/LLM-QUERY-RESPONSES.csv"}`.
3. Run one of these commands in PowerShell from the checkout.

```powershell
# Verify local paths and sample selection without starting inference
& ".\Run 4090 Pilot.cmd" --prepare-only

# Time the pilot
& ".\Run 4090 Pilot.cmd"

# Optional full replay of all 41,472 archived queries on one local model
& ".\Run 4090 Pilot.cmd" --full
```

The script reads identifiers and system/user prompts from the archived GPT-4o mini cohort. It excludes historical responses and scoring labels. The cohort name selects input rows only. All inference runs through local llama.cpp with CUDA.

The reference archive yields 112 pilot queries across techniques, scenarios, trials and prompt lengths. Each run creates a fresh `file_dumps_pilot_*` directory with responses, Ray telemetry and `timing.json`. Keep these files private. The launcher overwrites `4090-last-run.log` each time.

Use `weighted_hours` for the pilot estimate. It weights mean inference times by user prompt character length bands in the full cohort, adds observed per-query overhead and counts startup and shutdown once. Sparse long-prompt bands can make this estimate noisy. Full replay reports `measured_hours`. Both exclude CSV preparation and downstream evaluation. This replay measures a single model on archived prompts and does not implement the dissertation factorial design.


## How this fork differs

| Area | Original project | This fork |
| --- | --- | --- |
| Inference | Hosted models through the OpenRouter HTTP API | In-process llama.cpp via llama-cpp-python |
| Task distribution | A local `multiprocessing.Pool` | Bounded batches scheduled across persistent Ray model actors |
| Model residency | Managed by an external provider | One model per actor on a CUDA GPU or split across two Vulkan GPUs |
| Telemetry | Provider response envelopes plus per-process TSV checkpoints | A single Ray recorder actor writes an idempotent SQLite database and a run manifest on local storage |
| Recovery | Chunk files rewritten after each request | Stable query IDs allow a run to resume from durable recorded results |
| Network behavior | Requires an OpenRouter endpoint and API key | No provider endpoint, API key, HTTP inference path, or remote model fallback |
| Privacy controls | Provider-dependent | Local Ray scheduling with usage statistics disabled |

This is a new experiment, not a model-for-model reproduction of the original paper. GPT-4o mini, Claude 3 Haiku, and Gemini Flash are not locally deployable as GGUF weights. Configure truthful IDs, cutoff dates, context windows, revisions, and local paths for the open-weight models you actually run. Changing the model cohort also changes the pre-/post-cutoff sample boundaries.

See the live [comparison with upstream](https://github.com/LLM-Vulnerability-Prioritization/Prompting-The-Priorities/compare/main...Selbyl:main).

## Local architecture

```text
main.py
  |-- prepares the Vulnrichment/VulZoo experiment rows
  |-- groups pending rows by configured local model
  |-- keeps one bounded batch in flight per Ray actor
  |-- LocalModelWorker actors
  |     |-- load one GGUF and verify CUDA offload
  |     |-- preserve separate system and user chat roles
  |     `-- return validated SSVC JSON and local token counts
  `-- LocalTelemetryRecorder actor
        |-- ray_local/telemetry.sqlite3
        `-- ray_local/run_manifest.json
```

Models are processed one at a time by default so every available replica can work on one model without pinning the entire model cohort in GPU memory. At most one batch is queued per actor, which prevents a large configured experiment from flooding Ray's object store.

## Windows CUDA requirements

- Python 3.11-3.12. The supported SSVC release requires Python 3.11 or newer.
- An NVIDIA GPU with enough VRAM for all model layers and the configured context per replica.
- Local GGUF instruction models with embedded chat templates supporting system and user roles.
- Local Vulnrichment and processed VulZoo input snapshots, as required by the original pipeline.

Model weights are intentionally not included. Review each model's license before provisioning it.

## Installation

For Windows CUDA only, create a Python 3.11-3.12 environment and install the project dependencies:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
$env:CMAKE_ARGS = "-DGGML_CUDA=ON"
python -m pip install --no-cache-dir --no-binary llama-cpp-python -r requirements.txt
```

Install a compatible NVIDIA driver, CUDA toolkit and C++ build tools before building in a fresh environment. See the [binding installation guide](https://github.com/abetlen/llama-cpp-python#installation) for CUDA wheel options. A CPU wheel cannot run benchmarks. Each worker checks the llama.cpp load report for a CUDA model buffer and full layer offload. Missing or unrecognized reports stop the run. Tokenization and scheduling still use the CPU.

Pin and retain the resolved environment used for a published experiment. Dynamic package installation on Ray workers is deliberately not part of this project.

## Configuration

Copy the example and edit the untracked local file:

```powershell
Copy-Item configs\local.example.json configs\local.json
```

Each model entry must include:

- `id`: the exact model identity reported in results.
- `path`: a local .gguf file, relative to the configuration file or absolute. URLs are rejected.
- `revision`: a local revision or checksum suitable for experiment provenance.
- `cutoff_date`: the model's documented training cutoff in `YYYY-MM-DD` form.
- `context_window`: the usable context length for this deployment.
- Set backend to llama_cpp and num_gpus to 1. Remove the old dtype setting. Record quantization in the model ID or revision.
- Set replicas and num_cpus to fit the machine. Each concurrent replica needs its own GPU.

Unset RAY_ADDRESS and keep ray.address at local. Start a new run when migrating from Transformers so results remain separate.

The default sampling settings preserve the original OpenRouter request parameters: temperature `0.7`, top-k `50`, and top-p `0.7`. `max_new_tokens` and the base seed are explicit in the local configuration. Prompts that would exceed the configured context fail rather than silently dropping vulnerability evidence.

## Run on one owned machine

Leave `ray.address` set to `local`, size `local_num_cpus` and `local_num_gpus` for the machine, and run:

```powershell
python main.py --config configs\local.json
```

The script starts a local Ray runtime without its dashboard and shuts it down after the pipeline completes.

## Local telemetry and resumption

Every run writes under `file_dumps_<run-id>/ray_local/`:

- `telemetry.sqlite3` contains `responses` and `telemetry` tables.
- `run_manifest.json` records the configuration, local model paths/revisions, source checkout fingerprint, Python and dependency versions, cluster resources, and privacy settings.
- The final compatible query dataset is `Step_5_1_Run_LLM_Queries.tsv` in the run directory.

Telemetry includes query/model IDs, hashes, Ray node/actor/task IDs, timestamps, latency, token counts, sampling parameters, retry attempts, status, and truncated errors. Full prompts remain in the experiment result dataset for compatibility with the upstream analysis; they are not duplicated into telemetry.

To resume a run, reuse both its ID and output directory:

```powershell
python main.py `
  --config configs\local.json `
  --run-id 20260811-local-study `
  --output-directory file_dumps_20260811-local-study
```

Recorded query IDs are restored from SQLite and not resubmitted. Backend failures are retried up to the configured limit before a terminal error is recorded. An exhausted Ray actor failure stops the model run without marking its batch as processed. The recorder uses a unique query key, so a Ray retry cannot create a duplicate final observation. A resume is rejected if the run ID, configuration, source checkout, or recorded runtime dependencies have changed.

## Validation

The normal test suite uses deterministic fake model actors and needs no model weights, GPU, or internet connection:

```powershell
python -m unittest discover -s tests -t . -v
python -m compileall -q .
```

The tests exercise configuration safety, strict SSVC response validation, stable query IDs, SQLite deduplication, bounded Ray execution, result ordering, and resume behavior. They also assert the local-only environment switches.

## Original experiment flow

The analysis stages remain compatible with the upstream project. The optional Bokeh dashboard remains a separate manual analysis step, as it was in the upstream entry point:

1. Process ground-truth SSVC data from [Vulnrichment](https://github.com/cisagov/vulnrichment).
2. Process vulnerability data from [VulZoo](https://github.com/NUS-Curiosity/VulZoo).
3. Parse vulnerability data by prompting technique and prompting best practice.
4. Select vulnerabilities common to both sources.
5. Query the configured local models through Ray.
6. Clean the four SSVC decision points and evaluate model/prompting performance.

The upstream analysis data files are available from the authors' [Mega folder](https://mega.nz/folder/2fRVkS5C#P3J22tluXrTjYZihhZgQKQ). Those hosted results describe the original provider-backed model cohort, not the local models configured in this fork.
