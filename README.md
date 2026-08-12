# Prompting the Priorities - local Ray fork

This fork of [LLM-Vulnerability-Prioritization/Prompting-The-Priorities](https://github.com/LLM-Vulnerability-Prioritization/Prompting-The-Priorities) runs the vulnerability-prioritization experiment with **Ray and locally stored model weights**. It does not send prompts, responses, or inference telemetry to OpenRouter or another hosted inference provider.

The original repository accompanies _Prompting the Priorities: Evaluating LLMs for Organization-Specific Vulnerability Prioritization_, a workshop paper for the Workshop on AI for Cyber Threat Intelligence (WAITI) at the 2025 Annual Computer Security Applications Conference (ACSAC).

## How this fork differs

| Area | Original project | This fork |
| --- | --- | --- |
| Inference | Hosted models through the OpenRouter HTTP API | Hugging Face Transformers models loaded only from local directories |
| Task distribution | A local `multiprocessing.Pool` | Bounded batches scheduled across persistent Ray model actors |
| Model residency | Managed by an external provider | Each Ray actor loads a model once and keeps it resident on an owned CPU/GPU |
| Telemetry | Provider response envelopes plus per-process TSV checkpoints | A single Ray recorder actor writes an idempotent SQLite database and a run manifest on local storage |
| Recovery | Chunk files rewritten after each request | Stable query IDs allow a run to resume from durable recorded results |
| Network behavior | Requires an OpenRouter endpoint and API key | No provider endpoint, API key, HTTP inference path, or remote model fallback |
| Privacy controls | Provider-dependent | The application requests Ray/Hugging Face opt-outs and forces Transformers offline; host egress controls enforce strict locality |

This is a new experiment, not a model-for-model reproduction of the original paper. GPT-4o mini, Claude 3 Haiku, and Gemini Flash are not locally deployable through Transformers. Configure truthful IDs, cutoff dates, context windows, revisions, and local paths for the open-weight models you actually run. Changing the model cohort also changes the pre-/post-cutoff sample boundaries.

See the live [comparison with upstream](https://github.com/LLM-Vulnerability-Prioritization/Prompting-The-Priorities/compare/main...Selbyl:agent/ray-llama-self-hosted).

## Local architecture

```text
main.py
  |-- prepares the Vulnrichment/VulZoo experiment rows
  |-- groups pending rows by configured local model
  |-- keeps one bounded batch in flight per Ray actor
  |-- LocalModelWorker actors
  |     |-- load local tokenizer/model files once
  |     |-- preserve separate system and user chat roles
  |     `-- return validated SSVC JSON and local token counts
  `-- LocalTelemetryRecorder actor
        |-- ray_local/telemetry.sqlite3
        `-- ray_local/run_manifest.json
```

Models are processed one at a time by default so every available replica can work on one model without pinning the entire model cohort in GPU memory. At most one batch is queued per actor, which prevents a large configured experiment from flooding Ray's object store.

## Requirements

- Python 3.11-3.12. The supported SSVC release requires Python 3.11 or newer. Ray's Windows support is beta; use Linux hosts for an owned multi-node cluster.
- Ray installed on the driver and every worker node.
- PyTorch and Transformers installed on every node that can host a model actor.
- A local copy of every model, including its tokenizer and chat template.
- Enough CPU/GPU memory for the configured number of replicas.
- Local Vulnrichment and processed VulZoo input snapshots, as required by the original pipeline.

Model weights are intentionally not included. Review each model's license before provisioning it.

## Installation

Create a Python 3.11-3.12 environment and install the project dependencies:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

For a disconnected cluster, prepare a wheelhouse on a controlled staging machine, transfer it to each node, and install without an index:

```powershell
python -m pip download --dest wheelhouse -r requirements.txt
python -m pip install --no-index --find-links wheelhouse -r requirements.txt
```

Pin and retain the resolved environment used for a published experiment. Dynamic package installation on Ray workers is deliberately not part of this project.

## Configuration

Copy the example and edit the untracked local file:

```powershell
Copy-Item configs\local.example.json configs\local.json
```

Each model entry must include:

- `id`: the exact model identity reported in results.
- `path`: a local directory, relative to the configuration file or absolute. URLs are rejected.
- `revision`: a local revision or checksum suitable for experiment provenance.
- `cutoff_date`: the model's documented training cutoff in `YYYY-MM-DD` form.
- `context_window`: the usable context length for this deployment.
- `backend`: `transformers` for real runs; `fake` is reserved for offline tests.
- `replicas`, `num_cpus`, and `num_gpus`: Ray resources for that model.

Relative paths are resolved from `configs/local.json`. On a cluster, provision the same model at the same path on every eligible node. Transformers uses `local_files_only=True` and `trust_remote_code=False`; missing model files fail closed rather than downloading from a hub.

The default sampling settings preserve the original OpenRouter request parameters: temperature `0.7`, top-k `50`, and top-p `0.7`. `max_new_tokens` and the base seed are explicit in the local configuration. Prompts that would exceed the configured context fail rather than silently dropping vulnerability evidence.

## Run on one owned machine

Leave `ray.address` set to `local`, size `local_num_cpus` and `local_num_gpus` for the machine, and run:

```powershell
python main.py --config configs\local.json
```

The script starts a local Ray runtime without its dashboard and shuts it down after the pipeline completes.

## Run on an owned Ray cluster

Ray services can execute arbitrary code for clients that can reach them. Keep all Ray ports on a trusted private management network, restrict them with host/network firewalls, and never expose the dashboard, Ray Client, or Jobs API to the public internet. For a strict local-only deployment, also block internet egress from every cluster host before starting Ray. Ray's usage-statistics opt-out can still attempt a one-time disabled-usage notification when a head process starts, and this application cannot retrofit controls onto an already running head process.

On the Linux head node:

```bash
export RAY_USAGE_STATS_ENABLED=0 HF_HUB_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 TRANSFORMERS_OFFLINE=1
ray start --head --node-ip-address=<PRIVATE_HEAD_IP> --temp-dir=/srv/ray --disable-usage-stats
```

On every Linux worker:

```bash
export RAY_USAGE_STATS_ENABLED=0 HF_HUB_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 TRANSFORMERS_OFFLINE=1
ray start --address=<PRIVATE_HEAD_IP>:6379 --temp-dir=/srv/ray --disable-usage-stats
```

Set `ray.address` to `auto` in `configs/local.json`, make sure `RAY_ADDRESS` is unset, run `main.py` from the head node, and store the run directory on head-local or other locally owned storage. If you put a cluster address directly in the configuration, it must be a literal private, loopback, or link-local IP address and port; DNS names and public addresses are rejected. The driver distributes this checkout to the workers through Ray's local runtime environment, so every worker executes the same fork revision. The recorder actor is pinned to the driver's Ray node when Ray supports that scheduling strategy. Manifest privacy fields record the controls requested by this application; the host/network egress policy is the enforcement boundary for the separately started Ray head.

For deployment details, see Ray's [on-premises cluster guide](https://docs.ray.io/en/latest/cluster/vms/user-guides/launching-clusters/on-premises.html), [resource scheduling documentation](https://docs.ray.io/en/latest/ray-core/scheduling/resources.html), [usage-statistics controls](https://docs.ray.io/en/latest/cluster/usage-stats.html), and [security guidance](https://docs.ray.io/en/latest/ray-security/index.html).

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
python -m unittest discover -s tests -v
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
