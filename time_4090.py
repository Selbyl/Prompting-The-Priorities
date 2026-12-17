"""Local-only speed pilot. No real labels or research results."""

import argparse
import json
import os
import sqlite3
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from local_inference_config import load_local_inference_config
from ray_local_inference import Step_5_1_Run_LLM_Queries

EDGES = [0, 20000, 50000, 100000, 150000, float("inf")]


def estimate(observed, counts, gap, startup):
    groups = observed.groupby(
        pd.cut(observed.user_role_prompt.str.len(), EDGES), observed=False
    )
    means = groups.duration_ms.mean().to_numpy() / 1000
    if np.isnan(means[counts > 0]).any():
        raise ValueError("Missing length group")
    print(groups.duration_ms.agg(["size", "mean"]))
    return float((np.dot(np.nan_to_num(means) + gap, counts) + startup) / 3600)


def prepare_queries(source, model_id, full=False):
    keys = ["cve_id", "prompt", "scenario_system_role_risk", "trial_number"]
    cols = keys + ["system_role_prompt", "user_role_prompt", "llm"]
    print("Reading original prompts only...", flush=True)
    df = pd.concat(
        [
            part.loc[part.llm == "openai/gpt-4o-mini"]
            for part in pd.read_csv(
                source, sep="\t", usecols=cols, chunksize=4096, keep_default_na=False
            )
        ],
        ignore_index=True,
    )
    total = len(df)
    if total != 41472 or df.duplicated(keys).any():
        raise ValueError("Unexpected source cohort or duplicate query keys")
    df["llm"] = model_id
    df["llm-query-processed"] = 0
    lengths = df.user_role_prompt.str.len()
    if full:
        return df, lengths
    else:
        picks = []
        for low, high, fractions in [
            (50000, 100000, [0.15, 0.5, 0.85]),
            (150000, float("inf"), [0.5]),
        ]:
            ordered = lengths[(lengths > low) & (lengths <= high)].sort_values()
            if ordered.empty:
                continue
            picks.extend(ordered.index[int(len(ordered) * f)] for f in fractions)
        # One length-stratified selection per prompt, scenario and trial.
        groups = list(df.groupby(keys[1:]))
        offsets = (np.random.default_rng(42).permutation(len(groups)) + 0.5) / len(
            groups
        )
        indices = []
        for (_, group), fraction in zip(groups, offsets):
            ordered = group.user_role_prompt.str.len().sort_values()
            indices.append(ordered.index[int(fraction * len(group))])
        selected = set(indices + picks)
        # Cover any populated length band missed by the original pilot.
        bands = pd.cut(lengths, EDGES)
        for band in bands.dropna().unique():
            candidates = lengths[bands == band]
            if selected.isdisjoint(candidates.index):
                selected.add(candidates.sort_values().index[len(candidates) // 2])
        queries = df.loc[sorted(selected)].reset_index(drop=True)
    return queries, lengths


def main():
    root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--full", action="store_true", help="Replay all 41,472 archived queries"
    )
    parser.add_argument(
        "--csv", type=Path, help="Tab-delimited LLM-QUERY-RESPONSES.csv"
    )
    parser.add_argument("--config", type=Path, help="Single-model local inference JSON")
    parser.add_argument(
        "--prepare-only",
        action="store_true",
        help="Check inputs and sample without launching Ray",
    )
    args = parser.parse_args()
    local = root / "configs/pilot.local.json"
    options = (
        json.loads(local.read_text(encoding="utf-8-sig")) if local.exists() else {}
    )
    source = args.csv or Path(options.get("csv", root / "LLM-QUERY-RESPONSES.csv"))
    if not source.is_file():
        parser.error("Supply --csv or set csv in configs/pilot.local.json")
    source = source.resolve()
    if args.config:
        config = load_local_inference_config(args.config)
        if len(config.models) != 1 or config.models[0].replicas != 1:
            parser.error("Choose one model with one replica")
    else:
        settings = json.loads((root / "configs/local.example.json").read_text())
        directory = Path(os.environ.get("LOCALAPPDATA", Path.home())) / "PTP-Models"
        pattern = "qwen2.5-7b-instruct-q4_k_m-{:05d}-of-00002.gguf"
        shards = [directory / pattern.format(i) for i in (1, 2)]
        for shard in shards:
            if not shard.is_file():
                parser.error(
                    f"Missing {shard}. Install both Qwen shards or supply --config."
                )
        settings["models"][0].update(
            id="Qwen2.5-7B-Instruct-Q4_K_M-pilot",
            revision="bb5d59e06d9551d752d08b292a50eb208b07ab1f",
            path=str(shards[0]),
            context_window=98304,
            cutoff_date="1900-01-01",  # unused sentinel for archived prompts
        )
    os.chdir(root)
    folder = root / datetime.now().strftime("file_dumps_pilot_%Y%m%d_%H%M%S_%f")
    if not args.prepare_only:
        folder.mkdir()
        if not args.config:
            path = folder / "pilot-only.json"
            path.write_text(json.dumps(settings, indent=2))
            config = load_local_inference_config(path)
    model_id = config.models[0].id if args.config else settings["models"][0]["id"]
    queries, lengths = prepare_queries(source, model_id, args.full)
    total = len(lengths)
    if args.prepare_only:
        print(f"Selected {len(queries)} of {total} archived prompts for {model_id}")
        return
    print(f"Timing {len(queries)} archived prompts in {folder}", flush=True)
    start = time.perf_counter()
    results = Step_5_1_Run_LLM_Queries(queries, str(folder), config)
    elapsed = time.perf_counter() - start
    with sqlite3.connect(
        folder / config.storage.ray_subdirectory / "telemetry.sqlite3"
    ) as db:
        events = [
            json.loads(r[0])
            for r in db.execute("SELECT event_json FROM telemetry ORDER BY rowid")
        ]
    completed = [e for e in events if e["event"] == "inference_completed"]
    print(results["ray-status"].value_counts())
    if (
        len(completed) != len(queries)
        or not results["ray-status"].isin(["ok", "invalid_response"]).all()
    ):
        raise RuntimeError(
            str(
                [
                    (e.get("error_type"), e.get("error_message"))
                    for e in events
                    if e["event"] != "inference_completed"
                ][:2]
            )
        )
    warm = pd.DataFrame(completed)
    span = (
        pd.Timestamp(completed[-1]["finished_at_utc"])
        - pd.Timestamp(completed[0]["started_at_utc"])
    ).total_seconds()
    secs = span / len(queries)
    summary = {
        "pilot_seconds": elapsed,
        "query_span_seconds": span,
        "seconds_per_query": secs,
        "full_queries": total,
        "projected_hours": (secs * total + elapsed - span) / 3600,
        "valid": int((results["ray-status"] == "ok").sum()),
        "queries": len(queries),
    }
    if "gpu_placement" in warm and isinstance(warm.iloc[0]["gpu_placement"], dict):
        summary["gpu_placement"] = warm.iloc[0]["gpu_placement"]
    if not args.full:
        observed = results.merge(
            warm, left_on="ray-query-id", right_on="query_id", validate="one_to_one"
        )
        counts = pd.cut(lengths, EDGES).value_counts(sort=False).to_numpy()
        summary["weighted_hours"] = estimate(
            observed,
            counts,
            max(0, secs - warm.duration_ms.mean() / 1000),
            elapsed - span,
        )
        summary["unweighted_hours"] = summary.pop("projected_hours")
    else:
        summary["measured_hours"] = elapsed / 3600
        summary.pop("projected_hours")
    print(warm[["prompt_tokens", "completion_tokens", "duration_ms"]].describe())
    print(json.dumps(summary, indent=2))
    (folder / "timing.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
