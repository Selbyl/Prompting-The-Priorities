"""Run the Prompting the Priorities experiment on a local Ray cluster."""

from __future__ import annotations

import argparse
import os
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

import clean_llm_response as clr
import evaluate_llm_performance as elp
import key_variables as kv
import prepare_samples_queries as psq
import ray_local_inference as rli
import vulnrichment_data_processing as vrdp
import vulzoo_data_processing as vzdp
from local_inference_config import (
    CONFIG_ENV_VAR,
    LocalInferenceConfig,
    load_local_inference_config,
)


def run_pipeline(
    config: LocalInferenceConfig,
    output_directory: str | os.PathLike[str] | None = None,
) -> dict[str, object]:
    """Run the original analysis stages with Ray-backed local inference."""

    local_models = config.experiment_models()
    run_id = os.getenv("PROMPTING_PRIORITIES_RUN_ID")
    if not run_id:
        run_id = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
        os.environ["PROMPTING_PRIORITIES_RUN_ID"] = run_id

    folder = Path(output_directory or f"file_dumps_{run_id}").resolve()
    folder.mkdir(parents=True, exist_ok=True)

    vulnrichment_directory = os.getenv(
        "PROMPTING_PRIORITIES_VULNRICHMENT_DIRECTORY", "vulnrichment"
    )
    vulzoo_directory = os.getenv(
        "PROMPTING_PRIORITIES_VULZOO_DIRECTORY", "vulzoo_processed"
    )

    # Step 1: process Vulnrichment ground truth.
    step_1_1 = vrdp.Step_1_1_Import_Vulnrichment(
        vulnrichment_directory, str(folder)
    )
    step_1_2 = vrdp.Step_1_2_Clean_Vulnrichment(
        step_1_1,
        str(folder),
        local_models,
    )
    cve_list = step_1_2["cve_id"].unique()

    # Step 2: process the local VulZoo snapshot.
    step_2_1 = vzdp.Step_2_1_Import_Vulzoo(vulzoo_directory)
    _step_2_2 = vzdp.Step_2_2_Process_Attack(step_2_1)
    step_2_3 = vzdp.Step_2_3_Process_AttackKB(step_2_1)
    step_2_4 = vzdp.Step_2_4_Process_Bugtraq(step_2_1)
    _step_2_5 = vzdp.Step_2_5_Process_Capec(step_2_1)
    step_2_6 = vzdp.Step_2_6_Process_KEV(step_2_1)
    step_2_7 = vzdp.Step_2_7_Process_CVE(step_2_1)
    _step_2_8 = vzdp.Step_2_8_Process_CWE(step_2_1)
    step_2_9 = vzdp.Step_2_9_Process_Exploit(step_2_1)
    step_2_10 = vzdp.Step_2_10_Process_FullDisclosure(step_2_1)
    step_2_11 = vzdp.Step_2_11_Process_LinuxVulnerabilities(step_2_1)
    step_2_12 = vzdp.Step_2_12_Process_OSS(step_2_1)
    step_2_13 = vzdp.Step_2_13_Process_Patch(step_2_1)
    step_2_14 = vzdp.Step_2_14_Process_ZDI(step_2_1)
    step_2_15 = vzdp.Step_2_15_Merge_Cleaned_Vulzoo(
        step_2_3,
        step_2_4,
        step_2_6,
        step_2_7,
        step_2_9,
        step_2_10,
        step_2_11,
        step_2_12,
        step_2_13,
        step_2_14,
        cve_list,
    )

    # Step 3: merge ground truth and vulnerability evidence.
    step_3_1 = pd.merge(step_2_15, step_1_2, on="cve_id", how="left")

    # Step 4: sample vulnerabilities and generate the experiment queries.
    step_4_1 = psq.Step_4_1_Assign_Detail_Levels(step_3_1, str(folder))
    step_4_2 = psq.Step_4_2_Sample_Detail_Cutoff(step_4_1, 384, str(folder))
    step_4_3 = psq.Step_4_3_Generate_Queries(
        step_4_2,
        kv.trials,
        local_models,
        kv.approaches,
        str(folder),
    )

    # Step 5: Ray distributes local inference; one Ray actor records telemetry.
    step_5_1 = rli.Step_5_1_Run_LLM_Queries(step_4_3, str(folder), config)

    # Step 6: preserve the upstream response-cleaning and SSVC decision contract.
    step_6_1 = clr.Step_6_1_Clean_LLM_Response(step_5_1, str(folder))
    step_6_without_unknown = step_6_1[
        step_6_1["llm-ssvc-decision"] != "unknown"
    ]

    # Step 7: evaluate both complete results and the filtered subset.
    including_unknown_directory = folder / "Step_7_including_unknown"
    excluding_unknown_directory = folder / "Step_7_excluding_unknown"
    including_unknown_directory.mkdir(parents=True, exist_ok=True)
    excluding_unknown_directory.mkdir(parents=True, exist_ok=True)

    step_7_1 = elp.Step_7_1_Evaluate_LLM_Performance(
        step_6_1, str(including_unknown_directory)
    )
    step_7_2 = elp.Step_7_2_Evaluate_Detail_Cutoff_Performance(
        step_6_1, str(including_unknown_directory)
    )
    step_7_1_without_unknown = elp.Step_7_1_Evaluate_LLM_Performance(
        step_6_without_unknown, str(excluding_unknown_directory)
    )
    step_7_2_without_unknown = elp.Step_7_2_Evaluate_Detail_Cutoff_Performance(
        step_6_without_unknown, str(excluding_unknown_directory)
    )

    return {
        "queries": step_4_3,
        "raw_results": step_5_1,
        "clean_results": step_6_1,
        "clean_results_without_unknown": step_6_without_unknown,
        "overall_performance": step_7_1,
        "detail_cutoff_performance": step_7_2,
        "overall_performance_without_unknown": step_7_1_without_unknown,
        "detail_cutoff_performance_without_unknown": step_7_2_without_unknown,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run Prompting the Priorities with Ray and local models."
    )
    parser.add_argument(
        "--config",
        default=os.getenv(CONFIG_ENV_VAR),
        help="Local inference JSON file (default: configs/local.json).",
    )
    parser.add_argument(
        "--output-directory",
        help="Run output directory. Reuse it with the same run ID to resume.",
    )
    parser.add_argument(
        "--run-id",
        help="Stable run ID used for telemetry and resumption.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.run_id:
        os.environ["PROMPTING_PRIORITIES_RUN_ID"] = args.run_id
    config = load_local_inference_config(args.config)
    run_pipeline(config, args.output_directory)


if __name__ == "__main__":
    main()
