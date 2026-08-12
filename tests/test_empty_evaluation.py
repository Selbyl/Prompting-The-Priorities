from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import pandas as pd

from evaluate_llm_performance import (
    Step_7_1_Evaluate_LLM_Performance,
    Step_7_2_Evaluate_Detail_Cutoff_Performance,
)


class EmptyEvaluationTests(unittest.TestCase):
    @staticmethod
    def empty_results() -> pd.DataFrame:
        return pd.DataFrame(
            columns=[
                "llm",
                "prompt",
                "trial_number",
                "cutoff_status",
                "data_level",
                "vulnrichment_ssvc_exploitation",
                "llm-Exploitation",
                "vulnrichment_ssvc_automatable",
                "llm-Automatable",
                "vulnrichment_ssvc_technical_impact",
                "llm-Technical_Impact",
                "scenario_system_role_risk",
                "llm-Mission_Wellbeing",
            ]
        )

    def test_overall_evaluation_writes_defined_empty_output(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            result = Step_7_1_Evaluate_LLM_Performance(
                self.empty_results(), temporary
            )

            self.assertTrue(result.empty)
            self.assertIn("accuracy_harmonic_mean", result.columns)
            self.assertTrue(
                (Path(temporary) / "Step_7_1_Evaluate_LLM_Performance.csv").is_file()
            )

    def test_stratified_evaluation_writes_all_empty_outputs(self) -> None:
        expected_files = (
            "Step_7_2_Pre_Cutoff_Performance.tsv",
            "Step_7_2_Post_Cutoff_Performance.tsv",
            "Step_7_2_High_Detail_Performance.tsv",
            "Step_7_2_Medium_Detail_Performance.tsv",
            "Step_7_2_Low_Detail_Performance.tsv",
        )

        with tempfile.TemporaryDirectory() as temporary:
            results = Step_7_2_Evaluate_Detail_Cutoff_Performance(
                self.empty_results(), temporary
            )

            self.assertEqual(len(results), 5)
            self.assertTrue(all(result.empty for result in results))
            self.assertTrue(
                all((Path(temporary) / name).is_file() for name in expected_files)
            )


if __name__ == "__main__":
    unittest.main()
