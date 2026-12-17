import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from time_4090 import estimate, prepare_queries


class TimingTests(unittest.TestCase):
    def test_weighting_includes_overhead_and_ignores_empty_bands(self):
        observed = pd.DataFrame(
            {
                "user_role_prompt": ["a", "b" * 30000],
                "duration_ms": [1000, 3000],
            }
        )
        hours = estimate(observed, np.array([9, 1, 0, 0, 0]), 0.5, 7)
        self.assertAlmostEqual(hours * 3600, 24)
        with self.assertRaises(ValueError):
            estimate(observed, np.array([9, 1, 1, 0, 0]), 0, 0)

    def test_pilot_and_full_selection(self):
        i = np.arange(41472)
        frame = pd.DataFrame(
            {
                "cve_id": i // 108,
                "trial_number": i % 3,
                "prompt": i // 9 % 12,
                "scenario_system_role_risk": i // 3 % 3,
                "system_role_prompt": "system",
                "user_role_prompt": "prompt",
                "llm": "openai/gpt-4o-mini",
            }
        )
        frame.loc[0, "user_role_prompt"] = "x" * 120000
        with patch("time_4090.pd.read_csv", return_value=[frame]) as reader:
            sample, lengths = prepare_queries("archive", "local")
            full, _ = prepare_queries("archive", "local", full=True)
            self.assertEqual(len(full), len(lengths))
            self.assertEqual(len(full), 41472)
            self.assertEqual(sample.user_role_prompt.str.len().max(), 120000)
            self.assertTrue(sample.llm.eq("local").all())
            self.assertEqual(
                set(reader.call_args.kwargs["usecols"]), set(frame.columns)
            )
            self.assertEqual(
                sample.groupby(
                    ["prompt", "scenario_system_role_risk", "trial_number"]
                ).ngroups,
                108,
            )
            frame.iloc[0] = frame.iloc[1]
            with self.assertRaises(ValueError):
                prepare_queries("archive", "local")
