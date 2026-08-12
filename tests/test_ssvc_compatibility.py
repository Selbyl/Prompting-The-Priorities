from __future__ import annotations

import unittest

from conference_paper_figures.ssvc_helpers import (
    evaluate_ssvc_decision,
    normalize_ssvc_action,
)


class SsvcCompatibilityTests(unittest.TestCase):
    def test_current_action_values_use_legacy_display_labels(self) -> None:
        self.assertEqual(normalize_ssvc_action("track"), "Track")
        self.assertEqual(normalize_ssvc_action("track_star"), "Track*")
        self.assertEqual(normalize_ssvc_action("attend"), "Attend")
        self.assertEqual(normalize_ssvc_action("act"), "Act")

    def test_current_mission_wellbeing_api_returns_display_label(self) -> None:
        self.assertEqual(
            evaluate_ssvc_decision("none", "no", "partial", "high"),
            "Track*",
        )


if __name__ == "__main__":
    unittest.main()
