import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from src import agnes_video


class AgnesVideoTests(unittest.TestCase):
    def test_script_is_split_into_five_consecutive_sections(self):
        script = (
            "A turtle enters the water. It swims using its powerful front flippers. "
            "Its streamlined shell reduces drag. Some species can move quickly underwater. "
            "On land, the same turtle moves more slowly. Its body is adapted for both environments."
        )
        sections = agnes_video.split_script_into_sections(script, 5)
        self.assertEqual(len(sections), 5)
        self.assertTrue(all(section.strip() for section in sections))
        self.assertEqual(
            " ".join(" ".join(sections).split()),
            " ".join(script.split()),
        )

    def test_short_sentence_count_uses_contiguous_word_fallback(self):
        script = "One two three four five six seven eight nine ten eleven twelve."
        sections = agnes_video.split_script_into_sections(script, 5)
        self.assertEqual(len(sections), 5)
        self.assertEqual(
            " ".join(" ".join(sections).split()),
            " ".join(script.split()),
        )

    def test_regeneration_preserves_style_and_adds_only_correction(self):
        first = agnes_video._build_prompt(
            "Why turtles swim quickly",
            "The turtle swims rapidly through the water.",
            2,
        )
        retry = agnes_video._build_prompt(
            "Why turtles swim quickly",
            "The turtle swims rapidly through the water.",
            2,
            correction="Show the turtle's front flippers clearly.",
        )
        self.assertIn(agnes_video.STYLE_ANCHOR, first)
        self.assertIn(agnes_video.STYLE_ANCHOR, retry)
        self.assertIn("Show the turtle's front flippers clearly.", retry)
        self.assertEqual(
            agnes_video._stable_seed("Why turtles swim quickly", 2),
            agnes_video._stable_seed("Why turtles swim quickly", 2),
        )

    def test_global_rate_guard_waits_before_next_generation(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            state_path = Path(temp_dir) / "rate.json"
            with patch.object(agnes_video, "GENERATION_STATE_PATH", state_path):
                with patch.object(agnes_video.time, "time", return_value=200.0):
                    agnes_video._write_state({
                        "last_generation_request_epoch": 150.0
                    })
                    with patch.object(agnes_video.time, "sleep") as sleep:
                        agnes_video.wait_for_generation_slot()
                        sleep.assert_called_once_with(10.0)


if __name__ == "__main__":
    unittest.main()
