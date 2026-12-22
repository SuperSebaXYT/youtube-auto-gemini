import json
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

    def test_agnes_prompt_requires_visible_action_and_one_continuous_shot(self):
        prompt = agnes_video._build_prompt(
            "Why turtles swim quickly",
            "The turtle swims rapidly using its front flippers.",
            1,
        )
        self.assertIn("occupying roughly 30-60% of the frame", prompt)
        self.assertIn("within the first 1.5 seconds", prompt)
        self.assertIn("ONE continuous real-time shot", prompt)
        self.assertIn("no cuts, no montage, no slideshow", prompt)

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
                        sleep.assert_called_once_with(40.0)

    def test_global_generation_interval_is_90_seconds(self):
        self.assertEqual(agnes_video.GENERATION_INTERVAL_SECONDS, 90.0)

    def test_section_durations_follow_tts_word_boundaries(self):
        script = (
            "First scene starts now. Second scene is longer here. "
            "Third scene shows the action. Fourth scene explains the reason. "
            "Fifth scene finishes the story."
        )
        sections = agnes_video.split_script_into_sections(script, 5)
        counts = [len(section.split()) for section in sections]
        with tempfile.TemporaryDirectory() as temp_dir:
            timing_path = Path(temp_dir) / "timing.json"
            audio_path = Path(temp_dir) / "audio.mp3"
            timing_path.write_text(
                __import__("json").dumps([
                    {"text": f"word{i}", "duration_seconds": float(i + 1)}
                    for i in range(sum(counts))
                ]),
                encoding="utf-8",
            )
            with patch.object(
                agnes_video, "_audio_duration_from_ffprobe", return_value=60.0
            ):
                durations = agnes_video.calculate_section_durations(
                    script, str(timing_path), audio_path=str(audio_path)
                )
        self.assertEqual(len(durations), 5)
        self.assertAlmostEqual(sum(durations), 60.0, places=5)
        self.assertTrue(all(value > 0 for value in durations))

    def test_agnes_base_url_accepts_openai_v1_base(self):
        self.assertEqual(
            agnes_video._normalize_agnes_base_url(
                "https://apihub.agnes-ai.com/v1"
            ),
            "https://apihub.agnes-ai.com",
        )
        self.assertEqual(
            agnes_video._normalize_agnes_base_url(
                "https://apihub.agnes-ai.com"
            ),
            "https://apihub.agnes-ai.com",
        )

    def test_agnes_generation_payload_uses_supported_video_fields(self):
        class FakeResponse:
            ok = True
            status_code = 200
            text = ""
            def json(self):
                return {"video_id": "video-test"}

        with patch.object(agnes_video, "wait_for_generation_slot"):
            with patch.object(agnes_video, "_mark_generation_request"):
                with patch.object(agnes_video, "_api_key", return_value="test-key"):
                    with patch.object(
                        agnes_video.requests, "post", return_value=FakeResponse()
                    ) as post:
                        video_id = agnes_video._submit_generation("A turtle swims.", 123)
        self.assertEqual(video_id, "video-test")
        payload = post.call_args.kwargs["json"]
        self.assertEqual(payload["model"], "agnes-video-2.5-flash")
        self.assertEqual(payload["seconds"], "12")
        self.assertEqual(payload["size"], "720P")
        self.assertEqual(payload["aspect_ratio"], "9:16")
        self.assertEqual(payload["mode"], "text")


    def _valid_qwen_review(self, **overrides):
        axes = {
            "species_match": 9.0,
            "action_match": 8.5,
            "image_quality": 8.5,
            "photorealism": 9.0,
            "temporal_consistency": 8.5,
            "composition": 8.5,
        }
        evidence = {key: "Frames 1-3 clearly show the animal and the required visual detail." for key in axes}
        payload = {
            "approved": True,
            "score": 8.7,
            "axis_scores": axes,
            "evidence": evidence,
            "hard_failures": [],
            "issues": [],
            "corrections": [],
            "reason": "The correct animal performs the described action in clear footage.",
        }
        payload.update(overrides)
        return json.dumps(payload)

    def test_qwen_approval_requires_evidence_and_all_quality_dimensions(self):
        result = agnes_video._parse_review(self._valid_qwen_review())
        self.assertTrue(result["approved"])
        self.assertEqual(len(result["evidence"]), 6)

    def test_qwen_cannot_pass_a_low_action_match_with_high_overall_score(self):
        axes = {
            "species_match": 9.5,
            "action_match": 6.0,
            "image_quality": 9.5,
            "photorealism": 9.5,
            "temporal_consistency": 9.5,
            "composition": 9.5,
        }
        result = agnes_video._parse_review(self._valid_qwen_review(axis_scores=axes))
        self.assertFalse(result["approved"])
        self.assertTrue(any("action_match" in item for item in result["issues"]))

    def test_qwen_hard_failure_blocks_approval_even_with_ten_out_of_ten(self):
        result = agnes_video._parse_review(
            self._valid_qwen_review(hard_failures=["Wrong species visible."])
        )
        self.assertFalse(result["approved"])

    def test_qwen_missing_evidence_fails_closed(self):
        with self.assertRaises(agnes_video.AgnesVideoError):
            agnes_video._parse_review(self._valid_qwen_review(evidence={}))

    def test_qwen_rejects_image_quality_below_strict_threshold(self):
        axes = {
            "species_match": 9.5,
            "action_match": 9.5,
            "image_quality": 8.0,
            "photorealism": 9.5,
            "temporal_consistency": 9.5,
            "composition": 9.5,
        }
        result = agnes_video._parse_review(self._valid_qwen_review(axis_scores=axes))
        self.assertFalse(result["approved"])
        self.assertTrue(any("image_quality" in item for item in result["issues"]))

    def test_qwen_evidence_must_reference_sampled_frame_numbers(self):
        evidence = {
            key: "Clearly visible in the supplied frames."
            for key in (
                "species_match", "action_match", "image_quality",
                "photorealism", "temporal_consistency", "composition",
            )
        }
        with self.assertRaisesRegex(agnes_video.AgnesVideoError, "specific sampled frame numbers"):
            agnes_video._parse_review(self._valid_qwen_review(evidence=evidence))

    def test_qwen_missing_axis_score_fails_closed(self):
        with self.assertRaises(agnes_video.AgnesVideoError):
            agnes_video._parse_review(self._valid_qwen_review(axis_scores={}))

    def test_generated_video_rejects_320p_output(self):
        probe = type("Result", (), {
            "returncode": 0,
            "stdout": json.dumps({
                "format": {"duration": "12.0", "bit_rate": "1200000"},
                "streams": [{
                    "codec_type": "video", "width": 320, "height": 568,
                    "avg_frame_rate": "24/1", "bit_rate": "1200000"
                }]
            }),
            "stderr": "",
        })()
        with patch.object(agnes_video.subprocess, "run", return_value=probe):
            with self.assertRaisesRegex(agnes_video.AgnesVideoError, "resolution too low"):
                agnes_video._validate_generated_video(Path("low.mp4"))

    def test_generated_video_rejects_wrong_aspect_ratio(self):
        probe = type("Result", (), {
            "returncode": 0,
            "stdout": json.dumps({
                "format": {"duration": "12.0", "bit_rate": "1200000"},
                "streams": [{
                    "codec_type": "video", "width": 1280, "height": 720,
                    "avg_frame_rate": "24/1", "bit_rate": "1200000"
                }]
            }),
            "stderr": "",
        })()
        with patch.object(agnes_video.subprocess, "run", return_value=probe):
            with self.assertRaisesRegex(agnes_video.AgnesVideoError, "resolution too low"):
                agnes_video._validate_generated_video(Path("landscape.mp4"))

if __name__ == "__main__":
    unittest.main()
