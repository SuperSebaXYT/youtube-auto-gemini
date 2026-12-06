"""Tests for the three-round Cosmic Curious Wikimedia footage selector."""
import json
import re
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from src.fetch_stock import fetch_clips_for_shots


class WikimediaRoundSelectionTests(unittest.TestCase):
    def _shots(self, count=15):
        return [
            {
                "slot": index + 1,
                "animal": "Archerfish",
                "action": "swimming naturally",
                "visual": f"clear view {index + 1}",
                "search_query": f"Archerfish clear view {index + 1}",
            }
            for index in range(count)
        ]

    def test_rounds_are_15_then_remaining_and_qwen_selects_rejected_pool(self):
        searched_queries = []
        qa_round_counts = {1: 0, 2: 0, 3: 0}
        qwen_calls = []
        event_order = []

        def search(query, limit=50):
            searched_queries.append(query)
            return [
                {
                    "video_id": f"{query}:{index}",
                    "title": f"Archerfish footage {query} {index}",
                    "media_url": f"https://upload.wikimedia.org/video/{len(searched_queries)}_{index}.webm",
                    "credit": {
                        "title": f"Archerfish footage {query} {index}",
                        "author": "Uploader",
                        "license": "CC BY 4.0",
                        "license_url": "https://creativecommons.org/licenses/by/4.0/",
                        "source_page": "https://commons.wikimedia.org/wiki/File:Archerfish.webm",
                        "source": "Wikimedia Commons",
                    },
                }
                for index in range(50)
            ]

        def download(candidate, path):
            Path(path).write_bytes(b"x" * 12000)
            return True

        def visual_qa(paths, animal, strict_species=True, shot_contexts=None):
            verdicts = []
            for path in paths:
                match = re.search(
                    r"commons_round_(\d+)_candidate_(\d+)",
                    Path(path).name,
                )
                round_number = int(match.group(1))
                serial = int(match.group(2))
                qa_round_counts[round_number] += 1
                event_order.append(f"visual_qa_round_{round_number}")
                if round_number == 1:
                    passed = serial <= 10
                elif round_number == 2:
                    passed = serial <= 17
                else:
                    passed = False
                verdicts.append((passed, f"mock_visual_qa={passed}"))
            return verdicts

        def qwen_rank(pool, needed):
            event_order.append("qwen_final_selection")
            qwen_calls.append((len(pool), needed))
            return [0, 1, 2]

        with tempfile.TemporaryDirectory() as temp_dir:
            with (
                patch("src.fetch_stock._search_wikimedia_videos", side_effect=search),
                patch("src.fetch_stock._download_wikimedia_video", side_effect=download),
                patch("src.fetch_stock._verify_clip_batch_matches_shot", side_effect=visual_qa),
                patch("src.fetch_stock._rank_rejected_clips_with_qwen", side_effect=qwen_rank),
            ):
                paths = fetch_clips_for_shots(self._shots(), temp_dir)

            self.assertEqual(len(paths), 15)
            self.assertTrue(all(Path(path).exists() for path in paths))
            self.assertEqual(qa_round_counts, {1: 15, 2: 5, 3: 3})
            self.assertEqual(len(searched_queries), 1)  # one 50-result search is reused across slots and rounds
            self.assertEqual(qwen_calls, [(11, 3)])
            self.assertIn("visual_qa_round_3", event_order)
            self.assertLess(
                event_order.index("visual_qa_round_3"),
                event_order.index("qwen_final_selection"),
                "Rejected-pool selection must happen only after round 3 Visual QA finishes.",
            )
            self.assertEqual(event_order[-1], "qwen_final_selection")
            with open(Path(temp_dir) / "source_credits.json", encoding="utf-8") as handle:
                audit = json.load(handle)
            self.assertEqual(len(audit), 15)
            self.assertEqual(
                sum(item["visual_qa_status"] == "MATCH" for item in audit),
                12,
            )
            self.assertEqual(
                sum(item["visual_qa_status"] == "NO_MATCH" for item in audit),
                3,
            )
            self.assertEqual(
                sum(item["final_selection"] == "qwen_ranked_rejected_pool" for item in audit),
                3,
            )
            self.assertEqual(searched_queries, ["Archerfish"])

    def test_stops_only_when_all_rounds_produce_zero_usable_clips(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            with (
                patch("src.fetch_stock._search_wikimedia_videos", return_value=[]),
                patch("src.fetch_stock._download_wikimedia_video") as download,
                patch("src.fetch_stock._verify_clip_batch_matches_shot") as visual_qa,
                patch("src.fetch_stock._rank_rejected_clips_with_qwen", return_value=[]),
            ):
                with self.assertRaisesRegex(RuntimeError, "zero usable clips"):
                    fetch_clips_for_shots(self._shots(), temp_dir)

            download.assert_not_called()
            visual_qa.assert_not_called()


    def test_partial_result_continues_when_at_least_one_clip_exists(self):
        calls = {"search": 0}

        candidate = {
            "video_id": "commons:one-usable-clip",
            "title": "Archerfish usable footage",
            "media_url": "https://upload.wikimedia.org/video/one.webm",
            "credit": {
                "title": "Archerfish usable footage",
                "author": "Uploader",
                "license": "CC BY 4.0",
                "license_url": "https://creativecommons.org/licenses/by/4.0/",
                "source_page": "https://commons.wikimedia.org/wiki/File:Archerfish.webm",
                "source": "Wikimedia Commons",
            },
        }

        def search(query, limit=50):
            calls["search"] += 1
            return [candidate] if calls["search"] == 1 else []

        def download(item, path):
            Path(path).write_bytes(b"x" * 12000)
            return True

        with tempfile.TemporaryDirectory() as temp_dir:
            with (
                patch("src.fetch_stock._search_wikimedia_videos", side_effect=search),
                patch("src.fetch_stock._download_wikimedia_video", side_effect=download),
                patch(
                    "src.fetch_stock._verify_clip_batch_matches_shot",
                    return_value=[(True, "mock_visual_qa=True")],
                ),
                patch("src.fetch_stock._rank_rejected_clips_with_qwen") as qwen,
            ):
                paths = fetch_clips_for_shots(self._shots(), temp_dir)

            self.assertEqual(len(paths), 1)
            self.assertTrue(Path(paths[0]).exists())
            qwen.assert_not_called()


if __name__ == "__main__":
    unittest.main()
