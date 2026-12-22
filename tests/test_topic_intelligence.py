import unittest
from unittest.mock import patch

from src.agents.topic_intelligence import (
    generate_actual_topics,
    generate_queries,
    rank_queries,
    topic_search_qa,
)


class TopicIntelligenceTests(unittest.TestCase):
    def test_query_generator_keeps_guided_and_random_discovery_share(self):
        directions = [{"direction": "Unusual animal senses", "viewer_angle": "hidden abilities"}]
        for source in ("direction", "random_discovery"):
            model_queries = [
                {"query": f"{source} prompt {index}", "source": source}
                for index in range(24)
            ]
            with patch(
                "src.agents.topic_intelligence.run_json_batch",
                return_value={"queries": model_queries},
            ):
                queries = generate_queries(directions, count=24, random_count=8)

            self.assertEqual(len(queries), 24)
            self.assertEqual(
                sum(item["source"] == "random_discovery" for item in queries),
                8,
            )
            self.assertEqual(
                sum(item["source"] == "direction" for item in queries),
                16,
            )

    def test_topic_search_qa_requires_and_scores_every_direction(self):
        directions = [
            {"direction": "Deep sea adaptations", "category": "ocean", "viewer_angle": "survival"},
            {"direction": "Bird navigation", "category": "birds", "viewer_angle": "migration"},
        ]
        response = {
            "results": [
                {"index": 1, "verdict": "PASS", "score": 8, "reason": "strong visual potential"},
                {"index": 2, "verdict": "PASS", "score": 7, "reason": "clear viewer curiosity"},
            ]
        }
        with patch(
            "src.agents.topic_intelligence.run_json_batch",
            return_value=response,
        ) as mocked:
            approved = topic_search_qa(directions, "Analytics evidence", [], [])

        self.assertEqual(len(approved), 2)
        self.assertEqual(mocked.call_count, 1)
        self.assertIn("Deep sea adaptations", mocked.call_args.args[2])
        self.assertIn("Bird navigation", mocked.call_args.args[2])

    def test_query_qa_ranks_all_prompts_and_returns_top_ten(self):
        queries = [
            {"query": f"Research prompt {index}", "source": "direction"}
            for index in range(1, 13)
        ]
        response = {
            "results": [
                {
                    "index": index,
                    "verdict": "PASS",
                    "analytics_fit": index,
                    "curiosity": index,
                    "novelty": index,
                    "specificity": index,
                    "visual_potential": index,
                    "factual_potential": index,
                    "diversity": index,
                    "reason": f"score {index}",
                }
                for index in range(1, 13)
            ]
        }
        with patch(
            "src.agents.topic_intelligence.run_json_batch",
            return_value=response,
        ) as mocked:
            selected = rank_queries(
                queries,
                "Winner Hunter performance evidence",
                [],
                [],
                top_n=10,
            )

        self.assertEqual(len(selected), 10)
        self.assertEqual(selected[0]["query"], "Research prompt 12")
        self.assertEqual(selected[-1]["query"], "Research prompt 3")
        self.assertIn("Winner Hunter performance evidence", mocked.call_args.args[2])

    def test_topic_generation_filters_used_and_repeated_species(self):
        response = {
            "topics": [
                {
                    "topic": "How wolves coordinate a hunt",
                    "animal": "Gray wolf",
                    "scientific_name": "Canis lupus",
                },
                {
                    "topic": "How the archerfish shoots water",
                    "animal": "Archerfish",
                    "scientific_name": "Toxotes jaculatrix",
                    "source": "random_discovery",
                },
                {
                    "topic": "Why archerfish aim above the water",
                    "animal": "Banded archerfish",
                    "scientific_name": "Toxotes jaculatrix",
                },
                {
                    "topic": "How a mantis shrimp sees color",
                    "animal": "Mantis shrimp",
                    "scientific_name": "Odontodactylus scyllarus",
                },
                {
                    "topic": "How mantis shrimp hunt",
                    "animal": "Mantis shrimp",
                    "scientific_name": "Odontodactylus scyllarus",
                },
                {
                    "topic": "Why lions live in social groups",
                    "animal": "Lion",
                    "scientific_name": "Panthera leo",
                },
                {
                    "topic": "How octopuses camouflage instantly",
                    "animal": "Common octopus",
                    "scientific_name": "Octopus vulgaris",
                },
                {
                    "topic": "How ravens solve multi-step puzzles",
                    "animal": "Common raven",
                    "scientific_name": "Corvus corax",
                },
            ]
        }
        with patch(
            "src.agents.topic_intelligence.run_json_batch",
            return_value=response,
        ):
            topics = generate_actual_topics(
                {"display_name": "Cosmic Curious", "tone": "curious"},
                [],
                [],
                ["Gray wolf (Canis lupus)"],
                count=30,
            )

        self.assertEqual(len(topics), 5)
        self.assertEqual(
            len({item["scientific_name"] for item in topics}),
            5,
        )
        self.assertNotIn("Canis lupus", {item["scientific_name"] for item in topics})


    def test_topic_generation_accepts_three_valid_unused_candidates(self):
        response = {
            "topics": [
                {"topic": "How the kiwi detects prey underground", "animal": "Kiwi",
                 "scientific_name": "Apteryx australis"},
                {"topic": "How the sidewinder moves across sand", "animal": "Sidewinder rattlesnake",
                 "scientific_name": "Crotalus cerastes"},
                {"topic": "How the cone snail catches fish", "animal": "Geography cone",
                 "scientific_name": "Conus geographus"},
            ]
        }
        with patch(
            "src.agents.topic_intelligence.run_json_batch",
            return_value=response,
        ):
            topics = generate_actual_topics(
                {"display_name": "Cosmic Curious", "tone": "curious"},
                [],
                [],
                [],
                count=30,
            )

        self.assertEqual(len(topics), 3)
        self.assertEqual(
            len({item["scientific_name"] for item in topics}),
            3,
        )


if __name__ == "__main__":
    unittest.main()
