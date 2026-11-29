"""Daily topic intelligence and selection for Cosmic Curious."""
from __future__ import annotations

import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

import yaml

from src.agents.editor_agent import select_winners
from src.agents.memory import load_memory, load_used_topics, remember, save_daily_brain
from src.agents.novelty_agent import check_topics
from src.agents.production_agent import build_brief
from src.agents.science_agent import fact_check_topics
from src.agents.topic_intelligence import build_topic_candidates
from src.trend_scout import _fetch_reddit_trending, _fetch_youtube_trending
from src.winner_hunter import build_winner_context

ROOT = Path(__file__).resolve().parents[2]


def load_channel_config(channel_id: str) -> dict:
    path = ROOT / "channels" / f"{channel_id}.yaml"
    if not path.exists():
        raise FileNotFoundError(f"Channel config not found: {path}")
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def _load_used_species(channel_id: str) -> list[str]:
    path = ROOT / "state" / f"{channel_id}_last_animal.json"
    if not path.exists():
        return ["Archerfish"] if channel_id == "cosmic_curious" else []
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return []
    if not isinstance(data, dict):
        return []
    history = data.get("recent_animals", [])
    if not isinstance(history, list):
        history = []
    latest = str(data.get("animal", "")).strip()
    values = [str(x).strip() for x in history if str(x).strip()]
    if latest and (not values or latest.casefold() != values[-1].casefold()):
        values.append(latest)
    return list(dict.fromkeys(values))


def collect_signals(channel_id: str, config: dict) -> list[str]:
    signals: list[str] = []
    youtube = _fetch_youtube_trending(
        config.get("niche", "Animals and wildlife facts"),
        max_results=15,
    )
    if youtube:
        print(f"Trend Scout: received {len(youtube)} YouTube signals.")
        signals.extend(youtube)

    subreddit = config.get("trend_subreddit")
    if subreddit:
        reddit = _fetch_reddit_trending(subreddit, limit=12)
        if reddit:
            print(f"Trend Scout: received {len(reddit)} Reddit signals.")
            signals.extend(reddit)

    return list(dict.fromkeys(signals))


def _topic_key(value: str) -> str:
    return " ".join(str(value or "").casefold().split())


def run_daily_brain(channel_id: str) -> dict:
    config = load_channel_config(channel_id)
    memory = load_memory(channel_id)

    previous = list(load_used_topics(channel_id))
    previous.extend(
        str(item.get("topic"))
        for item in memory.get("topics", [])
        if isinstance(item, dict) and item.get("topic")
    )
    previous = list(dict.fromkeys(previous))
    used_species = _load_used_species(channel_id)

    print("=" * 70)
    print(f"{channel_id.upper()} — TOPIC INTELLIGENCE")
    print("=" * 70)
    print(f"Channel: {config['display_name']}")
    print(f"Previously used topics: {len(previous)}")
    print(f"All-time used species: {len(used_species)}")

    signals = collect_signals(channel_id, config)
    print(f"Live signal items: {len(signals)}")

    print("\nSTEP 0 — WINNER HUNTER / ANALYTICS CONTEXT")
    try:
        performance_context = build_winner_context(channel_id)
    except Exception as exc:
        print(f"WARNING: Winner Hunter context unavailable ({exc}).")
        performance_context = None
    if not performance_context:
        print("Winner Hunter: no usable Analytics context; discovery continues without it.")

    print("\nSTEP 1-4 — TOPIC SEARCH, TOPIC SEARCH QA, AI QUERY GENERATION, AI TOPIC GENERATION")
    candidates, discovery = build_topic_candidates(
        config=config,
        signals=signals,
        used_topics=previous,
        used_species=used_species,
        winner_context=performance_context,
        count=30,
    )
    print(f"Concrete candidate topics: {len(candidates)}")

    candidate_topics = [item["topic"] for item in candidates]

    print("\nSTEP 5A — STANDARD NOVELTY QA (ALL CANDIDATES)")
    novelty_raw = check_topics(channel_id, candidate_topics, previous)
    novelty_by_index = {
        int(item["index"]) - 1: item
        for item in novelty_raw
        if isinstance(item, dict) and str(item.get("index", "")).isdigit()
    }
    if len(novelty_by_index) != len(candidates):
        raise RuntimeError(
            "Standard Novelty QA did not return a result for every candidate "
            f"({len(novelty_by_index)}/{len(candidates)})."
        )

    novelty_pass = []
    for index, candidate in enumerate(candidates):
        review = novelty_by_index[index]
        if str(review.get("verdict", "")).upper() != "PASS":
            continue
        merged = dict(candidate)
        merged.update({
            "novelty_score": review.get("novelty_score", candidate.get("novelty", 0)),
            "novelty_reason": review.get("reason", ""),
            "similar_previous_topic": review.get("similar_previous_topic", ""),
        })
        novelty_pass.append(merged)

    print(f"Novelty-approved topics: {len(novelty_pass)}")
    if not novelty_pass:
        raise RuntimeError("No topic survived standard Novelty QA.")

    print("\nSTEP 5B — STANDARD SCIENCE QA (ALL NOVELTY-APPROVED TOPICS)")
    science_raw = fact_check_topics([item["topic"] for item in novelty_pass])
    science_by_index = {
        int(item["index"]) - 1: item
        for item in science_raw
        if isinstance(item, dict) and str(item.get("index", "")).isdigit()
    }
    if len(science_by_index) != len(novelty_pass):
        raise RuntimeError(
            "Standard Science QA did not return a result for every novelty-approved topic "
            f"({len(science_by_index)}/{len(novelty_pass)})."
        )

    science_pass = []
    for index, candidate in enumerate(novelty_pass):
        review = science_by_index[index]
        if str(review.get("verdict", "")).upper() != "PASS":
            continue
        merged = dict(candidate)
        merged.update({
            "accuracy_score": review.get("accuracy_score", 0),
            "claim_type": review.get("claim_type", ""),
            "safe_framing": review.get("safe_framing", ""),
            "science_risk": review.get("key_risk", ""),
        })
        science_pass.append(merged)

    print(f"Science-approved topics: {len(science_pass)}")
    if not science_pass:
        raise RuntimeError("No topic survived standard Science QA.")

    print("\nSTEP 6 — WINNER HUNTER FINAL RANKING")
    editorial = select_winners(
        science_pass,
        config,
        count=9,
        performance_summary=performance_context,
    )
    winners = editorial.get("winners", []) if isinstance(editorial, dict) else []
    winner = editorial.get("winner") if isinstance(editorial, dict) else None

    candidates_by_topic = {
        _topic_key(item["topic"]): item for item in science_pass
    }
    enriched_winners = []
    for item in winners:
        if not isinstance(item, dict) or not item.get("topic"):
            continue
        enriched = dict(item)
        source = candidates_by_topic.get(_topic_key(item["topic"]))
        if source is None:
            print(
                "Winner Hunter returned a topic that does not exactly match "
                f"an approved candidate; rejecting it: {item['topic']}"
            )
            continue
        enriched["animal"] = source.get("animal", "")
        enriched["scientific_name"] = source.get("scientific_name", "")
        enriched["source"] = source.get("source", "direction")
        enriched_winners.append(enriched)
    winners = enriched_winners
    if not winners:
        raise RuntimeError(
            "Winner Hunter returned no topic that exactly matches an "
            "approved, species-verified candidate."
        )

    winner_data = next(
        (item for item in winners if _topic_key(item.get("topic")) == _topic_key(winner)),
        None,
    )
    if winner_data is None and winners:
        winner_data = winners[0]
        winner = winner_data.get("topic")
    if not winner:
        raise RuntimeError("Winner Hunter returned no valid winner.")

    print("\nSTEP 7 — PRODUCTION DIRECTOR")
    brief = build_brief(winner, winner_data or {}, config)
    generated_at = datetime.now(timezone.utc).isoformat()

    report = {
        "channel_id": channel_id,
        "topic_intelligence_version": 1,
        "generated_at": generated_at,
        "signal_count": len(signals),
        "topic_search": discovery,
        "candidate_count": len(candidates),
        "novelty_pass_count": len(novelty_pass),
        "science_pass_count": len(science_pass),
        "winner": winner,
        "winner_data": winner_data,
        "production_brief": brief,
        "strategy_note": editorial.get("strategy_note", "") if isinstance(editorial, dict) else "",
        "winners": winners,
        "top_candidates": science_pass,
    }

    report_path = save_daily_brain(channel_id, report)
    remember(channel_id, "topics", {
        "topic": winner,
        "animal": (winner_data or {}).get("animal", ""),
        "scientific_name": (winner_data or {}).get("scientific_name", ""),
        "status": "brain_winner",
        "score": (winner_data or {}).get("score"),
        "date": generated_at,
    })
    remember(channel_id, "agent_notes", {
        "type": "topic_intelligence",
        "signal_count": len(signals),
        **{key: discovery.get(key) for key in (
            "direction_count", "approved_direction_count", "query_count",
            "random_query_count", "candidate_count", "random_candidate_count",
        )},
        "novelty_pass_count": len(novelty_pass),
        "science_pass_count": len(science_pass),
        "winner": winner,
        "report": str(report_path),
    })

    print("\n" + "=" * 70)
    print("WINNER HUNTER — RANKED TOPICS")
    print("=" * 70)
    for item in winners:
        print(
            f"#{item.get('rank', '?')} | {item.get('topic', '')} | "
            f"score={item.get('score', '?')} | "
            f"animal={item.get('animal', 'n/a')}"
        )
    print(f"WINNER: {winner}")
    print(f"REPORT: {report_path}")
    print("TOPIC INTELLIGENCE COMPLETE — 8 AI batch calls maximum.")
    return report


def main() -> None:
    if len(sys.argv) != 2:
        print("Usage: python -m src.agents.agent_manager cosmic_curious")
        raise SystemExit(1)
    run_daily_brain(sys.argv[1])


if __name__ == "__main__":
    main()
