"""Animals & Wildlife AI Daily Brain V1.6.

Research layer only. It selects and prepares a winner but does not upload.
"""
from __future__ import annotations

import json
import os
import sys
from datetime import datetime, timezone
from difflib import SequenceMatcher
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
    return yaml.safe_load(path.read_text())


def _analytics_token_path(channel_id: str) -> Path:
    """Resolve the shared or channel-specific Analytics token path.

    GitHub Actions supplies YOUTUBE_ANALYTICS_TOKEN_PATH. The channel-
    specific variable takes precedence when multiple channels are enabled.
    """
    channel_key = channel_id.upper().replace("-", "_")
    configured_path = (
        os.environ.get(f"YOUTUBE_ANALYTICS_TOKEN_PATH_{channel_key}")
        or os.environ.get("YOUTUBE_ANALYTICS_TOKEN_PATH")
    )

    if configured_path:
        return Path(configured_path)

    return ROOT / "tokens" / f"{channel_id}_analytics_token.pickle"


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

    yt = _fetch_youtube_trending(
        config.get("niche", "Animals and wildlife facts"),
        max_results=15,
    )

    if yt:
        print(f"Trend Scout: received {len(yt)} YouTube signals.")
        signals.extend(yt)

    subreddit = config.get("trend_subreddit")

    if subreddit:
        reddit = _fetch_reddit_trending(subreddit, limit=12)

        if reddit:
            print(f"Trend Scout: received {len(reddit)} Reddit signals.")
            signals.extend(reddit)

    return list(dict.fromkeys(signals))


def run_daily_brain(channel_id: str) -> dict:
    config = load_channel_config(channel_id)
    memory = load_memory(channel_id)

    previous = list(load_used_topics(channel_id))

    previous.extend(
        str(x.get("topic"))
        for x in memory.get("topics", [])
        if (
            isinstance(x, dict)
            and x.get("topic")
            and str(x.get("status", "")).casefold() != "brain_winner"
        )
    )

    previous = list(dict.fromkeys(previous))
    used_species = _load_used_species(channel_id)

    print("=" * 70)
    print(f"{channel_id.upper()} — AI DAILY BRAIN V1.6")
    print("=" * 70)
    print(f"Channel: {config['display_name']}")
    print(f"Previous topics: {len(previous)}")

    signals = collect_signals(channel_id, config)
    print(f"Live signal items: {len(signals)}")

    print("\nSTEP 0 — WINNER HUNTER / ANALYTICS CONTEXT")
    try:
        performance_context = build_winner_context(channel_id)
    except Exception as exc:
        print(f"WARNING: Winner Hunter context unavailable ({exc}).")
        performance_context = None
    if not performance_context:
        if channel_id == "cosmic_curious":
            raise RuntimeError(
                "Winner Hunter could not retrieve usable YouTube Analytics "
                "data. Cosmic Curious will not generate a topic without "
                "fresh Analytics context."
            )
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

    # Deterministic first-line duplicate elimination. Use the same 0.94
    # similarity threshold as generate_script.py's final Winner Hunter guard,
    # and compare against both the persisted upload history and agent memory.
    if channel_id == "cosmic_curious":
        def normalize_topic(value: str) -> str:
            return " ".join(str(value or "").casefold().split())

        unique_candidates = []
        seen_candidate_topics = []
        for candidate in candidates:
            topic = str(candidate.get("topic", "")).strip()
            normalized = normalize_topic(topic)
            duplicate_of = next(
                (
                    old_topic
                    for old_topic in [*previous, *seen_candidate_topics]
                    if normalized
                    and (
                        normalized == normalize_topic(old_topic)
                        or SequenceMatcher(
                            None, normalized, normalize_topic(old_topic)
                        ).ratio() >= 0.94
                    )
                ),
                None,
            )
            if duplicate_of is not None or not normalized:
                print(
                    "Deterministic Novelty Filter: rejected duplicate before "
                    f"AI QA / Winner Hunter: {topic}"
                )
                continue
            unique_candidates.append(candidate)
            seen_candidate_topics.append(topic)

        removed_count = len(candidates) - len(unique_candidates)
        candidates = unique_candidates
        print(
            "Deterministic Novelty Filter: "
            f"{len(candidates)} unique candidates remain; "
            f"{removed_count} duplicates removed."
        )
        if not candidates:
            raise RuntimeError(
                "All AI-generated topics were duplicates. "
                "Winner Hunter will not rank reused topics."
            )

    print(f"Concrete candidate topics after deterministic deduplication: {len(candidates)}")
    candidate_topics = [x["topic"] for x in candidates]

    print("\nSTEP 5A — STANDARD NOVELTY QA (ALL CANDIDATES)")
    novelty_raw = check_topics(
        channel_id,
        candidate_topics,
        previous,
    )

    novelty_by_index = {
        int(x.get("index")) - 1: x
        for x in novelty_raw
        if isinstance(x, dict) and str(x.get("index", "")).isdigit()
    }
    if len(novelty_by_index) != len(candidates):
        raise RuntimeError(
            "Standard Novelty QA did not return a result for every candidate "
            f"({len(novelty_by_index)}/{len(candidates)})."
        )

    novelty_pass = []

    for i, item in enumerate(candidates):
        review = novelty_by_index.get(i)

        if review and str(review.get("verdict", "")).upper() == "PASS":
            merged = dict(item)

            merged.update({
                "novelty_score": review.get(
                    "novelty_score",
                    item.get("novelty", 0),
                ),
                "novelty_reason": review.get("reason", ""),
                "similar_previous_topic": review.get(
                    "similar_previous_topic",
                    "",
                ),
            })

            novelty_pass.append(merged)

    print(f"Novelty-approved candidates: {len(novelty_pass)}")

    if not novelty_pass:
        raise RuntimeError("No topic survived novelty screening.")

    science_input = [x["topic"] for x in novelty_pass]

    print("\nSTEP 5B — STANDARD SCIENCE QA (ALL APPROVED CANDIDATES)")
    science_raw = fact_check_topics(science_input)

    science_by_index = {
        int(x.get("index")) - 1: x
        for x in science_raw
        if isinstance(x, dict) and str(x.get("index", "")).isdigit()
    }
    if len(science_by_index) != len(novelty_pass):
        raise RuntimeError(
            "Standard Science QA did not return a result for every novelty-approved topic "
            f"({len(science_by_index)}/{len(novelty_pass)})."
        )

    science_pass = []

    for i, item in enumerate(novelty_pass):
        review = science_by_index.get(i)

        if review and str(review.get("verdict", "")).upper() == "PASS":
            merged = dict(item)

            merged.update({
                "accuracy_score": review.get("accuracy_score", 0),
                "claim_type": review.get("claim_type", ""),
                "safe_framing": review.get("safe_framing", ""),
                "science_risk": review.get("key_risk", ""),
            })

            science_pass.append(merged)

    print(f"Science-approved candidates: {len(science_pass)}")

    if not science_pass:
        raise RuntimeError("No topic survived scientific screening.")

    print("\nSTEP 6 — WINNER HUNTER FINAL RANKING")

    editorial = select_winners(
        science_pass,
        config,
        count=9,
        performance_summary=performance_context,
    )

    winners = (
        editorial.get("winners", [])
        if isinstance(editorial, dict)
        else []
    )

    winner = (
        editorial.get("winner")
        if isinstance(editorial, dict)
        else None
    )

    candidates_by_topic = {
        " ".join(str(item["topic"]).casefold().split()): item
        for item in science_pass
    }
    enriched_winners = []
    for item in winners:
        if not isinstance(item, dict) or not item.get("topic"):
            continue
        enriched = dict(item)
        source = candidates_by_topic.get(
            " ".join(str(item["topic"]).casefold().split())
        )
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
    # The ranking model can occasionally repeat a candidate. Keep only
    # distinct topics so Daily Brain never cycles through duplicate ranks.
    unique_winners = []
    seen_winner_topics = []
    for item in enriched_winners:
        topic = str(item.get("topic", "")).strip()
        normalized = " ".join(topic.casefold().split())
        if not normalized:
            continue
        if any(
            normalized == " ".join(old.casefold().split())
            or SequenceMatcher(
                None, normalized, " ".join(old.casefold().split())
            ).ratio() >= 0.94
            for old in seen_winner_topics
        ):
            print(f"Winner Hunter: removing duplicate ranked result: {topic}")
            continue
        unique_winners.append(item)
        seen_winner_topics.append(topic)
    winners = unique_winners
    if not winners:
        raise RuntimeError(
            "Winner Hunter returned no topic that exactly matches an "
            "approved, species-verified candidate."
        )

    winner_data = next(
        (
            x for x in winners
            if " ".join(str(x.get("topic", "")).casefold().split())
            == " ".join(str(winner or "").casefold().split())
        ),
        None,
    )

    if winner_data is None:
        winner_data = winners[0]
        winner = winner_data.get("topic")

    if not winner:
        raise RuntimeError("Winner Hunter returned no valid winner.")

    print("\nSTEP 7 — PRODUCTION DIRECTOR")

    brief = build_brief(
        winner,
        winner_data or {},
        config,
    )

    generated_at = datetime.now(timezone.utc).isoformat()

    report = {
        "channel_id": channel_id,
        "topic_intelligence_version": 2,
        "generated_at": generated_at,
        "signal_count": len(signals),
        "topic_search": discovery,
        "candidate_count": len(candidates),
        "novelty_pass_count": len(novelty_pass),
        "science_pass_count": len(science_pass),
        "winner": winner,
        "winner_data": winner_data,
        "production_brief": brief,
        "strategy_note": (
            editorial.get("strategy_note", "")
            if isinstance(editorial, dict)
            else ""
        ),
        "winners": winners,
        "top_candidates": science_pass,
    }

    report_path = save_daily_brain(
        channel_id,
        report,
    )

    remember(
        channel_id,
        "topics",
        {
            "topic": winner,
            "animal": (winner_data or {}).get("animal", ""),
            "scientific_name": (winner_data or {}).get("scientific_name", ""),
            "status": "brain_winner",
            "score": (winner_data or {}).get("score"),
            "date": generated_at,
        },
    )

    remember(
        channel_id,
        "agent_notes",
        {
            "type": "topic_intelligence",
            "signal_count": len(signals),
            **{key: discovery.get(key) for key in (
                "direction_count", "approved_direction_count", "query_count",
                "random_query_count", "candidate_count", "random_candidate_count",
            )},
            "candidate_count": len(candidates),
            "novelty_pass_count": len(novelty_pass),
            "science_pass_count": len(science_pass),
            "winner": winner,
            "report": str(report_path),
        },
    )

    print("\n" + "=" * 70)
    print("WINNER HUNTER — RANKED TOPICS")
    print("=" * 70)

    for w in winners:
        print(
            f"#{w.get('rank', '?')} | "
            f"{w.get('topic', '')} | "
            f"score={w.get('score', '?')} | "
            f"format={w.get('recommended_format', '?')}"
        )

        print(f"    {w.get('why', '')}")

    print("\n" + "=" * 70)
    print(f"WINNER: {winner}")
    print(f"BRAIN REPORT SAVED: {report_path}")
    print("TOPIC INTELLIGENCE COMPLETE — 8 AI batch calls maximum.")
    print("=" * 70)

    return report


def main() -> None:
    if len(sys.argv) != 2:
        print(
            "Usage: python3 -m "
            "src.agents.agent_manager cosmic_curious"
        )
        raise SystemExit(1)

    run_daily_brain(sys.argv[1])


if __name__ == "__main__":
    main()
