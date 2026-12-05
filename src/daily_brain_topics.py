
"""
daily_brain_topics.py

Runs a fresh AI topic-selection cycle for every Cosmic Curious video.
Other channels retain the once-per-day report cache and ranked distribution.

Long-form gets winner #1.
Cosmic Curious Shorts use the full ranking starting at #1 because that
channel is Shorts-only. Other channels retain the older #2-first policy.

Topics are not reused by this module during the same UTC day.
Channel-wide duplicate prevention remains the responsibility of
generate_script.py.

Fails safe at every step. Any failure returns None; the caller decides
whether a fallback source is allowed for that channel.
"""

import json
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
STATE_DIR = ROOT / "state"


def _today_utc() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d")


def _brain_state_path(channel_id: str) -> Path:
    """Tracks which Daily Brain winners have been consumed."""
    return STATE_DIR / f"{channel_id}_daily_brain_progress.json"


def _load_todays_report(channel_id: str) -> dict:
    """Load today's saved Daily Brain report, if one exists."""
    path = (
        STATE_DIR
        / channel_id
        / "daily_brain"
        / f"{_today_utc()}.json"
    )

    if not path.exists():
        return {}

    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            return {}
        if channel_id == "cosmic_curious" and data.get("topic_intelligence_version") != 2:
            print("Daily Brain: stale report format detected; rebuilding Topic Intelligence.")
            return {}
        return data
    except (json.JSONDecodeError, OSError):
        return {}


def _run_daily_brain_once(channel_id: str) -> dict:
    """Run the Daily Brain pipeline when today's report does not exist."""
    from src.agents.agent_manager import run_daily_brain

    result = run_daily_brain(channel_id)
    return result if isinstance(result, dict) else {}


def _load_progress(
    progress_path: Path,
    day: str,
    topic_intelligence_version: int | None = None,
) -> dict:
    """Load today's progress, resetting stale or malformed state."""
    try:
        progress = (
            json.loads(progress_path.read_text(encoding="utf-8"))
            if progress_path.exists()
            else {}
        )
    except (json.JSONDecodeError, OSError):
        progress = {}

    if (
        not isinstance(progress, dict)
        or progress.get("date") != day
        or (
            topic_intelligence_version is not None
            and progress.get("topic_intelligence_version") != topic_intelligence_version
        )
    ):
        result = {
            "date": day,
            "long_form_used": False,
            "shorts_used": 0,
            "used_topics": [],
        }
        if topic_intelligence_version is not None:
            result["topic_intelligence_version"] = topic_intelligence_version
        return result

    # Migrate progress files created by older versions.
    progress.setdefault("long_form_used", False)
    progress.setdefault("shorts_used", 0)
    progress.setdefault("used_topics", [])

    if not isinstance(progress["used_topics"], list):
        progress["used_topics"] = []

    try:
        progress["shorts_used"] = max(
            0, int(progress["shorts_used"])
        )
    except (TypeError, ValueError):
        progress["shorts_used"] = 0

    return progress


def _normalize_topic(topic: str) -> str:
    """Normalize a topic for case- and whitespace-insensitive comparison."""
    return " ".join(str(topic).casefold().split())


def _load_channel_topic_history(channel_id: str) -> list[str]:
    """Load the same all-time topic history used by the final production guard."""
    topics: list[str] = []

    used_path = STATE_DIR / f"{channel_id}_used_topics.json"
    try:
        data = json.loads(used_path.read_text(encoding="utf-8"))
        if isinstance(data, list):
            topics.extend(str(item).strip() for item in data if str(item).strip())
    except (OSError, json.JSONDecodeError):
        pass

    # Brain memory is also authoritative: a winner can be saved before script
    # generation succeeds, so it may not yet appear in used_topics.json.
    memory_path = STATE_DIR / f"{channel_id}_agent_memory.json"
    try:
        memory = json.loads(memory_path.read_text(encoding="utf-8"))
        records = memory.get("topics", []) if isinstance(memory, dict) else []
        if isinstance(records, list):
            topics.extend(
                str(item.get("topic", "")).strip()
                for item in records
                if (
                    isinstance(item, dict)
                    and str(item.get("topic", "")).strip()
                    and str(item.get("status", "")).casefold() != "brain_winner"
                )
            )
    except (OSError, json.JSONDecodeError):
        pass

    return list(dict.fromkeys(topics))


def _is_duplicate_topic(topic: str, previous_topics: list[str]) -> bool:
    """Match generate_script.py's exact/near-duplicate production threshold."""
    from difflib import SequenceMatcher

    normalized = _normalize_topic(topic)
    if not normalized:
        return True

    for old_topic in previous_topics:
        old_normalized = _normalize_topic(old_topic)
        if not old_normalized:
            continue
        if normalized == old_normalized:
            return True
        if SequenceMatcher(None, normalized, old_normalized).ratio() >= 0.94:
            return True
    return False


def get_daily_brain_topic(
    channel_id: str,
    config: dict,
    is_short: bool,
) -> str | None:
    """
    Return one unused topic from today's ranked Daily Brain winners.

    Long-form uses winner #1.
    Cosmic Curious Shorts use winners #1, #2, #3, etc. because the channel
    publishes Shorts only. Other channels retain the older #2-first policy.
    Each winner can be used once per UTC day.

    Returns None on failure, exhaustion, or when Daily Brain is disabled.
    """

    if not config.get("use_daily_brain"):
        return None

    # Cosmic Curious must use fresh channel Analytics for every video,
    # not a cached batch that can run out during the day's upload slots.
    if channel_id == "cosmic_curious":
        try:
            print(
                "Daily Brain: refreshing Winner Hunter Analytics and "
                "generating a new topic batch for this video."
            )
            report = _run_daily_brain_once(channel_id)
        except Exception as e:
            print(
                f"WARNING: Fresh Analytics-based topic generation failed ({e})."
            )
            return None
    else:
        report = _load_todays_report(channel_id)

        if not report:
            try:
                print(
                    "Daily Brain: no report cached for today yet -- "
                    "running now."
                )
                report = _run_daily_brain_once(channel_id)
            except Exception as e:
                print(
                    f"WARNING: Daily Brain run failed ({e}); "
                    "no ranked topic is available from this report."
                )
                return None

    winners = report.get("winners") or []

    if not isinstance(winners, list) or not winners:
        return None

    # Keep only valid winner records with non-empty topics.
    winners = [
        winner
        for winner in winners
        if isinstance(winner, dict)
        and isinstance(winner.get("topic"), str)
        and winner["topic"].strip()
    ]

    if not winners:
        return None

    day = _today_utc()
    STATE_DIR.mkdir(parents=True, exist_ok=True)
    progress_path = _brain_state_path(channel_id)
    progress = _load_progress(
        progress_path,
        day,
        topic_intelligence_version=2 if channel_id == "cosmic_curious" else None,
    )

    # Exclude topics consumed today AND topics already used/saved anywhere
    # in the channel's persistent history. This makes the first check agree
    # with generate_script.py's independent final duplicate guard.
    channel_history = (
        _load_channel_topic_history(channel_id)
        if channel_id == "cosmic_curious"
        else []
    )
    used_topics = {
        _normalize_topic(topic)
        for topic in progress["used_topics"]
        if isinstance(topic, str) and topic.strip()
    }
    all_exclusions = list(dict.fromkeys([
        *channel_history,
        *progress["used_topics"],
    ]))

    if not is_short:
        # Long-form is assigned the top-ranked winner only.
        if progress["long_form_used"]:
            return None

        candidates = winners[:1]
    else:
        # Preserve the ranking policy: Shorts start at winner #2.
        # If there is only one winner, it is eligible once.
        # Cosmic Curious publishes Shorts only, so it must consume the
        # highest-ranked Winner Hunter result rather than skipping #1
        # as the older long-form + Shorts distribution policy did.
        start_index = 0 if channel_id == "cosmic_curious" else (1 if len(winners) > 1 else 0)
        candidates = winners[start_index:]

    selected_topic = None

    for winner in candidates:
        topic = winner["topic"].strip()
        normalized = _normalize_topic(topic)

        if normalized in used_topics:
            print(
                "Daily Brain: skipping a topic already consumed in today's "
                f"ranked queue: {topic}"
            )
            continue
        if channel_id == "cosmic_curious" and _is_duplicate_topic(topic, all_exclusions):
            print(
                "Daily Brain: skipping a topic already present in channel "
                f"history; trying the next Winner Hunter rank: {topic}"
            )
            continue

        selected_topic = topic
        break

    if not selected_topic:
        print(
            "Daily Brain: no unique ranked winners remain for this "
            "video slot after checking the complete channel history."
        )
        return None

    # Record the selection so the same Daily Brain topic is not returned
    # again during this UTC day.
    progress["used_topics"] = list(
        dict.fromkeys(
            [
                *progress["used_topics"],
                selected_topic,
            ]
        )
    )

    if is_short:
        progress["shorts_used"] += 1
    else:
        progress["long_form_used"] = True

    try:
        progress_path.write_text(
            json.dumps(progress, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
    except OSError as e:
        print(
            f"WARNING: Could not save Daily Brain progress ({e}); "
            "skipping this topic to avoid an untracked repeat."
        )
        return None

    if channel_id == "cosmic_curious":
        selected_record = next(
            (
                winner for winner in candidates
                if _normalize_topic(winner.get("topic", "")) == _normalize_topic(selected_topic)
            ),
            {},
        )
        animal = str(selected_record.get("animal", "")).strip()
        scientific_name = str(selected_record.get("scientific_name", "")).strip()
        if animal and scientific_name:
            return f"[ANIMAL: {animal} ({scientific_name})] {selected_topic}"

    return selected_topic
