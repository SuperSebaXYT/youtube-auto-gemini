"""Multi-stage topic discovery for Cosmic Curious."""
from __future__ import annotations

import random
import re

from src.agents.orchestrator import run_json_batch


RANDOM_DISCOVERY_CATEGORIES = (
    "deep-sea animals", "birds and aerial adaptations", "insects and invertebrates",
    "reptiles and amphibians", "unusual animal senses", "camouflage and mimicry",
    "migration and navigation", "animal intelligence", "symbiosis and parasites",
    "nocturnal animals", "animal engineering", "extreme survival",
    "venom and biological defenses", "unusual anatomy", "freshwater wildlife",
    "island species", "animal communication",
)


def _clean(value, limit=240):
    return str(value or "").strip()[:limit]


def _norm(value):
    return re.sub(r"[^a-z0-9]+", "", str(value or "").casefold())


def _used_binomials(used_species):
    result = set()
    for item in used_species:
        match = re.search(r"\(([A-Z][a-z-]+\s+[a-z][a-z-]+)\)", str(item))
        if match:
            result.add(_norm(match.group(1)))
        elif re.fullmatch(r"[A-Z][a-z-]+\s+[a-z][a-z-]+", str(item).strip()):
            result.add(_norm(item))
        elif _norm(item) in {
            "archerfish", "bandedarcherfish", "spottedarcherfish", "tigerarcherfish"
        }:
            result.add("toxotesjaculatrix")
    return result


def _used_common_names(used_species):
    names = set()
    for item in used_species:
        common = re.sub(r"\s*\([^)]*\)\s*$", "", str(item)).strip()
        if common:
            names.add(_norm(common))
    return names


def search_directions(config, signals, used_topics, used_species, winner_context, count=20):
    result = run_json_batch(
        "Topic Search",
        "Discover broad research directions for an animal and wildlife Shorts channel.",
        f"""
Find exactly {count} distinct topic directions. A direction is a broad
research area or viewer-interest angle, NOT a finished video title or
single species fact. Use the channel's real Analytics and Winner Hunter
patterns where available, but include genuinely new directions too.
Blend current YouTube/Reddit signals, proven channel patterns, and fresh
animal categories, habitats, abilities and behaviors. Do not copy previous
topics. No space, astronomy or unrelated science.

Return ONLY {{"directions":[{{"direction":"...","category":"...",
"viewer_angle":"...","reason":"..."}}]}}

CHANNEL: {config.get('display_name', 'Cosmic Curious')}
NICHE: Animals & wildlife facts
WINNER HUNTER / ANALYTICS:
{winner_context or "(unavailable this run)"}
LIVE SIGNALS:
{chr(10).join('- ' + str(x) for x in signals[:30]) or "(none)"}
USED TOPICS:
{chr(10).join('- ' + str(x) for x in used_topics[-150:]) or "(none)"}
ALL-TIME USED SPECIES:
{chr(10).join('- ' + str(x) for x in used_species) or "(none)"}
""",
        "Return distinct research directions, not finished topics.",
        max_output_tokens=3500,
    )
    raw = result.get("directions", []) if isinstance(result, dict) else []
    output, seen = [], set()
    for item in raw:
        if not isinstance(item, dict):
            continue
        direction = _clean(item.get("direction"), 180)
        key = _norm(direction)
        if direction and key not in seen:
            seen.add(key)
            output.append({
                "direction": direction,
                "category": _clean(item.get("category"), 80),
                "viewer_angle": _clean(item.get("viewer_angle"), 180),
                "reason": _clean(item.get("reason"), 180),
            })
    if len(output) < 3:
        raise RuntimeError(f"Topic Search returned only {len(output)} usable directions.")
    return output


def topic_search_qa(directions, winner_context, used_topics, used_species):
    packed = "\n\n".join(
        f"INDEX: {i}\nDIRECTION: {x['direction']}\nCATEGORY: {x['category']}\n"
        f"VIEWER ANGLE: {x['viewer_angle']}"
        for i, x in enumerate(directions, 1)
    )
    result = run_json_batch(
        "Topic Search QA",
        "Evaluate every research direction for a wildlife Shorts channel using real performance evidence.",
        f"""
Evaluate EVERY direction. Use Analytics and Winner Hunter evidence as an
important signal, but preserve exploration. Score analytics_fit, curiosity,
novelty, visual_potential, factual_potential and diversity from 1-10.
PASS viable directions. REJECT only off-niche, repetitive, misleading or
unworkably vague directions. Do not reject an experimental direction only
because it lacks historical data.

Return one result for every input index:
{{"results":[{{"index":1,"verdict":"PASS" or "REJECT",
"analytics_fit":1,"curiosity":1,"novelty":1,"visual_potential":1,
"factual_potential":1,"diversity":1,"score":1,"reason":"short"}}]}}

WINNER HUNTER / ANALYTICS:
{winner_context or "(unavailable)"}
USED TOPICS:
{chr(10).join('- ' + str(x) for x in used_topics[-150:]) or "(none)"}
USED SPECIES:
{chr(10).join('- ' + str(x) for x in used_species) or "(none)"}
DIRECTIONS:
{packed}
""",
        "Evaluate all directions, including experimental ones.",
        max_output_tokens=5000,
    )
    raw = result.get("results", []) if isinstance(result, dict) else []
    by_index = {
        int(x["index"]): x for x in raw
        if isinstance(x, dict) and str(x.get("index", "")).isdigit()
    }
    if len(by_index) != len(directions):
        raise RuntimeError(
            f"Topic Search QA evaluated {len(by_index)}/{len(directions)} directions."
        )
    approved = []
    for i, direction in enumerate(directions, 1):
        review = by_index[i]
        if str(review.get("verdict", "")).upper() != "PASS":
            continue
        metric_keys = (
            "analytics_fit", "curiosity", "novelty",
            "visual_potential", "factual_potential", "diversity",
        )
        metrics = {}
        for key in metric_keys:
            try:
                metrics[key] = max(1.0, float(review.get(key, 1)))
            except (TypeError, ValueError):
                metrics[key] = 1.0
        weights = {
            "analytics_fit": 0.25,
            "curiosity": 0.20,
            "novelty": 0.15,
            "visual_potential": 0.15,
            "factual_potential": 0.15,
            "diversity": 0.10,
        }
        score = sum(metrics[key] * weight for key, weight in weights.items())
        approved.append({
            **direction,
            "topic_search_score": round(score, 2),
            "topic_search_metrics": metrics,
            "topic_search_reason": _clean(review.get("reason"), 180),
        })
    approved.sort(key=lambda x: x["topic_search_score"], reverse=True)
    if not approved:
        raise RuntimeError("Topic Search QA rejected every direction.")
    return approved[:8]


def generate_queries(selected_directions, count=24, random_count=8, winner_context=None):
    categories = random.SystemRandom().sample(
        list(RANDOM_DISCOVERY_CATEGORIES),
        k=min(random_count, len(RANDOM_DISCOVERY_CATEGORIES)),
    )
    direction_text = "\n".join(
        f"- {x['direction']} | {x.get('viewer_angle', '')}"
        for x in selected_directions
    )
    result = run_json_batch(
        "AI Topic Query Generator",
        "Create instructions for a second AI to discover concrete wildlife video topics.",
        f"""
Create exactly {count} prompts for the next AI topic generator.
Most should follow the approved directions. At least {random_count} MUST
be independent random-discovery prompts from the categories below; they
must not depend on Analytics winners or the selected directions.
These are prompts to another AI, not finished topics or web URLs.
Each prompt should ask for one specific real species and a surprising,
verifiable behavior, adaptation or mechanism.

Return ONLY {{"queries":[{{"query":"...","source":"direction" or
"random_discovery","direction":"..."}}]}}

WINNER HUNTER / ANALYTICS — USE THIS AS THE PRIMARY STRATEGIC INPUT:
{winner_context or "(unavailable)"}
APPROVED DIRECTIONS:
{direction_text}
RANDOM DISCOVERY CATEGORIES:
{chr(10).join('- ' + x for x in categories)}
""",
        "Ensure the random-discovery share is present.",
        max_output_tokens=3500,
    )
    raw = result.get("queries", []) if isinstance(result, dict) else []
    queries, seen = [], set()
    for item in raw:
        if not isinstance(item, dict):
            continue
        query = _clean(item.get("query"), 500)
        key = _norm(query)
        if not query or key in seen:
            continue
        source = str(item.get("source", "")).casefold()
        if source not in {"direction", "random_discovery"}:
            source = "direction"
        seen.add(key)
        queries.append({
            "query": query,
            "source": source,
            "direction": _clean(item.get("direction"), 180),
        })
    queries = queries[:count]
    random_added = sum(x["source"] == "random_discovery" for x in queries)
    for category in categories:
        if random_added >= random_count:
            break
        query = (
            f"Independently discover a fresh, specific and scientifically "
            f"defensible animal Shorts topic from {category}. Choose a real "
            "species and one surprising factual reveal; do not imitate channel winners."
        )
        key = _norm(query)
        if key in seen:
            continue
        if len(queries) >= count:
            replace_index = next(
                (
                    index for index in range(len(queries) - 1, -1, -1)
                    if queries[index]["source"] != "random_discovery"
                ),
                None,
            )
            if replace_index is None:
                break
            queries.pop(replace_index)
        queries.append({
            "query": query, "source": "random_discovery", "direction": category
        })
        seen.add(key)
        random_added += 1
    required_random = min(random_count, count)
    required_direction = max(0, count - required_random)
    direction_added = sum(x["source"] == "direction" for x in queries)

    # Keep both sides of the discovery mix even if the AI labels every
    # returned prompt as random or direction-based.
    direction_index = 0
    while direction_added < required_direction and selected_directions:
        direction = selected_directions[direction_index % len(selected_directions)]
        direction_index += 1
        query = (
            "Find a concrete, surprising and scientifically defensible animal "
            f"Shorts topic based specifically on this approved direction: "
            f"{direction['direction']}. Create distinct angle variation "
            f"{direction_index}; name a fresh species and a new factual reveal."
        )
        key = _norm(query)
        if key in seen:
            continue
        if len(queries) >= count:
            replace_index = next(
                (
                    index for index in range(len(queries) - 1, -1, -1)
                    if queries[index]["source"] == "random_discovery"
                ),
                None,
            )
            if replace_index is None:
                break
            current_random = sum(
                x["source"] == "random_discovery" for x in queries
            )
            if current_random <= required_random:
                break
            queries.pop(replace_index)
        queries.append({
            "query": query,
            "source": "direction",
            "direction": direction["direction"],
        })
        seen.add(key)
        direction_added += 1

    random_added = sum(x["source"] == "random_discovery" for x in queries)
    direction_added = sum(x["source"] == "direction" for x in queries)
    if len(queries) < min(8, count) or random_added < required_random or direction_added < required_direction:
        raise RuntimeError(
            "AI Topic Query Generator could not produce the required mix "
            f"of direction and random prompts ({direction_added} direction, "
            f"{random_added} random)."
        )
    return queries[:count]



def rank_queries(queries, winner_context, used_topics, used_species, top_n=10):
    """Score the generated discovery prompts and keep the ten strongest."""
    if len(queries) < top_n:
        raise RuntimeError(
            f"AI Topic Query Generator produced only {len(queries)} prompts; "
            f"{top_n} are required for query ranking."
        )

    packed = "\n\n".join(
        f"INDEX: {i}\nSOURCE: {item['source']}\n"
        f"QUERY: {item['query']}\nDIRECTION: {item.get('direction', '')}"
        for i, item in enumerate(queries, 1)
    )
    result = run_json_batch(
        "AI Topic Query QA",
        "Rank generated research prompts by their ability to produce high-performing, original animal Shorts topics.",
        f"""
Evaluate EVERY generated query and rank the strongest {top_n} prompts.
These are research instructions, NOT finished video topics.

Use the real Winner Hunter / Analytics evidence as the primary strategic
signal: favor viewer promises, subject angles, and content patterns that
performed well, while avoiding patterns associated with weak performers.
Do not simply repeat winning titles or facts. Each selected query must lead
to a NEW topic and a distinct factual angle. Preserve some discovery
diversity when scores are close.

Score each query from 1-10 on:
analytics_fit, curiosity, novelty, specificity, visual_potential,
factual_potential, and diversity.

Reject only queries that are off-niche, duplicates, vague, misleading,
or unlikely to produce a verifiable species-specific animal fact.
Return exactly one result for every input index, including rejected ones.

Return ONLY:
{{"results":[{{"index":1,"verdict":"PASS" or "REJECT",
"analytics_fit":1,"curiosity":1,"novelty":1,"specificity":1,
"visual_potential":1,"factual_potential":1,"diversity":1,
"score":1,"reason":"short"}}]}}

WINNER HUNTER / ANALYTICS:
{winner_context or "(unavailable)"}
USED TOPICS:
{chr(10).join('- ' + str(x) for x in used_topics[-150:]) or "(none)"}
ALL-TIME USED SPECIES:
{chr(10).join('- ' + str(x) for x in used_species) or "(none)"}
GENERATED QUERIES:
{packed}
""",
        "Return a complete evaluation for every query index.",
        max_output_tokens=5000,
    )
    raw = result.get("results", []) if isinstance(result, dict) else []
    by_index = {
        int(item["index"]): item
        for item in raw
        if isinstance(item, dict) and str(item.get("index", "")).isdigit()
    }
    if len(by_index) != len(queries):
        raise RuntimeError(
            "AI Topic Query QA evaluated "
            f"{len(by_index)}/{len(queries)} queries."
        )

    weights = {
        "analytics_fit": 0.25,
        "curiosity": 0.20,
        "novelty": 0.15,
        "specificity": 0.10,
        "visual_potential": 0.10,
        "factual_potential": 0.10,
        "diversity": 0.10,
    }
    ranked = []
    for index, query in enumerate(queries, 1):
        review = by_index[index]
        if str(review.get("verdict", "")).upper() != "PASS":
            continue
        metrics = {}
        for key in weights:
            try:
                metrics[key] = max(1.0, float(review.get(key, 1)))
            except (TypeError, ValueError):
                metrics[key] = 1.0
        score = sum(metrics[key] * weight for key, weight in weights.items())
        ranked.append({
            **query,
            "query_score": round(score, 2),
            "_unrounded_query_score": score,
            "query_metrics": metrics,
            "query_reason": _clean(review.get("reason"), 180),
        })

    # Rounding is display-only; sort using the full-precision weighted score.
    ranked.sort(
        key=lambda item: (
            item["_unrounded_query_score"],
            sum(item["query_metrics"].values()),
        ),
        reverse=True,
    )
    for item in ranked:
        item.pop("_unrounded_query_score", None)
    minimum_approved = min(5, top_n, len(queries))
    if len(ranked) < minimum_approved:
        raise RuntimeError(
            f"AI Topic Query QA approved only {len(ranked)} queries; "
            f"at least {minimum_approved} are required."
        )

    selected = ranked[:min(top_n, len(ranked))]
    print(
        f"AI Topic Query QA: evaluated {len(queries)} prompts; "
        f"selected the top {len(selected)}."
    )
    for rank, item in enumerate(selected, 1):
        print(
            f"  Query #{rank} | score={item['query_score']:.2f} | "
            f"{item['query'][:180]}"
        )
    return selected

def generate_actual_topics(config, queries, used_topics, used_species, count=30):
    query_text = "\n".join(
        f"[{x['source'].upper()}] {x['query']}" for x in queries
    )
    result = run_json_batch(
        "AI Topic Generation",
        "Generate specific, accurate, high-retention animal and wildlife Shorts topics.",
        f"""
Generate between 3 and {count} concrete topics using ONLY the selected {len(queries)} approved prompts below. At least three valid, distinct, unused species topics are required. Include
both direction-based and random-discovery prompts; aim for at least one
third of topics to come from random discovery.

Each topic must contain:
topic, animal (common species name), scientific_name (valid Genus species),
curiosity, novelty, visual, science_confidence, reason, source.
Return ONLY:
{{"topics":[{{"topic":"...","animal":"...","scientific_name":"Genus species",
"curiosity":8,"novelty":8,"visual":8,"science_confidence":9,
"reason":"...","source":"random_discovery"}}]}}

Every topic must be about a real species and a defensible fact. The
topic text itself must name the animal/species clearly; never use vague
phrasing such as "this animal" without naming it. Never reuse any species
below or repeat a species in this batch. Scientific name must be a real
binomial and must match the common name. Do not invent abilities,
measurements, studies or discoveries. No astronomy, space or unrelated
science. Avoid used topics.

CHANNEL: {config.get('display_name', 'Cosmic Curious')}
TONE: {config.get('tone', 'curious and surprising')}
AI-GENERATED QUERIES:
{query_text}
USED TOPICS:
{chr(10).join('- ' + str(x) for x in used_topics[-200:]) or "(none)"}
ALL-TIME USED SPECIES:
{chr(10).join('- ' + str(x) for x in used_species) or "(none)"}
""",
        "Generate a diverse batch with unique species and verifiable animal facts.",
        max_output_tokens=6000,
    )
    raw = result.get("topics", []) if isinstance(result, dict) else []
    output, seen_topics, seen_species = [], set(), _used_binomials(used_species)
    seen_common_names = _used_common_names(used_species)
    for item in raw:
        if not isinstance(item, dict):
            continue
        topic = _clean(item.get("topic"), 220)
        animal = _clean(item.get("animal"), 100)
        scientific = _clean(item.get("scientific_name"), 80)
        if not topic or not animal or not re.fullmatch(
            r"[A-Z][a-z-]+\s+[a-z][a-z-]+", scientific
        ):
            continue
        topic_key, species_key = _norm(topic), _norm(scientific)
        common_key = _norm(animal)
        if (
            topic_key in seen_topics
            or species_key in seen_species
            or common_key in seen_common_names
        ):
            continue
        seen_topics.add(topic_key)
        seen_species.add(species_key)
        seen_common_names.add(common_key)
        output.append({
            "topic": topic,
            "animal": animal,
            "scientific_name": scientific,
            "curiosity": item.get("curiosity", 0),
            "novelty": item.get("novelty", 0),
            "visual": item.get("visual", 0),
            "science_confidence": item.get("science_confidence", 0),
            "reason": _clean(item.get("reason"), 180),
            "source": "random_discovery"
            if str(item.get("source", "")).casefold() == "random_discovery"
            else "direction",
        })
    if len(output) < 3:
        raise RuntimeError(
            f"AI Topic Generation returned only {len(output)} valid topics; at least three are required "
            "after all-time species and duplicate filtering."
        )
    return output


def build_topic_candidates(config, signals, used_topics, used_species, winner_context, count=30):
    directions = search_directions(
        config, signals, used_topics, used_species, winner_context
    )
    print(f"Topic Search: {len(directions)} directions found.")
    approved = topic_search_qa(directions, winner_context, used_topics, used_species)
    print(f"Topic Search QA: evaluated all {len(directions)}; {len(approved)} passed.")
    # Query QA can legitimately reject a large share of a generated batch.
    # Do not weaken QA or accept rejected prompts: generate a larger, fresh
    # candidate pool and evaluate it again before failing the publishing run.
    queries = None
    last_query_error = None
    for query_attempt, query_count in enumerate((30, 40, 50), start=1):
        generated_queries = generate_queries(
            approved,
            count=query_count,
            random_count=max(8, query_count // 4),
            winner_context=winner_context,
        )
        random_generated = sum(
            x["source"] == "random_discovery" for x in generated_queries
        )
        print(
            f"AI Query Generation attempt {query_attempt}/3: "
            f"{len(generated_queries)} prompts created, "
            f"{random_generated} random-discovery prompts."
        )
        try:
            queries = rank_queries(
                generated_queries,
                winner_context,
                used_topics,
                used_species,
                top_n=10,
            )
            break
        except RuntimeError as exc:
            if "approved only" not in str(exc):
                raise
            last_query_error = exc
            if query_attempt < 3:
                print(
                    "WARNING: Topic Query QA approved too few prompts; "
                    f"regenerating a larger pool ({query_count + 10} prompts)."
                )
    if not queries:
        raise RuntimeError(
            "Topic Query QA could not approve the minimum number of prompts "
            f"after three fresh batches: {last_query_error}"
        )
    random_queries = sum(x["source"] == "random_discovery" for x in queries)
    print(
        f"AI Topic Query QA: {len(queries)} best prompts selected "
        f"({random_queries} random-discovery)."
    )
    # A single model response can contain many unusable entries (invalid
    # binomials, already-used species, or duplicate common names). Retry the
    # generation stage with a larger requested pool instead of failing the
    # entire publishing run after the first filtered batch.
    candidates = None
    last_generation_error = None
    for generation_attempt in range(1, 4):
        requested_count = count * generation_attempt
        try:
            candidates = generate_actual_topics(
                config, queries, used_topics, used_species, requested_count
            )
            break
        except RuntimeError as exc:
            if "valid topics" not in str(exc):
                raise
            last_generation_error = exc
            print(
                "WARNING: Topic Intelligence produced too few unused species "
                f"topics; retrying generation with a requested batch size of {requested_count} "
                f"candidate slots (attempt {generation_attempt + 1}/3)."
            )
    if candidates is None:
        raise RuntimeError(
            "Topic Intelligence could not produce three valid unused species "
            f"topics after three generation batches: {last_generation_error}"
        )
    random_candidates = sum(x["source"] == "random_discovery" for x in candidates)
    print(
        f"AI Topic Generation: {len(candidates)} concrete topics, "
        f"{random_candidates} random."
    )
    metadata = {
        "direction_count": len(directions),
        "approved_direction_count": len(approved),
        "generated_query_count": len(generated_queries),
        "query_count": len(queries),
        "random_query_count": random_queries,
        "selected_queries": queries,
        "candidate_count": len(candidates),
        "random_candidate_count": random_candidates,
        "selected_directions": approved,
    }
    return candidates, metadata
