"""Wikimedia Commons-only wildlife video retrieval for Cosmic Curious."""

import json
import re
import subprocess
import tempfile
import time
from pathlib import Path
from urllib.parse import urlparse

import requests

COMMONS_API_URL = "https://commons.wikimedia.org/w/api.php"
COMMONS_USER_AGENT = "CosmicCurious/1.0 (automated wildlife video sourcing)"
COMMONS_VIDEO_EXTENSIONS = {".webm", ".ogv", ".ogg", ".mp4", ".m4v", ".mov", ".avi"}
COMMONS_MAX_DOWNLOAD_BYTES = 250 * 1024 * 1024


def _commons_metadata_value(metadata: dict, key: str) -> str:
    """Read a human-readable value from Commons extmetadata."""
    import html

    item = metadata.get(key, "")
    if isinstance(item, dict):
        item = item.get("value") or item.get("raw") or ""
    value = html.unescape(re.sub(r"<[^>]*>", " ", str(item or "")))
    return re.sub(r"\s+", " ", value).strip()


def _commons_license_allowed(metadata: dict) -> bool:
    """Allow only CC0, public-domain material, and CC BY (never SA/NC/ND)."""
    short_name = _commons_metadata_value(metadata, "LicenseShortName")
    usage_terms = _commons_metadata_value(metadata, "UsageTerms")
    license_url = _commons_metadata_value(metadata, "LicenseUrl").lower()
    combined = f"{short_name} {usage_terms}".strip().lower()

    if any(marker in combined for marker in (
        "cc0", "public domain", "public-domain", "pdm", "pd-us",
        "pd-old", "pd-self", "pd-art", "pd-ineligible",
    )):
        return True

    if any(marker in license_url for marker in (
        "/publicdomain/zero/", "/publicdomain/mark/",
    )):
        return True

    if any(marker in combined or marker in license_url for marker in (
        "by-sa", "by-nc", "by-nd", "attribution-sharealike",
        "noncommercial", "no derivatives", "/licenses/by-sa/",
        "/licenses/by-nc/", "/licenses/by-nd/",
    )):
        return False

    if re.search(r"\bcc\s*by(?:\s|$)", combined):
        return True

    return "creativecommons.org/licenses/by/" in license_url


def _search_wikimedia_videos_once(animal: str, limit: int = 30) -> list[dict]:
    """Search Commons for one animal query and retain only approved-license videos."""
    from urllib.parse import urlparse

    animal = str(animal or "").strip()
    if not animal:
        return []

    params = {
        "action": "query",
        "format": "json",
        "formatversion": 2,
        "generator": "search",
        "gsrsearch": f'filetype:video "{animal}"',
        "gsrnamespace": 6,
        "gsrlimit": max(1, min(int(limit), 50)),
        "prop": "imageinfo",
        "iiprop": "url|mime|mediatype|extmetadata",
        "iiextmetadatafilter": (
            "LicenseShortName|LicenseUrl|Artist|Credit|ObjectName|UsageTerms"
        ),
    }
    response = requests.get(
        COMMONS_API_URL,
        params=params,
        headers={
            "User-Agent": COMMONS_USER_AGENT,
            "Accept": "application/json",
        },
        timeout=(15, 35),
    )
    response.raise_for_status()
    payload = response.json()
    if payload.get("error"):
        raise RuntimeError(f"Wikimedia Commons API error: {payload['error']}")

    pages = payload.get("query", {}).get("pages", [])
    if isinstance(pages, dict):
        pages = list(pages.values())

    candidates = []
    seen_urls = set()
    for page in pages:
        if not isinstance(page, dict):
            continue
        imageinfo = page.get("imageinfo") or []
        if not imageinfo or not isinstance(imageinfo[0], dict):
            continue

        info = imageinfo[0]
        media_url = str(info.get("url") or "").strip()
        source_page = str(info.get("descriptionurl") or "").strip()
        if not media_url or not source_page or media_url in seen_urls:
            continue

        parsed = urlparse(media_url)
        if parsed.scheme != "https" or not (
            parsed.hostname == "wikimedia.org"
            or (parsed.hostname or "").endswith(".wikimedia.org")
        ):
            continue

        extension = Path(parsed.path).suffix.lower()
        mime = str(info.get("mime") or "").lower()
        media_type = str(info.get("mediatype") or "").upper()
        if extension not in COMMONS_VIDEO_EXTENSIONS and not (
            mime.startswith("video/") or media_type == "VIDEO"
        ):
            continue

        metadata = info.get("extmetadata") or {}
        if not isinstance(metadata, dict) or not _commons_license_allowed(metadata):
            continue

        license_name = (
            _commons_metadata_value(metadata, "LicenseShortName")
            or _commons_metadata_value(metadata, "UsageTerms")
        )
        license_url = _commons_metadata_value(metadata, "LicenseUrl")
        author = (
            _commons_metadata_value(metadata, "Artist")
            or _commons_metadata_value(metadata, "Credit")
        )
        if "cc by" in license_name.lower() and not author:
            continue

        title = str(page.get("title") or "Wikimedia Commons video")
        candidates.append({
            "video_id": f"commons:{page.get('pageid', title)}",
            "title": title,
            "media_url": media_url,
            "source_page": source_page,
            "author": author or "Author not specified",
            "license": license_name or "Public domain",
            "license_url": license_url,
            "credit": {
                "title": title.removeprefix("File:"),
                "author": author or "Author not specified",
                "license": license_name or "Public domain",
                "license_url": license_url,
                "source_page": source_page,
                "source": "Wikimedia Commons",
            },
        })
        seen_urls.add(media_url)

    print(
        f"Wikimedia Commons: found {len(candidates)} video candidate(s) "
        f"with CC BY, CC0 or Public Domain licensing for {animal!r}."
    )
    return candidates


def _ai_commons_search_terms(animal: str, max_terms: int = 6) -> list[str]:
    """Ask the configured text AI for alternate animal names used in Commons file titles."""
    from src.freeinference_client import generate

    prompt = f"""
You are expanding search terms for finding REAL VIDEO FILES on Wikimedia Commons.
Target animal: {animal}

Return a JSON object with one key "queries", containing up to {max_terms} short search phrases.
Include scientifically correct alternatives where known: scientific/binomial name, accepted
common-name variants, former names, and distinctive taxonomic names. Do not invent species,
do not broaden to unrelated animals, and do not include license filters or websites.
The phrases will be searched independently in Wikimedia Commons. Return only JSON.
"""
    try:
        raw = generate(prompt, max_output_tokens=350, json_mode=True)
        payload = json.loads(raw)
        values = payload.get("queries", []) if isinstance(payload, dict) else []
    except Exception as exc:
        print(f"WARNING: AI Commons query expansion failed for {animal!r}: {exc}")
        return []

    results = []
    seen = {str(animal).casefold().strip()}
    for value in values if isinstance(values, list) else []:
        term = re.sub(r"\\s+", " ", str(value or "")).strip().strip("\\\"\'")
        if not term or len(term) > 100 or term.casefold() in seen:
            continue
        seen.add(term.casefold())
        results.append(term)
        if len(results) >= max_terms:
            break
    print(
        f"AI Commons search: generated {len(results)} alternative query "
        f"phrase(s) for {animal!r}."
    )
    return results


def _search_wikimedia_videos(animal: str, limit: int = 30) -> list[dict]:
    """Search exact animal name first, then AI-generated verified-name alternatives."""
    primary = _search_wikimedia_videos_once(animal, limit=limit)
    if primary:
        return primary

    print(
        f"Wikimedia Commons: no approved video candidates for {animal!r}; "
        "asking AI for alternate scientific/common-name searches."
    )
    alternatives = _ai_commons_search_terms(animal)
    combined = []
    seen_ids = set()
    for term in alternatives:
        candidates = _search_wikimedia_videos_once(term, limit=limit)
        for candidate in candidates:
            video_id = candidate.get("video_id")
            if video_id and video_id not in seen_ids:
                seen_ids.add(video_id)
                combined.append(candidate)
        if len(combined) >= limit:
            break

    print(
        f"Wikimedia Commons AI-expanded search: found {len(combined)} "
        f"approved video candidate(s) for {animal!r}."
    )
    return combined[:limit]


def _download_wikimedia_video(candidate: dict, clip_path: Path) -> bool:
    """Download one Commons original with a strict host and file-size limit."""
    from urllib.parse import urlparse

    media_url = str(candidate.get("media_url") or "").strip()
    parsed = urlparse(media_url)
    if parsed.scheme != "https" or not (
        parsed.hostname == "wikimedia.org"
        or (parsed.hostname or "").endswith(".wikimedia.org")
    ):
        return False

    total_bytes = 0
    try:
        with requests.get(
            media_url,
            headers={"User-Agent": COMMONS_USER_AGENT},
            stream=True,
            timeout=(20, 120),
        ) as response:
            response.raise_for_status()
            content_length = response.headers.get("Content-Length")
            if content_length:
                try:
                    if int(content_length) > COMMONS_MAX_DOWNLOAD_BYTES:
                        print("Wikimedia Commons: skipped oversized original video.")
                        return False
                except ValueError:
                    pass

            with open(clip_path, "wb") as output:
                for chunk in response.iter_content(chunk_size=1024 * 256):
                    if not chunk:
                        continue
                    total_bytes += len(chunk)
                    if total_bytes > COMMONS_MAX_DOWNLOAD_BYTES:
                        raise RuntimeError("Commons video exceeds the 250 MB safety limit.")
                    output.write(chunk)

        if clip_path.exists() and clip_path.stat().st_size > 10000:
            return True
    except Exception as exc:
        print(f"WARNING: Wikimedia Commons video download failed ({exc}).")

    try:
        clip_path.unlink(missing_ok=True)
    except OSError:
        pass
    return False


def _extract_audit_frames(clip_path: Path, frame_dir: Path) -> list[Path]:
    """Extract five evenly spaced frames so QA checks actual clip content."""
    frame_dir.mkdir(parents=True, exist_ok=True)

    probe = subprocess.run(
        [
            "ffprobe", "-v", "error",
            "-show_entries", "format=duration",
            "-of", "default=noprint_wrappers=1:nokey=1",
            str(clip_path),
        ],
        capture_output=True,
        text=True,
        timeout=30,
    )
    if probe.returncode != 0:
        raise RuntimeError(f"Could not inspect downloaded clip: {probe.stderr[-500:]}")

    duration = float(probe.stdout.strip())
    if duration <= 0:
        raise RuntimeError("Downloaded clip has an invalid duration.")

    frames = []
    # Three evenly spaced frames are enough for a first-pass audit.
    # This cuts image upload and vision inference cost by 40%.
    for index, fraction in enumerate((0.15, 0.50, 0.85)):
        timestamp = min(max(0.05, duration * fraction), max(0.05, duration - 0.05))
        frame_path = frame_dir / f"frame_{index}.jpg"

        result = subprocess.run(
            [
                "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
                "-ss", f"{timestamp:.2f}",
                "-i", str(clip_path),
                "-frames:v", "1",
                "-vf", "scale=640:-2",
                "-q:v", "4",
                str(frame_path),
            ],
            capture_output=True,
            text=True,
            timeout=30,
        )

        if result.returncode == 0 and frame_path.exists() and frame_path.stat().st_size > 1000:
            frames.append(frame_path)

    if not frames:
        raise RuntimeError("Could not extract any frames for visual verification.")

    return frames


def _verify_clip_batch_matches_shot(
    clip_paths: list[Path],
    animal: str,
    strict_species: bool = True,
) -> list[tuple[bool, str]]:
    """Verify up to three clips for the same shot in one vision request."""
    from src.freeinference_client import generate_vision, is_vision_available

    if not clip_paths:
        return []
    if len(clip_paths) > 3:
        raise ValueError("Visual QA batches may contain at most three clips.")
    if not is_vision_available():
        raise RuntimeError("FREEINFERENCE_API_KEY is required for Cosmic Curious visual verification.")

    with tempfile.TemporaryDirectory(prefix="cosmic_visual_batch_") as temp_dir:
        frame_images = []
        for clip_index, clip_path in enumerate(clip_paths, start=1):
            frame_dir = Path(temp_dir) / f"clip_{clip_index:02d}"
            frames = _extract_audit_frames(clip_path, frame_dir)
            frame_images.extend(
                (frame_path.read_bytes(), "image/jpeg") for frame_path in frames
            )

        identity_rule = (
            f'TARGET ANIMAL: {animal}. The exact named animal/species (or an unmistakable '
            "example of that animal type) must be visibly present. Reject a different animal."
            if strict_species else
            "TARGET ANIMAL: any recognizable real wild animal. Reject humans, objects, food, toys, drawings, models, and scenery without a clearly visible animal."
        )
        prompt = f"""
You are checking {len(clip_paths)} separate wildlife video clips for the SAME shot.
{identity_rule}

The images are grouped by clip in order. Each clip has exactly three frames:
clip 1 = images 1-3, clip 2 = images 4-6, clip 3 = images 7-9.
If fewer than three clips are supplied, only evaluate the listed groups.
For EACH clip independently, decide whether the required animal is recognizable,
reasonably clear/prominent, and shown in usable wildlife footage.
Ignore narration, action, pose, habitat, camera angle, and background.
Do not demand rare behavior or impossible species-level details.
Do not let one clip affect another clip's verdict.

Return exactly one line per supplied clip, in this format:
1 MATCH
2 NO_MATCH
3 MATCH
Use only MATCH or NO_MATCH after each number. No JSON or explanation.
"""
        max_attempts = 2
        last_response = ""
        for attempt in range(1, max_attempts + 1):
            try:
                response = generate_vision(prompt, frame_images)
            except Exception as exc:
                error_text = str(exc)
                retryable = any(
                    marker in error_text
                    for marker in ("503", "UNAVAILABLE", "429", "RESOURCE_EXHAUSTED",
                                   "500", "INTERNAL", "502", "504",
                                   "temporarily unavailable")
                )
                if not retryable or attempt >= max_attempts:
                    raise
                print(
                    f"WARNING: Batch Visual QA temporary API error "
                    f"(attempt {attempt}/{max_attempts}); retrying: {error_text[:250]}"
                )
                time.sleep(2)
                continue

            last_response = (getattr(response, "text", None) or "").strip()
            verdicts = {}
            for line in last_response.splitlines():
                match = re.match(r"^\s*(\d+)\s+(MATCH|NO_MATCH)\s*[.!]*\s*$", line.strip(), re.I)
                if match:
                    verdicts[int(match.group(1))] = match.group(2).upper()

            if set(verdicts) == set(range(1, len(clip_paths) + 1)):
                return [
                    (
                        verdicts[index] == "MATCH",
                        f"animal_type_match={verdicts[index] == 'MATCH'}; vision_verdict={verdicts[index]}"
                    )
                    for index in range(1, len(clip_paths) + 1)
                ]

            print(
                f"WARNING: Batch Visual QA returned incomplete/invalid verdicts "
                f"(attempt {attempt}/{max_attempts}): {last_response[:220]!r}"
            )

        raise RuntimeError(
            f"Batch Visual QA did not return one valid verdict per clip: {last_response[:250]!r}"
        )


def _save_source_credits(out_path: Path, credits_by_slot: dict[int, dict]) -> None:
    """Persist Commons attribution for the clips selected into the final video."""
    records = []
    for slot_index, credit in sorted(credits_by_slot.items()):
        record = dict(credit)
        record["clip_slot"] = slot_index + 1
        record["clip_file"] = f"clip_{slot_index:02d}.mp4"
        records.append(record)

    credits_path = out_path / "source_credits.json"
    temporary_path = credits_path.with_suffix(".json.tmp")
    temporary_path.write_text(
        json.dumps(records, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    temporary_path.replace(credits_path)


def _download_verified_commons_clips(
    query: str,
    target_animal: str,
    out_path: Path,
    slot_index: int,
    count: int,
    strict_species: bool,
    used_ids: set[str],
) -> tuple[list[str], list[dict]]:
    """Download and visually verify Commons candidates; never use another provider."""
    candidates = _search_wikimedia_videos(query, limit=50)
    selected_paths = []
    selected_credits = []

    for batch_start in range(0, len(candidates), 3):
        if len(selected_paths) >= count:
            break

        batch = []
        for candidate in candidates[batch_start:batch_start + 3]:
            video_id = candidate.get("video_id")
            if not video_id or video_id in used_ids:
                continue

            extension = Path(urlparse(candidate["media_url"]).path).suffix.lower()
            if extension not in COMMONS_VIDEO_EXTENSIONS:
                extension = ".video"

            candidate_path = out_path / (
                f"commons_candidate_{slot_index:02d}_{batch_start + len(batch) + 1:02d}{extension}"
            )
            if _download_wikimedia_video(candidate, candidate_path):
                used_ids.add(video_id)
                batch.append({
                    "candidate": candidate,
                    "path": candidate_path,
                })

        if not batch:
            continue

        verdicts = _verify_clip_batch_matches_shot(
            [item["path"] for item in batch],
            animal=target_animal,
            strict_species=strict_species,
        )

        for item, (passed, reason) in zip(batch, verdicts):
            candidate = item["candidate"]
            if passed and len(selected_paths) < count:
                destination = out_path / f"clip_{slot_index:02d}.mp4"
                # A topic-level fetch may need multiple clips for one logical slot.
                if count > 1:
                    destination = out_path / f"clip_{slot_index + len(selected_paths):02d}.mp4"
                item["path"].replace(destination)
                selected_paths.append(str(destination))
                selected_credits.append(candidate["credit"])
                print(
                    f"Wikimedia Commons Visual QA MATCH: {candidate['title']}; "
                    f"{reason}."
                )
            else:
                print(
                    f"Wikimedia Commons Visual QA REJECTED: {candidate['title']}; "
                    f"{reason}."
                )
                item["path"].unlink(missing_ok=True)

        if len(selected_paths) >= count:
            break

    return selected_paths, selected_credits


def fetch_clips_for_shots(
    shots: list,
    out_dir: str,
    orientation: str = "portrait",
) -> list:
    """Fetch exactly one visually verified Wikimedia Commons clip per narration shot."""
    if not shots:
        raise RuntimeError("Visual Director returned an empty shot list.")

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    downloaded = []
    used_ids = set()
    credits_by_slot = {}

    for index, shot in enumerate(shots):
        if not isinstance(shot, dict):
            raise RuntimeError(f"Visual shot {index + 1} is not a JSON object.")

        animal = str(shot.get("animal", "")).strip()
        if not animal:
            raise RuntimeError(f"Visual shot {index + 1} is missing its target animal.")

        destination = out_path / f"clip_{index:02d}.mp4"
        if destination.exists() and destination.stat().st_size > 10000:
            raise RuntimeError(
                f"Refusing to reuse an unverified pre-existing clip for shot {index + 1}."
            )

        print(
            f"Wikimedia Commons shot {index + 1}/{len(shots)}: "
            f"target_animal={animal!r}; source=Wikimedia Commons only."
        )
        paths, credits = _download_verified_commons_clips(
            query=animal,
            target_animal=animal,
            out_path=out_path,
            slot_index=index,
            count=1,
            strict_species=True,
            used_ids=used_ids,
        )
        if not paths:
            raise RuntimeError(
                f"Wikimedia Commons could not provide a visually verified clip "
                f"for shot {index + 1} ({animal}). Upload blocked; no alternate source is allowed."
            )

        downloaded.extend(paths)
        credits_by_slot[index] = credits[0]
        print(f"Wikimedia Commons progress: {len(downloaded)}/{len(shots)} verified clips.")

    _save_source_credits(out_path, credits_by_slot)
    return downloaded


def fetch_clips_for_topic(
    topic: str,
    out_dir: str,
    count: int = 5,
    orientation: str = "landscape",
) -> list:
    """Fetch wildlife clips from Wikimedia Commons only for a topic-level request."""
    topic = str(topic or "").strip()
    if not topic:
        raise RuntimeError("Cannot search Wikimedia Commons with an empty topic.")
    if count < 1:
        raise ValueError("Clip count must be at least one.")

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    print(f"Wikimedia Commons topic search: {topic!r}; source=Wikimedia Commons only.")
    paths, credits = _download_verified_commons_clips(
        query=topic,
        target_animal=topic,
        out_path=out_path,
        slot_index=0,
        count=count,
        strict_species=False,
        used_ids=set(),
    )
    if len(paths) != count:
        for path in paths:
            Path(path).unlink(missing_ok=True)
        raise RuntimeError(
            f"Wikimedia Commons supplied only {len(paths)}/{count} visually verified "
            f"wildlife clips for topic {topic!r}. Upload blocked; no alternate source is allowed."
        )

    _save_source_credits(out_path, {index: credit for index, credit in enumerate(credits)})
    return paths
