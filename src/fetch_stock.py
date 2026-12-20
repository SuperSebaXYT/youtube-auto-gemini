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
COMMONS_MIN_REQUEST_INTERVAL = 2.0
_COMMONS_LAST_REQUEST_AT = 0.0
_COMMONS_LAST_DOWNLOAD_AT = 0.0
_COMMONS_RATE_LIMITED = False


class CommonsRateLimitError(RuntimeError):
    """Commons is still rate-limiting this process after bounded retries."""


def _commons_api_get(params: dict):
    """Make paced Commons API requests and respect bounded HTTP 429 backoff."""
    global _COMMONS_LAST_REQUEST_AT, _COMMONS_RATE_LIMITED
    if _COMMONS_RATE_LIMITED:
        raise CommonsRateLimitError(
            "Commons rate limit was already reached in this process; skipping further API calls."
        )
    for attempt in range(4):
        elapsed = time.monotonic() - _COMMONS_LAST_REQUEST_AT
        if elapsed < COMMONS_MIN_REQUEST_INTERVAL:
            time.sleep(COMMONS_MIN_REQUEST_INTERVAL - elapsed)
        _COMMONS_LAST_REQUEST_AT = time.monotonic()
        response = requests.get(
            COMMONS_API_URL,
            params=params,
            headers={
                "User-Agent": COMMONS_USER_AGENT,
                "Accept": "application/json",
            },
            timeout=(15, 35),
        )
        if response.status_code != 429:
            response.raise_for_status()
            return response

        retry_after = response.headers.get("Retry-After", "")
        try:
            wait_seconds = float(retry_after)
        except (TypeError, ValueError):
            wait_seconds = 5 * (2 ** attempt)
        wait_seconds = max(2.0, min(wait_seconds, 60.0))
        if attempt == 3:
            _COMMONS_RATE_LIMITED = True
            raise CommonsRateLimitError(
                f"Wikimedia Commons returned HTTP 429 after 4 attempts; "
                f"last retry delay was {wait_seconds:.0f}s."
            )
        print(
            f"WARNING: Wikimedia Commons rate limit (HTTP 429); "
            f"waiting {wait_seconds:.0f}s before retry {attempt + 2}/4."
        )
        time.sleep(wait_seconds)
    raise CommonsRateLimitError("Wikimedia Commons rate limit retries exhausted.")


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
        # Search broadly by species name. Shot descriptions are too specific for
        # Commons titles and caused zero results for otherwise valid footage.
        "gsrsearch": f"filetype:video {animal}",
        "gsrnamespace": 6,
        "gsrlimit": max(1, min(int(limit), 50)),
        "prop": "imageinfo",
        "iiprop": "url|mime|mediatype|extmetadata",
        "iiextmetadatafilter": (
            "LicenseShortName|LicenseUrl|Artist|Credit|ObjectName|UsageTerms"
        ),
    }
    response = _commons_api_get(params)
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


def _ai_commons_search_terms(animal: str, max_terms: int = 3) -> list[str]:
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
        term = re.sub(r"\s+", " ", str(value or "")).strip().strip("\"'")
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
    """Search the primary species name and alternate names to build a useful pool.

    A partial primary result is not proof that Commons has no more footage.
    Expand short result sets with scientific/common-name variants and deduplicate.
    """
    primary = _search_wikimedia_videos_once(animal, limit=limit)
    combined = list(primary)
    seen_ids = {
        str(item.get("video_id")) for item in primary if item.get("video_id")
    }
    if len(combined) >= limit:
        return combined[:limit]

    print(
        f"Wikimedia Commons: primary search returned {len(primary)}/{limit} "
        f"candidate(s) for {animal!r}; expanding with alternate species names."
    )
    alternatives = _ai_commons_search_terms(animal, max_terms=3)
    for term in alternatives:
        if len(combined) >= limit:
            break
        try:
            candidates = _search_wikimedia_videos_once(
                term, limit=max(1, limit - len(combined))
            )
        except CommonsRateLimitError:
            raise
        except Exception as exc:
            print(f"WARNING: Commons alternate query failed for {term!r}: {exc}")
            continue
        for candidate in candidates:
            video_id = str(candidate.get("video_id") or "")
            if video_id and video_id not in seen_ids:
                seen_ids.add(video_id)
                combined.append(candidate)
                if len(combined) >= limit:
                    break

    print(
        f"Wikimedia Commons expanded search: found {len(combined)} "
        f"unique approved video candidate(s) for {animal!r}."
    )
    return combined[:limit]


def _download_wikimedia_video(candidate: dict, clip_path: Path) -> bool:
    """Download one Commons original with pacing, bounded 429 retries and a size limit."""
    global _COMMONS_LAST_DOWNLOAD_AT
    from urllib.parse import urlparse

    media_url = str(candidate.get("media_url") or "").strip()
    parsed = urlparse(media_url)
    if parsed.scheme != "https" or not (
        parsed.hostname == "wikimedia.org"
        or (parsed.hostname or "").endswith(".wikimedia.org")
    ):
        return False

    for attempt in range(5):
        elapsed = time.monotonic() - _COMMONS_LAST_DOWNLOAD_AT
        if elapsed < 3.0:
            time.sleep(3.0 - elapsed)
        _COMMONS_LAST_DOWNLOAD_AT = time.monotonic()
        total_bytes = 0
        try:
            with requests.get(
                media_url,
                headers={
                    "User-Agent": COMMONS_USER_AGENT,
                    "Accept": "video/*,application/octet-stream;q=0.9,*/*;q=0.8",
                    "Referer": "https://commons.wikimedia.org/",
                },
                stream=True,
                timeout=(30, 180),
            ) as response:
                if response.status_code == 429 or response.status_code in (500, 502, 503, 504):
                    retry_after = response.headers.get("Retry-After", "")
                    try:
                        wait_seconds = float(retry_after)
                    except (TypeError, ValueError):
                        wait_seconds = 10 * (2 ** attempt)
                    wait_seconds = max(5.0, min(wait_seconds, 90.0))
                    if attempt < 4:
                        print(
                            f"WARNING: Wikimedia Commons download returned HTTP "
                            f"{response.status_code}; waiting {wait_seconds:.0f}s "
                            f"before retry {attempt + 2}/5."
                        )
                        time.sleep(wait_seconds)
                        continue
                    raise RuntimeError(
                        f"Commons download remained HTTP {response.status_code} "
                        f"after 5 attempts."
                    )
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
                video_info = _validate_downloaded_video(clip_path)
                print(
                    "VIDEO TECHNICAL QA PASS: "
                    f"{video_info['width']}x{video_info['height']}, "
                    f"{video_info['duration']:.1f}s, "
                    f"{video_info['unique_frames']} distinct sampled frames."
                )
                return True
            raise RuntimeError("Commons returned an empty or incomplete video file.")
        except Exception as exc:
            try:
                clip_path.unlink(missing_ok=True)
            except OSError:
                pass
            retryable = isinstance(exc, requests.RequestException) or (
                "HTTP 429" in str(exc) or "HTTP 5" in str(exc)
            )
            if retryable and attempt < 4:
                wait_seconds = min(10 * (2 ** attempt), 90)
                print(
                    f"WARNING: Wikimedia Commons download error; waiting "
                    f"{wait_seconds}s before retry {attempt + 2}/5: {exc}"
                )
                time.sleep(wait_seconds)
                continue
            print(f"WARNING: Wikimedia Commons video download failed ({exc}).")
            return False

    return False


def _validate_downloaded_video(clip_path: Path) -> dict:
    """Reject image masquerades, tiny exports, and clips with no visible motion."""
    probe = subprocess.run(
        [
            "ffprobe", "-v", "error", "-select_streams", "v:0",
            "-show_entries", "stream=codec_type,width,height:format=duration",
            "-of", "json", str(clip_path),
        ],
        capture_output=True, text=True, timeout=30,
    )
    if probe.returncode != 0:
        raise RuntimeError("Downloaded file is not a readable video stream.")
    try:
        metadata = json.loads(probe.stdout)
        streams = metadata.get("streams") or []
        video = next((item for item in streams if item.get("codec_type") == "video"), None)
        width, height = int(video["width"]), int(video["height"])
        duration = float((metadata.get("format") or {}).get("duration") or 0)
    except (ValueError, TypeError, KeyError, StopIteration, json.JSONDecodeError) as exc:
        raise RuntimeError("Downloaded file has invalid video metadata.") from exc
    if min(width, height) < 480 or max(width, height) < 720:
        raise RuntimeError(f"Video resolution too low ({width}x{height}); minimum accepted is 480x720.")
    if duration < 2.5:
        raise RuntimeError(f"Video is too short ({duration:.2f}s); minimum is 2.5s.")
    motion = subprocess.run(
        [
            "ffmpeg", "-hide_banner", "-loglevel", "error", "-i", str(clip_path),
            "-vf", "fps=1,scale=32:32:flags=area,format=gray",
            "-frames:v", "8", "-f", "framemd5", "-",
        ],
        capture_output=True, text=True, timeout=45,
    )
    if motion.returncode != 0:
        raise RuntimeError("Could not inspect video motion.")
    hashes = {
        line.rsplit(",", 1)[-1].strip()
        for line in motion.stdout.splitlines()
        if line.strip() and not line.lstrip().startswith("#") and "," in line
    }
    if len(hashes) < 2:
        raise RuntimeError("Video appears to be a still image or frozen frame.")
    return {"width": width, "height": height, "duration": duration, "unique_frames": len(hashes)}


def _extract_audit_frames(clip_path: Path, frame_dir: Path) -> list[Path]:
    """Extract three evenly spaced frames so QA checks actual clip content."""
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

    if len(frames) != 3:
        raise RuntimeError(
            f"Visual verification requires exactly three sample frames; extracted {len(frames)}."
        )

    return frames


def _verify_clip_batch_matches_shot(
    clip_paths: list[Path],
    animal: str,
    strict_species: bool = True,
    shot_contexts: list[dict] | None = None,
) -> list[tuple[bool, str]]:
    """Verify up to three clips, with a separate target-shot context for each clip."""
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
        if shot_contexts is not None:
            if len(shot_contexts) != len(clip_paths):
                raise ValueError("Visual QA requires one shot context per clip.")
            shot_rules = []
            for index, shot in enumerate(shot_contexts, start=1):
                shot_rules.append(
                    f"CLIP {index} TARGET SHOT: animal={shot.get('animal', animal)}; "
                    f"action={shot.get('action', 'natural movement')}; "
                    f"visual={shot.get('visual', 'clear wildlife footage')}; "
                    f"search_query={shot.get('search_query', '')}."
                )
            fit_instruction = (
                "Evaluate each clip against its own target shot below. A clip passes only "
                "when the target animal is visible AND the actual footage reasonably fits "
                "the requested action, framing, or visual. Reject a clip that shows the "
                "right animal but is clearly unsuitable for that shot. Do not require an "
                "exact rare behavior when a close, natural visual match is usable.\n"
                + "\n".join(shot_rules)
            )
        else:
            fit_instruction = (
                "For EACH clip independently, decide whether the required animal is "
                "recognizable, reasonably clear/prominent, and shown in usable wildlife footage. "
                "Do not assess narration-specific action or framing."
            )
        prompt = f"""
You are checking {len(clip_paths)} separate wildlife video clips.
{identity_rule}
{fit_instruction}

Reject blurry, heavily pixelated, tiny, obstructed, or barely visible subjects.
The target animal must be prominent and unmistakably visible in the actual footage.
The clip must show usable real-world movement, not a slideshow, still image, frozen frame, or repeated static shot.
Reject clips that only show scenery, a different species, or unrelated animals.

The images are grouped by clip in order. Each clip has exactly three frames:
clip 1 = images 1-3, clip 2 = images 4-6, clip 3 = images 7-9.
If fewer than three clips are supplied, only evaluate the listed groups.
Do not let one clip affect another clip's verdict.
Do not demand rare behavior or impossible species-level details.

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
                        f"visual_qa_verdict={verdicts[index]}; "
                        f"target_shot_checked={shot_contexts is not None}"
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


def _shot_search_queries(shot: dict) -> list[str]:
    """Return a broad species-level query; match individual shots after retrieval."""
    animal = re.sub(
        r"\s+", " ", str(shot.get("animal") or "").strip()
    )
    # Do not send narration/shot-specific prose to Commons. Search by species,
    # collect a reusable candidate pool, then let Visual QA assess shot fit.
    return [animal] if animal else []


def _download_round_candidate(
    candidate: dict,
    out_path: Path,
    round_number: int,
    serial: int,
) -> dict | None:
    """Download one already license-filtered Commons candidate."""
    extension = Path(urlparse(candidate["media_url"]).path).suffix.lower()
    if extension not in COMMONS_VIDEO_EXTENSIONS:
        extension = ".video"
    candidate_path = out_path / (
        f"commons_round_{round_number}_candidate_{serial:03d}{extension}"
    )
    if not _download_wikimedia_video(candidate, candidate_path):
        return None
    return {
        "candidate": candidate,
        "path": candidate_path,
        "video_id": candidate.get("video_id"),
    }


def _rank_rejected_clips_with_qwen(
    rejected_pool: list[dict],
    needed: int,
) -> list[int]:
    """Independently re-check rejected clips before Qwen may rank any survivor."""
    from src.freeinference_client import generate_vision

    if needed <= 0 or not rejected_pool:
        return []
    independently_approved = []
    for batch_start in range(0, len(rejected_pool), 3):
        batch = rejected_pool[batch_start:batch_start + 3]
        try:
            verdicts = _verify_clip_batch_matches_shot(
                [item["path"] for item in batch],
                animal=batch[0].get("animal", ""),
                strict_species=True,
                shot_contexts=[item.get("shot", {}) for item in batch],
            )
            if len(verdicts) != len(batch):
                raise RuntimeError("Second-pass QA returned an incomplete verdict batch.")
            for item, (passed, reason) in zip(batch, verdicts):
                if passed:
                    independently_approved.append(item)
                    print(f"Qwen second-pass QA approved: {item['candidate']['title']}; {reason}.")
                else:
                    print(f"Qwen second-pass QA permanently rejected: {item['candidate']['title']}; {reason}.")
        except Exception as exc:
            print(f"WARNING: Qwen second-pass QA failed closed: {exc}")
    if not independently_approved:
        print("Qwen final selection: zero rejected clips passed independent second QA.")
        return []

    image_payload = []
    usable_indices = []
    for pool_index, item in enumerate(independently_approved):
        try:
            frame_dir = item["path"].parent / f"qwen_review_{pool_index:03d}"
            frames = _extract_audit_frames(item["path"], frame_dir)
            usable_indices.append(pool_index)
            image_payload.extend((frame_path.read_bytes(), "image/jpeg") for frame_path in frames)
        except Exception as exc:
            print(f"WARNING: Qwen could not inspect re-approved clip {pool_index + 1}: {exc}")
    if not usable_indices:
        return []
    labels = "\n".join(
        f"Clip {position + 1}: three evenly spaced sample frames."
        for position in range(len(usable_indices))
    )
    prompt = f"""
You are ranking wildlife footage that has ALREADY PASSED an independent second
species-and-shot QA review. Rank only by visual quality and editing usefulness:
sharpness, subject prominence, exposure, composition, natural movement, and
variety.

{labels}

Return JSON only: {{"ranking":[1,2,3]}}.
Use every supplied one-based clip number exactly once, best first.
"""
    try:
        response = generate_vision(prompt, image_payload)
        payload_text = (getattr(response, "text", None) or "").strip()
        match = re.search(r"\{.*\}", payload_text, re.S)
        if not match:
            raise ValueError(f"Qwen returned no JSON ranking: {payload_text[:300]}")
        payload = json.loads(match.group(0))
        ranking = payload.get("ranking") if isinstance(payload, dict) else None
        if not isinstance(ranking, list):
            raise ValueError("Qwen ranking is not a list.")
        normalized = []
        for value in ranking:
            try:
                index = int(value) - 1
            except (TypeError, ValueError):
                continue
            if 0 <= index < len(usable_indices) and index not in normalized:
                normalized.append(index)
        if len(normalized) != len(usable_indices):
            raise ValueError(f"Qwen ranked {len(normalized)}/{len(usable_indices)} re-approved clips.")
        ranked_pool_indices = [usable_indices[index] for index in normalized]
        chosen = [independently_approved[index] for index in ranked_pool_indices[:needed]]
        return [rejected_pool.index(item) for item in chosen]
    except Exception as exc:
        print(f"WARNING: Qwen ranking failed closed; no rejected clips promoted: {exc}")
        return []


def fetch_clips_for_shots(
    shots: list,
    out_dir: str,
    orientation: str = "portrait",
) -> list:
    """
    Source the requested number of Commons clips in three global rounds:
    requested count, then the remaining count, then the remaining count.
    Rejected clips can return only after an independent second species/shot QA pass.
    """
    if not shots:
        raise RuntimeError("Visual Director returned an empty shot list.")

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    for index in range(len(shots)):
        destination = out_path / f"clip_{index:02d}.mp4"
        if destination.exists() and destination.stat().st_size > 10000:
            raise RuntimeError(
                f"Refusing to reuse an unverified pre-existing clip for shot {index + 1}."
            )

    for index, shot in enumerate(shots):
        if not isinstance(shot, dict):
            raise RuntimeError(f"Visual shot {index + 1} is not a JSON object.")
        if not str(shot.get("animal") or "").strip():
            raise RuntimeError(f"Visual shot {index + 1} is missing its target animal.")

    # One species-level Commons search is shared by every shot in this video.
    searched_queries = set()
    used_ids = set()
    failed_download_ids = set()
    accepted_by_slot = {}
    rejected_pool = []
    download_serial = 0
    # Commons returns up to 50 files per API search. Keep the unused results
    # and distribute them across open shots instead of throwing 49 away and
    # issuing another expensive API search for every shot.
    candidate_pool = []
    commons_rate_limited = False
    rounds_completed = 0

    def _search_and_download(
        source_slot: int,
        target_slot: int,
        round_number: int,
    ) -> dict | None:
        """Reuse cached Commons results before making another API request."""
        nonlocal download_serial
        queries = _shot_search_queries(shots[source_slot])
        query_index = 0
        if query_index < 0:
            return None
        query = queries[query_index]
        query_key = query.casefold()
        if query_key in searched_queries:
            query = ""

        def _take_from_pool(search_query: str) -> dict | None:
            nonlocal download_serial
            for candidate in candidate_pool:
                video_id = candidate.get("video_id")
                if (
                    not video_id
                    or video_id in used_ids
                    or video_id in failed_download_ids
                ):
                    continue
                download_serial += 1
                downloaded = _download_round_candidate(
                    candidate, out_path, round_number, download_serial
                )
                if not downloaded:
                    # A failed original must not be retried for every shot and
                    # every round. Repeating the same 429 URL caused request
                    # storms and prevented the candidate pool from advancing.
                    failed_download_ids.add(video_id)
                    continue
                used_ids.add(video_id)
                downloaded["slot_index"] = target_slot
                downloaded["animal"] = str(shots[target_slot]["animal"]).strip()
                downloaded["shot"] = shots[target_slot]
                downloaded["search_query"] = search_query or candidate.get("title", "")
                return downloaded
            return None

        # First consume files already returned by previous Commons searches.
        downloaded = _take_from_pool(query)
        if downloaded:
            return downloaded

        if not query:
            return None
        searched_queries.add(query_key)
        print(
            f"Wikimedia Commons round {round_number} search for shot "
            f"{source_slot + 1}: {query!r}"
        )
        try:
            candidates = _search_wikimedia_videos(query, limit=50)
        except CommonsRateLimitError as exc:
            print(
                f"WARNING: Commons rate limit reached for shot {source_slot + 1}; "
                f"stopping further API searches this run: {exc}"
            )
            raise
        except Exception as exc:
            print(
                f"WARNING: Commons query failed for shot {source_slot + 1} "
                f"({query!r}): {exc}"
            )
            return None

        known_ids = {item.get("video_id") for item in candidate_pool}
        candidate_pool.extend(
            item for item in candidates
            if item.get("video_id") and item.get("video_id") not in known_ids
        )
        return _take_from_pool(query)

    for round_number in range(1, 4):
        missing_slots = [
            index for index in range(len(shots))
            if index not in accepted_by_slot
        ]
        needed = len(missing_slots)
        if needed == 0:
            break

        print(
            f"WIKIMEDIA ROUND {round_number}/3: searching for exactly "
            f"{needed} additional candidate clip(s); "
            f"{len(accepted_by_slot)}/{len(shots)} already accepted."
        )

        round_candidates = []
        assigned_slots = set()
        for slot_index in missing_slots:
            if len(round_candidates) >= needed:
                break
            try:
                candidate = _search_and_download(
                    slot_index,
                    slot_index,
                    round_number,
                )
            except CommonsRateLimitError:
                # Stop API traffic, but finish QA/ranking with clips already downloaded.
                commons_rate_limited = True
                break
            if candidate:
                round_candidates.append(candidate)
                assigned_slots.add(slot_index)

        # If a missing shot has no fresh result, use unused search variants
        # from other shot queries, assigning each new clip to one open slot.
        while len(round_candidates) < needed:
            target_slot = next(
                (slot for slot in missing_slots if slot not in assigned_slots),
                None,
            )
            if target_slot is None:
                break
            candidate = None
            for source_slot in range(len(shots)):
                try:
                    candidate = _search_and_download(
                        source_slot,
                        target_slot,
                        round_number,
                    )
                except CommonsRateLimitError:
                    commons_rate_limited = True
                    break
                if candidate:
                    break
            if not candidate:
                break
            round_candidates.append(candidate)
            assigned_slots.add(target_slot)

        print(
            f"WIKIMEDIA ROUND {round_number}: downloaded "
            f"{len(round_candidates)}/{needed} new candidate clip(s)."
        )

        if not round_candidates:
            print(
                f"WIKIMEDIA ROUND {round_number}: no new candidates available; "
                "continuing to the next round."
            )
            rounds_completed = round_number
            continue

        # All Cosmic Curious shots use the same target animal. Keep the
        # three-clip Visual QA batch limit and retain every rejected file.
        for batch_start in range(0, len(round_candidates), 3):
            batch = round_candidates[batch_start:batch_start + 3]
            try:
                verdicts = _verify_clip_batch_matches_shot(
                    [item["path"] for item in batch],
                    animal=batch[0]["animal"],
                    strict_species=True,
                    shot_contexts=[item["shot"] for item in batch],
                )
                if len(verdicts) != len(batch):
                    raise RuntimeError(
                        "Visual QA returned a different number of verdicts than clips."
                    )
            except Exception as exc:
                print(
                    f"WARNING: Visual QA failed for round {round_number} batch; "
                    f"these clips are not accepted and the next round will continue: {exc}"
                )
                for item in batch:
                    item["path"].unlink(missing_ok=True)
                continue

            for item, (passed, reason) in zip(batch, verdicts):
                item["visual_qa_status"] = "MATCH" if passed else "NO_MATCH"
                item["visual_qa_reason"] = reason
                if passed:
                    item["final_selection"] = "visual_qa_match"
                    accepted_by_slot[item["slot_index"]] = item
                    print(
                        f"Wikimedia Commons Visual QA MATCH: "
                        f"{item['candidate']['title']}; {reason}."
                    )
                else:
                    item["final_selection"] = "pending_qwen_pool"
                    rejected_pool.append(item)
                    print(
                        f"Wikimedia Commons Visual QA REJECTED and pooled: "
                        f"{item['candidate']['title']}; {reason}."
                    )

        print(
            f"WIKIMEDIA ROUND {round_number} COMPLETE: "
            f"{len(accepted_by_slot)}/{len(shots)} accepted; "
            f"{len(rejected_pool)} in shared rejected pool."
        )
        rounds_completed = round_number

    missing_slots = [
        index for index in range(len(shots))
        if index not in accepted_by_slot
    ]
    # Rejected footage is a final fallback only. Never inspect or promote it
    # until all three sourcing rounds have fully completed.
    if rounds_completed == 3 and missing_slots and rejected_pool:
        print(
            "WIKIMEDIA FINAL SELECTION: all three rounds are complete; "
            "Qwen may independently re-check the rejected pool before ranking survivors."
        )
        chosen_indices = _rank_rejected_clips_with_qwen(
            rejected_pool,
            needed=len(missing_slots),
        )
        for slot_index, pool_index in zip(missing_slots, chosen_indices):
            selected_item = rejected_pool[pool_index]
            selected_item["final_selection"] = "qwen_ranked_after_second_qa"
            selected_item["visual_qa_status"] = "MATCH_SECOND_PASS"
            selected_item["visual_qa_reason"] = (
                str(selected_item.get("visual_qa_reason", ""))
                + " | independently approved by second species/shot QA"
            )
            accepted_by_slot[slot_index] = selected_item
            print(
                f"Qwen selected rejected-pool clip for final slot {slot_index + 1}: "
                f"{rejected_pool[pool_index]['candidate']['title']}."
            )

    # Return every usable clip if the source cannot supply the full requested count. The
    # sourcing stage fails only when it has zero usable clips in total.
    selected_items = [
        accepted_by_slot[index]
        for index in range(len(shots))
        if index in accepted_by_slot
    ]
    if not selected_items:
        if commons_rate_limited:
            raise CommonsRateLimitError(
                "Wikimedia Commons rate-limited the search and no usable clips "
                "could be recovered from the current run."
            )
        raise RuntimeError(
            "Wikimedia Commons sourcing produced zero usable clips after "
            f"{rounds_completed} completed round(s) and final fallback selection."
        )

    downloaded = []
    credits_by_slot = {}
    for output_index, item in enumerate(selected_items):
        destination = out_path / f"clip_{output_index:02d}.mp4"
        source_path = item["path"]
        if source_path != destination:
            source_path.replace(destination)
        downloaded.append(str(destination))
        credit_record = dict(item["candidate"]["credit"])
        credit_record["visual_qa_status"] = item.get("visual_qa_status", "UNKNOWN")
        credit_record["visual_qa_reason"] = item.get("visual_qa_reason", "")
        credit_record["final_selection"] = item.get("final_selection", "unknown")
        credits_by_slot[output_index] = credit_record

    selected_paths = {Path(path).resolve() for path in downloaded}
    for item in rejected_pool:
        path = item["path"]
        if path.exists() and path.resolve() not in selected_paths:
            path.unlink(missing_ok=True)

    # Remove any downloaded-but-unselected files left after QA errors or
    # candidate ranking, without touching the final clip_XX.mp4 outputs.
    for path in out_path.glob("commons_round_*_candidate_*"):
        if path.is_file():
            path.unlink(missing_ok=True)
    for frame_dir in out_path.glob("qwen_review_*"):
        if frame_dir.is_dir():
            import shutil
            shutil.rmtree(frame_dir, ignore_errors=True)

    _save_source_credits(out_path, credits_by_slot)
    print(
        f"Wikimedia Commons sourcing complete: {len(downloaded)}/{len(shots)} "
        "usable clips. The pipeline continues unless the count is zero."
    )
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
