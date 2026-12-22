"""Agnes Video 2.5 Flash generation with Qwen visual QA and a global RPM guard."""

from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import time
from email.utils import parsedate_to_datetime
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import requests

ROOT = Path(__file__).resolve().parents[1]
AGNES_MODEL = "agnes-video-2.5-flash"
def _normalize_agnes_base_url(value: str) -> str:
    configured = str(value or "https://apihub.agnes-ai.com").rstrip("/")
    # Accept either the API host root or the OpenAI-compatible /v1 base URL.
    return configured[:-3] if configured.endswith("/v1") else configured


AGNES_BASE_URL = _normalize_agnes_base_url(
    os.environ.get("AGNES_BASE_URL", "https://apihub.agnes-ai.com")
)
GENERATION_INTERVAL_SECONDS = 90.0
GENERATION_STATE_PATH = Path(
    os.environ.get(
        "AGNES_RATE_LIMIT_STATE_PATH",
        str(ROOT / "state" / "agnes_video_rate_limit.json"),
    )
)
POLL_INTERVAL_SECONDS = 10
GENERATION_TIMEOUT_SECONDS = 900
DOWNLOAD_TIMEOUT_SECONDS = 180
REVIEW_FRAME_COUNT = 12
MIN_APPROVAL_SCORE = 8.5
MIN_AXIS_SCORE = 8.0
MIN_IMAGE_QUALITY_SCORE = 8.5
MIN_VIDEO_BITRATE = 500_000
MAX_CLIP_RETRIES = int(os.environ.get("AGNES_CLIP_MAX_RETRIES", "2"))

STYLE_ANCHOR = (
    "Photorealistic premium wildlife documentary footage, natural animal anatomy "
    "and physically accurate movement, authentic natural habitat, cinematic but "
    "observational camera work, soft natural lighting, realistic colors and "
    "textures, crisp subject detail, subtle camera motion, no animation, no CGI "
    "look, no illustration, no humans unless explicitly required by the script, "
    "no captions, no text, no logos, no watermark. Vertical 9:16 composition."
)


class AgnesVideoError(RuntimeError):
    """Raised when Agnes cannot produce a usable approved clip."""


def split_script_into_sections(script: str, count: int = 5) -> list[str]:
    """Split narration into count consecutive, roughly equal word-length sections."""
    if count < 1:
        raise ValueError("count must be at least 1")
    text = re.sub(r"\s+", " ", str(script or "")).strip()
    if not text:
        raise ValueError("Cannot create visual sections from an empty script.")

    sentences = [
        part.strip()
        for part in re.split(r"(?<=[.!?])\s+", text)
        if part.strip()
    ]
    if len(sentences) < count:
        words = text.split()
        if len(words) < count:
            raise ValueError(
                f"Script has only {len(words)} words; cannot make {count} non-empty sections."
            )
        # Preserve every word and keep the fallback sections contiguous.
        return [
            " ".join(words[(i * len(words)) // count:((i + 1) * len(words)) // count])
            for i in range(count)
        ]

    sections: list[str] = []
    remaining = list(sentences)
    for section_index in range(count):
        sections_left = count - section_index
        if sections_left == 1:
            sections.append(" ".join(remaining))
            break

        remaining_words = sum(len(item.split()) for item in remaining)
        target_words = remaining_words / sections_left
        current: list[str] = []
        current_words = 0

        while remaining:
            # Leave at least one sentence for every remaining section.
            if len(remaining) == sections_left - 1:
                break
            candidate = remaining[0]
            candidate_words = len(candidate.split())
            if current and abs(current_words - target_words) <= abs(
                current_words + candidate_words - target_words
            ):
                break
            current.append(remaining.pop(0))
            current_words += candidate_words

        if not current:
            current.append(remaining.pop(0))
        sections.append(" ".join(current))

    if len(sections) != count or any(not item.strip() for item in sections):
        raise RuntimeError("Script segmentation did not produce five non-empty sections.")
    return sections


def _read_state() -> dict:
    try:
        data = json.loads(GENERATION_STATE_PATH.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, json.JSONDecodeError):
        return {}


def _write_state(data: dict) -> None:
    GENERATION_STATE_PATH.parent.mkdir(parents=True, exist_ok=True)
    temporary = GENERATION_STATE_PATH.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, indent=2), encoding="utf-8")
    temporary.replace(GENERATION_STATE_PATH)


def wait_for_generation_slot() -> None:
    """Enforce one Agnes generation POST per 90 seconds across the whole run."""
    state = _read_state()
    try:
        last_request = float(state.get("last_generation_request_epoch", 0))
    except (TypeError, ValueError):
        last_request = 0.0

    wait_seconds = GENERATION_INTERVAL_SECONDS - (time.time() - last_request)
    if wait_seconds > 0:
        print(
            f"Agnes global rate guard: waiting {wait_seconds:.1f}s "
            "before the next generation request."
        )
        time.sleep(wait_seconds)


def _mark_generation_request() -> None:
    state = _read_state()
    state["last_generation_request_epoch"] = time.time()
    state["last_generation_request_utc"] = time.strftime(
        "%Y-%m-%dT%H:%M:%SZ", time.gmtime()
    )
    _write_state(state)


def _api_key() -> str:
    key = os.environ.get("AGNES_API_KEY", "").strip()
    if not key:
        raise AgnesVideoError(
            "AGNES_API_KEY is missing. Add it to the GitHub Actions environment."
        )
    return key


def _headers() -> dict[str, str]:
    return {
        "Authorization": f"Bearer {_api_key()}",
        "Content-Type": "application/json",
        "Accept": "application/json",
    }


def _response_json(response: requests.Response, operation: str) -> dict:
    try:
        payload = response.json()
    except ValueError as exc:
        raise AgnesVideoError(
            f"Agnes {operation} returned non-JSON HTTP {response.status_code}: "
            f"{response.text[:500]}"
        ) from exc
    if not isinstance(payload, dict):
        raise AgnesVideoError(f"Agnes {operation} returned an unexpected response.")
    return payload


def _retry_after(response: requests.Response, fallback: float) -> float:
    raw = response.headers.get("Retry-After", "").strip()
    if not raw:
        return fallback
    try:
        return max(1.0, min(float(raw), 900.0))
    except (TypeError, ValueError):
        try:
            retry_at = parsedate_to_datetime(raw).timestamp()
            return max(1.0, min(retry_at - time.time(), 900.0))
        except (TypeError, ValueError, OverflowError):
            return fallback


def _submit_generation(prompt: str, seed: int) -> str:
    """Submit one 12-second 720p vertical text-to-video task."""
    endpoint = f"{AGNES_BASE_URL}/v1/videos"
    payload = {
        "model": AGNES_MODEL,
        "prompt": prompt,
        "mode": "text",
        "seconds": "12",
        "size": "720P",
        "aspect_ratio": "9:16",
        "seed": seed,
        "n": 1,
    }

    for attempt in range(4):
        wait_for_generation_slot()
        # Persist the timestamp before sending so a timeout cannot accidentally
        # cause an immediate second POST.
        _mark_generation_request()
        try:
            response = requests.post(
                endpoint,
                headers=_headers(),
                json=payload,
                timeout=(20, 90),
            )
        except requests.RequestException as exc:
            if attempt >= 3:
                raise AgnesVideoError(
                    f"Agnes generation request failed after retries: {exc}"
                ) from exc
            delay = 90.0
            print(
                f"Agnes connection error: {exc}. Waiting {delay:.0f}s "
                f"before retry {attempt + 2}/4."
            )
            time.sleep(delay)
            continue

        if response.status_code == 429:
            delay = max(90.0, _retry_after(response, 90.0))
            if attempt >= 3:
                raise AgnesVideoError(
                    "Agnes rate limit (HTTP 429) persisted after four generation attempts."
                )
            print(f"Agnes returned HTTP 429; waiting {delay:.0f}s.")
            time.sleep(delay)
            continue

        # A full generation queue is a capacity signal, not a generic server
        # crash. Give Agnes time to drain queued jobs before resubmitting the
        # exact same scene; respect Retry-After when the gateway provides it.
        if response.status_code == 503 and "video_queue_full" in response.text.casefold():
            delay = max(300.0, _retry_after(response, 300.0))
            if attempt >= 3:
                raise AgnesVideoError(
                    "Agnes generation queue remained full after four submissions "
                    f"and capacity backoff: HTTP 503 {response.text[:400]}"
                )
            print(
                f"Agnes generation queue is full; waiting {delay:.0f}s "
                f"before retry {attempt + 2}/4."
            )
            time.sleep(delay)
            continue

        if response.status_code in (408, 500, 502, 503, 504, 520, 522, 524):
            delay = max(90.0, min(90.0 * (2 ** attempt), 900.0))
            if attempt >= 3:
                raise AgnesVideoError(
                    f"Agnes generation endpoint remained unavailable: "
                    f"HTTP {response.status_code} {response.text[:400]}"
                )
            print(
                f"Agnes temporary HTTP {response.status_code}; "
                f"waiting {delay:.0f}s before retry."
            )
            time.sleep(delay)
            continue

        if not response.ok:
            raise AgnesVideoError(
                f"Agnes generation request failed: HTTP {response.status_code}: "
                f"{response.text[:700]}"
            )

        result = _response_json(response, "generation")
        video_id = (
            result.get("video_id")
            or result.get("id")
            or result.get("task_id")
        )
        if not video_id:
            raise AgnesVideoError(
                f"Agnes did not return a video_id/task_id: {json.dumps(result)[:700]}"
            )
        return str(video_id)

    raise AgnesVideoError("Agnes generation request retry budget exhausted.")


def _poll_video(video_id: str) -> str:
    """Poll the asynchronous Agnes task until a downloadable video URL is ready."""
    deadline = time.monotonic() + GENERATION_TIMEOUT_SECONDS
    endpoint = f"{AGNES_BASE_URL}/agnesapi"
    params = {"video_id": video_id, "model_name": AGNES_MODEL}
    legacy_endpoint = f"{AGNES_BASE_URL}/v1/videos/{video_id}"

    while time.monotonic() < deadline:
        try:
            response = requests.get(
                endpoint,
                headers=_headers(),
                params=params,
                timeout=(20, 60),
            )
        except requests.RequestException as exc:
            print(f"Agnes polling connection error: {exc}; retrying in 15s.")
            time.sleep(15)
            continue
        if response.status_code == 404:
            # Compatibility fallback for older task_id-only responses.
            response = requests.get(
                legacy_endpoint,
                headers=_headers(),
                timeout=(20, 60),
            )
        if response.status_code == 429:
            delay = _retry_after(response, 15.0)
            print(f"Agnes polling rate-limited; waiting {delay:.0f}s.")
            time.sleep(delay)
            continue
        if response.status_code in (500, 502, 503, 504):
            time.sleep(15)
            continue
        if not response.ok:
            raise AgnesVideoError(
                f"Agnes polling failed: HTTP {response.status_code}: "
                f"{response.text[:500]}"
            )

        data = _response_json(response, "status poll")
        status = str(data.get("status") or "").casefold()
        if status in {"completed", "succeeded", "success"}:
            url = data.get("url")
            if not url and isinstance(data.get("data"), list) and data["data"]:
                url = data["data"][0].get("url")
            if not url:
                raise AgnesVideoError(
                    f"Agnes marked video {video_id} complete without a result URL."
                )
            parsed = urlparse(str(url))
            if parsed.scheme != "https":
                raise AgnesVideoError("Agnes returned a non-HTTPS video URL.")
            return str(url)

        if status in {"failed", "error", "cancelled", "canceled"}:
            raise AgnesVideoError(
                f"Agnes video generation failed: {data.get('message') or data.get('error') or data}"
            )

        time.sleep(POLL_INTERVAL_SECONDS)

    raise AgnesVideoError(
        f"Timed out waiting {GENERATION_TIMEOUT_SECONDS}s for Agnes video {video_id}."
    )


def _download_video(url: str, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = output_path.with_suffix(".download")
    last_error = None
    for attempt in range(3):
        try:
            with requests.get(
                url, stream=True, timeout=(20, DOWNLOAD_TIMEOUT_SECONDS)
            ) as response:
                response.raise_for_status()
                with temporary.open("wb") as target:
                    for chunk in response.iter_content(chunk_size=1024 * 1024):
                        if chunk:
                            target.write(chunk)
            if not temporary.exists() or temporary.stat().st_size < 50_000:
                raise AgnesVideoError(
                    "Agnes returned an empty or suspiciously small video file."
                )
            temporary.replace(output_path)
            _validate_generated_video(output_path)
            return
        except (requests.RequestException, OSError, AgnesVideoError) as exc:
            last_error = exc
            temporary.unlink(missing_ok=True)
            if attempt < 2:
                delay = 10 * (attempt + 1)
                print(f"Agnes video download/validation failed: {exc}; retrying in {delay}s.")
                time.sleep(delay)
    raise AgnesVideoError(
        f"Could not download a valid Agnes video after three attempts: {last_error}"
    ) from last_error


def _validate_generated_video(video_path: Path) -> None:
    """Reject corrupt, non-video, or unexpectedly short generation results."""
    result = subprocess.run(
        [
            "ffprobe", "-v", "error", "-show_entries",
            "format=duration,bit_rate:stream=codec_type,width,height,bit_rate,avg_frame_rate,r_frame_rate",
            "-of", "json", str(video_path),
        ],
        capture_output=True, text=True, timeout=30,
    )
    if result.returncode != 0:
        raise AgnesVideoError(
            f"Agnes returned an unreadable video file: {result.stderr[-500:]}"
        )
    try:
        metadata = json.loads(result.stdout)
        duration = float(metadata.get("format", {}).get("duration", 0))
        video_streams = [
            stream for stream in metadata.get("streams", [])
            if stream.get("codec_type") == "video"
        ]
    except (TypeError, ValueError, json.JSONDecodeError) as exc:
        raise AgnesVideoError("Agnes video metadata is malformed.") from exc
    if len(video_streams) != 1 or not 11.5 <= duration <= 12.5:
        raise AgnesVideoError(
            f"Expected one playable 12-second video stream; got "
            f"{len(video_streams)} stream(s), duration={duration:.2f}s."
        )
    video = video_streams[0]
    width = int(video.get("width", 0))
    height = int(video.get("height", 0))
    if width < 720 or height < 1280:
        raise AgnesVideoError(
            f"Video resolution too low ({width}x{height}); minimum is 720x1280."
        )
    ratio = width / height
    if abs(ratio - (9 / 16)) > 0.025:
        raise AgnesVideoError(
            f"Expected a 9:16 frame, got {width}x{height} ({ratio:.3f})."
        )
    try:
        frame_rate_text = str(video.get("avg_frame_rate") or video.get("r_frame_rate") or "0/1")
        numerator, denominator = frame_rate_text.split("/", 1)
        frame_rate = float(numerator) / max(float(denominator), 1.0)
    except (TypeError, ValueError, ZeroDivisionError):
        frame_rate = 0.0
    try:
        bitrate = int(video.get("bit_rate") or metadata.get("format", {}).get("bit_rate") or 0)
    except (TypeError, ValueError):
        bitrate = 0
    if frame_rate < 23.0:
        raise AgnesVideoError(
            f"Video frame rate too low ({frame_rate:.2f} fps); minimum is 23 fps."
        )
    if bitrate < MIN_VIDEO_BITRATE:
        raise AgnesVideoError(
            f"Video bitrate too low ({bitrate} bps); minimum is {MIN_VIDEO_BITRATE} bps."
        )
    _validate_generated_motion(video_path)
    print(
        f"Agnes technical QA PASS: {width}x{height}, {frame_rate:.2f} fps, "
        f"{duration:.2f}s, {bitrate} bps."
    )


def _validate_generated_motion(video_path: Path) -> None:
    """Reject frozen/still-image outputs using sampled pixel differences."""
    frame_size = 64 * 64
    motion = subprocess.run(
        [
            "ffmpeg", "-v", "error", "-i", str(video_path),
            "-vf", "fps=1,scale=64:64:flags=area,format=gray",
            "-frames:v", "12", "-f", "rawvideo", "-pix_fmt", "gray", "pipe:1",
        ],
        capture_output=True, timeout=60,
    )
    if motion.returncode != 0:
        raise AgnesVideoError("Could not measure motion in generated video.")
    raw = motion.stdout
    frame_count = len(raw) // frame_size
    if frame_count < 8 or len(raw) % frame_size:
        raise AgnesVideoError(f"Motion QA expected 8-12 complete frames; received {frame_count}.")
    frames = [raw[index * frame_size:(index + 1) * frame_size] for index in range(frame_count)]
    differences = []
    distinct = {frames[0]}
    for previous, current in zip(frames, frames[1:]):
        delta = sum(abs(left - right) for left, right in zip(previous, current)) / frame_size
        differences.append(delta)
        if delta >= 1.25:
            distinct.add(current)
    active_pairs = sum(value >= 1.25 for value in differences)
    if len(distinct) < 4 or active_pairs < 3:
        raise AgnesVideoError("Generated clip appears frozen or nearly static: "
            f"{len(distinct)} distinct sampled frames, {active_pairs} motion transitions.")
    print(f"Agnes motion QA PASS: {len(distinct)}/{frame_count} distinct frames, {active_pairs} transitions.")


def _extract_review_frames(video_path: Path, frames_dir: Path) -> list[tuple[bytes, str]]:
    """Extract twelve evenly spaced frames for Qwen's visual review."""
    frames_dir.mkdir(parents=True, exist_ok=True)
    for stale_frame in frames_dir.glob("frame_*.jpg"):
        stale_frame.unlink(missing_ok=True)
    pattern = frames_dir / "frame_%02d.jpg"
    command = [
        "ffmpeg", "-y", "-i", str(video_path),
        "-vf", "fps=1,scale=768:-1:flags=lanczos",
        "-frames:v", str(REVIEW_FRAME_COUNT),
        "-q:v", "3", str(pattern),
    ]
    result = subprocess.run(
        command, capture_output=True, text=True, timeout=90
    )
    if result.returncode != 0:
        raise AgnesVideoError(
            f"Could not extract QA frames from Agnes video: {result.stderr[-700:]}"
        )

    frame_files = sorted(frames_dir.glob("frame_*.jpg"))
    if len(frame_files) != REVIEW_FRAME_COUNT:
        raise AgnesVideoError(
            f"Qwen QA requires all {REVIEW_FRAME_COUNT} one-second samples; "
            f"found {len(frame_files)}."
        )
    return [(path.read_bytes(), "image/jpeg") for path in frame_files]


def _parse_review(text: str) -> dict:
    cleaned = str(text or "").strip()
    start, end = cleaned.find("{"), cleaned.rfind("}")
    if start < 0 or end < start:
        raise AgnesVideoError(f"Qwen returned invalid visual QA JSON: {cleaned[:500]}")
    try:
        result = json.loads(cleaned[start:end + 1])
    except json.JSONDecodeError as exc:
        raise AgnesVideoError(f"Qwen returned malformed visual QA JSON: {exc}") from exc
    if not isinstance(result, dict) or not isinstance(result.get("approved"), bool):
        raise AgnesVideoError("Qwen QA must return a boolean approved field.")
    try:
        score = float(result.get("score"))
    except (TypeError, ValueError):
        raise AgnesVideoError("Qwen QA must return an overall numeric score.")
    if not 0.0 <= score <= 10.0:
        raise AgnesVideoError(f"Qwen returned invalid overall score: {score}.")
    required_axes = (
        "species_match", "action_match", "image_quality",
        "photorealism", "temporal_consistency", "composition",
    )
    axis_scores = result.get("axis_scores")
    if not isinstance(axis_scores, dict):
        raise AgnesVideoError("Qwen QA omitted separate scores for each quality dimension.")
    normalized_axes = {}
    for axis in required_axes:
        try:
            value = float(axis_scores[axis])
        except (KeyError, TypeError, ValueError):
            raise AgnesVideoError(f"Qwen QA omitted a valid score for {axis}.")
        if not 0.0 <= value <= 10.0:
            raise AgnesVideoError(f"Qwen QA returned invalid {axis} score: {value}.")
        normalized_axes[axis] = value
    hard_failures = result.get("hard_failures")
    if not isinstance(hard_failures, list):
        raise AgnesVideoError("Qwen QA must explicitly return a hard_failures list.")
    evidence = result.get("evidence")
    if not isinstance(evidence, dict):
        raise AgnesVideoError("Qwen QA must provide concrete evidence for all six dimensions.")
    for axis in required_axes:
        detail = str(evidence.get(axis, "")).strip()
        if len(detail) < 20 or not re.search(r"\bframes?\s*#?\s*\d+", detail, re.I):
            raise AgnesVideoError(
                f"Qwen QA evidence for {axis} must cite specific sampled frame numbers."
            )
    reason = str(result.get("reason") or "").strip()
    if not reason:
        raise AgnesVideoError("Qwen QA must provide an evidence-based reason.")
    result["score"] = score
    result["axis_scores"] = normalized_axes
    result["hard_failures"] = [str(item).strip() for item in hard_failures if str(item).strip()]
    result["evidence"] = evidence
    result["approved"] = bool(
        result["approved"] and score >= MIN_APPROVAL_SCORE
        and min(normalized_axes.values()) >= MIN_AXIS_SCORE
        and normalized_axes["image_quality"] >= MIN_IMAGE_QUALITY_SCORE
        and not result["hard_failures"]
    )
    if not result["approved"]:
        if not isinstance(result.get("issues"), list):
            result["issues"] = []
        if score < MIN_APPROVAL_SCORE:
            result["issues"].append(f"Overall score {score:.1f}/10 is below {MIN_APPROVAL_SCORE:.1f}.")
        for axis, value in normalized_axes.items():
            threshold = MIN_IMAGE_QUALITY_SCORE if axis == "image_quality" else MIN_AXIS_SCORE
            if value < threshold:
                result["issues"].append(f"{axis} score {value:.1f}/10 is below {threshold:.1f}.")
        result["issues"].extend(result["hard_failures"])
    return result


def review_clip_with_qwen(
    video_path: Path,
    *,
    topic: str,
    section: str,
    clip_number: int,
    frames_dir: Path,
) -> dict:
    """Use the repository's existing Qwen vision route to inspect sampled video frames."""
    from src.freeinference_client import generate_vision

    images = _extract_review_frames(video_path, frames_dir)
    prompt = f"""
You are the strict visual quality controller for a realistic wildlife documentary Short.

TOPIC: {topic}
CLIP: {clip_number} of 5
THE EXACT NARRATION SECTION THIS CLIP MUST ILLUSTRATE:
{section}

You are an extremely strict production QC reviewer for photorealistic wildlife documentary footage.
You are reviewing {len(images)} ordered frames sampled at one-second intervals across a 12-second video.
Treat them as a time sequence. Do not infer motion or details that are not visible.

TOPIC: {topic}
NARRATION SECTION: {section}

For EACH dimension, score 0-10 and cite specific visible evidence. Every evidence string MUST name sampled frame numbers, for example 'Frames 2-4 show...':
- species_match: correct exact animal, unmistakable identity, consistent anatomy.
- action_match: visible behavior actually demonstrates the narration, not a generic animal shot.
- image_quality: sharp subject detail, clean resolution, no blockiness, blur, pixelation, noise or compression damage.
- photorealism: real-world textures, anatomy, lighting, habitat; no CGI/plastic/illustration look or AI distortions.
- temporal_consistency: same plausible animal and scene across frames; no morphing, flicker, duplicate limbs, teleporting or frozen/repeated frames.
- composition: subject large enough to identify, unobstructed, well lit, correctly framed for vertical 9:16.

Hard-fail immediately for wrong species, animal absent/too tiny to identify, action not demonstrated,
still-image/slideshow appearance, frozen/repeated frames, severe pixelation/blur, obvious AI anatomy,
or captions/text/logos/watermarks. List every hard failure explicitly.

Do not award a high score because the clip is attractive if it fails the narration. A generic portrait is
NOT a match for an action-specific narration section. Never guess. If evidence is uncertain, score lower.
Approve only when overall score is at least 8.5/10, EVERY dimension is at least 8.0/10,
image_quality is at least 8.5/10, and hard_failures is empty. The approved boolean must follow those rules.

Return exactly one JSON object with this schema:
{{
  "approved": false,
  "score": 0.0,
  "axis_scores": {{
    "species_match": 0.0,
    "action_match": 0.0,
    "image_quality": 0.0,
    "photorealism": 0.0,
    "temporal_consistency": 0.0,
    "composition": 0.0
  }},
  "evidence": {{
    "species_match": "Frames 1-3 show the identifiable animal",
    "action_match": "Frames 4-6 visibly demonstrate the described action",
    "image_quality": "Frames 2 and 8 show sharp detail and no pixelation",
    "photorealism": "Frames 3-5 show plausible anatomy, texture and lighting",
    "temporal_consistency": "Frames 1-12 show consistent anatomy and scene continuity",
    "composition": "Frames 2 and 7 show a clear, prominent, well-framed subject"
  }},
  "hard_failures": [],
  "issues": [],
  "corrections": [],
  "reason": "concise evidence-based verdict"
}}
"""
    last_error = None
    for attempt in range(3):
        try:
            response = generate_vision(prompt, images)
            return _parse_review(response.text)
        except Exception as exc:
            last_error = exc
            if attempt < 2:
                delay = (5, 15)[attempt]
                print(
                    f"Qwen visual QA request failed: {exc}; "
                    f"retrying in {delay}s ({attempt + 2}/3)."
                )
                time.sleep(delay)
    raise AgnesVideoError(
        f"Qwen visual QA could not complete after three attempts: {last_error}"
    ) from last_error


def _build_prompt(
    topic: str,
    section: str,
    clip_number: int,
    *,
    correction: str = "",
) -> str:
    prompt = f"""
Create one continuous 12-second wildlife documentary shot for a five-part vertical Short.

OVERALL TOPIC: {topic}
CLIP: {clip_number}/5
VISUAL STYLE (keep identical across all five clips and every retry):
{STYLE_ANCHOR}

EXACT NARRATION SECTION TO ILLUSTRATE:
{section}

The correct target animal must be clearly identifiable and large enough to inspect,
normally occupying roughly 30-60% of the frame. Keep it unobstructed and in focus.
Show the exact behavior or physical detail that communicates the most important facts
in this narration section. The key action must begin within the first 1.5 seconds and
remain visibly understandable for most of the shot. If the narration describes movement,
show the full body and the movement, not a close-up portrait.

Create ONE continuous real-time shot: no cuts, no montage, no slideshow, no time-lapse,
no slow-motion padding, no frozen pose, and no abrupt scene or animal changes. Use a
coherent natural habitat, realistic daylight/exposure, crisp detail and stable focus.
Camera movement must support the action, never hide it. Keep the same target species and,
where the story allows, the same individual and habitat as the other clips.

Do not add events, species, props, danger, feeding, or behavior that the narration does
not describe. No voice, soundtrack, subtitles, titles, labels, logos or graphic overlays.
"""
    if correction.strip():
        prompt += f"""

QWEN QA REGENERATION NOTES:
Fix only these specific failures from the previous attempt:
{correction}

Preserve everything that already passed: the exact same wildlife-documentary style,
species, habitat, time-of-day feel, color palette, camera language and scene continuity.
Do not introduce a new visual concept. Correct the listed issues and nothing else.
"""
    return re.sub(r"\n{3,}", "\n\n", prompt).strip()


def _stable_seed(topic: str, clip_number: int) -> int:
    digest = hashlib.sha256(f"{topic}|{clip_number}".encode("utf-8")).hexdigest()
    return int(digest[:8], 16) & 0x7FFFFFFF


def calculate_section_durations(
    script: str,
    timing_path: str,
    *,
    audio_path: str,
) -> list[float]:
    """Map each contiguous visual script section to its actual TTS word timings."""
    sections = split_script_into_sections(script, 5)
    timing_data = json.loads(Path(timing_path).read_text(encoding="utf-8"))
    if not isinstance(timing_data, list) or not timing_data:
        raise AgnesVideoError("TTS timing file is empty or has an unsupported format.")

    word_counts = [len(section.split()) for section in sections]
    if sum(word_counts) != len(timing_data):
        raise AgnesVideoError(
            "The five visual sections do not align with the TTS word-timing entries "
            f"({sum(word_counts)} script words vs {len(timing_data)} timing entries)."
        )

    durations = []
    offset = 0
    for word_count in word_counts:
        section_timings = timing_data[offset:offset + word_count]
        duration = sum(
            max(0.0, float(item.get("duration_seconds", 0.0)))
            for item in section_timings
        )
        if duration <= 0:
            raise AgnesVideoError("A visual section has no positive TTS duration.")
        durations.append(duration)
        offset += word_count

    audio_duration = _audio_duration_from_ffprobe(audio_path)
    total = sum(durations)
    if total <= 0:
        raise AgnesVideoError("Could not derive visual durations from TTS timings.")
    # Native word boundaries may leave tiny gaps; scale all sections to exact audio length.
    scale = audio_duration / total
    durations = [value * scale for value in durations]
    durations[-1] += audio_duration - sum(durations)
    return durations


def _audio_duration_from_ffprobe(audio_path: str) -> float:
    result = subprocess.run(
        [
            "ffprobe", "-v", "error", "-show_entries", "format=duration",
            "-of", "default=noprint_wrappers=1:nokey=1", audio_path,
        ],
        capture_output=True, text=True, check=True, timeout=30,
    )
    duration = float(result.stdout.strip())
    if duration <= 0:
        raise AgnesVideoError("Narration audio has an invalid duration.")
    return duration


def generate_video_clips(
    topic: str,
    script: str,
    output_dir: str,
    *,
    clip_count: int = 5,
    clip_seconds: int = 12,
    max_retries: int = MAX_CLIP_RETRIES,
) -> list[str]:
    """Generate five Agnes clips, Qwen-review each, and regenerate failures."""
    if clip_count != 5 or clip_seconds != 12:
        raise ValueError("Cosmic Curious Agnes production is configured for exactly 5 x 12-second clips.")
    if max_retries < 0:
        raise ValueError("max_retries cannot be negative.")

    sections = split_script_into_sections(script, clip_count)
    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    approved_paths: list[str] = []

    for index, section in enumerate(sections, start=1):
        output_path = destination / f"agnes_clip_{index:02d}.mp4"
        frames_dir = destination / f"qa_frames_{index:02d}"
        correction = ""
        approved = False

        for attempt in range(max_retries + 1):
            prompt = _build_prompt(
                topic,
                section,
                index,
                correction=correction,
            )
            print(
                f"Agnes: generating clip {index}/5, "
                f"attempt {attempt + 1}/{max_retries + 1}."
            )
            video_id = _submit_generation(prompt, _stable_seed(topic, index))
            video_url = _poll_video(video_id)
            try:
                _download_video(video_url, output_path)
            except AgnesVideoError as exc:
                output_path.unlink(missing_ok=True)
                correction = (
                    "The previous generated file failed deterministic technical video QA. "
                    "Generate a genuine sharp 720p-or-better vertical moving video, not a "
                    "still image or low-resolution export. Technical failure: " + str(exc)
                )
                print(f"Agnes technical QA rejected clip {index}: {exc}")
                if attempt < max_retries:
                    print(
                        f"Regenerating technically invalid clip {index}; "
                        f"remaining retries: {max_retries - attempt}."
                    )
                    continue
                raise AgnesVideoError(
                    f"Clip {index}/5 failed technical video QA after "
                    f"{max_retries + 1} generation attempts: {exc}"
                ) from exc

            review = review_clip_with_qwen(
                output_path,
                topic=topic,
                section=section,
                clip_number=index,
                frames_dir=frames_dir,
            )
            score = review.get("score", 0)
            print(
                f"Qwen Visual QA clip {index}/5: "
                f"approved={review['approved']} score={score} "
                f"reason={str(review.get('reason', ''))[:240]}"
            )

            if review["approved"]:
                approved = True
                break

            issues = review.get("issues", [])
            corrections = review.get("corrections", [])
            if not isinstance(issues, list):
                issues = [str(issues)]
            if not isinstance(corrections, list):
                corrections = [str(corrections)]
            correction = "\n".join(
                f"- {str(item)[:500]}" for item in [*issues, *corrections]
                if str(item).strip()
            ).strip()
            if not correction:
                correction = str(review.get("reason") or "Improve visual accuracy and realism.")
            if attempt < max_retries:
                print(
                    f"Qwen rejected clip {index}; regenerating in the same style. "
                    f"Remaining retries: {max_retries - attempt}."
                )

        if not approved:
            raise AgnesVideoError(
                f"Clip {index}/5 failed Qwen visual QA after "
                f"{max_retries + 1} total generation attempts. "
                "The Short is blocked from assembly and upload."
            )
        approved_paths.append(str(output_path))

    if len(approved_paths) != clip_count:
        raise AgnesVideoError(
            f"Only {len(approved_paths)}/{clip_count} clips were approved."
        )
    return approved_paths
