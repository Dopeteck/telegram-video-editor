"""Local visual inspection for short-form editorial planning.

This module uses FFmpeg scene-change timestamps, OpenCV frame sampling/face
localisation, and a local Ollama vision-language model. No external vision API
or remote asset service is used.
"""
from __future__ import annotations

import base64
import json
import math
import re
import subprocess
import urllib.error
import urllib.request
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from statistics import median
from typing import Any, Sequence


@dataclass(frozen=True)
class FaceObservation:
    timestamp: float
    x: float
    y: float
    width: float
    height: float


@dataclass(frozen=True)
class FrameInsight:
    index: int
    timestamp: float
    description: str
    shot_type: str = "unknown"
    content_type: str = "other"
    visual_format: str = "unknown"
    visible_subjects: tuple[str, ...] = ()
    composition: str = "unknown"
    visual_interest: str = ""


@dataclass(frozen=True)
class VisualAnalysis:
    scene_changes: tuple[float, ...]
    frames: tuple[FrameInsight, ...]
    faces: tuple[FaceObservation, ...]
    vision_model: str
    vision_status: str
    warnings: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "scene_changes": [round(value, 3) for value in self.scene_changes],
            "frames": [asdict(frame) for frame in self.frames],
            "faces": [asdict(face) for face in self.faces],
            "vision_model": self.vision_model,
            "vision_status": self.vision_status,
            "warnings": list(self.warnings),
        }

    def planner_context(self) -> dict[str, Any]:
        # Keep the planner prompt compact; the complete observations remain in
        # the manifest for inspection/debugging.
        sampled_faces = self.faces
        if len(sampled_faces) > 18:
            stride = max(1, len(sampled_faces) // 18)
            sampled_faces = sampled_faces[::stride][:18]
        return {
            "scene_changes_seconds": [round(value, 2) for value in self.scene_changes[:24]],
            "sampled_frames": [
                {
                    "timestamp": round(frame.timestamp, 2),
                    "description": frame.description,
                    "shot_type": frame.shot_type,
                    "content_type": frame.content_type,
                    "visual_format": frame.visual_format,
                    "visible_subjects": list(frame.visible_subjects),
                    "composition": frame.composition,
                    "visual_interest": frame.visual_interest,
                }
                for frame in self.frames
            ],
            "face_positions": [
                {
                    "timestamp": round(face.timestamp, 2),
                    "center_x": round(face.x, 3),
                    "center_y": round(face.y, 3),
                    "relative_size": round(face.width * face.height, 4),
                }
                for face in sampled_faces
            ],
            "vision_status": self.vision_status,
        }


def parse_scene_times(log_text: str, duration: float, *, min_gap: float = 1.25) -> tuple[float, ...]:
    """Parse FFmpeg showinfo timestamps emitted by the scene select filter."""
    raw = [
        float(value)
        for value in re.findall(r"pts_time:([0-9]+(?:[.][0-9]+)?)", log_text)
    ]
    accepted: list[float] = []
    for timestamp in sorted(raw):
        if timestamp <= 0.25 or timestamp >= duration - 0.25:
            continue
        if not accepted or timestamp - accepted[-1] >= min_gap:
            accepted.append(timestamp)
    return tuple(accepted[:30])


def detect_scene_changes(video_path: Path, duration: float, *, threshold: float = 0.32) -> tuple[float, ...]:
    """Detect hard visual changes with FFmpeg's scene score, without splitting media."""
    if duration <= 0:
        return ()
    command = [
        "ffmpeg", "-hide_banner", "-loglevel", "info", "-i", str(video_path),
        "-vf", f"select='gt(scene,{threshold:.2f})',showinfo",
        "-an", "-f", "null", "-",
    ]
    result = subprocess.run(
        command, check=False, capture_output=True, text=True,
        timeout=min(180, max(30, int(duration * 0.8))),
    )
    if result.returncode != 0:
        detail = (result.stderr or result.stdout or "unknown FFmpeg error")[-800:]
        raise RuntimeError(f"FFmpeg scene detection failed: {detail}")
    return parse_scene_times(result.stderr + "\n" + result.stdout, duration)


def choose_frame_timestamps(
    duration: float,
    scene_changes: Sequence[float],
    *,
    max_frames: int = 6,
) -> tuple[float, ...]:
    """Choose scene-centred frames, filling gaps with evenly spaced samples."""
    if duration <= 0 or max_frames <= 0:
        return ()
    boundaries = [0.0, *sorted(
        value for value in scene_changes if 0 < value < duration
    ), duration]
    candidates: list[float] = []
    for start, end in zip(boundaries, boundaries[1:]):
        midpoint = (start + end) / 2
        if 0.05 < midpoint < duration - 0.05:
            candidates.append(midpoint)
    for index in range(max_frames * 2):
        timestamp = duration * (index + 1) / (max_frames * 2 + 1)
        if 0.05 < timestamp < duration - 0.05:
            candidates.append(timestamp)
    unique: list[float] = []
    for value in sorted(candidates):
        if not unique or value - unique[-1] > 0.35:
            unique.append(value)
    if len(unique) <= max_frames:
        return tuple(round(value, 3) for value in unique)
    selected_indices = [
        round(index * (len(unique) - 1) / (max_frames - 1))
        for index in range(max_frames)
    ] if max_frames > 1 else [len(unique) // 2]
    return tuple(round(unique[index], 3) for index in selected_indices)


def parse_vision_response(content: str, timestamps: Sequence[float]) -> tuple[FrameInsight, ...]:
    """Validate ordered frame descriptions returned by the local VLM."""
    try:
        payload = json.loads(content)
    except (TypeError, json.JSONDecodeError) as exc:
        raise ValueError("Vision model did not return valid JSON.") from exc
    rows = payload.get("frames") if isinstance(payload, dict) else None
    if not isinstance(rows, list):
        raise ValueError("Vision model response must contain a frames list.")
    if len(rows) != len(timestamps):
        raise ValueError(
            f"Vision model returned {len(rows)} frame descriptions for {len(timestamps)} sampled images."
        )
    insights: list[FrameInsight] = []
    for index, timestamp in enumerate(timestamps):
        row = rows[index]
        if not isinstance(row, dict):
            raise ValueError(f"Vision model frame {index + 1} is not an object.")
        description = str(row.get("description") or "").strip()
        if not description:
            raise ValueError(f"Vision model omitted the description for frame {index + 1}.")
        subjects = row.get("visible_subjects", [])
        if not isinstance(subjects, list):
            subjects = []
        insights.append(FrameInsight(
            index=index,
            timestamp=float(timestamp),
            description=description[:500],
            shot_type=str(row.get("shot_type") or "unknown")[:40],
            content_type=str(row.get("content_type") or "other").lower()[:32],
            visual_format=str(row.get("visual_format") or "unknown").lower()[:40],
            visible_subjects=tuple(str(item)[:80] for item in subjects[:8]),
            composition=str(row.get("composition") or "unknown")[:80],
            visual_interest=str(row.get("visual_interest") or "")[:240],
        ))
    return tuple(insights)


def _select_primary_face_rectangle(rectangles, frame_width: int) -> tuple[int, int, int, int] | None:
    """Choose one primary face per sampled frame instead of merging all detections.

    A union of every Haar rectangle can span two speakers or include distant
    false positives. That oversized synthetic box then makes a valid portrait
    crop impossible. The portrait reframer follows the largest plausible face
    in each sample; successive samples allow it to follow speaker/camera cuts.
    """
    candidates: list[tuple[int, int, int, int]] = []
    for rectangle in rectangles:
        try:
            x, y, width, height = (int(value) for value in rectangle[:4])
        except (TypeError, ValueError):
            continue
        if width <= 0 or height <= 0:
            continue
        aspect = width / float(height)
        if not 0.55 <= aspect <= 1.45:
            continue
        candidates.append((x, y, width, height))

    if not candidates:
        return None

    centre = max(0, int(frame_width)) / 2.0
    return max(
        candidates,
        key=lambda face: (
            face[2] * face[3],
            -abs((face[0] + face[2] / 2.0) - centre),
        ),
    )


def _extract_samples_and_faces(
    video_path: Path,
    duration: float,
    frame_timestamps: Sequence[float],
    *,
    max_face_samples: int = 120,
) -> tuple[list[dict[str, Any]], tuple[FaceObservation, ...]]:
    try:
        import cv2
    except ImportError as exc:
        raise RuntimeError("OpenCV is required for local frame sampling and face tracking.") from exc

    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise RuntimeError(f"OpenCV could not open video: {video_path}")
    cascade = cv2.CascadeClassifier(
        str(Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml")
    )
    if cascade.empty():
        capture.release()
        raise RuntimeError("OpenCV's frontal-face detector could not be loaded.")

    sample_set = {round(value, 2) for value in frame_timestamps}
    face_step = max(0.5, duration / max(1, max_face_samples))
    scan_times = [round(value, 2) for value in _frange(0.15, max(0.15, duration - 0.1), face_step)]
    timestamps = sorted(sample_set.union(scan_times))
    images: list[dict[str, Any]] = []
    faces: list[FaceObservation] = []
    try:
        for timestamp in timestamps:
            capture.set(cv2.CAP_PROP_POS_MSEC, timestamp * 1000)
            ok, frame = capture.read()
            if not ok or frame is None:
                continue
            height, width = frame.shape[:2]
            if width > 640:
                target_height = max(1, round(height * 640 / width))
                frame = cv2.resize(frame, (640, target_height), interpolation=cv2.INTER_AREA)
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            rectangles = cascade.detectMultiScale(
                gray, scaleFactor=1.1, minNeighbors=5,
                minSize=(max(24, int(frame.shape[1] * 0.035)), max(24, int(frame.shape[0] * 0.035))),
            )
            if len(rectangles):
                frame_height, frame_width = frame.shape[:2]
                primary_face = _select_primary_face_rectangle(rectangles, frame_width)
                if primary_face is not None:
                    left, top, face_width, face_height = primary_face
                    faces.append(FaceObservation(
                        timestamp=float(timestamp),
                        x=max(0.0, min(1.0, (float(left) + face_width / 2.0) / frame_width)),
                        y=max(0.0, min(1.0, (float(top) + face_height / 2.0) / frame_height)),
                        width=max(0.0, min(1.0, float(face_width) / frame_width)),
                        height=max(0.0, min(1.0, float(face_height) / frame_height)),
                    ))
            if round(timestamp, 2) in sample_set:
                ok, encoded = cv2.imencode(
                    ".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 72]
                )
                if ok:
                    images.append({
                        "timestamp": float(timestamp),
                        "image": base64.b64encode(encoded.tobytes()).decode("ascii"),
                    })
    finally:
        capture.release()
    return images, tuple(faces)


def _frange(start: float, stop: float, step: float):
    value = start
    while value <= stop:
        yield value
        value += step


def _describe_frame_batch(
    images: Sequence[dict[str, Any]],
    *,
    model: str,
    ollama_url: str,
    timeout_seconds: int,
) -> tuple[FrameInsight, ...]:
    timestamps = [float(item["timestamp"]) for item in images]
    mapping = "\n".join(
        f"Image {index}: timestamp {timestamp:.2f} seconds"
        for index, timestamp in enumerate(timestamps)
    )
    prompt = (
        "You are inspecting sampled frames from a short-form video that may belong to any genre. "
        "Describe only visible evidence. Do not infer identities, speech, events outside the frame, "
        "or details you cannot see. For every image return a concise description, shot_type "
        "(talking_head, interview, screen_recording, object_closeup, broll, wide_scene, other), "
        "content_type (gaming, sports, tutorial, education, business, news, interview, vlog, travel, "
        "music, product, entertainment, documentary, other), visual_format "
        "(gameplay, sports_action, screen_recording, demonstration, montage, scenic, product_shot, "
        "stage_performance, talking_head, interview, animation, mixed, unknown), visible_subjects, "
        "composition (left, centre, right, wide, close, or mixed), and one useful visual-interest note. "
        "Classify only what the image supports; use other/unknown when uncertain. Return JSON only with this shape: "
        '{"frames":[{"description":"...","shot_type":"talking_head","content_type":"interview",'
        '"visual_format":"talking_head","visible_subjects":["person"],'
        '"composition":"centre","visual_interest":"..."}]}. '
        "Keep the frame array in exactly the supplied image order.\n" + mapping
    )
    body = {
        "model": model,
        "stream": False,
        "format": "json",
        # Keep the vision model warm across small batches; unloading after every
        # batch is disproportionately expensive on CPU-only runners.
        "keep_alive": "5m",
        "options": {"temperature": 0.1, "num_ctx": 4096, "num_predict": 500},
        "messages": [{
            "role": "user",
            "content": prompt,
            "images": [item["image"] for item in images],
        }],
    }
    request = urllib.request.Request(
        ollama_url.rstrip("/") + "/api/chat",
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout_seconds) as response:
            result = json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        detail = exc.read(1200).decode("utf-8", errors="replace")
        raise RuntimeError(f"Ollama vision model failed with HTTP {exc.code}: {detail}") from exc
    except (urllib.error.URLError, TimeoutError) as exc:
        raise RuntimeError(f"Cannot reach Ollama vision model at {ollama_url}: {exc}") from exc
    content = result.get("message", {}).get("content", "")
    return parse_vision_response(content, timestamps)


def describe_frames_with_ollama(
    images: Sequence[dict[str, Any]],
    *,
    model: str,
    ollama_url: str,
    timeout_seconds: int = 180,
    batch_size: int = 2,
    warnings: list[str] | None = None,
) -> tuple[FrameInsight, ...]:
    """Describe small frame batches so a slow CPU VLM cannot discard all samples."""
    if not images:
        return ()
    if batch_size < 1:
        raise ValueError("batch_size must be at least 1.")

    insights: list[FrameInsight] = []
    failures: list[str] = []
    for offset in range(0, len(images), batch_size):
        batch = images[offset:offset + batch_size]
        batch_number = offset // batch_size + 1
        try:
            batch_insights = _describe_frame_batch(
                batch,
                model=model,
                ollama_url=ollama_url,
                timeout_seconds=timeout_seconds,
            )
            insights.extend(
                replace(frame, index=offset + index)
                for index, frame in enumerate(batch_insights)
            )
        except Exception as exc:
            message = (
                f"Vision batch {batch_number} (frames {offset + 1}-{offset + len(batch)}) "
                f"failed: {str(exc)[:500]}"
            )
            failures.append(message)
            if warnings is not None:
                warnings.append(message)

    # The analysis pipeline supplies a warning collector and can keep partial
    # descriptions. Direct callers retain fail-fast behavior if any batch fails.
    if warnings is None and failures:
        raise RuntimeError("; ".join(failures))
    return tuple(insights)



def detect_primary_content_band(
    video_path: Path,
    duration: float,
    *,
    sample_count: int = 7,
    analysis_width: int = 360,
) -> tuple[int, int] | None:
    """Detect a genuine landscape panel inside a blurred portrait canvas.

    The detector is deliberately conservative: it runs only on portrait
    sources and accepts only a detected panel with a plausible landscape
    aspect ratio. Local changes in texture inside a normal portrait shot are
    not sufficient evidence of an inset panel.
    """
    if duration <= 0 or sample_count < 3:
        return None
    try:
        import cv2
        import numpy as np
    except ImportError as exc:
        raise RuntimeError("OpenCV and NumPy are required for content-band detection.") from exc

    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise RuntimeError(f"OpenCV could not open video: {video_path}")

    source_frame_width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    source_frame_height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    source_ratio = source_frame_width / max(1, source_frame_height)
    if source_frame_width <= 0 or source_frame_height <= 0 or source_ratio >= 0.80:
        capture.release()
        return None

    profiles = []
    try:
        for timestamp in np.linspace(duration * 0.10, duration * 0.90, sample_count):
            capture.set(cv2.CAP_PROP_POS_MSEC, float(timestamp) * 1000)
            ok, frame = capture.read()
            if not ok or frame is None:
                continue
            original_height, original_width = frame.shape[:2]
            source_frame_width = original_width
            source_frame_height = original_height
            if original_height <= 0 or original_width <= 0:
                continue
            target_height = max(1, round(original_height * analysis_width / original_width))
            small = cv2.resize(
                frame, (analysis_width, target_height), interpolation=cv2.INTER_AREA
            )
            gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
            energy = np.abs(cv2.Laplacian(gray, cv2.CV_32F, ksize=3))
            # Ignore the sides where watermarks and portrait-layout decoration
            # can create false horizontal edges.
            left = int(analysis_width * 0.06)
            right = max(left + 1, int(analysis_width * 0.94))
            profiles.append(energy[:, left:right].mean(axis=1))
    finally:
        capture.release()

    if len(profiles) < 3:
        return None
    row_profile = np.median(np.stack(profiles, axis=0), axis=0)
    height = int(row_profile.shape[0])
    if height < 100:
        return None
    smooth = np.convolve(row_profile, np.ones(9, dtype=np.float32) / 9.0, mode="same")
    upper = smooth[int(height * 0.06):int(height * 0.16)]
    lower = smooth[int(height * 0.82):int(height * 0.94)]
    if not len(upper) or not len(lower):
        return None
    baseline = float(np.median(np.concatenate([upper, lower])))
    search_start = int(height * 0.16)
    search_end = int(height * 0.78)
    search = smooth[search_start:search_end]
    if not len(search):
        return None
    peak = float(np.percentile(search, 95))
    if peak < max(8.0, baseline * 2.2):
        return None
    threshold = baseline + max(4.0, (peak - baseline) * 0.15)
    active = smooth >= threshold

    # Bridge tiny holes caused by faces, subtitles or compression blocks.
    for index in range(2, height - 2):
        if active[index - 1] and active[index + 1]:
            active[index] = True
    search_active = active[search_start:search_end]
    spans: list[tuple[int, int]] = []
    start = None
    for offset, is_active in enumerate(search_active):
        y = search_start + offset
        if is_active and start is None:
            start = y
        elif not is_active and start is not None:
            spans.append((start, y))
            start = None
    if start is not None:
        spans.append((start, search_end))
    candidates = [
        (top, bottom)
        for top, bottom in spans
        if height * 0.12 <= bottom - top <= height * 0.50
    ]
    if not candidates:
        return None

    top, bottom = max(
        candidates,
        key=lambda span: float(np.mean(smooth[span[0]:span[1]])) * (span[1] - span[0]),
    )
    band_energy = float(np.median(smooth[top:bottom]))
    if band_energy < max(7.0, baseline * 2.0):
        return None
    padding = max(2, round((bottom - top) * 0.06))
    top = max(0, top + padding)
    bottom = min(height, bottom - padding)
    if bottom - top < height * 0.10:
        return None

    # Convert the analysis coordinates back to source-video pixels.
    scale = source_frame_height / float(height)
    source_top = max(0, round(top * scale))
    source_band_height = max(2, round((bottom - top) * scale))

    # A full-width landscape panel in a portrait canvas normally has an
    # aspect ratio close to 16:9. The earlier detector accepted narrow
    # texture-rich strips (including ordinary speaker detail), then enlarged
    # them into a severe close-up. Reject those ambiguous shapes.
    panel_aspect_ratio = source_frame_width / float(source_band_height)
    if not 1.20 <= panel_aspect_ratio <= 2.20:
        return None

    return source_top, source_band_height


def _face_safe_crop_bounds(
    observation: FaceObservation,
    frame_width: int,
    crop_width: int,
    *,
    padding_fraction: float = 0.25,
    minimum_padding: int = 12,
) -> tuple[int, int] | None:
    """Return the allowed crop-left interval that fully contains the face box."""
    if frame_width <= 0 or crop_width <= 0 or observation.width <= 0:
        return None
    max_left = max(0, frame_width - crop_width)
    centre = float(observation.x) * frame_width
    half_width = float(observation.width) * frame_width / 2
    padding = max(float(minimum_padding), half_width * padding_fraction)
    face_left = centre - half_width - padding
    face_right = centre + half_width + padding
    # Do not silently discard the required safety margin at the source edge.
    if face_left < 0.0 or face_right > float(frame_width):
        return None
    if face_right - face_left > crop_width:
        return None

    lower = max(0, math.ceil(face_right - crop_width))
    upper = min(max_left, math.floor(face_left))
    if lower > upper:
        return None
    return lower, upper


def _face_fits_vertical_crop(
    observation: FaceObservation,
    frame_height: int,
    crop_top: int,
    crop_height: int,
    *,
    padding_fraction: float = 0.35,
    minimum_padding: int = 16,
) -> bool:
    """Return True only when the complete face box plus headroom fits vertically."""
    if (
        frame_height <= 0
        or crop_height <= 0
        or observation.height <= 0
        or not 0.0 <= observation.y <= 1.0
    ):
        return False

    centre = float(observation.y) * frame_height
    half_height = float(observation.height) * frame_height / 2
    padding = max(float(minimum_padding), half_height * padding_fraction)
    face_top = centre - half_height - padding
    face_bottom = centre + half_height + padding
    crop_bottom = crop_top + crop_height

    # Keep the margin inside both the source frame and the actual crop.
    return (
        face_top >= 0.0
        and face_bottom <= float(frame_height)
        and face_top >= float(crop_top)
        and face_bottom <= float(crop_bottom)
    )


def _face_safe_crop_y_bounds(
    observation: FaceObservation,
    frame_height: int,
    crop_height: int,
    *,
    padding_fraction: float = 0.35,
    minimum_padding: int = 16,
) -> tuple[int, int] | None:
    """Return the allowed crop-top interval that contains a face plus headroom."""
    if (
        frame_height <= 0
        or crop_height <= 0
        or observation.height <= 0
        or not 0.0 <= observation.y <= 1.0
    ):
        return None

    max_top = max(0, frame_height - crop_height)
    centre = float(observation.y) * frame_height
    half_height = float(observation.height) * frame_height / 2.0
    padding = max(float(minimum_padding), half_height * padding_fraction)
    face_top = centre - half_height - padding
    face_bottom = centre + half_height + padding

    if (
        face_top < 0.0
        or face_bottom > float(frame_height)
        or face_bottom - face_top > crop_height
    ):
        return None

    lower = max(0, math.ceil(face_bottom - crop_height))
    upper = min(max_top, math.floor(face_top))
    if lower > upper:
        return None
    return lower, upper


def build_face_crop_y_expression(
    observations: Sequence[FaceObservation],
    frame_height: int,
    crop_height: int,
    *,
    preferred_top: int = 0,
) -> str | None:
    """Build a safe vertical crop expression and shift only when a head would clip.

    The preferred first position is normally the top of the detected sharp
    speaker panel. If a face needs a little extra headroom above or below that
    panel, the fixed-height 9:16 crop can move into the surrounding canvas while
    retaining the complete face. It never shrinks the face box or guesses a
    crop when the required margin cannot fit inside the source.
    """
    if frame_height <= 0 or crop_height <= 0 or crop_height > frame_height or not observations:
        return None

    ordered = sorted(observations, key=lambda item: item.timestamp)
    first_bounds = _face_safe_crop_y_bounds(ordered[0], frame_height, crop_height)
    if first_bounds is None:
        return None

    lower, upper = first_bounds
    current = max(lower, min(upper, int(preferred_top)))
    states: list[tuple[float, int]] = [(float(ordered[0].timestamp), current)]

    for index in range(1, len(ordered)):
        bounds = _face_safe_crop_y_bounds(ordered[index], frame_height, crop_height)
        if bounds is None:
            return None
        lower, upper = bounds
        if lower <= current <= upper:
            continue

        desired = int(round(
            float(ordered[index].y) * frame_height - crop_height / 2.0
        ))
        target = max(lower, min(upper, desired))
        switch_at = (
            float(ordered[index - 1].timestamp) + float(ordered[index].timestamp)
        ) / 2.0
        states.append((switch_at, target))
        current = target

    expression = str(states[-1][1])
    for state_index in range(len(states) - 1, 0, -1):
        switch_at = states[state_index][0]
        previous_position = states[state_index - 1][1]
        expression = (
            f"if(lt(t\\,{switch_at:.3f})\\,{previous_position}\\,{expression})"
        )
    return expression


def _face_safe_crop_left(
    observation: FaceObservation,
    frame_width: int,
    crop_width: int,
    *,
    padding_fraction: float = 0.25,
    minimum_padding: int = 12,
) -> int | None:
    """Return a centred crop-left coordinate that contains the complete face box."""
    bounds = _face_safe_crop_bounds(
        observation, frame_width, crop_width,
        padding_fraction=padding_fraction,
        minimum_padding=minimum_padding,
    )
    if bounds is None:
        return None
    lower, upper = bounds
    desired = int(round(float(observation.x) * frame_width - crop_width / 2))
    return max(lower, min(upper, desired))


def build_face_crop_x_expression(
    observations: Sequence[FaceObservation],
    frame_width: int,
    crop_width: int,
) -> str | None:
    """Build a crop expression that keeps every sampled face box fully visible.

    The crop remains fixed while its current position still contains the face.
    It moves only when the next sampled face box would otherwise be clipped.
    If any observed face box cannot fit, the caller must preserve/contain the
    complete source instead of guessing a crop.
    """
    max_left = max(0, frame_width - crop_width)
    if max_left == 0 or not observations:
        return None

    ordered = sorted(
        (item for item in observations if 0.0 <= item.x <= 1.0 and item.width > 0.0),
        key=lambda item: item.timestamp,
    )
    if not ordered:
        return None

    first_position = _face_safe_crop_left(ordered[0], frame_width, crop_width)
    if first_position is None:
        return None
    states: list[tuple[float, int]] = [(float(ordered[0].timestamp), first_position)]
    current = first_position

    for index in range(1, len(ordered)):
        bounds = _face_safe_crop_bounds(ordered[index], frame_width, crop_width)
        if bounds is None:
            return None
        lower, upper = bounds
        if lower <= current <= upper:
            continue

        # Move only when the current crop would cut the next observed face.
        desired = int(round(float(ordered[index].x) * frame_width - crop_width / 2))
        target = max(lower, min(upper, desired))
        switch_at = (
            float(ordered[index - 1].timestamp) + float(ordered[index].timestamp)
        ) / 2
        states.append((switch_at, target))
        current = target

    expression = str(states[-1][1])
    for state_index in range(len(states) - 1, 0, -1):
        switch_at = states[state_index][0]
        previous_position = states[state_index - 1][1]
        expression = (
            f"if(lt(t\\,{switch_at:.3f})\\,{previous_position}\\,{expression})"
        )
    return expression

def face_focus_at(
    observations: Sequence[FaceObservation],
    timestamp: float,
    *,
    window_seconds: float = 3.0,
) -> tuple[float, float]:
    """Return a smoothed normalised face centre near a planned emphasis moment."""
    nearby = [
        item for item in observations
        if abs(item.timestamp - timestamp) <= window_seconds
    ]
    if not nearby:
        return 0.5, 0.5
    # Prefer detections near the cue midpoint; median resists a stray false box.
    nearby.sort(key=lambda item: abs(item.timestamp - timestamp))
    nearby = nearby[:7]
    return (
        max(0.0, min(1.0, float(median(item.x for item in nearby)))),
        max(0.0, min(1.0, float(median(item.y for item in nearby)))),
    )


def apply_face_focus(punch_ins: Sequence[Any], observations: Sequence[FaceObservation]) -> tuple[Any, ...]:
    """Attach tracked face positions to zoom cues without changing their timing."""
    focused = []
    for cue in punch_ins:
        x, y = face_focus_at(observations, (float(cue.start) + float(cue.end)) / 2)
        focused.append(replace(cue, focus_x=x, focus_y=y))
    return tuple(focused)


def analyze_video(
    video_path: Path,
    duration: float,
    *,
    model: str = "qwen3-vl:2b",
    ollama_url: str = "http://127.0.0.1:11434",
    max_frames: int = 6,
    timeout_seconds: int = 180,
) -> VisualAnalysis:
    """Inspect scenes, sampled frames and face positions using local tools."""
    warnings: list[str] = []
    try:
        scene_changes = detect_scene_changes(video_path, duration)
    except Exception as exc:
        scene_changes = ()
        warnings.append(str(exc)[:500])
    frame_timestamps = choose_frame_timestamps(duration, scene_changes, max_frames=max_frames)
    try:
        images, faces = _extract_samples_and_faces(video_path, duration, frame_timestamps)
    except Exception as exc:
        # Preserve the transcript-based edit if optional local visual sampling fails.
        images, faces = [], ()
        warnings.append(str(exc)[:500])
    vision_warnings: list[str] = []
    try:
        frames = describe_frames_with_ollama(
            images,
            model=model,
            ollama_url=ollama_url,
            timeout_seconds=timeout_seconds,
            batch_size=2,
            warnings=vision_warnings,
        )
        if frames:
            vision_status = "completed" if len(frames) == len(images) else "partial"
        elif images and vision_warnings:
            vision_status = "unavailable"
        else:
            vision_status = "no_frames"
        warnings.extend(vision_warnings)
    except Exception as exc:
        frames = ()
        vision_status = "unavailable"
        warnings.append(str(exc)[:500])
    return VisualAnalysis(
        scene_changes=scene_changes,
        frames=frames,
        faces=faces,
        vision_model=model,
        vision_status=vision_status,
        warnings=tuple(warnings),
    )
