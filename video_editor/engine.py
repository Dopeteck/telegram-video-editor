"""R2 ingestion, local AI planning, editorial rendering, and FFmpeg output."""

from __future__ import annotations

import json
import math
import os
import re
import subprocess
import tempfile
import textwrap
import urllib.error
import urllib.request
from dataclasses import asdict, dataclass, replace
from pathlib import Path, PurePosixPath
from typing import Any

from .editorial import (
    CalloutCue,
    PunchInCue,
    _find_timed_phrase,
    detect_burned_in_captions,
    validate_editorial_cues,
)
from .visual import (
    analyze_video,
    build_face_crop_x_expression,
    build_face_crop_y_expression,
    detect_primary_content_band,
)
from .director import EditorialProfile, GraphicCue, validate_editorial_direction

SUPPORTED_VIDEO_SUFFIXES = {".mp4", ".mov", ".mkv", ".webm"}
SYSTEM_PROMPT = """You are a senior cross-genre short-form video editor, not a caption generator.
Create a restrained but noticeable editorial plan for the supplied finished clip.
Make useful decisions even when the B-roll catalogue is empty.
Use the transcript timestamps and inspected video frames to choose the strongest moments; never invent facts. Treat visual descriptions as observations, not assumptions.
Return JSON only:
{
  "title": "short editorial title",
  "editorial_profile": {
    "content_type": "gaming|sports|tutorial|education|business|news|interview|vlog|travel|music|product|entertainment|documentary|other",
    "visual_mode": "impact|instructional|editorial|cinematic|minimal",
    "energy": "low|medium|high",
    "rationale": "brief reason for this creative direction",
    "visual_treatment": "standard|podcast_monochrome"
  },
  "graphic_cues": [
    {"start": 12.0, "end": 15.0, "kind": "impact|stat|quote|step", "headline": "exact spoken phrase", "detail": "optional exact spoken phrase", "reason": "what this graphic helps viewers understand"}
  ],
  "broll_cues": [
    {"start": 12.0, "end": 17.0, "asset_id": "exact-catalogue-id", "evidence": "exact spoken words at this time", "reason": "why this shot supports those words"}
  ],
  "punch_ins": [
    {"start": 21.0, "end": 25.0, "zoom": 1.10, "reason": "specific moment of emphasis"}
  ],
  "callouts": [
    {"start": 32.0, "end": 35.0, "text": "exact words from transcript", "reason": "why this phrase deserves visual emphasis"}
  ]
}
Rules:
- B-roll: use only supplied catalogue IDs; never invent an asset. At most 2 cues, 2–8 seconds each, non-overlapping. Each cue MUST include an exact, contiguous transcript quote in "evidence". The quote must be spoken during that cue. Only select an asset when at least two distinctive words/concepts in the evidence also appear in its description or tags (or one highly distinctive 8+ character term). If the available footage does not clearly match, return no B-roll cue. Never use a merely mood-adjacent or generic shot.
- Framing: keep the source camera framing fixed. NEVER propose punch-ins, zooms, face-tracking crops, or simulated camera movement. Natural cuts already present in the source are sufficient.
- Editorial profile: classify the actual clip using BOTH the transcript and inspected frames. Choose one supported content_type, one visual_mode, an energy level, and a visual_treatment. Use podcast_monochrome ONLY for real podcast/interview footage with visible speakers. Preserve an already-portrait source unless a clearly bounded, plausible landscape panel is detected inside blurred padding. A candidate panel must have a landscape aspect ratio of approximately 1.2–2.2; local changes in texture or contrast are not enough to classify a panel. For landscape input, create a vertical crop only when reliable face detections support it. Reposition a fixed-size crop only when the current crop would clip a detected face. Every detected face must fit inside the crop with horizontal and vertical headroom. If face detection is missing, the face box is too large, or the face/head margin would cross any crop edge, preserve the original portrait canvas or contain the complete landscape source on a blurred 9:16 background. Never guess a centre crop. Do not add animated zooms or arbitrary movement. Use grayscale with restrained contrast, compact uppercase phrase captions only when needed, and minimal overlays. Do not propose B-roll, callouts, cards, or decorative graphics for this treatment.
- Graphic cues: choose at most 3 moments that genuinely benefit from a designed motion-graphic treatment. Each is 1.6–4.5 seconds, non-overlapping, and has a kind of impact, stat, quote, or step. The headline MUST be an exact contiguous phrase spoken during that exact time window. Optional detail must also be an exact spoken phrase at that time. A stat headline must contain a number or symbol that was actually spoken. Never invent statistics, labels presented as facts, or explanations. Use no graphic when the footage already communicates clearly.
- Callouts: legacy simple emphasis only; choose at most 2, exact transcript phrases, 1.5–5 seconds. Do not duplicate a graphic cue or place one over a graphic cue.
- Graphic cards are not subtitles. Keep the important subject visible and avoid covering source captions.
- Do not propose subtitles. Existing burned-in subtitles are preserved; new captions are added only after a separate detection check.
- If an edit does not improve clarity or emphasis, leave its cue list empty.
- Keep all cue times inside the clip and do not overlap cues of the same type."""


@dataclass(frozen=True)
class TranscriptWord:
    start: float
    end: float
    text: str


@dataclass(frozen=True)
class TranscriptSegment:
    start: float
    end: float
    text: str
    words: tuple[TranscriptWord, ...] = ()


@dataclass(frozen=True)
class BrollAsset:
    asset_id: str
    key: str
    description: str
    tags: tuple[str, ...]
    source_url: str
    license: str
    rights_verified: bool


@dataclass(frozen=True)
class BrollCue:
    start: float
    end: float
    asset_id: str
    reason: str
    evidence: str = ""


@dataclass(frozen=True)
class EditPlan:
    title: str
    broll_cues: tuple[BrollCue, ...]
    punch_ins: tuple[PunchInCue, ...] = ()
    callouts: tuple[CalloutCue, ...] = ()
    rejected_cues: tuple[str, ...] = ()
    editorial_profile: EditorialProfile = EditorialProfile()
    graphic_cues: tuple[GraphicCue, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "title": self.title,
            "editorial_profile": self.editorial_profile.to_dict(),
            "broll_cues": [asdict(cue) for cue in self.broll_cues],
            "punch_ins": [asdict(cue) for cue in self.punch_ins],
            "callouts": [asdict(cue) for cue in self.callouts],
            "graphic_cues": [cue.to_dict() for cue in self.graphic_cues],
            "rejected_cues": list(self.rejected_cues),
        }


def parse_catalog(payload: dict[str, Any]) -> list[BrollAsset]:
    rows = payload.get("assets", []) if isinstance(payload, dict) else None
    if not isinstance(rows, list):
        raise ValueError("B-roll catalogue must contain an 'assets' list.")
    assets: list[BrollAsset] = []
    seen: set[str] = set()
    for row in rows:
        if not isinstance(row, dict) or row.get("rights_verified") is not True:
            continue
        asset_id = str(row.get("id") or "").strip()
        key = str(row.get("key") or "").strip()
        description = str(row.get("description") or "").strip()
        source_url = str(row.get("source_url") or "").strip()
        licence = str(row.get("license") or "").strip()
        parts = key.split("/")
        suffix = "." + key.rsplit(".", 1)[-1].lower() if "." in key else ""
        if (
            not asset_id or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}", asset_id)
            or asset_id in seen
            or not key.startswith("broll/") or key.startswith("/")
            or ".." in parts or suffix not in SUPPORTED_VIDEO_SUFFIXES
            or not description or not source_url.startswith(("https://", "http://"))
            or not licence
        ):
            continue
        raw_tags = row.get("tags", [])
        tags = tuple(str(tag).strip().lower() for tag in raw_tags if str(tag).strip()) if isinstance(raw_tags, list) else ()
        assets.append(BrollAsset(asset_id, key, description, tags, source_url, licence, True))
        seen.add(asset_id)
    return assets


_BROLL_STOPWORDS = {
    "about", "after", "again", "also", "another", "because", "been", "being",
    "could", "does", "doing", "from", "have", "having", "into", "just",
    "made", "make", "many", "more", "most", "much", "only", "other", "over",
    "same", "some", "such", "than", "that", "their", "them", "then", "there",
    "these", "they", "this", "those", "through", "very", "were", "what", "when",
    "where", "which", "while", "with", "would", "your", "the", "and", "for", "are",
    "was", "were", "has", "had", "its", "not", "you", "he", "she", "we", "our", "they", "it", "can", "people", "person",
    "video", "footage", "image", "images", "clip", "shot", "scene", "visual",
    "visuals", "generic", "background",
}

_BROLL_SYNONYM_GROUPS = (
    {"phone", "phones", "smartphone", "smartphones", "mobile", "cellphone"},
    {"car", "cars", "vehicle", "vehicles", "automobile", "automobiles", "traffic", "driving", "road", "roads"},
    {"computer", "computers", "laptop", "laptops", "desktop", "desktops", "pc"},
    {"internet", "online", "web", "website", "websites"},
    {"money", "cash", "finance", "financial", "dollar", "dollars", "payment", "payments", "banking"},
    {"court", "judge", "law", "lawsuit", "legal", "litigation", "trial"},
    {"football", "soccer", "fifa", "goal", "goals"},
)

_BROLL_CANONICAL = {
    term: f"concept_{index}"
    for index, group in enumerate(_BROLL_SYNONYM_GROUPS)
    for term in group
}


def _broll_concepts(value: str) -> set[str]:
    tokens = {
        token for token in re.findall(r"[a-z0-9]+", value.casefold())
        if len(token) >= 3 and token not in _BROLL_STOPWORDS
    }
    return {_BROLL_CANONICAL.get(token, token) for token in tokens}


def _broll_evidence_matches_asset(evidence: str, asset: BrollAsset) -> bool:
    """Require concrete topic overlap before inserting a licensed visual."""
    spoken = _broll_concepts(evidence)
    metadata = _broll_concepts(" ".join((asset.description, *asset.tags)))
    matches = spoken & metadata
    # Two independent concepts are preferred; a single unusually specific
    # word (e.g. a named platform or organisation) can also be a clear match.
    return len(matches) >= 2 or any(len(term) >= 8 and not term.startswith("concept_") for term in matches)


def validate_edit_plan(
    payload: dict[str, Any],
    duration: float,
    assets: list[BrollAsset],
    *,
    transcript: list[TranscriptSegment] | None = None,
    max_cues: int = 2,
    min_cue_seconds: float = 2.0,
    max_cue_seconds: float = 8.0,
) -> EditPlan:
    if not isinstance(payload, dict):
        raise ValueError("AI edit plan must be a JSON object.")
    title = str(payload.get("title") or "Edited clip").strip()[:100] or "Edited clip"
    rows = payload.get("broll_cues", [])
    if not isinstance(rows, list):
        raise ValueError("AI edit plan 'broll_cues' must be a list.")
    allowed = {asset.asset_id for asset in assets if asset.rights_verified}
    assets_by_id = {asset.asset_id: asset for asset in assets if asset.rights_verified}
    accepted: list[BrollCue] = []
    rejected: list[str] = []
    for index, row in enumerate(rows):
        if len(accepted) >= max_cues:
            rejected.append(f"cue {index + 1}: over the {max_cues}-cue limit")
            continue
        if not isinstance(row, dict):
            rejected.append(f"cue {index + 1}: malformed row")
            continue
        try:
            start, end = float(row["start"]), float(row["end"])
            asset_id = str(row["asset_id"])
        except (KeyError, TypeError, ValueError):
            rejected.append(f"cue {index + 1}: missing or invalid fields")
            continue
        if asset_id not in allowed:
            rejected.append(f"cue {index + 1}: asset is not rights-cleared in the catalogue")
            continue
        if start < 0 or end <= start or end > duration:
            rejected.append(f"cue {index + 1}: timestamps are outside the clip")
            continue
        if not min_cue_seconds <= end - start <= max_cue_seconds:
            rejected.append(f"cue {index + 1}: cutaway length is outside allowed limits")
            continue

        evidence = str(row.get("evidence") or "").strip()
        if transcript is not None:
            if not evidence:
                rejected.append(f"cue {index + 1}: missing exact spoken evidence for B-roll relevance")
                continue
            spoken_window = _find_timed_phrase(evidence, transcript, near=start)
            if spoken_window is None:
                rejected.append(f"cue {index + 1}: evidence is not an exact phrase in the transcript")
                continue
            spoken_start, spoken_end = spoken_window
            if end < spoken_start - 0.75 or start > spoken_end + 0.75:
                rejected.append(f"cue {index + 1}: evidence is not spoken during the proposed B-roll cue")
                continue
            asset = assets_by_id[asset_id]
            if not _broll_evidence_matches_asset(evidence, asset):
                rejected.append(
                    f"cue {index + 1}: transcript evidence does not match the asset description or tags"
                )
                continue
        accepted.append(BrollCue(
            start,
            end,
            asset_id,
            str(row.get("reason") or "Contextual cutaway")[:180],
            evidence,
        ))
    accepted.sort(key=lambda cue: cue.start)
    non_overlapping: list[BrollCue] = []
    for cue in accepted:
        if non_overlapping and cue.start < non_overlapping[-1].end:
            rejected.append(f"{cue.asset_id}: overlapping cue rejected")
        else:
            non_overlapping.append(cue)

    transcript_text = " ".join(segment.text for segment in (transcript or []))
    punch_ins, callouts, editorial_rejections = validate_editorial_cues(
        payload, duration, transcript_text, transcript_segments=transcript,
        max_callouts=2,
    )
    rejected.extend(editorial_rejections)
    editorial_profile, graphic_cues, direction_rejections = validate_editorial_direction(
        payload.get("editorial_profile"),
        payload.get("graphic_cues", []),
        duration,
        transcript or [],
    )
    rejected.extend(direction_rejections)
    if graphic_cues:
        filtered_callouts = []
        for cue in callouts:
            if any(cue.start < graphic.end and cue.end > graphic.start for graphic in graphic_cues):
                rejected.append(f"callout at {cue.start:.2f}s: overlaps an adaptive graphic")
            else:
                filtered_callouts.append(cue)
        callouts = tuple(filtered_callouts)
    return EditPlan(
        title, tuple(non_overlapping), punch_ins, callouts, tuple(rejected),
        editorial_profile, graphic_cues,
    )


def load_broll_catalog(client, bucket: str, catalog_key: str) -> list[BrollAsset]:
    """Load the user's cleared B-roll catalogue; a missing key means no B-roll yet."""
    try:
        response = client.get_object(Bucket=bucket, Key=catalog_key)
    except Exception as exc:
        error = getattr(exc, "response", {}) or {}
        code = str(((error.get("Error") or {}).get("Code")) or "")
        if code in {"NoSuchKey", "404", "NotFound"}:
            return []
        raise RuntimeError(f"Could not read B-roll catalogue '{catalog_key}': {exc}") from exc

    try:
        payload = json.loads(response["Body"].read().decode("utf-8"))
    except (KeyError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise RuntimeError(f"B-roll catalogue '{catalog_key}' is not valid UTF-8 JSON.") from exc
    return parse_catalog(payload)


def transcribe_video(video_path: Path, model_size: str = "small") -> tuple[list[TranscriptSegment], str | None]:
    try:
        from faster_whisper import WhisperModel
    except ImportError as exc:
        raise RuntimeError("faster-whisper is not installed; install requirements.txt.") from exc
    model = WhisperModel(model_size, device="cpu", compute_type="int8")
    segments, info = model.transcribe(
        str(video_path), vad_filter=True, beam_size=3, word_timestamps=True
    )
    transcript: list[TranscriptSegment] = []
    for segment in segments:
        text = str(segment.text or "").strip()
        if not text:
            continue
        segment_start = max(0.0, float(segment.start))
        segment_end = max(segment_start, float(segment.end))
        words: list[TranscriptWord] = []
        for word in (getattr(segment, "words", None) or []):
            word_text = str(getattr(word, "word", "") or "").strip()
            word_start = getattr(word, "start", None)
            word_end = getattr(word, "end", None)
            if not word_text or word_start is None or word_end is None:
                continue
            start = max(segment_start, float(word_start))
            end = min(segment_end, max(start, float(word_end)))
            if end > start:
                words.append(TranscriptWord(start, end, word_text))
        transcript.append(TranscriptSegment(segment_start, segment_end, text, tuple(words)))
    # A clip without dialogue is still valid editing input: gameplay, sports,
    # music, scenic footage and silent tutorials can be directed visually.
    return transcript, getattr(info, "language", None)


def _timestamp(seconds: float) -> str:
    minutes, remainder = divmod(max(0.0, seconds), 60.0)
    return f"{int(minutes):02d}:{remainder:05.2f}"


@dataclass(frozen=True)
class SocialCutPlan:
    start: float
    end: float
    hook_quote: str
    focus: str
    reason: str
    content_type: str = "interview"
    campaign_relevance_score: int | None = None
    campaign_evidence_quotes: tuple[str, ...] = ()
    campaign_relevance_rationale: str = ""
    story_arc_score: int | None = None
    story_arc_evidence_quotes: tuple[str, ...] = ()
    story_arc_rationale: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


SOCIAL_CUT_CONTENT_TYPES = {
    "gaming", "sports", "tutorial", "education", "business", "news",
    "interview", "vlog", "travel", "music", "product", "entertainment",
    "documentary", "other",
}
SOCIAL_FILLER_WORDS = {"um", "uh", "erm", "er", "hmm"}


def validate_campaign_brief(value: str) -> str:
    """Validate free-form campaign intent supplied for one social edit."""
    brief = str(value or "").strip()
    if len(brief) < 30:
        raise ValueError(
            "A campaign brief is required for a social campaign cut. Describe the campaign "
            "goal, intended audience, key message, and what would be off-topic."
        )
    if len(brief) > 6000:
        raise ValueError("Campaign brief must be 6,000 characters or fewer.")
    return brief


def _normalise_spoken_word(value: str) -> str:
    return re.sub(r"[^a-z']+", "", str(value or "").casefold().replace("’", "'"))


def _is_filler_word(value: str) -> bool:
    return _normalise_spoken_word(value) in SOCIAL_FILLER_WORDS


# A narrowly scoped, high-confidence correction for a common Whisper homophone
# in social-psychology/ad-tech clips. The exact surrounding phrase is required;
# unrelated uses of "click" and "like" are left unchanged.
_SOCIAL_ASR_PHRASE_CORRECTIONS = {
    ("click", "like", "headlines"): ("clickbait", "headlines"),
    ("click", "like", "headline"): ("clickbait", "headline"),
}


def _normalise_asr_token(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", str(value or "").casefold())


def correct_social_shortform_asr_phrases(
    transcript: list[TranscriptSegment],
) -> list[TranscriptSegment]:
    """Correct only exact, high-confidence ASR phrase confusions before captions render."""
    corrected_segments: list[TranscriptSegment] = []
    for segment in transcript:
        source_words = list(segment.words or ())
        output_words: list[TranscriptWord] = []
        changed = False
        index = 0
        while index < len(source_words):
            matched = None
            for source_phrase, target_phrase in _SOCIAL_ASR_PHRASE_CORRECTIONS.items():
                count = len(source_phrase)
                candidate = tuple(
                    _normalise_asr_token(word.text)
                    for word in source_words[index:index + count]
                )
                if candidate != source_phrase or index + count > len(source_words):
                    continue
                phrase_words = source_words[index:index + count]
                gaps = [
                    phrase_words[offset + 1].start - phrase_words[offset].end
                    for offset in range(count - 1)
                ]
                if any(gap > 0.35 or gap < -0.05 for gap in gaps):
                    continue
                matched = (phrase_words, target_phrase)
                break

            if matched is None:
                output_words.append(source_words[index])
                index += 1
                continue

            phrase_words, target_phrase = matched
            first_word, last_source_word = phrase_words[0], phrase_words[-1]
            corrected_text = target_phrase[0]
            if first_word.text[:1].isupper():
                corrected_text = corrected_text.capitalize()
            output_words.append(TranscriptWord(
                start=first_word.start,
                end=phrase_words[1].end,
                text=corrected_text,
            ))
            output_words.append(TranscriptWord(
                start=last_source_word.start,
                end=last_source_word.end,
                text=target_phrase[1] + (
                    last_source_word.text[len(last_source_word.text.rstrip(".,!?;:")):]
                    if last_source_word.text.rstrip(".,!?;:") != last_source_word.text
                    else ""
                ),
            ))
            index += len(phrase_words)
            changed = True

        if changed:
            corrected_segments.append(replace(
                segment,
                text=" ".join(word.text for word in output_words),
                words=tuple(output_words),
            ))
        else:
            corrected_segments.append(segment)
    return corrected_segments


_SENTENCE_START_WEAK_OPENERS = {
    "and", "but", "or", "so", "because", "although", "though", "if", "when",
    "while", "which", "that", "as", "on", "in", "at", "by", "for", "to",
    "of", "with", "from", "after", "before", "until", "unless",
}
_SENTENCE_ABBREVIATIONS = {
    "dr.", "mr.", "mrs.", "ms.", "prof.", "etc.", "e.g.", "i.e.", "u.s.",
}
_UNFINISHED_SENTENCE_TAILS = {
    "and", "but", "or", "so", "because", "then", "there's", "there", "which",
    "that", "to", "of", "for", "with", "on", "in", "at", "by", "from", "if",
    "when", "while", "although", "unless", "i", "we", "you", "they", "he",
    "she", "it", "a", "an", "the", "my", "your", "our", "their",
}
_SPLIT_DOMAIN_SUFFIXES = {
    "com", "net", "org", "io", "co", "ai", "app", "dev", "gov", "edu",
    "uk", "ng", "us", "info", "biz", "me",
}


def _word_ends_sentence(value: str) -> bool:
    token = str(value or "").strip()
    if not token or token.casefold() in _SENTENCE_ABBREVIATIONS:
        return False
    stripped = token
    while stripped.endswith(('"', "'", "’", "”", ")", "}", "]")):
        stripped = stripped[:-1]
    return stripped.endswith((".", "!", "?", "…"))


def _looks_like_sentence_opening(value: str) -> bool:
    token = str(value or "").strip()
    match = re.search(r"[A-Za-z]", token)
    if not match:
        return False
    first_letter = match.group(0)
    # Capitalised discourse markers such as "And then..." can begin a real
    # sentence after a source pause; lower-case continuation words are excluded.
    return first_letter.isupper()


def _is_sentence_opening_candidate(value: str) -> bool:
    """Accept lower-case ASR tokens only when boundary evidence supports a new thought."""
    if _looks_like_sentence_opening(value):
        return True
    token = _normalise_spoken_word(value)
    return bool(token and token not in _SENTENCE_START_WEAK_OPENERS)


def _transcript_sentence_end_indexes(segment: TranscriptSegment) -> set[int]:
    """Map sentence punctuation in Whisper segment text onto timed word indices."""
    words = list(segment.words or ())
    if not words:
        return set()

    normalised_words = [_normalise_spoken_word(word.text) for word in words]
    sentence_parts = re.findall(r"[^.!?…]+[.!?…]+|[^.!?…]+$", segment.text or "")
    end_indexes: set[int] = set()
    cursor = 0

    for part in sentence_parts:
        if not re.search(r"[.!?…]", part):
            continue
        text_tokens = [
            _normalise_spoken_word(token)
            for token in re.findall(r"[A-Za-z0-9]+(?:['’][A-Za-z0-9]+)?", part)
        ]
        text_tokens = [token for token in text_tokens if token]
        if not text_tokens:
            continue

        # Do not require the whole sentence to align exactly. Whisper can
        # normalise contractions, omit disfluencies, or join words differently.
        # The sentence-final lexical token is enough to locate the timed end.
        terminal = text_tokens[-1]
        match = next(
            (
                index for index in range(cursor, len(normalised_words))
                if normalised_words[index] == terminal
            ),
            None,
        )
        if match is None:
            # A conservative local fallback handles a final token split into
            # two Whisper words (e.g. a punctuation-attached contraction).
            for index in range(cursor, min(len(normalised_words), cursor + 5)):
                if terminal and (
                    terminal in normalised_words[index]
                    or normalised_words[index] in terminal
                ):
                    match = index
                    break
        if match is not None:
            end_indexes.add(match)
            cursor = match + 1

    end_indexes.update(
        index for index, word in enumerate(words)
        if _word_ends_sentence(word.text)
    )
    if _word_ends_sentence(segment.text):
        end_indexes.add(len(words) - 1)
    return end_indexes


def align_social_cut_to_sentence_boundaries(
    transcript: list[TranscriptSegment],
    proposed_start: float,
    proposed_end: float,
    *,
    max_adjustment_seconds: float = 15.0,
    minimum_seconds: float = 35.0,
    maximum_seconds: float = 60.0,
) -> tuple[float, float]:
    """Choose the nearest complete-sentence span, using punctuation and natural pauses."""
    timed_rows: list[dict[str, Any]] = []
    for segment_index, segment in enumerate(transcript):
        indexed_words = [
            (index, word) for index, word in enumerate(segment.words or ())
            if word.end > word.start
        ]
        indexed_words.sort(key=lambda row: (row[1].start, row[1].end))
        sentence_end_indexes = _transcript_sentence_end_indexes(segment)
        for original_index, word in indexed_words:
            timed_rows.append({
                "word": word,
                "ends_sentence": original_index in sentence_end_indexes,
                "segment_index": segment_index,
                "original_index": original_index,
            })
    timed_rows.sort(key=lambda row: (row["word"].start, row["word"].end))
    if not timed_rows:
        raise ValueError("Sentence-safe social editing requires word-level timestamps.")

    start_candidates: list[TranscriptWord] = []
    end_candidates: list[TranscriptWord] = []
    for index, row in enumerate(timed_rows):
        word = row["word"]
        previous = timed_rows[index - 1] if index else None
        following = timed_rows[index + 1] if index + 1 < len(timed_rows) else None

        if previous is None:
            clean_opening = _looks_like_sentence_opening(word.text)
        else:
            previous_word = previous["word"]
            pause_before = max(0.0, word.start - previous_word.end)
            new_whisper_segment = row["segment_index"] != previous["segment_index"]
            sentence_after_pause = (
                pause_before >= 0.25
                and _looks_like_sentence_opening(word.text)
            )
            previous_text = str(previous_word.text or "").strip()
            next_token = _normalise_spoken_word(word.text)
            is_split_domain_boundary = (
                (previous_text.endswith(".") or previous["ends_sentence"])
                and next_token in _SPLIT_DOMAIN_SUFFIXES
                and pause_before <= 0.45
            )
            sentence_after_boundary = (
                previous["ends_sentence"] and not is_split_domain_boundary
            )
            sentence_after_segment_break = (
                new_whisper_segment
                and (
                    (pause_before >= 0.18 and _looks_like_sentence_opening(word.text))
                    or (pause_before >= 0.35 and _is_sentence_opening_candidate(word.text))
                )
            )
            # A preceding punctuation mark or Whisper segment break is not enough:
            # ASR can split a domain (e.g. "paypal.com") across segments and make
            # the trailing ".com" look like a new sentence. Keep the split-domain
            # guard even when punctuation was recovered from segment-level text.
            clean_opening = (
                not is_split_domain_boundary
                and _is_sentence_opening_candidate(word.text)
                and (
                    sentence_after_boundary
                    or sentence_after_pause
                    or sentence_after_segment_break
                )
            )

        if clean_opening and word.start >= proposed_start - 0.35:
            start_candidates.append(word)

        pause_ends_sentence = False
        if following is not None:
            next_word = following["word"]
            pause_after = max(0.0, next_word.start - word.end)
            next_segment = following["segment_index"] != row["segment_index"]
            pause_ends_sentence = (
                (
                    pause_after >= 0.35
                    or (next_segment and pause_after >= 0.18)
                )
                and _normalise_spoken_word(word.text) not in _UNFINISHED_SENTENCE_TAILS
            )
        at_transcript_end = (
            following is None
            and _normalise_spoken_word(word.text) not in _UNFINISHED_SENTENCE_TAILS
        )
        if row["ends_sentence"] or pause_ends_sentence or at_transcript_end:
            end_candidates.append(word)

    if not start_candidates or not end_candidates:
        raise ValueError(
            "Could not detect usable sentence or speech-pause boundaries "
            f"(starts={len(start_candidates)}, ends={len(end_candidates)}, "
            f"segments={len(transcript)}, words={len(timed_rows)})."
        )

    valid_pairs: list[tuple[float, float, float]] = []
    preferred_pairs: list[tuple[float, float, float]] = []
    for start_word in start_candidates:
        for end_word in end_candidates:
            duration = end_word.end - start_word.start
            if not minimum_seconds <= duration <= maximum_seconds:
                continue
            start_delta = abs(start_word.start - proposed_start)
            end_delta = abs(end_word.end - proposed_end)
            # Prefer a boundary close to the model's chosen passage. Within
            # equal distance, prefer a 40–50s cut and trimming the ending back.
            duration_penalty = abs(duration - 45.0) * 0.02
            score = (
                start_delta + end_delta + duration_penalty
                + (0.10 if end_word.end > proposed_end else 0.0)
            )
            pair = (score, start_word.start, end_word.end)
            valid_pairs.append(pair)
            if start_delta <= max_adjustment_seconds and end_delta <= max_adjustment_seconds:
                preferred_pairs.append(pair)

    # Prefer trimming to the last complete sentence before the model's
    # proposed out-point. Only extend beyond it when no valid earlier ending
    # exists; this prevents retaining the unfinished clause that follows a
    # completed thought.
    trim_back_pairs = [
        pair for pair in valid_pairs if pair[2] <= proposed_end - 0.02
    ]
    preferred_trim_back_pairs = [
        pair for pair in preferred_pairs if pair[2] <= proposed_end - 0.02
    ]

    # The old implementation treated the ±15s search window as a hard limit,
    # causing good real transcripts to fail. It is now a preference only.
    candidates = (
        preferred_trim_back_pairs
        or trim_back_pairs
        or preferred_pairs
        or valid_pairs
    )
    if not candidates:
        raise ValueError(
            "No complete-sentence or speech-pause span fits the 35–60 second target "
            f"(starts={len(start_candidates)}, ends={len(end_candidates)}, "
            f"proposed={proposed_start:.2f}–{proposed_end:.2f}s)."
        )
    _, aligned_start, aligned_end = min(candidates, key=lambda row: row[0])
    return round(aligned_start, 3), round(aligned_end, 3)

def validate_social_cut_plan(
    payload: dict[str, Any],
    transcript: list[TranscriptSegment],
    source_duration: float,
    *,
    minimum_seconds: float = 35.0,
    maximum_seconds: float = 60.0,
) -> SocialCutPlan:
    """Validate one transcript-grounded, self-contained short-form selection."""
    if not isinstance(payload, dict):
        raise ValueError("Social cut planner must return a JSON object.")

    raw_start, raw_end = payload.get("start"), payload.get("end")
    try:
        start, end = float(raw_start), float(raw_end)
    except (TypeError, ValueError):
        raise ValueError("Social cut planner did not return numeric start/end times.")

    if not math.isfinite(start) or not math.isfinite(end):
        raise ValueError("Social cut timestamps must be finite numbers.")
    if start < 0 or end <= start or end > source_duration:
        raise ValueError("Social cut timestamps are outside the source clip.")

    timed_words = sorted(
        (
            word for segment in transcript for word in (segment.words or ())
            if word.end > word.start and word.start < end and word.end > start
        ),
        key=lambda word: (word.start, word.end),
    )
    if not timed_words:
        raise ValueError("Social short-form editing requires word-level transcript timestamps.")

    # Snap to speech boundaries instead of cutting into a spoken word.
    first_word = min(timed_words, key=lambda word: abs(word.start - start))
    last_word = min(timed_words, key=lambda word: abs(word.end - end))
    if abs(first_word.start - start) > 3.0 or abs(last_word.end - end) > 3.0:
        raise ValueError("The proposed social cut does not align closely enough with spoken words.")
    # Do not reject a short initial model proposal here. Whisper/model time ranges can
    # land inside a thought or stop just before a complete sentence. The aligner can
    # extend to a nearby complete sentence (or natural speech-pause boundary), then
    # the final 35–60s duration check below decides whether a safe cut exists.
    start, end = align_social_cut_to_sentence_boundaries(
        transcript,
        first_word.start,
        last_word.end,
        minimum_seconds=minimum_seconds,
        maximum_seconds=maximum_seconds,
    )
    if end - start < minimum_seconds or end - start > maximum_seconds:
        raise ValueError(
            f"Chosen social cut must be {minimum_seconds:.0f}–{maximum_seconds:.0f} seconds after sentence-boundary alignment."
        )

    hook_quote = str(payload.get("hook_quote") or "").strip()[:180]
    if not hook_quote:
        raise ValueError("Social cut planner must identify an exact spoken opening hook.")
    hook_window = _find_timed_phrase(hook_quote, transcript, near=start)
    if hook_window is None:
        raise ValueError("The proposed opening hook is not an exact transcript phrase.")
    hook_start, hook_end = hook_window
    if hook_start < start - 0.35 or hook_end > start + 8.0:
        # A common small-model failure is to quote a real sentence from later
        # in the selected passage as the "opening" hook. Keep the selected
        # passage, but replace that misplaced quote with the actual first
        # spoken words. This is safe because the fallback is copied only from
        # word-timed transcript tokens and is revalidated against their times.
        # Rebuild the opening phrase from the *aligned* cut, not timed_words.
        # timed_words is intentionally scoped to the model's original proposed
        # [start, end] window. Sentence alignment can move the final cut beyond
        # that window, so using it here can leave no words at the true opening.
        aligned_words = sorted(
            (
                word
                for segment in transcript
                for word in (segment.words or ())
                if word.end > word.start and str(word.text).strip()
                and _normalise_spoken_word(word.text)
            ),
            key=lambda word: (word.start, word.end),
        )
        opening_words = [
            word for word in aligned_words
            if word.start >= start - 0.05
            and word.start <= start + 8.0
            and word.end <= start + 8.25
        ]
        repaired_hook: tuple[str, tuple[float, float]] | None = None
        for word_count in range(min(6, len(opening_words)), 1, -1):
            phrase_words = opening_words[:word_count]
            # Do not fabricate a contiguous hook across a long silence or
            # malformed overlapping word timestamps.
            gaps = [
                phrase_words[index].start - phrase_words[index - 1].end
                for index in range(1, len(phrase_words))
            ]
            if any(gap > 1.0 or gap < -0.25 for gap in gaps):
                continue
            candidate = " ".join(str(word.text).strip() for word in phrase_words)
            # The quote is made only from the actual timed transcript tokens;
            # its timing therefore comes directly from those same source words.
            # Re-searching the entire transcript is unnecessary and can select
            # a duplicate occurrence instead of the opening occurrence.
            candidate_window = (
                phrase_words[0].start,
                phrase_words[-1].end,
            )
            if (
                candidate_window[0] >= start - 0.35
                and candidate_window[1] <= start + 8.0
            ):
                repaired_hook = (candidate, candidate_window)
                break
        if repaired_hook is None:
            raise ValueError(
                "The selected cut has no recoverable two-word spoken opening phrase "
                f"within 8 seconds of its aligned start ({start:.2f}s; "
                f"{len(opening_words)} timed words found)."
            )
        hook_quote, (hook_start, hook_end) = repaired_hook

    focus = re.sub(r"\s+", " ", str(payload.get("focus") or "")).strip()[:120]
    reason = re.sub(r"\s+", " ", str(payload.get("reason") or "")).strip()[:240]
    content_type = str(payload.get("content_type") or "interview").strip().lower()
    if content_type not in SOCIAL_CUT_CONTENT_TYPES:
        content_type = "interview"

    return SocialCutPlan(
        start=round(start, 3),
        end=round(end, 3),
        hook_quote=hook_quote,
        focus=focus or "Focused short-form argument",
        reason=reason or "A self-contained argument with a clear opening and payoff.",
        content_type=content_type,
    )




def audit_shortform_story_arc(
    plan: SocialCutPlan,
    transcript: list[TranscriptSegment],
    *,
    model: str = "qwen3:4b-instruct-2507-q4_K_M",
    ollama_url: str = "http://127.0.0.1:11434",
    timeout_seconds: int = 150,
) -> SocialCutPlan:
    """Independently verify that a short-form cut contains one complete idea.

    Sentence-safe timestamps alone do not make a useful excerpt: a passage can
    begin and end on grammatical sentences while still starting mid-topic or
    stopping before the explanation/payoff. This second editorial pass checks
    the actual selected words and requires time-grounded evidence for its
    opening, development, and resolution.
    """
    excerpt = _campaign_transcript_window(transcript, plan.start, plan.end)
    if not excerpt.strip():
        raise ValueError("Story-arc review could not read spoken words inside the selected passage.")

    system_prompt = """You are an independent, strict short-form story-arc editor.
Judge ONLY the selected timestamped speech. Do not trust the candidate title,
hook, focus, or rationale as proof that the clip is complete.

A usable clip must communicate ONE substantial idea or topic as a self-contained
mini-discussion:
1. OPENING: the first seconds identify the subject, question, problem, claim,
   or situation clearly enough for a viewer who has not seen the source. Reject
   mid-sentence starts, dangling references ("this", "that", "they", "it"),
   unexplained pronouns, dependent clauses, and contextless reactions.
2. DEVELOPMENT: the speaker materially explains, supports, illustrates, or
   develops that same idea. A topic mention followed by unrelated talk is not
   substantial development.
3. RESOLUTION: the selected ending delivers the answer, conclusion, implication,
   example payoff, punchline, or a natural completed stopping point for the same
   idea. Reject clips that end just before the speaker explains the important
   point, changes topic, or leaves a question hanging.
The opening, middle, and ending must belong to the same discussion. Do not
confuse grammatical sentence boundaries with a complete topic: complete
sentences can still form an incomplete or arbitrary excerpt. A clip is not
complete merely because its first and last sentences are grammatically complete.

Do not demand a formal summary or artificial conclusion when the speaker has
already made a complete point. Preserve the speaker's actual meaning and do not
invent context. Prefer rejecting a weak passage over approving an excerpt that
needs the surrounding podcast to make sense.

Return JSON only:
{
  "complete": true,
  "score": 9,
  "opening_quote": "an exact contiguous quote of at least 5 words from the first 8 seconds",
  "development_quote": "an exact contiguous quote of at least 8 words from the middle development",
  "payoff_quote": "an exact contiguous quote of at least 5 words from the final part",
  "explanation": "why the topic is understandable, developed, and resolved"
}
Rules:
- Set complete=true only when all three stages are genuinely present and discuss one
  coherent idea. Otherwise set complete=false and explain the specific missing stage.
- Score from 0 to 10. A score of 8 or higher is required.
- All three evidence quotes must be exact, contiguous words spoken in the supplied
  transcript excerpt. Never paraphrase or repair a quote.
- The opening quote must occur within 8 seconds of the selected start.
- The development quote must be after the opening and before the final section.
- The payoff quote must occur within the final 35 percent of the selected passage.
- A true result with missing, invented, mistimed, or out-of-order evidence is invalid.
- Do not reward visual style, editing polish, emotional intensity, or generic virality.
"""
    request_body = {
        "model": model,
        "stream": False,
        "format": "json",
        "keep_alive": "5m",
        "options": {"temperature": 0.0, "num_ctx": 8192, "num_predict": 450},
        "messages": [
            {"role": "system", "content": system_prompt},
            {
                "role": "user",
                "content": json.dumps(
                    {
                        "candidate_focus": plan.focus,
                        "candidate_reason": plan.reason,
                        "selected_source_range": {
                            "start_seconds": round(plan.start, 3),
                            "end_seconds": round(plan.end, 3),
                        },
                        "transcript_excerpt": excerpt,
                    },
                    ensure_ascii=False,
                ),
            },
        ],
    }
    request = urllib.request.Request(
        ollama_url.rstrip("/") + "/api/chat",
        data=json.dumps(request_body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout_seconds) as response:
            result = json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        detail = exc.read(1200).decode("utf-8", errors="replace")
        raise RuntimeError(f"Short-form story-arc review failed with HTTP {exc.code}: {detail}") from exc
    except (urllib.error.URLError, TimeoutError) as exc:
        raise RuntimeError(f"Cannot reach Ollama for short-form story-arc review: {exc}") from exc

    try:
        assessment = json.loads(result.get("message", {}).get("content", ""))
    except (TypeError, json.JSONDecodeError) as exc:
        raise ValueError("Ollama returned an invalid short-form story-arc assessment.") from exc
    if not isinstance(assessment, dict):
        raise ValueError("Short-form story-arc assessment must be a JSON object.")

    complete = assessment.get("complete") is True
    try:
        score = float(assessment.get("score", 0))
    except (TypeError, ValueError):
        score = 0.0
    explanation = re.sub(r"\s+", " ", str(assessment.get("explanation") or "").strip())[:600]

    duration = plan.end - plan.start
    opening_range = (plan.start - 0.25, min(plan.end, plan.start + 8.0) + 0.25)
    development_range = (
        plan.start + max(4.0, duration * 0.18),
        plan.end - max(8.0, duration * 0.18),
    )
    payoff_range = (
        max(plan.start + duration * 0.65, plan.end - 14.0),
        plan.end + 0.25,
    )
    quote_specs = (
        ("opening_quote", 5, opening_range, plan.start + 3.0),
        ("development_quote", 8, development_range, plan.start + duration * 0.48),
        ("payoff_quote", 5, payoff_range, plan.end - 5.0),
    )
    grounded_quotes: list[str] = []
    quote_windows: list[tuple[float, float]] = []
    errors: list[str] = []
    for field, minimum_words, (low, high), near in quote_specs:
        quote = re.sub(r"\s+", " ", str(assessment.get(field) or "")).strip()
        tokens = re.findall(r"[a-z0-9]+(?:'[a-z0-9]+)?", quote.casefold())
        if len(tokens) < minimum_words:
            errors.append(f"{field} must contain at least {minimum_words} exact spoken words")
            continue
        window = _find_timed_phrase(quote, transcript, near=near)
        if window is None:
            errors.append(f"{field} is not an exact contiguous phrase in the transcript")
            continue
        quote_start, quote_end = window
        if quote_start < low or quote_end > high:
            errors.append(f"{field} is outside its required part of the selected passage")
            continue
        grounded_quotes.append(quote)
        quote_windows.append(window)

    if len(quote_windows) == 3:
        if not (
            quote_windows[0][1] <= quote_windows[1][0]
            and quote_windows[1][1] <= quote_windows[2][0]
        ):
            errors.append("opening, development, and payoff evidence are not in chronological order")

    if not complete or not math.isfinite(score) or score < 8.0 or errors:
        reasons = []
        if not complete:
            reasons.append("the reviewer did not find a complete standalone discussion")
        if not math.isfinite(score) or score < 8.0:
            reasons.append(f"story-arc score {score if math.isfinite(score) else 0:.1f}/10 is below 8")
        reasons.extend(errors)
        if explanation:
            reasons.append(explanation)
        raise ValueError("Short-form story-arc gate rejected this cut: " + "; ".join(reasons))

    return replace(
        plan,
        story_arc_score=int(round(score)),
        story_arc_evidence_quotes=tuple(grounded_quotes),
        story_arc_rationale=explanation,
    )


def _campaign_transcript_window(
    transcript: list[TranscriptSegment],
    start: float,
    end: float,
) -> str:
    """Return source-timestamped words from a proposed cut for independent review."""
    rows: list[str] = []
    for segment in transcript:
        words = sorted(
            (
                word for word in (segment.words or ())
                if word.end > start - 0.25 and word.start < end + 0.25
                and word.end > word.start
            ),
            key=lambda word: (word.start, word.end),
        )
        for word in words:
            rows.append(f"[{_timestamp(word.start)}] {word.text}")
    return " ".join(rows)


def audit_campaign_relevance(
    plan: SocialCutPlan,
    transcript: list[TranscriptSegment],
    campaign_brief: str,
    *,
    model: str = "qwen3:4b-instruct-2507-q4_K_M",
    ollama_url: str = "http://127.0.0.1:11434",
    timeout_seconds: int = 150,
) -> SocialCutPlan:
    """Independently check that a selected passage actually serves the campaign."""
    brief = validate_campaign_brief(campaign_brief)
    excerpt = _campaign_transcript_window(transcript, plan.start, plan.end)
    if not excerpt.strip():
        raise ValueError("Campaign review could not read spoken words inside the selected passage.")

    system_prompt = """You are an independent, strict campaign-compliance editor.
Judge ONLY the supplied campaign brief and the timestamped spoken transcript excerpt.
Ignore the candidate editor's title, claimed focus, rationale, and hook when judging relevance.
A passage is suitable when its spoken content directly communicates or materially advances
the campaign objective through a substantive theme or mechanism stated in the brief. The
audience field identifies the campaign's intended recipients; it does NOT require the speaker
to name that demographic in every relevant passage.
Interpret explicit alternatives (including items joined by "or") as alternatives. Do not
require one short passage to cover every listed theme or downstream effect.
For a youth digital-wellbeing campaign, a passage can qualify when it substantively explains
how like/reaction buttons, social validation, approval seeking, notification design, variable
rewards, engagement optimisation, habit-forming features, or attention capture encourage
repeat use or compete for attention—even if the speaker does not explicitly mention children
or teenagers. These are mechanisms that can directly advance the campaign when they are
part of its stated themes. Do NOT invent youth-specific, developmental, or clinical harms
unless the transcript actually states them.
A bare mention of a platform, brand, like button, notification, or campaign keyword is NOT
enough. Shared industry, vague similarity, passing mentions, or connections the speaker never
explains do NOT establish relevance. Check the objective, alternatives in the listed themes,
and every exclusion. Reject unrelated tangents, company histories, financial/stock discussions,
product details, or platform news unless the brief explicitly makes them relevant.
Return JSON only:
{
  "relevant": false,
  "score": 0,
  "supporting_quotes": [],
  "explanation": "specific reason for the decision"
}
Rules:
- Be conservative, but assess the mechanism actually discussed rather than demanding an
  explicit mention of every audience segment or downstream consequence.
- Set relevant=true only when direct transcript evidence supports a substantive campaign theme.
- Score relevance from 0 to 10; 8 or higher is required for approval.
- Provide at least one exact, contiguous spoken quote of 5 or more words that directly supports
  the theme. Copy it verbatim from the transcript excerpt; do not paraphrase.
- If the excerpt is off-topic, vague, or only tangentially related, set relevant=false and return
  no supporting quotes.
- Do not reward editing quality, emotionality, virality, or visual appearance. This is a topic-fit
  decision, not a general quality score.
"""
    request_body = {
        "model": model,
        "stream": False,
        "format": "json",
        "keep_alive": "5m",
        "options": {"temperature": 0.0, "num_ctx": 8192, "num_predict": 350},
        "messages": [
            {"role": "system", "content": system_prompt},
            {
                "role": "user",
                "content": json.dumps(
                    {
                        "campaign_brief": brief,
                        "selected_source_range": {
                            "start_seconds": round(plan.start, 3),
                            "end_seconds": round(plan.end, 3),
                        },
                        "transcript_excerpt": excerpt,
                    },
                    ensure_ascii=False,
                ),
            },
        ],
    }
    request = urllib.request.Request(
        ollama_url.rstrip("/") + "/api/chat",
        data=json.dumps(request_body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout_seconds) as response:
            result = json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        detail = exc.read(1200).decode("utf-8", errors="replace")
        raise RuntimeError(f"Campaign relevance review failed with HTTP {exc.code}: {detail}") from exc
    except (urllib.error.URLError, TimeoutError) as exc:
        raise RuntimeError(f"Cannot reach Ollama for campaign relevance review: {exc}") from exc

    try:
        assessment = json.loads(result.get("message", {}).get("content", ""))
    except (TypeError, json.JSONDecodeError) as exc:
        raise ValueError("Ollama returned an invalid campaign relevance assessment.") from exc
    if not isinstance(assessment, dict):
        raise ValueError("Campaign relevance assessment must be a JSON object.")

    relevant = assessment.get("relevant") is True
    try:
        score = float(assessment.get("score", 0))
    except (TypeError, ValueError):
        score = 0.0
    explanation = re.sub(r"\s+", " ", str(assessment.get("explanation") or "").strip())[:600]
    raw_quotes = assessment.get("supporting_quotes")
    quotes = raw_quotes if isinstance(raw_quotes, list) else []
    grounded_quotes: list[str] = []
    for raw_quote in quotes[:3]:
        quote = re.sub(r"\s+", " ", str(raw_quote or "")).strip()
        tokens = re.findall(r"[a-z0-9]+(?:'[a-z0-9]+)?", quote.casefold())
        if len(tokens) < 5:
            continue
        window = _find_timed_phrase(
            quote, transcript, near=(plan.start + plan.end) / 2
        )
        if window is None:
            continue
        spoken_start, spoken_end = window
        if spoken_start < plan.start - 0.25 or spoken_end > plan.end + 0.25:
            continue
        grounded_quotes.append(quote)

    if not relevant or not math.isfinite(score) or score < 8.0 or not grounded_quotes:
        reason = explanation or "The selected passage does not contain enough direct campaign evidence."
        raise ValueError(
            "Campaign relevance gate rejected this cut "
            f"(score={score if math.isfinite(score) else 0:.1f}/10): {reason}"
        )

    return replace(
        plan,
        campaign_relevance_score=int(round(score)),
        campaign_evidence_quotes=tuple(grounded_quotes),
        campaign_relevance_rationale=explanation,
    )


def create_social_cut_plan(
    transcript: list[TranscriptSegment],
    source_duration: float,
    *,
    model: str = "qwen3:4b-instruct-2507-q4_K_M",
    ollama_url: str = "http://127.0.0.1:11434",
    timeout_seconds: int = 180,
    campaign_brief: str = "",
) -> SocialCutPlan:
    """Select and independently audit one complete 35–60 second short-form discussion."""
    if not transcript or not any(segment.words for segment in transcript):
        raise ValueError("Social short-form editing requires speech and word-level timestamps.")

    transcript_text = "\n".join(
        f"[{_timestamp(row.start)} - {_timestamp(row.end)}] {row.text}"
        for row in transcript
    )
    brief = validate_campaign_brief(campaign_brief) if str(campaign_brief or "").strip() else ""
    system_prompt = """You are a precise short-form story editor.
Select ONE continuous passage from the source transcript for a high-retention social video.
Return JSON only with this exact shape:
{
  "start": 12.4,
  "end": 62.1,
  "hook_quote": "an exact opening phrase spoken near the selected start",
  "focus": "the one clear idea this cut communicates",
  "reason": "why this exact passage is self-contained and worth watching",
  "content_type": "interview"
}
Rules:
- Choose a single continuous passage between 40 and 60 seconds long. Never stitch unrelated parts together.
- The selected passage must be a complete, substantial discussion that a first-time viewer can understand without watching the surrounding podcast.
- The first sentence must introduce the actual subject, question, problem, or claim. Never begin with an unexplained "this/that/it/they", a dependent clause, a reaction, or a continuation that needs earlier context.
- The middle must materially explain or develop that same topic with reasoning, an example, a story, or useful detail. A passing topic mention is not enough.
- The final section must complete the discussion with its answer, conclusion, implication, example payoff, punchline, or natural stopping point. Never cut just before the important explanation or payoff.
- Keep one central idea from opening through ending. Exclude topic drift, tangents, repeated explanations, long dead-air pauses, and setup that does not help the story.
- Use the timestamps from the transcript. Start and end at complete spoken-sentence boundaries, not merely word boundaries; do not cut a word or a sentence in half.
- Do not mistake two complete sentences for a complete topic: the selected start, development, and ending must form one understandable mini-discussion.
- Never open on a dangling clause, a preposition, or a continuation such as "on", "and then", or "because" unless it is the first word of a complete sentence in the transcript.
- Never finish on an unfinished clause or trailing connector such as "and", "but", "then", or "there's". End after the last complete sentence that fits the target duration.
- The hook_quote MUST be an exact contiguous spoken phrase from within the first 8 seconds of the selected passage.
- Preserve the speaker's meaning and context. Do not invent words, claims, statistics, or framing.
- Do not choose rage-bait, hate-farming, or misleading snippets. Do not make the speaker sound more extreme than they are.
- Return one best option, not alternatives.
"""
    if brief:
        system_prompt += """\nCAMPAIGN-AWARE SELECTION (MANDATORY):
The campaign brief, not generic virality, defines the purpose of this edit. Match its
objective through direct, substantive spoken evidence. Interpret explicit alternatives
(including items joined by "or") as alternatives; do not require one passage to cover every
listed theme or downstream effect.
The audience field identifies who the campaign is for; it does NOT require the speaker to
name that demographic in every relevant passage. A passage may advance the campaign by
explaining a central design mechanism or incentive underlying the problem, even if the
speaker does not state every downstream effect.
For a youth digital-wellbeing campaign, substantive explanations of like/reaction buttons,
social validation, approval seeking, notification design, variable rewards, engagement
optimisation, habit-forming features, or attention capture can qualify when the speaker
explains how they encourage repeat use or compete for attention—even without explicitly
naming children or teenagers. Treat these as potentially relevant mechanisms when they
match the brief's stated themes. Do not invent youth-specific, developmental, or clinical
harms that the transcript does not state.
A bare mention of a platform, brand, like button, notification, or campaign keyword is NOT
enough. Shared industry, company, or keyword alone, passing mentions, and tangential
business/finance material do NOT establish relevance. Avoid every exclusion and off-topic
tangent. Inspect the actual words at the proposed opening and ending, not just the general
topic of the full source.
If no 35–60 second passage is directly relevant and self-contained, return suitable=false,
set start and end to null, and explain why. NEVER choose an unrelated "best available" passage.
When suitable, return suitable=true and include a short focus and reason grounded in the words.
The JSON MUST include a boolean "suitable" field. Set it false if no suitable passage exists.
"""
    else:
        system_prompt += """\nVIRAL-MOMENT SELECTION (MANDATORY):
Compare the whole transcript and choose the single strongest potentially shareable passage.
Prioritise an immediate honest hook, a surprising or emotionally resonant/useful insight, a
distinctive opinion or relatable tension, one clear standalone idea, and a memorable payoff.
Prefer a specific moment over a generic summary. Do not select a passage merely because it
occurs early or contains loud/emphatic language. Virality must come from the actual spoken
content; never use rage-bait, misleading clipping, or invented claims.
"""

    request_body = {
        "model": model,
        "stream": False,
        "format": "json",
        "keep_alive": "5m",
        "options": {"temperature": 0.1, "num_ctx": 12288, "num_predict": 450},
        "messages": [
            {"role": "system", "content": system_prompt},
            {
                "role": "user",
                "content": json.dumps(
                    {
                        "source_duration_seconds": round(source_duration, 2),
                        "transcript": transcript_text[:24000],
                        "campaign_brief": brief or None,
                        "target_duration_seconds": {"minimum": 40, "maximum": 60},
                    },
                    ensure_ascii=False,
                ),
            },
        ],
    }
    request = urllib.request.Request(
        ollama_url.rstrip("/") + "/api/chat",
        data=json.dumps(request_body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout_seconds) as response:
            result = json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        detail = exc.read(1200).decode("utf-8", errors="replace")
        raise RuntimeError(f"Social cut planner failed with HTTP {exc.code}: {detail}") from exc
    except (urllib.error.URLError, TimeoutError) as exc:
        raise RuntimeError(f"Cannot reach Ollama at {ollama_url}: {exc}") from exc
    try:
        payload = json.loads(result.get("message", {}).get("content", ""))
    except (TypeError, json.JSONDecodeError) as exc:
        raise ValueError("Ollama did not return a valid social cut selection.") from exc
    if brief and payload.get("suitable") is not True:
        reason = str(payload.get("reason") or "No passage was shown to fit the campaign.")
        raise ValueError(f"No campaign-suitable passage found: {reason[:400]}")
    plan = validate_social_cut_plan(payload, transcript, source_duration)
    # A campaign relevance pass answers "is this on brief?"; it does not answer
    # "does this excerpt make sense on its own?". Apply the independent story-arc
    # gate to both short-form presets before any campaign-specific review.
    plan = audit_shortform_story_arc(
        plan, transcript, model=model, ollama_url=ollama_url,
    )
    if brief:
        plan = audit_campaign_relevance(
            plan, transcript, brief, model=model, ollama_url=ollama_url,
        )
    return plan


def build_speech_edit_ranges(
    transcript: list[TranscriptSegment],
    start: float,
    end: float,
    *,
    max_pause_seconds: float = 0.85,
    retained_pause_seconds: float = 0.18,
    remove_fillers: bool = True,
) -> list[tuple[float, float]]:
    """Build source ranges that keep speech, shorten long pauses, and optionally remove clear fillers."""
    words = sorted(
        (
            word for segment in transcript for word in (segment.words or ())
            if word.start >= start - 0.05 and word.end <= end + 0.05 and word.end > word.start
        ),
        key=lambda word: (word.start, word.end),
    )
    if not words:
        raise ValueError("No word-level speech was found inside the selected social cut.")

    ranges: list[tuple[float, float]] = []
    group_start: float | None = None
    group_end: float | None = None
    previous_kept = None

    def flush() -> None:
        nonlocal group_start, group_end, previous_kept
        if group_start is not None and group_end is not None and group_end > group_start:
            ranges.append((max(start, group_start), min(end, group_end)))
        group_start = None
        group_end = None
        previous_kept = None

    for word in words:
        if remove_fillers and _is_filler_word(word.text):
            if group_start is not None and previous_kept is not None:
                group_end = min(group_end or previous_kept.end, previous_kept.end + 0.025)
            flush()
            continue

        if group_start is None:
            group_start = max(start, word.start - 0.10)
            group_end = min(end, word.end + 0.12)
            previous_kept = word
            continue

        gap = max(0.0, word.start - previous_kept.end)
        if gap > max_pause_seconds:
            group_end = min(end, previous_kept.end + retained_pause_seconds / 2)
            flush()
            group_start = max(start, word.start - retained_pause_seconds / 2)
            group_end = min(end, word.end + 0.12)
        else:
            group_end = min(end, word.end + 0.12)
        previous_kept = word

    flush()

    cleaned: list[tuple[float, float]] = []
    for range_start, range_end in ranges:
        range_start = max(start, round(range_start, 3))
        range_end = min(end, round(range_end, 3))
        if range_end <= range_start:
            continue
        if cleaned and range_start <= cleaned[-1][1] + 0.015:
            cleaned[-1] = (cleaned[-1][0], max(cleaned[-1][1], range_end))
        else:
            cleaned.append((range_start, range_end))
    if not cleaned:
        raise ValueError("Speech tightening did not produce any usable edit ranges.")
    return cleaned


def remap_transcript_to_edit_ranges(
    transcript: list[TranscriptSegment],
    ranges: list[tuple[float, float]],
    *,
    remove_fillers: bool = True,
) -> list[TranscriptSegment]:
    """Remap word timestamps onto the compacted timeline for accurate captions."""
    remapped: list[TranscriptSegment] = []
    timeline_offset = 0.0
    for range_start, range_end in ranges:
        for segment in transcript:
            mapped_words: list[TranscriptWord] = []
            for word in segment.words or ():
                if word.start < range_start or word.end > range_end or word.end <= word.start:
                    continue
                if remove_fillers and _is_filler_word(word.text):
                    continue
                mapped_words.append(TranscriptWord(
                    start=round(timeline_offset + word.start - range_start, 3),
                    end=round(timeline_offset + word.end - range_start, 3),
                    text=word.text,
                ))
            if mapped_words:
                mapped_words.sort(key=lambda word: word.start)
                remapped.append(TranscriptSegment(
                    start=mapped_words[0].start,
                    end=mapped_words[-1].end,
                    text=" ".join(word.text for word in mapped_words),
                    words=tuple(mapped_words),
                ))
        timeline_offset += range_end - range_start
    remapped.sort(key=lambda segment: segment.start)
    return remapped


def render_compacted_speech_video(
    input_path: Path,
    output_path: Path,
    ranges: list[tuple[float, float]],
) -> Path:
    """Render the selected speech ranges back-to-back, applying identical cuts to video and audio."""
    details = probe_video(input_path)
    if not details["has_audio"]:
        raise ValueError("Speech compaction requires an audio stream.")
    if not ranges:
        raise ValueError("Speech compaction requires at least one source range.")

    filters: list[str] = []
    concat_inputs: list[str] = []
    for index, (range_start, range_end) in enumerate(ranges):
        if range_start < 0 or range_end <= range_start or range_end > details["duration"] + 0.05:
            raise ValueError("Speech edit range is outside the source video.")
        duration = range_end - range_start
        video_label, audio_label = f"vseg{index}", f"aseg{index}"
        filters.append(
            f"[0:v]trim=start={range_start:.3f}:end={range_end:.3f},"
            f"setpts=PTS-STARTPTS[{video_label}]"
        )
        fade = min(0.025, duration / 4)
        fade_out_start = max(0.0, duration - fade)
        filters.append(
            f"[0:a]atrim=start={range_start:.3f}:end={range_end:.3f},asetpts=PTS-STARTPTS,"
            f"afade=t=in:st=0:d={fade:.3f},"
            f"afade=t=out:st={fade_out_start:.3f}:d={fade:.3f}[{audio_label}]"
        )
        concat_inputs.extend((f"[{video_label}]", f"[{audio_label}]"))

    filters.append(
        "".join(concat_inputs) +
        f"concat=n={len(ranges)}:v=1:a=1[vout][aout]"
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    command = [
        "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
        "-i", str(input_path),
        "-filter_complex", ";".join(filters),
        "-map", "[vout]", "-map", "[aout]",
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "19",
        "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "160k",
        "-movflags", "+faststart", str(output_path),
    ]
    try:
        subprocess.run(command, check=True, capture_output=True, text=True)
    except subprocess.CalledProcessError as exc:
        raise RuntimeError(f"Speech compaction failed: {(exc.stderr or '')[-1200:]}") from exc
    if not output_path.is_file() or output_path.stat().st_size == 0:
        raise RuntimeError("Speech compaction did not produce a video.")
    return output_path


def create_edit_plan(
    transcript: list[TranscriptSegment],
    duration: float,
    assets: list[BrollAsset],
    *,
    model: str = "qwen3:4b-instruct-2507-q4_K_M",
    ollama_url: str = "http://127.0.0.1:11434",
    timeout_seconds: int = 900,
    visual_context: dict[str, Any] | None = None,
) -> EditPlan:
    if not transcript and visual_context is None:
        raise ValueError("A visual analysis is required when no transcript is available.")
    transcript_text = "\n".join(
        f"[{_timestamp(row.start)} - {_timestamp(row.end)}] {row.text}" for row in transcript
    )
    catalogue = [
        {"id": a.asset_id, "description": a.description, "tags": list(a.tags)}
        for a in assets if a.rights_verified
    ]
    prompt = {
        "clip_duration_seconds": round(duration, 2),
        "transcript": transcript_text[:14000],
        "available_rights_cleared_broll": catalogue,
        "visual_analysis": visual_context or {},
        "speech_available": bool(transcript),
        "instruction": (
            "Return editorial decisions for this clip. Only propose B-roll when the asset's "
            "description/tags clearly match the quoted words in that exact time window. "
            "Provide an exact transcript 'evidence' quote for each B-roll cue. Do not invent "
            "facts or visuals. Use visual frame descriptions and scene changes to understand "
            "what is already on screen and avoid redundant or contradictory inserts. "
            "Keep the original camera framing fixed: never request punch-ins, zooms, face tracking, or crop movement. Prefer zero B-roll over a weak or decorative insert."
            + (
                " This clip has no usable speech: do not create captions, callouts, quotes, "
                "statistics or transcript-grounded B-roll. Base the content profile and any "
                "visual-only emphasis on the sampled frames and scene changes. Do not invent "
                "dialogue or on-screen text."
                if not transcript else ""
            )
        ),
    }
    body = {
        "model": model, "stream": False, "format": "json", "keep_alive": 0,
        "options": {"temperature": 0.15, "num_ctx": 8192, "num_predict": 1100},
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": json.dumps(prompt, ensure_ascii=False)},
        ],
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
        raise RuntimeError(f"Ollama failed with HTTP {exc.code}: {detail}") from exc
    except (urllib.error.URLError, TimeoutError) as exc:
        reason = getattr(exc, "reason", None)
        timed_out = (
            isinstance(exc, TimeoutError)
            or isinstance(reason, TimeoutError)
            or "timed out" in str(exc).casefold()
        )
        if timed_out:
            raise RuntimeError(
                f"Ollama editorial planning did not return within {timeout_seconds} seconds "
                f"at {ollama_url}; the local model may still be loading or generating on CPU."
            ) from exc
        raise RuntimeError(f"Cannot reach Ollama at {ollama_url}: {exc}") from exc
    try:
        payload = json.loads(result.get("message", {}).get("content", ""))
    except (TypeError, json.JSONDecodeError) as exc:
        raise ValueError("Ollama did not return a valid JSON edit plan.") from exc
    return validate_edit_plan(payload, duration, assets, transcript=transcript)


def probe_video(path: Path) -> dict[str, Any]:
    command = ["ffprobe", "-v", "error", "-show_streams", "-show_format", "-of", "json", str(path)]
    result = subprocess.run(command, check=True, capture_output=True, text=True)
    data = json.loads(result.stdout)
    video = next((s for s in data.get("streams", []) if s.get("codec_type") == "video"), None)
    if not video:
        raise ValueError(f"No video stream found in {path}.")
    return {
        "width": int(video["width"]), "height": int(video["height"]),
        "duration": float(data.get("format", {}).get("duration") or 0),
        "has_audio": any(s.get("codec_type") == "audio" for s in data.get("streams", [])),
    }


def resolve_caption_policy(
    mode: str,
    video_path: Path,
    duration: float,
    *,
    has_transcript: bool = True,
) -> tuple[bool, str]:
    """Decide whether to add captions, failing safe when source text is uncertain."""
    if mode not in {"auto", "preserve", "force"}:
        raise ValueError("caption_mode must be one of: auto, preserve, force.")
    if mode == "preserve":
        return False, "preserve_source_captions"
    if not has_transcript:
        return False, "no_speech_detected_no_new_captions"
    if mode == "force":
        return True, "forced_new_captions"
    detected = detect_burned_in_captions(video_path, duration)
    if detected is True:
        return False, "existing_burned_in_captions_detected"
    if detected is False:
        return True, "no_existing_burned_in_captions_detected"
    return False, "caption_detection_unavailable_preserved_source"


def _ass_timestamp(seconds: float) -> str:
    whole = max(0, int(seconds * 100))
    hours, remainder = divmod(whole, 360000)
    minutes, remainder = divmod(remainder, 6000)
    secs, centiseconds = divmod(remainder, 100)
    return f"{hours}:{minutes:02d}:{secs:02d}.{centiseconds:02d}"


def _clean_caption_word(value: str) -> str:
    return (
        str(value).replace("\\", "").replace("{", "(").replace("}", ")")
        .replace("\n", " ").replace("\r", " ").strip()
    )


def _caption_word_chunks(
    words: list[TranscriptWord],
    *,
    max_chars: int,
    max_words: int = 5,
    max_duration: float = 2.6,
) -> list[list[TranscriptWord]]:
    chunks: list[list[TranscriptWord]] = []
    current: list[TranscriptWord] = []
    current_chars = 0
    for word in words:
        token = _clean_caption_word(word.text)
        if not token or word.end <= word.start:
            continue
        next_chars = current_chars + (1 if current else 0) + len(token)
        should_flush = bool(current) and (
            len(current) >= max_words
            or word.end - current[0].start > max_duration
            or next_chars > max_chars * 2
            or bool(re.search(r"[.!?][\"')\]]?$", _clean_caption_word(current[-1].text)))
        )
        if should_flush:
            chunks.append(current)
            current = []
            current_chars = 0
        current.append(word)
        current_chars += (1 if current_chars else 0) + len(token)
        if re.search(r"[.!?][\"')\]]?$", token):
            chunks.append(current)
            current = []
            current_chars = 0
    if current:
        chunks.append(current)
    return chunks


def _render_karaoke_words(
    words: list[TranscriptWord],
    max_chars: int,
    *,
    uppercase: bool = False,
) -> str:
    """Render word-timed karaoke tags, optionally preserving a display case."""
    rendered: list[str] = []
    line_chars = 0
    for word in words:
        token = _clean_caption_word(word.text)
        if not token:
            continue
        if uppercase:
            token = token.upper()
        separator = " " if line_chars else ""
        if line_chars and line_chars + len(token) + 1 > max_chars:
            rendered.append(r"\N")
            line_chars = 0
            separator = ""
        elif separator:
            rendered.append(separator)
        duration_cs = max(1, int(round((word.end - word.start) * 100)))
        rendered.append(f"{{\\kf{duration_cs}}}{token}")
        line_chars += len(token) + (1 if separator else 0)
    return "".join(rendered)

def write_ass_captions(
    transcript: list[TranscriptSegment],
    destination: Path,
    width: int,
    height: int,
    *,
    style: str = "karaoke",
) -> None:
    """Write timed karaoke captions in either standard or compact podcast styling."""
    if style not in {"karaoke", "podcast"}:
        raise ValueError("caption style must be 'karaoke' or 'podcast'.")
    if style == "podcast":
        font_size = max(22, min(42, int(height * 0.022)))
        margin_h = max(24, int(width * 0.06))
        # Bottom-centre placement with a 12% safe margin above the frame edge.
        margin_v = max(72, int(height * 0.12))
        max_chars = max(16, int((width - 2 * margin_h) / (font_size * 0.56)))
        style_line = (
            f"Style: Default,Liberation Sans Narrow,{font_size},&H00FFFFFF,&H0000FFFF,"
            f"&H00000000,&H00000000,-1,0,1,2,1,2,{margin_h},{margin_h},{margin_v},1"
        )
        position = ""
    else:
        font_size = max(34, min(64, int(height * 0.032)))
        margin_h = max(48, int(width * 0.075))
        margin_v = max(96, int(height * 0.13))
        max_chars = max(16, int((width - 2 * margin_h) / (font_size * 0.52)))
        style_line = (
            f"Style: Default,Liberation Sans,{font_size},&H00FFFFFF,&H0000FFFF,"
            f"&H00000000,&H80000000,-1,0,1,3,1,2,{margin_h},{margin_h},{margin_v},1"
        )
        position = ""

    lines = [
        "[Script Info]", "ScriptType: v4.00+", f"PlayResX: {width}", f"PlayResY: {height}", "WrapStyle: 0", "",
        "[V4+ Styles]",
        "Format: Name,Fontname,Fontsize,PrimaryColour,SecondaryColour,OutlineColour,BackColour,Bold,Italic,BorderStyle,Outline,Shadow,Alignment,MarginL,MarginR,MarginV,Encoding",
        style_line,
        "", "[Events]", "Format: Layer,Start,End,Style,Name,MarginL,MarginR,MarginV,Effect,Text",
    ]
    for segment in transcript:
        if segment.end <= segment.start:
            continue
        timed_words = [
            word for word in segment.words
            if word.end > word.start and word.start >= segment.start - 0.05 and word.end <= segment.end + 0.05
        ]
        if timed_words:
            chunks = (
                _caption_word_chunks(timed_words, max_chars=max_chars, max_words=4, max_duration=2.2)
                if style == "podcast"
                else _caption_word_chunks(timed_words, max_chars=max_chars)
            )
            for chunk in chunks:
                start = max(segment.start, chunk[0].start)
                end = min(segment.end, chunk[-1].end)
                if end <= start:
                    continue
                caption = _render_karaoke_words(
                    chunk, max_chars, uppercase=(style == "podcast")
                )
                if caption:
                    lines.append(
                        f"Dialogue: 0,{_ass_timestamp(start)},{_ass_timestamp(end)},Default,,0,0,0,,{position}{caption}"
                    )
            continue

        # Compatibility fallback for transcripts created without word timestamps.
        caption = str(segment.text).replace("\\", "").replace("{", "(").replace("}", ")").replace("\n", " ").replace("\r", " ")
        if style == "podcast":
            caption = caption.upper()
        if caption:
            wrapped = textwrap.fill(
                caption, width=max_chars, break_long_words=True, break_on_hyphens=False
            ).replace("\n", r"\N")
            lines.append(
                f"Dialogue: 0,{_ass_timestamp(segment.start)},{_ass_timestamp(segment.end)},Default,,0,0,0,,{position}{wrapped}"
            )
    destination.write_text("\n".join(lines) + "\n", encoding="utf-8")



def _escape_drawtext(value: str) -> str:
    return (
        value.replace("\\", "\\\\").replace("'", "\\'").replace(":", "\\:")
        .replace(",", "\\,").replace("%", "\\%").replace("[", "\\[").replace("]", "\\]")
    )


def build_filter_complex(
    cues: list[BrollCue],
    width: int,
    height: int,
    punch_ins: list[PunchInCue] | None = None,
    callouts: list[CalloutCue] | None = None,
    *,
    include_captions: bool = True,
    graphic_cues: list[GraphicCue] | None = None,
    editorial_profile: EditorialProfile | None = None,
    opening_title: str = "",
) -> str:
    profile = editorial_profile or EditorialProfile()
    podcast_style = profile.visual_treatment == "podcast_monochrome"
    active_cues = [] if podcast_style else cues
    active_punch_ins = [] if podcast_style else (punch_ins or [])
    active_callouts = [] if podcast_style else (callouts or [])
    active_graphics = [] if podcast_style else (graphic_cues or [])
    treatment_filter = "eq=saturation=0:contrast=1.08," if podcast_style else ""
    filters = [f"[0:v]{treatment_filter}format=yuv420p[base0]"]
    current = "base0"

    # Punch-ins remain supported by this low-level renderer for explicit/manual
    # callers, but the automatic /edit production path removes them entirely.
    for index, cue in enumerate(active_punch_ins, start=1):
        start, end = f"{cue.start:.3f}", f"{cue.end:.3f}"
        zoom_width = math.ceil(width * cue.zoom / 2) * 2
        zoom_height = math.ceil(height * cue.zoom / 2) * 2
        fade_out_start = max(cue.start, cue.end - 0.22)
        base_label, zoom_source, zoom_label, output_label = (
            f"pbase{index}", f"pzoomsrc{index}", f"pzoom{index}", f"punch{index}"
        )
        filters.append(f"[{current}]split=2[{base_label}][{zoom_source}]")
        filters.append(
            f"[{zoom_source}]scale={zoom_width}:{zoom_height}:flags=lanczos,"
            f"crop={width}:{height}:x='min(max(0\\,{cue.focus_x:.4f}*iw-ow/2)\\,iw-ow)':"
            f"y='min(max(0\\,{cue.focus_y:.4f}*ih-oh/2)\\,ih-oh)',format=yuva420p,"
            f"fade=t=in:st={start}:d=0.22:alpha=1,"
            f"fade=t=out:st={fade_out_start:.3f}:d=0.22:alpha=1[{zoom_label}]"
        )
        filters.append(
            f"[{base_label}][{zoom_label}]overlay=0:0:eof_action=pass:repeatlast=0:"
            f"enable='between(t,{start},{end})'[{output_label}]"
        )
        current = output_label

    # Preserve the complete B-roll frame. Landscape/portrait mismatches use a
    # blurred, darkened fill behind a contain-scaled foreground instead of
    # enlarging and cropping away the actual subject.
    for index, cue in enumerate(active_cues, start=1):
        start, end = f"{cue.start:.3f}", f"{cue.end:.3f}"
        duration = f"{cue.end - cue.start:.3f}"
        bg_source, fg_source = f"brbgsrc{index}", f"brfgsrc{index}"
        bg_label, fg_label = f"brbg{index}", f"brfg{index}"
        frame_label, output_label = f"brframe{index}", f"v{index}"
        filters.append(
            f"[{index}:v]trim=duration={duration},setpts=PTS-STARTPTS+{start}/TB,"
            f"split=2[{bg_source}][{fg_source}]"
        )
        filters.append(
            f"[{bg_source}]scale={width}:{height}:force_original_aspect_ratio=increase,"
            f"crop={width}:{height},boxblur=24:2,eq=brightness=-0.30:saturation=0.75,"
            f"setsar=1[{bg_label}]"
        )
        filters.append(
            f"[{fg_source}]scale={width}:{height}:force_original_aspect_ratio=decrease,"
            f"format=yuva420p,pad={width}:{height}:(ow-iw)/2:(oh-ih)/2:color=black@0,"
            f"setsar=1[{fg_label}]"
        )
        filters.append(
            f"[{bg_label}][{fg_label}]overlay=0:0:eof_action=pass:repeatlast=0[{frame_label}]"
        )
        filters.append(
            f"[{current}][{frame_label}]overlay=0:0:eof_action=pass:repeatlast=0:"
            f"enable='between(t,{start},{end})'[{output_label}]"
        )
        current = output_label

    for index, cue in enumerate(active_callouts, start=1):
        safe_font_size = max(
            22, min(48, int(height * 0.026),
                    int((width * 0.82) / (max(1, len(cue.text)) * 0.58)))
        )
        text = _escape_drawtext(cue.text)
        output_label = f"callout{index}"
        filters.append(
            f"[{current}]drawtext=font='Liberation Sans':text='{text}':"
            f"fontcolor=white:fontsize={safe_font_size}:borderw=2:bordercolor=black@0.85:"
            f"box=1:boxcolor=black@0.72:boxborderw=18:"
            f"x=(w-text_w)/2:y=h*0.14:"
            f"enable='between(t,{cue.start:.3f},{cue.end:.3f})'[{output_label}]"
        )
        current = output_label

    # Adaptive graphic treatments are selected from the clip's editorial
    # profile and the planner's transcript-grounded moments.
    theme_by_content = {
        "gaming": "0xFFD84A", "sports": "0xFFD84A",
        "tutorial": "0x58D7F5", "education": "0x58D7F5",
        "business": "0xE9B767", "news": "0xE9B767",
        "documentary": "0xE9B767", "travel": "0xF29A72",
        "vlog": "0xF29A72", "music": "0xF29A72",
        "entertainment": "0xF29A72", "product": "0xA9D6A2",
    }
    accent = theme_by_content.get(profile.content_type, "0xF1F1F1")
    mode = profile.visual_mode
    for index, cue in enumerate(active_graphics, start=1):
        if mode == "instructional":
            panel_x, panel_y, panel_w = int(width * 0.055), int(height * 0.115), int(width * 0.89)
            text_x, align = int(width * 0.105), "left"
            panel_alpha = "black@0.84"
        elif mode == "editorial":
            panel_x, panel_y, panel_w = int(width * 0.075), int(height * 0.16), int(width * 0.85)
            text_x, align = int(width * 0.12), "left"
            panel_alpha = "black@0.78"
        elif mode == "cinematic":
            panel_x, panel_y, panel_w = int(width * 0.08), int(height * 0.19), int(width * 0.84)
            text_x, align = int(width * 0.11), "left"
            panel_alpha = "black@0.58"
        elif mode == "impact":
            panel_x, panel_y, panel_w = int(width * 0.045), int(height * 0.18), int(width * 0.91)
            text_x, align = int(width * 0.08), "center"
            panel_alpha = "black@0.86"
        else:
            panel_x, panel_y, panel_w = int(width * 0.08), int(height * 0.14), int(width * 0.84)
            text_x, align = int(width * 0.11), "center"
            panel_alpha = "black@0.68"
        panel_h = int(height * (0.235 if cue.kind == "step" else 0.205 if cue.detail else 0.155))
        title_size = int(height * (
            0.066 if cue.kind == "stat" else
            0.052 if cue.kind == "impact" else
            0.046 if cue.kind == "quote" else 0.044
        ))
        if profile.energy == "low":
            title_size = int(title_size * 0.88)
        elif profile.energy == "high":
            title_size = int(title_size * 1.08)
        available_width = max(80, panel_w - int(width * 0.16))
        title_size = min(title_size, int(available_width / (max(1, len(cue.headline)) * 0.58)))
        title_size = max(12, min(int(height * 0.075), title_size))
        detail_size = max(12, min(34, int(height * 0.026)))
        if cue.detail:
            detail_size = min(detail_size, int(available_width / (max(1, len(cue.detail)) * 0.56)))
            detail_size = max(12, detail_size)
        title = _escape_drawtext(cue.headline.upper() if cue.kind in {"impact", "stat"} else cue.headline)
        detail = _escape_drawtext(cue.detail) if cue.detail else ""
        enable = f"between(t,{cue.start:.3f},{cue.end:.3f})"
        alpha_expr = f"max(0\\,min(1\\,(t-{cue.start:.3f})/0.18))"
        box_label = f"graphicbox{index}"
        accent_label = f"graphicbar{index}"
        title_label = f"graphictitle{index}"
        filters.append(
            f"[{current}]drawbox=x={panel_x}:y={panel_y}:w={panel_w}:h={panel_h}:"
            f"color={panel_alpha}:t=fill:enable='{enable}'[{box_label}]"
        )
        filters.append(
            f"[{box_label}]drawbox=x={panel_x}:y={panel_y}:w={max(7, int(width * 0.012))}:"
            f"h={panel_h}:color={accent}@0.98:t=fill:enable='{enable}'[{accent_label}]"
        )
        title_y = panel_y + int(height * (0.085 if cue.kind == "step" else 0.035))
        title_x_expr = "(w-text_w)/2" if align == "center" else str(text_x)
        if cue.kind == "quote":
            quote_label = f"graphicquote{index}"
            quote_size = max(34, int(height * 0.09))
            quote_x = panel_x + int(width * 0.018)
            quote_y = panel_y + int(height * 0.012)
            filters.append(
                f"[{accent_label}]drawtext=font='Liberation Sans':text='“':"
                f"fontcolor={accent}:fontsize={quote_size}:x={quote_x}:y={quote_y}:"
                f"enable='{enable}'[{quote_label}]"
            )
            accent_label = quote_label
        elif cue.kind == "step":
            step_label = f"graphicstep{index}"
            step_text = _escape_drawtext(f"STEP {index:02d}")
            filters.append(
                f"[{accent_label}]drawtext=font='Liberation Sans':text='{step_text}':"
                f"fontcolor={accent}:fontsize={detail_size}:x={text_x}:y={panel_y + int(height * 0.015)}:"
                f"enable='{enable}'[{step_label}]"
            )
            accent_label = step_label
        title_colour = accent if cue.kind == "stat" else "white"
        filters.append(
            f"[{accent_label}]drawtext=font='Liberation Sans':text='{title}':"
            f"fontcolor={title_colour}:alpha='{alpha_expr}':fontsize={title_size}:borderw=2:bordercolor=black@0.7:"
            f"x={title_x_expr}:y={title_y}:enable='{enable}'[{title_label}]"
        )
        current = title_label
        if detail:
            detail_label = f"graphicdetail{index}"
            detail_y = panel_y + int(height * (0.16 if cue.kind == "step" else 0.112))
            filters.append(
                f"[{current}]drawtext=font='Liberation Sans':text='{detail}':"
                f"fontcolor={accent}:alpha='{alpha_expr}':fontsize={detail_size}:borderw=1:bordercolor=black@0.65:"
                f"x={title_x_expr}:y={detail_y}:enable='{enable}'[{detail_label}]"
            )
            current = detail_label

    # A single static opening headline uses the existing blurred/safe upper
    # area on portrait podcast canvases. It never moves or changes the source crop.
    safe_title = re.sub(r"\s+", " ", str(opening_title or "")).strip()[:64]
    if safe_title:
        title_text = _escape_drawtext(safe_title.upper())
        title_size = max(22, min(48, int(height * 0.030)))
        title_label = "openingtitle"
        filters.append(
            f"[{current}]drawtext=font='Liberation Sans':text='{title_text}':"
            f"fontcolor=white:fontsize={title_size}:borderw=1:bordercolor=black@0.85:"
            f"box=1:boxcolor=black@0.68:boxborderw=20:"
            f"x=(w-text_w)/2:y=h*0.055:"
            f"enable='between(t,0,2.8)'[{title_label}]"
        )
        current = title_label

    if include_captions:
        filters.append(f"[{current}]subtitles=captions.ass[vout]")
    else:
        filters.append(f"[{current}]null[vout]")
    return ";".join(filters)


def _render_contained_podcast_canvas(
    input_path: Path,
    output_path: Path,
    duration: float,
) -> Path:
    """Fit the complete landscape source inside a blurred 9:16 canvas."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    canvas_width, canvas_height = 720, 1280
    video_filter = (
        f"split=2[bgsrc][fgsrc];"
        f"[bgsrc]scale={canvas_width}:{canvas_height}:force_original_aspect_ratio=increase,"
        f"crop={canvas_width}:{canvas_height},boxblur=24:2,"
        "eq=brightness=-0.30:saturation=0.75,setsar=1[bg];"
        f"[fgsrc]scale={canvas_width}:{canvas_height}:force_original_aspect_ratio=decrease,"
        "format=yuva420p,"
        f"pad={canvas_width}:{canvas_height}:(ow-iw)/2:(oh-ih)/2:color=black@0,"
        "setsar=1[fg];"
        "[bg][fg]overlay=0:0:eof_action=pass:shortest=1,format=yuv420p[vout]"
    )
    command = [
        "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
        "-i", str(input_path),
        "-filter_complex", video_filter,
        "-map", "[vout]", "-map", "0:a?",
        "-t", f"{duration:.3f}",
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "19",
        "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "160k",
        "-movflags", "+faststart", str(output_path),
    ]
    try:
        subprocess.run(command, check=True, capture_output=True, text=True)
    except subprocess.CalledProcessError as exc:
        raise RuntimeError(f"Safe full-source podcast canvas failed: {(exc.stderr or '')[-1200:]}") from exc
    if not output_path.is_file() or output_path.stat().st_size == 0:
        raise RuntimeError("Safe full-source podcast canvas did not produce an output file.")
    return output_path


def prepare_podcast_portrait(
    input_path: Path,
    output_path: Path,
    faces,
    duration: float,
) -> tuple[Path, dict[str, Any]]:
    """Fill 9:16 with speaker footage only when every detected face can stay whole.

    A crop is permitted only when all face detections in each sampled frame fit
    inside it with a safety margin. If not, the existing portrait canvas is
    preserved or the complete landscape source is contained on a blurred
    portrait canvas. The system never guesses a centre crop when face detection
    is missing or cannot safely contain all visible speakers.
    """
    details = probe_video(input_path)
    width, height = details["width"], details["height"]
    ratio = width / max(1, height)

    band = detect_primary_content_band(input_path, duration)
    if band is not None:
        band_y, crop_height = band
        reason = "detected sharp speaker panel inside an existing portrait canvas"
    elif ratio >= 1.05:
        band_y, crop_height = 0, height
        reason = "landscape podcast source"
    else:
        return input_path, {
            "applied": False,
            "reason": "native portrait source has no inset landscape panel; preserved source framing",
            "source_width": width,
            "source_height": height,
            "speaker_tracking": "not needed; native portrait source",
            "face_observations_used": len(faces or ()),
            "safe_face_crop": True,
        }

    crop_height = min(height - band_y, max(2, crop_height))
    crop_width = min(width, int(round(crop_height * 9.0 / 16.0)))
    crop_width -= crop_width % 2
    crop_height -= crop_height % 2
    if crop_width < 2 or crop_height < 2:
        return input_path, {
            "applied": False,
            "reason": "detected crop geometry was too small; preserved the complete source",
            "face_observations_used": len(faces or ()),
            "safe_face_crop": False,
        }

    usable_faces = tuple(faces or ())
    if band is not None:
        band_top = band_y / max(1, height)
        band_bottom = (band_y + crop_height) / max(1, height)
        # Face detections in the blurred duplicate above/below the sharp panel
        # are background artefacts. Keep only detections centred in the panel,
        # then validate their complete face boxes against its vertical bounds.
        usable_faces = tuple(
            face for face in usable_faces
            if band_top <= face.y <= band_bottom
        )

    x_expression = build_face_crop_x_expression(usable_faces, width, crop_width)
    y_expression = build_face_crop_y_expression(
        usable_faces, height, crop_height, preferred_top=band_y
    )
    if x_expression is None or y_expression is None:
        failed_axes = []
        if x_expression is None:
            failed_axes.append("horizontal")
        if y_expression is None:
            failed_axes.append("vertical")
        failure_reason = (
            "safe " + " and ".join(failed_axes) +
            " speaker crop could not be established from primary-face observations"
        )
        if band is not None:
            return input_path, {
                "applied": False,
                "reason": failure_reason + "; preserved the complete original portrait canvas",
                "source_width": width,
                "source_height": height,
                "source_band_y": band_y,
                "source_band_height": crop_height,
                "crop_width": crop_width,
                "speaker_tracking": "safe full-canvas fallback; no face crop",
                "face_observations_used": len(usable_faces),
                "primary_face_tracking": "largest plausible face per sampled frame",
                "horizontal_crop_checked": True,
                "vertical_face_bounds_checked": bool(usable_faces),
                "crop_validation_failure": failed_axes,
                "safe_face_crop": True,
            }
        _render_contained_podcast_canvas(input_path, output_path, duration)
        return output_path, {
            "applied": True,
            "reason": failure_reason + "; contained the complete landscape source on a blurred 9:16 canvas",
            "source_width": width,
            "source_height": height,
            "output_width": 720,
            "output_height": 1280,
            "speaker_tracking": "safe full-source fallback; no face crop",
            "face_observations_used": len(usable_faces),
            "primary_face_tracking": "largest plausible face per sampled frame",
            "horizontal_crop_checked": True,
            "vertical_face_bounds_checked": bool(usable_faces),
            "crop_validation_failure": failed_axes,
            "safe_face_crop": True,
        }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_width, output_height = 720, 1280
    video_filter = (
        f"crop={crop_width}:{crop_height}:x='{x_expression}':y='{y_expression}',"
        f"scale={output_width}:{output_height}:flags=lanczos,setsar=1"
    )
    command = [
        "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
        "-i", str(input_path),
        "-vf", video_filter,
        "-map", "0:v:0", "-map", "0:a?",
        "-t", f"{duration:.3f}",
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "19",
        "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "160k",
        "-movflags", "+faststart", str(output_path),
    ]
    try:
        subprocess.run(command, check=True, capture_output=True, text=True)
    except subprocess.CalledProcessError as exc:
        raise RuntimeError(f"Podcast speaker reframe failed: {(exc.stderr or '')[-1200:]}") from exc
    if not output_path.is_file() or output_path.stat().st_size == 0:
        raise RuntimeError("Podcast speaker reframe did not produce an output file.")

    return output_path, {
        "applied": True,
        "reason": reason,
        "source_width": width,
        "source_height": height,
        "source_band_y": band_y,
        "source_band_height": crop_height,
        "crop_width": crop_width,
        "crop_height": crop_height,
        "output_width": output_width,
        "output_height": output_height,
        "speaker_tracking": "primary-face-aware; horizontal and vertical face/head margins validated; crop shifts only when needed; fixed crop size; no zoom",
        "face_observations_used": len(usable_faces),
        "primary_face_tracking": "largest plausible face per sampled frame",
        "crop_y_expression": y_expression,
        "vertical_face_bounds_checked": True,
        "safe_face_crop": True,
    }



def render_video(
    input_path: Path,
    broll_paths: dict[str, Path],
    cues: list[BrollCue],
    transcript: list[TranscriptSegment],
    output_path: Path,
    *,
    punch_ins: list[PunchInCue] | None = None,
    callouts: list[CalloutCue] | None = None,
    add_captions: bool = False,
    graphic_cues: list[GraphicCue] | None = None,
    editorial_profile: EditorialProfile | None = None,
    opening_title: str = "",
) -> Path:
    details = probe_video(input_path)
    if details["duration"] <= 0:
        raise ValueError("Input clip duration could not be determined.")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if add_captions:
        caption_style = (
            "podcast"
            if editorial_profile and editorial_profile.visual_treatment == "podcast_monochrome"
            else "karaoke"
        )
        write_ass_captions(
            transcript, output_path.parent / "captions.ass",
            details["width"], details["height"], style=caption_style,
        )

    selected_cues, selected_paths = [], []
    for cue in cues:
        asset_path = broll_paths.get(cue.asset_id)
        if asset_path and asset_path.is_file():
            selected_cues.append(cue)
            selected_paths.append(asset_path)

    command = ["ffmpeg", "-hide_banner", "-y", "-i", str(input_path)]
    for path in selected_paths:
        command.extend(["-i", str(path)])
    command.extend([
        "-filter_complex", build_filter_complex(
            selected_cues, details["width"], details["height"],
            punch_ins=punch_ins, callouts=callouts, include_captions=add_captions,
            graphic_cues=graphic_cues, editorial_profile=editorial_profile,
            opening_title=opening_title,
        ),
        "-map", "[vout]", "-map", "0:a?", "-t", f"{details['duration']:.3f}",
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "19",
        "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "160k",
        "-movflags", "+faststart",
    ])
    if details["has_audio"]:
        command.extend(["-af", "loudnorm=I=-16:TP=-1.5:LRA=11"])
    command.append(str(output_path))
    subprocess.run(command, check=True, cwd=str(output_path.parent))
    if not output_path.is_file() or output_path.stat().st_size == 0:
        raise RuntimeError("FFmpeg did not produce a rendered output.")
    return output_path


def create_r2_client():
    import boto3
    from botocore.config import Config

    account_id = os.environ.get("R2_ACCOUNT_ID", "").strip()
    access_key = os.environ.get("R2_ACCESS_KEY_ID", "").strip()
    secret_key = os.environ.get("R2_SECRET_ACCESS_KEY", "").strip()
    missing = [name for name, value in (
        ("R2_ACCOUNT_ID", account_id), ("R2_ACCESS_KEY_ID", access_key),
        ("R2_SECRET_ACCESS_KEY", secret_key),
    ) if not value]
    if missing:
        raise RuntimeError("Missing required environment variables: " + ", ".join(missing))
    return boto3.client(
        "s3",
        endpoint_url=f"https://{account_id}.r2.cloudflarestorage.com",
        aws_access_key_id=access_key,
        aws_secret_access_key=secret_key,
        region_name="auto",
        config=Config(signature_version="s3v4", connect_timeout=20, read_timeout=180,
                      retries={"mode": "standard", "total_max_attempts": 5}),
    )


def process_r2_clip(
    clip_key: str,
    job_id: str,
    *,
    catalog_key: str = "broll/catalog.json",
    output_prefix: str = "edited",
    model: str = "qwen3:4b-instruct-2507-q4_K_M",
    whisper_model: str = "small",
    ollama_url: str = "http://127.0.0.1:11434",
    caption_mode: str = "auto",
    vision_model: str = "qwen3-vl:2b",
    visual_treatment: str = "auto",
    edit_preset: str = "standard",
    campaign_brief: str = "",
) -> dict[str, Any]:
    clip_key = clip_key.strip()
    if not clip_key or clip_key.startswith("/") or ".." in clip_key.split("/"):
        raise ValueError("clip_key must be a relative R2 key without '..' path parts.")
    if not clip_key.startswith("jobs/"):
        raise ValueError("Source clip key must be inside the original jobs/ prefix.")
    if PurePosixPath(clip_key).suffix.lower() != ".mp4":
        raise ValueError("Source clip must be an MP4 object.")
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,80}", str(job_id)):
        raise ValueError("job_id may contain only letters, numbers, underscores, and hyphens.")
    if not catalog_key.startswith("broll/") or ".." in catalog_key.split("/"):
        raise ValueError("catalog_key must be a relative object key inside broll/.")
    if output_prefix.strip("/") != "edited":
        raise ValueError("Output prefix is fixed to edited/ to protect original clip objects.")
    if caption_mode not in {"auto", "preserve", "force"}:
        raise ValueError("caption_mode must be one of: auto, preserve, force.")
    if visual_treatment not in {"auto", "standard", "podcast_monochrome"}:
        raise ValueError("visual_treatment must be auto, standard, or podcast_monochrome.")

    if edit_preset not in {"standard", "social_shortform", "viral_shortform"}:
        raise ValueError("edit_preset must be standard, social_shortform, or viral_shortform.")
    if edit_preset == "social_shortform":
        campaign_brief = validate_campaign_brief(campaign_brief)
    elif edit_preset == "viral_shortform":
        campaign_brief = ""

    shortform_preset = edit_preset in {"social_shortform", "viral_shortform"}

    bucket = os.environ.get("R2_BUCKET", "telegram-video-clipper-uploads").strip()
    client = create_r2_client()
    with tempfile.TemporaryDirectory(prefix="video-editor-") as temp_dir:
        workdir = Path(temp_dir)
        clip_path = workdir / "input" / PurePosixPath(clip_key).name
        clip_path.parent.mkdir(parents=True, exist_ok=True)
        client.download_file(bucket, clip_key, str(clip_path))
        if not clip_path.is_file() or clip_path.stat().st_size == 0:
            raise RuntimeError(f"R2 download was empty: {clip_key}")

        source_details = probe_video(clip_path)
        details = source_details
        if source_details["has_audio"]:
            transcript, language = transcribe_video(clip_path, whisper_model)
        else:
            transcript, language = [], None
        if shortform_preset and transcript:
            # Correct the exact, high-confidence "click like headline(s)"
            # Whisper confusion before either cut selection or caption timing.
            transcript = correct_social_shortform_asr_phrases(transcript)

        shortform_cut_manifest: dict[str, Any] | None = None
        shortform_source: Path | None = None
        if shortform_preset:
            if not transcript:
                raise RuntimeError("A 35–60 second short-form cut needs spoken dialogue; no usable speech was detected.")
            if edit_preset == "social_shortform" and language and str(language).lower().split("-")[0] != "en":
                raise RuntimeError(
                    f"Tight campaign cut currently burns captions in the source language ({language}); "
                    "this preset requires English source speech for English captions."
                )
            shortform_cut = create_social_cut_plan(
                transcript, source_details["duration"], model=model, ollama_url=ollama_url,
                campaign_brief=campaign_brief if edit_preset == "social_shortform" else "",
            )
            filler_words_removed_count = sum(
                1 for segment in transcript for word in segment.words if _is_filler_word(word.text)
                and shortform_cut.start <= word.start and word.end <= shortform_cut.end
            )
            if edit_preset == "viral_shortform":
                # The reference edit keeps one coherent continuous performance.
                # Do not create extra jump cuts by compacting natural pauses or
                # removing conversational fillers from viral podcast moments.
                speech_ranges = [(shortform_cut.start, shortform_cut.end)]
                compacted_duration = shortform_cut.end - shortform_cut.start
                fillers_removed = False
                tightening_applied = False
            else:
                # Preserve the established campaign-shortform tightening path.
                speech_ranges = build_speech_edit_ranges(
                    transcript, shortform_cut.start, shortform_cut.end,
                    max_pause_seconds=0.85, retained_pause_seconds=0.18,
                    remove_fillers=True,
                )
                compacted_duration = sum(end_time - start_time for start_time, end_time in speech_ranges)
                fillers_removed = True
                tightening_applied = True
                if compacted_duration < 35.0:
                    speech_ranges = [(shortform_cut.start, shortform_cut.end)]
                    compacted_duration = shortform_cut.end - shortform_cut.start
                    fillers_removed = False
                    tightening_applied = False
            if not 35.0 <= compacted_duration <= 60.0:
                raise RuntimeError(
                    f"The selected short-form cut would render to {compacted_duration:.1f}s; expected 35–60 seconds."
                )

            shortform_source = workdir / "input" / "shortform-source.mp4"
            render_compacted_speech_video(clip_path, shortform_source, speech_ranges)
            transcript = remap_transcript_to_edit_ranges(
                transcript, speech_ranges, remove_fillers=fillers_removed,
            )
            details = probe_video(shortform_source)
            if not transcript:
                raise RuntimeError("No captionable speech remained after tightening the selected passage.")
            if not 35.0 <= details["duration"] <= 60.0:
                raise RuntimeError(
                    f"Rendered short-form cut is {details['duration']:.1f}s; expected 35–60 seconds."
                )
            shortform_cut_manifest = {
                **shortform_cut.to_dict(),
                "selection_mode": "campaign" if edit_preset == "social_shortform" else "viral_moment",
                "campaign_brief": campaign_brief if edit_preset == "social_shortform" else None,
                "source_duration_seconds": round(source_details["duration"], 3),
                "selected_source_duration_seconds": round(shortform_cut.end - shortform_cut.start, 3),
                "rendered_duration_seconds": round(details["duration"], 3),
                "speech_ranges": [
                    {"start": round(range_start, 3), "end": round(range_end, 3)}
                    for range_start, range_end in speech_ranges
                ],
                "long_pauses_compacted": tightening_applied,
                "sentence_boundaries_enforced": True,
                "obvious_fillers_removed": fillers_removed,
                "fillers_removed_count": filler_words_removed_count if fillers_removed else 0,
            }

        if edit_preset == "social_shortform":
            # Keep the existing campaign cut's deliberately minimal visual
            # treatment and independent campaign relevance gate unchanged.
            assets = []
            visual_analysis = analyze_video(
                shortform_source, details["duration"], model=vision_model, ollama_url=ollama_url
            )
            selected_visual_treatment = "standard" if visual_treatment == "auto" else visual_treatment
            plan = EditPlan(
                title=shortform_cut_manifest["focus"][:100] or "Tight social cut",
                broll_cues=(),
                punch_ins=(),
                callouts=(),
                rejected_cues=(),
                editorial_profile=EditorialProfile(
                    content_type=shortform_cut_manifest["content_type"],
                    visual_mode="minimal",
                    energy="high",
                    rationale=shortform_cut_manifest["reason"],
                    visual_treatment=selected_visual_treatment,
                ),
                graphic_cues=(),
            )
        else:
            # A viral short is cut first, then receives the same full editorial
            # pass as a standard edit: rights-cleared B-roll, a subtle punch-in,
            # transcript-grounded callouts/graphics and the chosen visual look.
            assets = load_broll_catalog(client, bucket, catalog_key)
            analysis_source = shortform_source if shortform_source is not None else clip_path
            visual_analysis = analyze_video(
                analysis_source, details["duration"], model=vision_model, ollama_url=ollama_url
            )
            plan = create_edit_plan(
                transcript, details["duration"], assets, model=model, ollama_url=ollama_url,
                visual_context=visual_analysis.planner_context(),
            )

        if visual_treatment != "auto":
            plan = replace(
                plan,
                editorial_profile=replace(
                    plan.editorial_profile, visual_treatment=visual_treatment
                ),
            )
        # Static framing is the pipeline default. AI-suggested punch-ins and
        # face-centred crop shifts are discarded; source camera cuts remain.
        plan = replace(plan, punch_ins=())
        if plan.editorial_profile.visual_treatment == "podcast_monochrome":
            # The reference style relies on shot framing and compact captions,
            # not extra cutaways or the general-purpose graphic system.
            plan = replace(
                plan, broll_cues=(), punch_ins=(), callouts=(), graphic_cues=()
            )
        # No face tracking or dynamic crop is applied for the other treatments.
        # B-roll, transcript-grounded callouts and graphics remain available.

        broll_paths: dict[str, Path] = {}
        for cue in plan.broll_cues:
            asset = next(item for item in assets if item.asset_id == cue.asset_id)
            path = workdir / "broll" / f"{asset.asset_id}{PurePosixPath(asset.key).suffix}"
            path.parent.mkdir(parents=True, exist_ok=True)
            client.download_file(bucket, asset.key, str(path))
            if not path.is_file() or path.stat().st_size == 0:
                raise RuntimeError(f"Selected B-roll asset download was empty: {asset.asset_id}")
            broll_paths[asset.asset_id] = path

        render_source = shortform_source if shortform_source is not None else clip_path
        portrait_reframe = {
            "applied": False, "reason": "standard treatment selected"
        }
        if plan.editorial_profile.visual_treatment == "podcast_monochrome":
            render_source, portrait_reframe = prepare_podcast_portrait(
                render_source, workdir / "input" / "podcast-monochrome-source.mp4",
                visual_analysis.faces, details["duration"],
            )
        if edit_preset == "social_shortform":
            add_captions = bool(transcript)
            caption_decision = "forced_english_captions_for_social_shortform"
        else:
            # Viral edits receive "auto" from Telegram by default, preserving
            # existing subtitles. Explicit workflow overrides remain available.
            add_captions, caption_decision = resolve_caption_policy(
                caption_mode, render_source, details["duration"],
                has_transcript=bool(transcript),
            )
        output_name = f"{clip_path.stem}.edited.mp4"
        output_path = workdir / "output" / output_name
        output_path.parent.mkdir(parents=True, exist_ok=True)
        render_video(
            render_source, broll_paths, list(plan.broll_cues), transcript, output_path,
            punch_ins=list(plan.punch_ins), callouts=list(plan.callouts),
            add_captions=add_captions, graphic_cues=list(plan.graphic_cues),
            editorial_profile=plan.editorial_profile,
            opening_title=plan.title if edit_preset == "viral_shortform" else "",
        )
        output_key = f"edited/{job_id}/{output_name}"
        if output_key == clip_key:
            raise RuntimeError("Output key unexpectedly matches the source key.")

        manifest = {
            "source_key": clip_key, "output_key": output_key,
            "edit_preset": edit_preset,
            "source_duration_seconds": round(source_details["duration"], 3),
            "duration_seconds": round(details["duration"], 3), "language": language,
            "social_cut": shortform_cut_manifest if edit_preset == "social_shortform" else None,
            "shortform_cut": shortform_cut_manifest,
            "model": model, "vision_model": vision_model,
            "visual_analysis": visual_analysis.to_dict(),
            "whisper_model": whisper_model, "title": plan.title,
            "editorial_profile": plan.editorial_profile.to_dict(),
            "portrait_reframe": portrait_reframe,
            "framing_policy": "static_source_framing_no_zoom_no_face_tracking",
            "opening_title": plan.title if edit_preset == "viral_shortform" else None,
            "graphic_cues": [cue.to_dict() for cue in plan.graphic_cues],
            "caption_mode": caption_mode, "caption_decision": caption_decision,
            "broll_cues": [asdict(cue) for cue in plan.broll_cues],
            "punch_ins": [asdict(cue) for cue in plan.punch_ins],
            "callouts": [asdict(cue) for cue in plan.callouts],
            "rejected_cues": list(plan.rejected_cues),
            "broll_asset_sources": {
                cue.asset_id: {
                    "source_url": next(a.source_url for a in assets if a.asset_id == cue.asset_id),
                    "license": next(a.license for a in assets if a.asset_id == cue.asset_id),
                } for cue in plan.broll_cues
            },
        }
        client.upload_file(str(output_path), bucket, output_key, ExtraArgs={"ContentType": "video/mp4"})
        manifest_key = f"edited/{job_id}/edit-plan.json"
        client.put_object(
            Bucket=bucket, Key=manifest_key,
            Body=json.dumps(manifest, ensure_ascii=False, indent=2).encode("utf-8"),
            ContentType="application/json",
        )
        return {
            "source_key": clip_key, "output_key": output_key, "manifest_key": manifest_key,
            "title": plan.title, "edit_preset": edit_preset,
            "social_cut": shortform_cut_manifest if edit_preset == "social_shortform" else None,
            "shortform_cut": shortform_cut_manifest,
            "broll_count": len(plan.broll_cues),
            "punch_in_count": len(plan.punch_ins), "callout_count": len(plan.callouts),
            "graphic_count": len(plan.graphic_cues),
            "content_type": plan.editorial_profile.content_type,
            "visual_treatment": plan.editorial_profile.visual_treatment,
            "portrait_reframe": portrait_reframe,
            "framing_policy": "static_source_framing_no_zoom_no_face_tracking",
            "visual_mode": plan.editorial_profile.visual_mode,
            "caption_decision": caption_decision,
            "visual_status": visual_analysis.vision_status,
            "visual_frames_count": len(visual_analysis.frames),
            "face_observations_count": len(visual_analysis.faces),
            "scene_changes_count": len(visual_analysis.scene_changes),
            "visual_warnings": list(visual_analysis.warnings),
            "editorial_rationale": plan.editorial_profile.rationale,
            "broll_cues": [asdict(cue) for cue in plan.broll_cues],
            "punch_ins": [asdict(cue) for cue in plan.punch_ins],
            "callouts": [asdict(cue) for cue in plan.callouts],
            "graphic_cues": [cue.to_dict() for cue in plan.graphic_cues],
            "rejected_cues": list(plan.rejected_cues),
            "duration_seconds": round(details["duration"], 3),
        }
