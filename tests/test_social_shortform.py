import json
import shutil
import subprocess

import pytest

from video_editor.engine import (
    TranscriptSegment,
    TranscriptWord,
    build_speech_edit_ranges,
    create_social_cut_plan,
    probe_video,
    remap_transcript_to_edit_ranges,
    render_compacted_speech_video,
    validate_social_cut_plan,
)


def _long_transcript():
    words = [
        TranscriptWord(0.0, 0.35, "The"),
        TranscriptWord(0.35, 0.75, "like"),
        TranscriptWord(0.75, 1.25, "button"),
        TranscriptWord(1.25, 1.65, "changes"),
    ]
    # A single continuous speech segment gives the test a valid 40–60s window.
    for index in range(4, 48):
        start = 1.65 + (index - 3) * 1.0
        words.append(TranscriptWord(start, start + 0.55, f"word{index}"))
    return [
        TranscriptSegment(
            0.0, 49.0, "The like button changes " + " ".join(w.text for w in words[4:]),
            tuple(words),
        )
    ]


def test_social_cut_validation_snaps_to_words_and_requires_a_grounded_opening_hook():
    transcript = _long_transcript()
    plan = validate_social_cut_plan(
        {
            "start": 0.1,
            "end": 48.8,
            "hook_quote": "The like button changes",
            "focus": "How likes reinforce behaviour",
            "reason": "A single, self-contained social psychology argument.",
            "content_type": "interview",
        },
        transcript,
        source_duration=55.0,
    )
    assert plan.start == 0.0
    assert 40.0 <= plan.end - plan.start <= 60.0
    assert plan.hook_quote == "The like button changes"


def test_social_cut_validation_rejects_an_invented_hook():
    with pytest.raises(ValueError, match="exact transcript phrase"):
        validate_social_cut_plan(
            {
                "start": 0.0,
                "end": 45.0,
                "hook_quote": "The platform controls your brain",
                "focus": "Social media",
            },
            _long_transcript(),
            source_duration=55.0,
        )


def test_social_cut_validation_repairs_an_exact_but_late_hook_with_actual_opening_words():
    transcript = _long_transcript()
    plan = validate_social_cut_plan(
        {
            "start": 0.1,
            "end": 48.8,
            # This is genuine transcript text, but it occurs well after the
            # selected cut begins. The editor should use the actual opening.
            "hook_quote": "word20 word21 word22",
            "focus": "How likes reinforce behaviour",
            "reason": "One coherent argument.",
            "content_type": "interview",
        },
        transcript,
        source_duration=55.0,
    )
    assert plan.hook_quote == "The like button changes word4 word5"


def test_social_cut_validation_rejects_a_passage_outside_duration_limits():
    with pytest.raises(ValueError, match="40–60 seconds"):
        validate_social_cut_plan(
            {
                "start": 0.0,
                "end": 30.0,
                "hook_quote": "The like button",
            },
            _long_transcript(),
            source_duration=55.0,
        )


def test_speech_edit_ranges_remove_clear_fillers_and_compact_long_pauses():
    transcript = [
        TranscriptSegment(
            0.0, 5.0, "This is um important after a pause.",
            (
                TranscriptWord(0.0, 0.2, "This"),
                TranscriptWord(0.2, 0.4, "is"),
                TranscriptWord(0.4, 0.7, "um"),
                TranscriptWord(0.9, 1.4, "important"),
                TranscriptWord(3.0, 3.5, "after"),
                TranscriptWord(3.6, 4.0, "a"),
                TranscriptWord(4.0, 4.5, "pause."),
            ),
        )
    ]
    ranges = build_speech_edit_ranges(transcript, 0.0, 5.0)
    assert len(ranges) == 3
    assert ranges[0][1] < 0.5
    assert ranges[1][1] - ranges[1][0] < 0.8
    assert ranges[2][0] > 2.8


def test_transcript_is_remapped_to_compacted_timeline_without_filler_words():
    transcript = [
        TranscriptSegment(
            0.0, 5.0, "This is um important after a pause.",
            (
                TranscriptWord(0.0, 0.2, "This"),
                TranscriptWord(0.2, 0.4, "is"),
                TranscriptWord(0.4, 0.7, "um"),
                TranscriptWord(0.9, 1.4, "important"),
                TranscriptWord(3.0, 3.5, "after"),
                TranscriptWord(3.6, 4.0, "a"),
                TranscriptWord(4.0, 4.5, "pause."),
            ),
        )
    ]
    ranges = build_speech_edit_ranges(transcript, 0.0, 5.0)
    remapped = remap_transcript_to_edit_ranges(transcript, ranges)
    text = " ".join(segment.text for segment in remapped)
    assert text == "This is important after a pause."
    all_words = [word for segment in remapped for word in segment.words]
    assert min(word.start for word in all_words) >= 0
    assert max(word.end for word in all_words) <= sum(end - start for start, end in ranges) + 0.01
    assert [word.start for word in all_words] == sorted(word.start for word in all_words)


def test_social_cut_planner_uses_local_ollama_and_validates_the_returned_json(monkeypatch):
    transcript = _long_transcript()
    payload = {
        "start": 0.0,
        "end": 48.8,
        "hook_quote": "The like button changes",
        "focus": "Like-button psychology",
        "reason": "The opening argument is self-contained and stays on one idea.",
        "content_type": "interview",
    }

    class FakeResponse:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def read(self):
            return json.dumps({"message": {"content": json.dumps(payload)}}).encode("utf-8")

    def fake_urlopen(request, timeout):
        body = json.loads(request.data.decode("utf-8"))
        prompt = json.loads(body["messages"][1]["content"])
        assert prompt["target_duration_seconds"] == {"minimum": 40, "maximum": 60}
        assert "The like button" in prompt["transcript"]
        return FakeResponse()

    monkeypatch.setattr("video_editor.engine.urllib.request.urlopen", fake_urlopen)
    plan = create_social_cut_plan(transcript, 55.0)
    assert plan.focus == "Like-button psychology"
    assert plan.content_type == "interview"


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="FFmpeg is not installed")
def test_speech_compactor_applies_identical_cuts_to_video_and_audio(tmp_path):
    source = tmp_path / "source.mp4"
    output = tmp_path / "compacted.mp4"
    subprocess.run(
        [
            "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
            "-f", "lavfi", "-i", "testsrc2=size=360x640:rate=24:duration=4.5",
            "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=44100:duration=4.5",
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac",
            "-shortest", str(source),
        ],
        check=True,
        capture_output=True,
    )

    render_compacted_speech_video(source, output, [(0.0, 1.2), (2.8, 4.0)])
    details = probe_video(output)
    assert details["width"] == 360
    assert details["height"] == 640
    assert details["has_audio"] is True
    assert 2.3 <= details["duration"] <= 2.6
