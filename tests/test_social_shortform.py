import json
from pathlib import Path

import video_editor.engine as engine
import shutil
import subprocess

import pytest

from video_editor.engine import (
    TranscriptSegment,
    TranscriptWord,
    align_social_cut_to_sentence_boundaries,
    build_speech_edit_ranges,
    correct_social_shortform_asr_phrases,
    create_social_cut_plan,
    probe_video,
    remap_transcript_to_edit_ranges,
    render_compacted_speech_video,
    validate_social_cut_plan,
    audit_campaign_relevance,
    audit_shortform_story_arc,
    validate_campaign_brief,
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
    words[-1] = TranscriptWord(words[-1].start, words[-1].end, words[-1].text + ".")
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


def test_social_cut_skips_an_incomplete_opening_and_trims_an_unfinished_ending():
    words = [
        TranscriptWord(0.00, 0.25, "on,"),
        TranscriptWord(0.25, 0.50, "it's"),
        TranscriptWord(0.50, 0.85, "really"),
        TranscriptWord(0.85, 1.05, "what"),
        TranscriptWord(1.05, 1.20, "it"),
        TranscriptWord(1.20, 1.35, "is"),
        TranscriptWord(1.35, 1.50, "up."),
    ]
    opening = "And then they also realize that the advertising model wanted certainty on behavior."
    tokens = opening.split()
    time = 1.55
    for index, token in enumerate(tokens):
        words.append(TranscriptWord(time, time + 0.28, token))
        time += 0.30
    # A long, continuous argument ending with a complete sentence.
    fillers = [f"point{index}" for index in range(120)]
    for token in fillers:
        words.append(TranscriptWord(time, time + 0.25, token))
        time += 0.27
    closing = "force these companies to do good and do what's right."
    for token in closing.split():
        words.append(TranscriptWord(time, time + 0.25, token))
        time += 0.27
    # The model's chosen cut includes the following unfinished clause.
    words.extend([
        TranscriptWord(time, time + 0.25, "then,"),
        TranscriptWord(time + 0.27, time + 0.52, "then"),
        TranscriptWord(time + 0.54, time + 0.78, "there's"),
    ])
    transcript = [TranscriptSegment(
        0.0, time + 1.0,
        "on it's really what it is up. " + opening + " " + " ".join(fillers) + " "
        + closing + " then then there's",
        tuple(words),
    )]
    plan = validate_social_cut_plan(
        {
            "start": 0.0,
            "end": time + 0.75,
            "hook_quote": "on it's really what it is",
            "focus": "Advertising incentives and oversight",
            "reason": "A complete argument with a finished conclusion.",
            "content_type": "interview",
        },
        transcript,
        source_duration=time + 1.0,
    )
    assert plan.start == pytest.approx(1.55)
    assert plan.end == pytest.approx(words[-4].end)
    assert plan.hook_quote.startswith("And then they also realize")
    assert 35.0 <= plan.end - plan.start <= 60.0


def test_sentence_aligner_uses_segment_text_punctuation_when_word_tokens_omit_it():
    words = [
        TranscriptWord(0.0, 0.25, "on"),
        TranscriptWord(0.25, 0.5, "it's"),
        TranscriptWord(0.5, 0.8, "really"),
        TranscriptWord(0.8, 1.0, "what"),
        TranscriptWord(1.0, 1.2, "it"),
        TranscriptWord(1.2, 1.4, "is"),
    ]
    opening = "And then they also realize that the advertising model wanted certainty on behavior"
    time = 1.5
    for token in opening.split():
        words.append(TranscriptWord(time, time + 0.25, token))
        time += 0.27
    middle = [f"argument{index}" for index in range(120)]
    for token in middle:
        words.append(TranscriptWord(time, time + 0.25, token))
        time += 0.27
    closing = "force these companies to do good and do what's right"
    for token in closing.split():
        words.append(TranscriptWord(time, time + 0.25, token))
        time += 0.27
    words.extend([
        TranscriptWord(time, time + 0.25, "then"),
        TranscriptWord(time + 0.27, time + 0.52, "then"),
        TranscriptWord(time + 0.54, time + 0.78, "there's"),
    ])

    segment_text = (
        "on it's really what it is. " + opening + ". "
        + " ".join(middle) + ". " + closing + ". then then there's"
    )
    transcript = [TranscriptSegment(0.0, time + 1.0, segment_text, tuple(words))]
    start, end = align_social_cut_to_sentence_boundaries(
        transcript, proposed_start=0.0, proposed_end=time + 0.75,
    )
    assert start == pytest.approx(1.5)
    assert end == pytest.approx(words[-4].end)
    assert 35.0 <= end - start <= 60.0


def test_sentence_aligner_uses_speech_pauses_when_whisper_has_no_punctuation():
    words = [
        TranscriptWord(0.0, 0.3, "on"),
        TranscriptWord(0.3, 0.6, "it's"),
        TranscriptWord(0.6, 0.9, "really"),
    ]
    time = 1.2
    opening = "And then they also realize that the advertising model wanted certainty on behavior"
    for token in opening.split():
        words.append(TranscriptWord(time, time + 0.25, token))
        time += 0.27
    # Speech continues for over 35 seconds, with a sentence-level pause after
    # the final complete thought and before a lower-case continuation.
    for index in range(140):
        token = f"argument{index}"
        words.append(TranscriptWord(time, time + 0.22, token))
        time += 0.24
    closing = "force these companies to do good and do what's right"
    for token in closing.split():
        words.append(TranscriptWord(time, time + 0.25, token))
        time += 0.27
    end_of_sentence = words[-1].end
    words.append(TranscriptWord(time + 0.55, time + 0.8, "then"))
    words.append(TranscriptWord(time + 0.82, time + 1.05, "then"))
    words.append(TranscriptWord(time + 1.07, time + 1.3, "there's"))
    transcript = [
        TranscriptSegment(0.0, time + 1.5, " ".join(w.text for w in words), tuple(words))
    ]
    start, end = align_social_cut_to_sentence_boundaries(
        transcript, proposed_start=0.0, proposed_end=time + 1.3,
    )
    assert start == pytest.approx(1.2)
    assert end == pytest.approx(end_of_sentence)
    assert 35.0 <= end - start <= 60.0


def test_sentence_aligner_accepts_lowercase_asr_words_after_segment_text_punctuation():
    words = [
        TranscriptWord(0.0, 0.3, "on"),
        TranscriptWord(0.3, 0.6, "it's"),
        TranscriptWord(0.6, 0.9, "really"),
    ]
    time = 1.2
    opening = ["the", "platform", "changes", "how", "people", "think"]
    for token in opening:
        words.append(TranscriptWord(time, time + 0.25, token))
        time += 0.27
    argument = [f"argument{index}" for index in range(135)]
    for token in argument:
        words.append(TranscriptWord(time, time + 0.25, token))
        time += 0.27
    words.append(TranscriptWord(time, time + 0.25, "right"))
    segment_text = (
        "on it's really. the platform changes how people think. "
        + " ".join(argument)
        + " right."
    )
    transcript = [TranscriptSegment(0.0, time + 0.3, segment_text, tuple(words))]

    start, end = align_social_cut_to_sentence_boundaries(
        transcript, proposed_start=0.0, proposed_end=time + 0.25,
    )

    assert start == pytest.approx(1.2)
    assert 35.0 <= end - start <= 60.0


def test_sentence_aligner_uses_lowercase_words_after_a_real_speech_pause():
    leading_words = (
        TranscriptWord(0.0, 0.25, "this"),
        TranscriptWord(0.25, 0.5, "is"),
        TranscriptWord(0.5, 0.75, "an"),
        TranscriptWord(0.75, 1.0, "unfinished"),
    )
    words = []
    time = 1.65
    for token in ["the", "platform", "changes", "how", "people", "think"]:
        words.append(TranscriptWord(time, time + 0.25, token))
        time += 0.27
    argument = [f"thought{index}" for index in range(135)]
    for token in argument:
        words.append(TranscriptWord(time, time + 0.25, token))
        time += 0.27
    words.append(TranscriptWord(time, time + 0.25, "clearly."))
    transcript = [
        TranscriptSegment(0.0, 1.0, "this is an unfinished", leading_words),
        TranscriptSegment(
            1.65, time + 0.3, " ".join(word.text for word in words), tuple(words)
        ),
    ]

    start, end = align_social_cut_to_sentence_boundaries(
        transcript, proposed_start=0.0, proposed_end=time + 0.25,
    )

    assert start == pytest.approx(1.65)
    assert 35.0 <= end - start <= 60.0


def test_social_cut_hook_recovery_uses_aligned_words_outside_the_original_proposal():
    words = [TranscriptWord(0.0, 0.2, "the")]

    # The planner proposes a passage from 10–50s, but that region has no
    # sentence-safe opening. The aligner must move forward to the next clean
    # sentence at 52s, which sits outside the original proposed time window.
    time = 10.0
    index = 0
    while time < 49.5:
        words.append(TranscriptWord(time, time + 0.18, f"continuation{index}"))
        time += 0.25
        index += 1

    # A clean sentence begins after a natural pause and ends 38+ seconds later.
    time = 52.0
    for token in ["And", "then", "they", "also", "realize", "that"]:
        words.append(TranscriptWord(time, time + 0.20, token))
        time += 0.27

    index = 0
    while time < 65.0:
        words.append(TranscriptWord(time, time + 0.20, f"argument{index}"))
        time += 0.27
        index += 1

    words.extend([
        TranscriptWord(time, time + 0.20, "later"),
        TranscriptWord(time + 0.27, time + 0.47, "real"),
        TranscriptWord(time + 0.54, time + 0.74, "phrase"),
    ])
    time += 1.0
    index = 0
    while time < 89.0:
        words.append(TranscriptWord(time, time + 0.20, f"point{index}"))
        time += 0.27
        index += 1
    words.append(TranscriptWord(time, time + 0.25, "right."))

    transcript_text = " ".join(word.text for word in words)
    transcript = [TranscriptSegment(0.0, time + 0.5, transcript_text, tuple(words))]

    plan = validate_social_cut_plan(
        {
            "start": 10.0,
            "end": 50.0,
            # This is a real phrase, but it is later than the aligned opening.
            "hook_quote": "later real phrase",
            "focus": "A coherent argument",
            "reason": "A complete sentence-led passage.",
            "content_type": "interview",
        },
        transcript,
        source_duration=time + 1.0,
    )

    assert plan.start == pytest.approx(52.0)
    assert plan.hook_quote.startswith("And then they also realize")
    assert 35.0 <= plan.end - plan.start <= 60.0


def test_social_shortform_asr_correction_repairs_clickbait_homophone_with_timing():
    transcript = [TranscriptSegment(
        4.0, 8.0, "They use click like headlines.",
        (
            TranscriptWord(4.0, 4.2, "They"),
            TranscriptWord(4.2, 4.4, "use"),
            TranscriptWord(4.5, 4.75, "click"),
            TranscriptWord(4.76, 4.95, "like"),
            TranscriptWord(4.96, 5.35, "headlines."),
        ),
    )]
    corrected = correct_social_shortform_asr_phrases(transcript)
    words = corrected[0].words
    assert [word.text for word in words] == ["They", "use", "clickbait", "headlines."]
    assert words[2].start == pytest.approx(4.5)
    assert words[2].end == pytest.approx(4.95)
    assert corrected[0].text == "They use clickbait headlines."


def test_social_shortform_asr_correction_does_not_change_unrelated_click_like_words():
    transcript = [TranscriptSegment(
        0.0, 2.0, "Click and like the page.",
        (
            TranscriptWord(0.0, 0.2, "Click"),
            TranscriptWord(0.25, 0.45, "and"),
            TranscriptWord(0.5, 0.7, "like"),
            TranscriptWord(0.75, 0.9, "the"),
            TranscriptWord(1.0, 1.3, "page."),
        ),
    )]
    assert correct_social_shortform_asr_phrases(transcript) == transcript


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


def test_social_cut_validation_expands_a_short_model_proposal_to_complete_sentences():
    # The model proposes only the first 30 seconds, but the transcript contains
    # a complete 46-second thought. Alignment should extend to that thought
    # before enforcing the final duration requirement.
    plan = validate_social_cut_plan(
        {
            "start": 0.1,
            "end": 30.0,
            "hook_quote": "The like button changes",
            "focus": "How likes reinforce behaviour",
            "reason": "A complete thought that continues beyond the model's short proposal.",
            "content_type": "interview",
        },
        _long_transcript(),
        source_duration=55.0,
    )
    assert plan.start == pytest.approx(0.0)
    assert 35.0 <= plan.end - plan.start <= 60.0


def test_social_cut_validation_still_rejects_a_source_without_a_35_second_sentence_safe_passage():
    words = [TranscriptWord(0.0, 0.4, "The")]
    for index in range(1, 29):
        words.append(TranscriptWord(float(index), index + 0.4, f"word{index}"))
    words.append(TranscriptWord(29.0, 29.4, "ending."))
    transcript = [TranscriptSegment(
        0.0, 30.0, " ".join(word.text for word in words), tuple(words)
    )]
    with pytest.raises(ValueError, match="35–60 second target"):
        validate_social_cut_plan(
            {
                "start": 0.0,
                "end": 29.4,
                "hook_quote": "The word1",
            },
            transcript,
            source_duration=30.0,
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

    story_review = {
        "complete": True,
        "score": 9,
        "opening_quote": "The like button changes word4 word5",
        "development_quote": "word20 word21 word22 word23 word24 word25 word26 word27",
        "payoff_quote": "word42 word43 word44 word45 word46 word47.",
        "explanation": "The opening identifies the topic, the middle explains it, and the ending resolves the point.",
    }
    calls = []

    class FakeResponse:
        def __init__(self, response_payload):
            self.response_payload = response_payload

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def read(self):
            return json.dumps({
                "message": {"content": json.dumps(self.response_payload)}
            }).encode("utf-8")

    def fake_urlopen(request, timeout):
        body = json.loads(request.data.decode("utf-8"))
        system_prompt = body["messages"][0]["content"]
        prompt = json.loads(body["messages"][1]["content"])
        calls.append((system_prompt, prompt))
        if "VIRAL-MOMENT SELECTION" in system_prompt:
            assert prompt["target_duration_seconds"] == {"minimum": 40, "maximum": 60}
            assert "The like button" in prompt["transcript"]
            assert "strongest potentially shareable passage" in system_prompt
            assert prompt["campaign_brief"] is None
            return FakeResponse(payload)
        assert "independent, strict short-form story-arc editor" in system_prompt
        assert prompt["selected_source_range"]["start_seconds"] == 0.0
        assert "The like button" in prompt["transcript_excerpt"]
        return FakeResponse(story_review)

    monkeypatch.setattr("video_editor.engine.urllib.request.urlopen", fake_urlopen)
    plan = create_social_cut_plan(transcript, 55.0)
    assert len(calls) == 2
    assert plan.focus == "Like-button psychology"
    assert plan.content_type == "interview"
    assert plan.story_arc_score == 9
    assert len(plan.story_arc_evidence_quotes) == 3


def test_story_arc_gate_rejects_a_grammatical_excerpt_that_stops_before_the_payoff(monkeypatch):
    transcript = _long_transcript()
    plan = engine.SocialCutPlan(
        start=0.0,
        end=47.2,
        hook_quote="The like button changes",
        focus="Like-button psychology",
        reason="The proposed section has complete sentences at both edges.",
    )
    assessment = {
        "complete": False,
        "score": 5,
        "opening_quote": "The like button changes word4 word5",
        "development_quote": "word20 word21 word22 word23 word24 word25 word26 word27",
        "payoff_quote": "word42 word43 word44 word45 word46 word47.",
        "explanation": "The excerpt ends before the speaker finishes explaining the point.",
    }

    class FakeResponse:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def read(self):
            return json.dumps({
                "message": {"content": json.dumps(assessment)}
            }).encode("utf-8")

    monkeypatch.setattr(
        "video_editor.engine.urllib.request.urlopen",
        lambda request, timeout: FakeResponse(),
    )
    with pytest.raises(ValueError, match="story-arc gate rejected"):
        audit_shortform_story_arc(plan, transcript)


def test_story_arc_gate_rejects_evidence_that_is_not_in_the_opening_middle_and_payoff_windows(monkeypatch):
    transcript = _long_transcript()
    plan = engine.SocialCutPlan(
        start=0.0,
        end=47.2,
        hook_quote="The like button changes",
        focus="Like-button psychology",
        reason="A proposed self-contained discussion.",
    )
    assessment = {
        "complete": True,
        "score": 9,
        "opening_quote": "The like button changes word4 word5",
        "development_quote": "word20 word21 word22 word23 word24 word25 word26 word27",
        # This is a real quote, but it appears at the opening rather than the payoff.
        "payoff_quote": "The like button changes word4 word5",
        "explanation": "The model claims the clip has a complete arc.",
    }

    class FakeResponse:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def read(self):
            return json.dumps({
                "message": {"content": json.dumps(assessment)}
            }).encode("utf-8")

    monkeypatch.setattr(
        "video_editor.engine.urllib.request.urlopen",
        lambda request, timeout: FakeResponse(),
    )
    with pytest.raises(ValueError, match="payoff_quote is outside"):
        audit_shortform_story_arc(plan, transcript)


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


def _campaign_transcript():
    words = []
    time = 0.0
    opening = [
        "Social", "media", "platforms", "use", "likes", "to", "reinforce",
        "approval", "seeking", "among", "teenagers.",
    ]
    for token in opening:
        words.append(TranscriptWord(time, time + 0.22, token))
        time += 0.25
    for index in range(170):
        token = f"discussion{index}"
        if index == 169:
            token += "."
        words.append(TranscriptWord(time, time + 0.20, token))
        time += 0.25
    text = " ".join(word.text for word in words)
    return [TranscriptSegment(0.0, words[-1].end, text, tuple(words))]


def _campaign_plan_and_brief():
    transcript = _campaign_transcript()
    plan = validate_social_cut_plan(
        {
            "start": 0.0,
            "end": transcript[0].end,
            "hook_quote": "Social media platforms use likes",
            "focus": "How engagement features influence young people's behaviour",
            "reason": "The passage directly addresses engagement design and its effect on teenagers.",
            "content_type": "education",
        },
        transcript,
        source_duration=transcript[0].end + 1.0,
    )
    brief = (
        "Campaign: Youth Digital Wellbeing. Goal: explain how social-media engagement "
        "features affect young people's attention and wellbeing. Audience: teenagers, "
        "parents, and educators. Must communicate: addictive design, reward loops, "
        "or effects on young people. Exclude unrelated company history and stock-market "
        "discussion. CTA: encourage healthier platform design."
    )
    return transcript, plan, brief


def test_campaign_brief_is_required_and_bounded():
    with pytest.raises(ValueError, match="campaign brief is required"):
        validate_campaign_brief("")
    with pytest.raises(ValueError, match="6,000 characters"):
        validate_campaign_brief("x" * 6001)
    assert validate_campaign_brief("Campaign goal: educate parents about youth wellbeing.") == (
        "Campaign goal: educate parents about youth wellbeing."
    )


def test_campaign_relevance_audit_accepts_only_grounded_evidence(monkeypatch):
    transcript, plan, brief = _campaign_plan_and_brief()
    quote = "Social media platforms use likes to reinforce approval seeking among teenagers."

    class FakeResponse:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def read(self):
            payload = {
                "message": {
                    "content": json.dumps({
                        "relevant": True,
                        "score": 9,
                        "supporting_quotes": [quote],
                        "explanation": "The passage directly explains engagement design and its effect on teenagers.",
                    })
                }
            }
            return json.dumps(payload).encode("utf-8")

    def fake_urlopen(request, timeout):
        body = json.loads(request.data.decode("utf-8"))
        prompt = json.loads(body["messages"][1]["content"])
        system_prompt = body["messages"][0]["content"]
        assert prompt["campaign_brief"] == brief
        assert "Social" in prompt["transcript_excerpt"]
        assert "audience field identifies the campaign's intended recipients" in system_prompt
        assert "like/reaction buttons" in system_prompt
        return FakeResponse()

    monkeypatch.setattr("video_editor.engine.urllib.request.urlopen", fake_urlopen)
    reviewed = audit_campaign_relevance(plan, transcript, brief)
    assert reviewed.campaign_relevance_score == 9
    assert reviewed.campaign_evidence_quotes == (quote,)


def test_campaign_relevance_audit_rejects_unrelated_or_unsupported_passage(monkeypatch):
    transcript, plan, brief = _campaign_plan_and_brief()

    class FakeResponse:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def read(self):
            payload = {
                "message": {
                    "content": json.dumps({
                        "relevant": False,
                        "score": 2,
                        "supporting_quotes": [],
                        "explanation": "The passage is mainly unrelated business and acquisition history.",
                    })
                }
            }
            return json.dumps(payload).encode("utf-8")

    monkeypatch.setattr(
        "video_editor.engine.urllib.request.urlopen",
        lambda request, timeout: FakeResponse(),
    )
    with pytest.raises(ValueError, match="Campaign relevance gate rejected"):
        audit_campaign_relevance(plan, transcript, brief)


def test_campaign_aware_social_planner_sends_brief_and_runs_independent_audit(monkeypatch):
    transcript = _campaign_transcript()
    brief = (
        "Campaign: Youth Digital Wellbeing. Goal: explain how social-media engagement "
        "features affect young people's attention and wellbeing. Audience: teenagers, "
        "parents, and educators. Must communicate addictive design or effects on young "
        "people. Exclude unrelated stock and acquisition discussions. CTA: encourage "
        "healthier platform design."
    )
    selection = {
        "suitable": True,
        "start": 0.0,
        "end": transcript[0].end,
        "hook_quote": "Social media platforms use likes",
        "focus": "How engagement features affect young people",
        "reason": "A complete passage directly about youth wellbeing.",
        "content_type": "education",
    }
    evidence = "Social media platforms use likes to reinforce approval seeking among teenagers."
    assessment = {
        "relevant": True,
        "score": 9,
        "supporting_quotes": [evidence],
        "explanation": "The spoken passage directly addresses the campaign objective.",
    }
    story_review = {
        "complete": True,
        "score": 9,
        "opening_quote": "Social media platforms use likes to reinforce approval seeking among teenagers.",
        "development_quote": "discussion60 discussion61 discussion62 discussion63 discussion64 discussion65 discussion66 discussion67",
        "payoff_quote": "discussion150 discussion151 discussion152 discussion153 discussion154 discussion155",
        "explanation": "The passage introduces the design mechanism, develops its effect, and closes the discussion.",
    }
    responses = [selection, story_review, assessment]
    calls = []

    class FakeResponse:
        def __init__(self, payload):
            self.payload = payload

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def read(self):
            return json.dumps({
                "message": {"content": json.dumps(self.payload)}
            }).encode("utf-8")

    def fake_urlopen(request, timeout):
        body = json.loads(request.data.decode("utf-8"))
        user_payload = json.loads(body["messages"][1]["content"])
        calls.append((body["messages"][0]["content"], user_payload))
        return FakeResponse(responses.pop(0))

    monkeypatch.setattr("video_editor.engine.urllib.request.urlopen", fake_urlopen)
    plan = create_social_cut_plan(
        transcript,
        transcript[0].end + 1.0,
        campaign_brief=brief,
    )
    assert len(calls) == 3
    assert "CAMPAIGN-AWARE SELECTION" in calls[0][0]
    assert "The campaign brief, not generic virality" in calls[0][0]
    assert "VIRAL-MOMENT SELECTION" not in calls[0][0]
    assert "Interpret explicit alternatives" in calls[0][0]
    assert "like/reaction buttons" in calls[0][0]
    assert "does NOT require the speaker to" in calls[0][0]
    assert calls[0][1]["campaign_brief"] == brief
    assert calls[0][1]["target_duration_seconds"] == {"minimum": 40, "maximum": 60}
    assert "independent, strict short-form story-arc editor" in calls[1][0]
    assert "selected_source_range" in calls[1][1]
    assert calls[2][1]["campaign_brief"] == brief
    assert plan.story_arc_score == 9
    assert plan.campaign_relevance_score == 9
    assert plan.campaign_evidence_quotes == (evidence,)


def test_campaign_aware_planner_refuses_model_suggestion_when_no_fit_exists(monkeypatch):
    transcript = _campaign_transcript()
    brief = (
        "Campaign: Road Safety. Goal: teach drivers about safe following distance and "
        "speed control. Audience: new drivers. Must communicate safe driving practices. "
        "Exclude social-media and entertainment topics. CTA: drive safely."
    )

    class FakeResponse:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def read(self):
            payload = {
                "message": {"content": json.dumps({
                    "suitable": False,
                    "start": None,
                    "end": None,
                    "reason": "The source contains no road-safety discussion.",
                })}
            }
            return json.dumps(payload).encode("utf-8")

    monkeypatch.setattr(
        "video_editor.engine.urllib.request.urlopen",
        lambda request, timeout: FakeResponse(),
    )
    with pytest.raises(ValueError, match="No campaign-suitable passage"):
        create_social_cut_plan(
            transcript,
            transcript[0].end + 1.0,
            campaign_brief=brief,
        )


def test_sentence_aligner_rejects_split_domain_fragment_as_opening():
    words = [
        TranscriptWord(0.0, 0.2, "they"),
        TranscriptWord(0.25, 0.45, "bought"),
        TranscriptWord(0.5, 0.8, "Paypal"),
        TranscriptWord(0.85, 1.05, "com"),
        TranscriptWord(1.1, 1.3, "and"),
        TranscriptWord(1.35, 1.6, "they"),
    ]
    time = 1.8
    for token in "were supposed to merge after the acquisition was announced".split():
        words.append(TranscriptWord(time, time + 0.20, token))
        time += 0.23
    # A genuine sentence begins after the broken domain continuation.
    time += 0.6
    words.append(TranscriptWord(time, time + 0.22, "The"))
    time += 0.25
    for token in "platform was designed to connect people and share meaningful conversations".split():
        words.append(TranscriptWord(time, time + 0.20, token))
        time += 0.23
    # Give the complete passage enough spoken material to meet the target duration.
    for index in range(160):
        token = f"topic{index}"
        if index == 129:
            token += "."
        words.append(TranscriptWord(time, time + 0.2, token))
        time += 0.23
    transcript_text = (
        "they bought Paypal.com and they were supposed to merge after the acquisition was announced. "
        "The platform was designed to connect people and share meaningful conversations "
        + " ".join(
            f"topic{index}." if index == 129 else f"topic{index}"
            for index in range(160)
        )
    )
    transcript = [TranscriptSegment(
        0.0, words[-1].end, transcript_text, tuple(words)
    )]
    start, end = align_social_cut_to_sentence_boundaries(
        transcript, proposed_start=0.6, proposed_end=words[-1].end
    )
    assert start > 1.5
    assert 35.0 <= end - start <= 60.0



def test_viral_shortform_trims_then_runs_the_full_visual_editor(monkeypatch):
    transcript = _long_transcript()
    client_calls = {"downloads": [], "uploads": [], "objects": []}
    plan_calls = {}
    rendered = {}

    class FakeR2Client:
        def download_file(self, bucket, key, path):
            client_calls["downloads"].append((bucket, key))
            Path(path).write_bytes(b"source")

        def upload_file(self, path, bucket, key, ExtraArgs=None):
            client_calls["uploads"].append((bucket, key, Path(path).read_bytes()))

        def put_object(self, **kwargs):
            client_calls["objects"].append(kwargs)

    class FakeVisualAnalysis:
        faces = ()
        scene_changes = ()
        vision_status = "ok"
        frames = ()
        warnings = ()

        def planner_context(self):
            return {"visual_summary": "a clear talking-head frame"}

        def to_dict(self):
            return {"vision_status": "ok", "frames": [{"summary": "speaker"}]}

    monkeypatch.setattr(engine, "create_r2_client", lambda: FakeR2Client())
    monkeypatch.setattr(
        engine, "probe_video",
        lambda path: {
            "duration": 48.8 if Path(path).name == "shortform-source.mp4" else 120.0,
            "has_audio": True,
            "width": 1080,
            "height": 1920,
        },
    )
    monkeypatch.setattr(engine, "transcribe_video", lambda *args, **kwargs: (transcript, "en"))
    monkeypatch.setattr(
        engine, "create_social_cut_plan",
        lambda rows, duration, **kwargs: (
            plan_calls.update({
                "source_duration": duration,
                "campaign_brief": kwargs.get("campaign_brief"),
            }) or engine.SocialCutPlan(
                start=0.0, end=48.8, hook_quote="The like button changes",
                focus="The surprising effect of a like button",
                reason="A complete and shareable explanation with a clear payoff.",
                content_type="education",
            )
        ),
    )
    def unexpected_speech_compaction(*args, **kwargs):
        raise AssertionError("viral_shortform must preserve continuous source timing and natural pauses")

    monkeypatch.setattr(engine, "build_speech_edit_ranges", unexpected_speech_compaction)
    monkeypatch.setattr(
        engine, "render_compacted_speech_video",
        lambda source, output, ranges: Path(output).write_bytes(b"short"),
    )
    monkeypatch.setattr(engine, "remap_transcript_to_edit_ranges", lambda rows, *args, **kwargs: rows)
    monkeypatch.setattr(engine, "load_broll_catalog", lambda *args, **kwargs: [])
    monkeypatch.setattr(engine, "analyze_video", lambda *args, **kwargs: FakeVisualAnalysis())

    graphic = engine.GraphicCue(
        start=4.0, end=7.0, kind="quote",
        headline="The like button changes", detail="",
        reason="Emphasise the exact opening idea",
    )
    visual_plan = engine.EditPlan(
        title="The like button changes behaviour",
        broll_cues=(),
        punch_ins=(engine.PunchInCue(5.0, 8.0, 1.08, "AI requested emphasis"),),
        callouts=(),
        editorial_profile=engine.EditorialProfile(
            content_type="education", visual_mode="impact", energy="high",
            rationale="The spoken moment carries a clear insight.",
            visual_treatment="standard",
        ),
        graphic_cues=(graphic,),
    )

    def fake_create_edit_plan(rows, duration, assets, **kwargs):
        plan_calls["full_visual_plan_duration"] = duration
        plan_calls["visual_context"] = kwargs.get("visual_context")
        return visual_plan

    monkeypatch.setattr(engine, "create_edit_plan", fake_create_edit_plan)
    caption_calls = []

    def fake_caption_policy(mode, *args, **kwargs):
        caption_calls.append(mode)
        return False, "existing_burned_in_captions_detected"

    monkeypatch.setattr(engine, "resolve_caption_policy", fake_caption_policy)

    def fake_render_video(source, broll_paths, broll_cues, rows, output, **kwargs):
        rendered["source"] = Path(source).name
        rendered["graphics"] = kwargs.get("graphic_cues")
        rendered["captions"] = kwargs.get("add_captions")
        rendered["punch_ins"] = kwargs.get("punch_ins")
        rendered["opening_title"] = kwargs.get("opening_title")
        Path(output).parent.mkdir(parents=True, exist_ok=True)
        Path(output).write_bytes(b"edited")

    monkeypatch.setattr(engine, "render_video", fake_render_video)

    result = engine.process_r2_clip(
        "jobs/job_123/long-highlight.mp4",
        "viral-run-123",
        edit_preset="viral_shortform",
        caption_mode="auto",
        visual_treatment="standard",
    )

    assert plan_calls["source_duration"] == 120.0
    assert plan_calls["campaign_brief"] == ""
    assert plan_calls["full_visual_plan_duration"] == pytest.approx(48.8)
    assert plan_calls["visual_context"]["visual_summary"]
    assert rendered["source"] == "shortform-source.mp4"
    assert rendered["graphics"] == [graphic]
    assert rendered["captions"] is False
    assert caption_calls == ["auto"]
    assert rendered["punch_ins"] == []
    assert rendered["opening_title"] == "The like button changes behaviour"
    assert result["framing_policy"] == "static_source_framing_no_zoom_no_face_tracking"
    assert result["shortform_cut"]["long_pauses_compacted"] is False
    assert result["shortform_cut"]["obvious_fillers_removed"] is False
    assert result["edit_preset"] == "viral_shortform"
    assert result["duration_seconds"] == pytest.approx(48.8)
    assert result["shortform_cut"]["selection_mode"] == "viral_moment"
    assert result["social_cut"] is None
    assert result["graphic_count"] == 1
    assert client_calls["uploads"][0][1].startswith("edited/viral-run-123/")
    assert client_calls["objects"][0]["Key"] == result["manifest_key"]
