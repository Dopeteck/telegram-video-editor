import shutil
import subprocess

import pytest



def _write_embedded_speaker_source(path, duration=2.0):
    import cv2
    import numpy as np

    width, height = 360, 640
    rng = np.random.default_rng(4)
    noise = rng.integers(0, 80, size=(height, width, 3), dtype=np.uint8)
    blurred_background = cv2.GaussianBlur(noise, (0, 0), sigmaX=18)
    yy, xx = np.indices((200, width))
    checker = ((xx // 4 + yy // 4) % 2 * 210 + 20).astype(np.uint8)
    checker = cv2.cvtColor(checker, cv2.COLOR_GRAY2BGR)

    fps = 12
    writer = cv2.VideoWriter(
        str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height)
    )
    assert writer.isOpened()
    for _ in range(max(1, round(duration * fps))):
        frame = blurred_background.copy()
        frame[220:420] = checker
        writer.write(frame)
    writer.release()

from video_editor.engine import (
    BrollCue,
    CalloutCue,
    PunchInCue,
    TranscriptSegment,
    TranscriptWord,
    build_filter_complex,
    probe_video,
    render_video,
)


def test_filter_graph_contains_timed_contain_broll_and_caption_layer():
    graph = build_filter_complex(
        [BrollCue(4.0, 9.0, "city", "City is discussed", "city traffic")],
        1080,
        1920,
    )
    assert "[1:v]trim=duration=5.000" in graph
    assert "enable='between(t,4.000,9.000)'" in graph
    assert "force_original_aspect_ratio=increase,crop=1080:1920,boxblur=24:2" in graph
    assert "force_original_aspect_ratio=decrease" in graph
    assert "pad=1080:1920:(ow-iw)/2:(oh-ih)/2:color=black@0" in graph
    assert "subtitles=captions.ass[vout]" in graph


def test_caption_only_render_does_not_add_unrelated_footage():
    graph = build_filter_complex([], 1080, 1920)
    assert graph == "[0:v]format=yuv420p[base0];[base0]subtitles=captions.ass[vout]"


def test_source_caption_preservation_can_skip_subtitle_filter():
    graph = build_filter_complex([], 1080, 1920, include_captions=False)
    assert graph == "[0:v]format=yuv420p[base0];[base0]null[vout]"


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="FFmpeg is not installed")
def test_ffmpeg_renders_zoom_callout_karaoke_captions_and_preserves_audio(tmp_path):
    source = tmp_path / "source.mp4"
    output = tmp_path / "edited.mp4"
    subprocess.run(
        [
            "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
            "-f", "lavfi", "-i", "testsrc2=size=360x640:rate=24:duration=3",
            "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=44100:duration=3",
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac",
            "-shortest", str(source),
        ],
        check=True,
        capture_output=True,
    )
    render_video(
        source,
        {},
        [],
        [TranscriptSegment(
            0, 3, "A synthetic test sentence.",
            (
                TranscriptWord(0.0, 0.25, "A"),
                TranscriptWord(0.25, 0.55, "synthetic"),
                TranscriptWord(0.55, 0.85, "test"),
                TranscriptWord(0.85, 1.2, "sentence."),
            ),
        )],
        output,
        punch_ins=[PunchInCue(0.5, 2.5, 1.10, "Test emphasis")],
        callouts=[CalloutCue(1.0, 2.8, "A synthetic fact", "Test graphic")],
        add_captions=True,
        opening_title="A static test title",
    )
    details = probe_video(output)
    assert details["width"] == 360
    assert details["height"] == 640
    assert details["has_audio"] is True
    assert 2.8 <= details["duration"] <= 3.1



@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="FFmpeg is not installed")
def test_ffmpeg_renders_landscape_broll_without_cropping_the_foreground(tmp_path):
    source = tmp_path / "portrait-source.mp4"
    broll = tmp_path / "landscape-broll.mp4"
    output = tmp_path / "edited-with-broll.mp4"
    subprocess.run(
        [
            "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
            "-f", "lavfi", "-i", "testsrc2=size=360x640:rate=24:duration=3",
            "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=44100:duration=3",
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac",
            "-shortest", str(source),
        ],
        check=True,
        capture_output=True,
    )
    subprocess.run(
        [
            "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
            "-f", "lavfi", "-i", "testsrc2=size=640x360:rate=24:duration=2",
            "-c:v", "libx264", "-pix_fmt", "yuv420p", str(broll),
        ],
        check=True,
        capture_output=True,
    )
    render_video(
        source,
        {"landscape": broll},
        [BrollCue(0.5, 2.5, "landscape", "Matching cutaway", "social media")],
        [TranscriptSegment(0, 3, "A synthetic test sentence.")],
        output,
        add_captions=False,
    )
    details = probe_video(output)
    assert details["width"] == 360
    assert details["height"] == 640
    assert details["has_audio"] is True
    assert 2.8 <= details["duration"] <= 3.1



def test_podcast_monochrome_filter_suppresses_broll_zoom_and_graphics():
    from video_editor.director import EditorialProfile, GraphicCue

    graph = build_filter_complex(
        [BrollCue(1.0, 2.5, "stock", "cutaway", "matching words")],
        720, 1280,
        punch_ins=[PunchInCue(1.0, 2.5, 1.08, "emphasis")],
        callouts=[CalloutCue(1.0, 2.5, "spoken phrase", "key point")],
        graphic_cues=[
            GraphicCue(1.0, 2.5, "quote", "spoken phrase", "", "highlight")
        ],
        editorial_profile=EditorialProfile(
            "interview", "minimal", "medium",
            visual_treatment="podcast_monochrome",
        ),
        include_captions=False,
    )
    assert "eq=saturation=0:contrast=1.08" in graph
    assert "[1:v]" not in graph
    assert "drawtext=" not in graph
    assert "scale=778:1382" not in graph
    assert graph.endswith("null[vout]")


def test_podcast_captions_use_bottom_aligned_uppercase_karaoke_highlights(tmp_path):
    from video_editor.engine import write_ass_captions

    words = (
        TranscriptWord(0.0, 0.25, "This"),
        TranscriptWord(0.25, 0.5, "is"),
        TranscriptWord(0.5, 0.75, "a"),
        TranscriptWord(0.75, 1.0, "test"),
        TranscriptWord(1.0, 1.25, "of"),
        TranscriptWord(1.25, 1.5, "the"),
        TranscriptWord(1.5, 1.75, "podcast"),
        TranscriptWord(1.75, 2.0, "caption."),
    )
    transcript = [TranscriptSegment(
        0.0, 2.0, "This is a test of the podcast caption.", words
    )]
    path = tmp_path / "podcast-captions.ass"
    write_ass_captions(transcript, path, 720, 1280, style="podcast")
    content = path.read_text(encoding="utf-8")
    dialogue = [line for line in content.splitlines() if line.startswith("Dialogue:")]
    style = next(line for line in content.splitlines() if line.startswith("Style: Default"))
    assert len(dialogue) == 2
    assert r"{\kf25}THIS" in dialogue[0]
    assert r"{\kf25}IS" in dialogue[0]
    assert r"{\kf25}OF" in dialogue[1]
    assert r"\pos(" not in dialogue[0]
    assert "&H00FFFFFF,&H0000FFFF" in style
    assert ",2,43,43,153,1" in style
    assert "Liberation Sans Narrow" in style


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="FFmpeg is not installed")
def test_podcast_portrait_expands_sharp_speaker_band_to_full_frame_and_tracks_speaker_changes(tmp_path):
    from video_editor.engine import prepare_podcast_portrait
    from video_editor.visual import FaceObservation

    source = tmp_path / "embedded-landscape.mp4"
    output = tmp_path / "podcast-portrait.mp4"
    _write_embedded_speaker_source(source, duration=2.0)
    faces = [
        FaceObservation(0.0, 0.55, 0.50, 0.05, 0.10),
        FaceObservation(0.1, 0.54, 0.50, 0.05, 0.10),
        FaceObservation(0.2, 0.56, 0.50, 0.05, 0.10),
        FaceObservation(0.8, 0.34, 0.50, 0.05, 0.10),
        FaceObservation(0.9, 0.35, 0.50, 0.05, 0.10),
        FaceObservation(1.0, 0.34, 0.50, 0.05, 0.10),
        FaceObservation(1.5, 0.55, 0.50, 0.05, 0.10),
        FaceObservation(1.6, 0.56, 0.50, 0.05, 0.10),
        FaceObservation(1.7, 0.55, 0.50, 0.05, 0.10),
    ]
    rendered, manifest = prepare_podcast_portrait(source, output, faces, 2.0)

    assert rendered == output
    assert manifest["applied"] is True
    assert "sharp speaker panel" in manifest["reason"]
    assert manifest["speaker_tracking"] == "primary-face-aware; horizontal and vertical face/head margins validated; crop shifts only when needed; fixed crop size; no zoom"
    assert manifest["face_observations_used"] == len(faces)
    assert manifest["source_band_y"] > 0
    details = probe_video(output)
    assert details["width"] == 720
    assert details["height"] == 1280


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="FFmpeg is not installed")
def test_landscape_podcast_uses_full_frame_vertical_crop_instead_of_blurred_pillarbox(tmp_path):
    from video_editor.engine import prepare_podcast_portrait
    from video_editor.visual import FaceObservation

    source = tmp_path / "landscape-source.mp4"
    output = tmp_path / "speaker-fullframe.mp4"
    subprocess.run(
        [
            "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
            "-f", "lavfi", "-i", "testsrc2=size=640x360:rate=12:duration=2",
            "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=44100:duration=2",
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac",
            "-shortest", str(source),
        ],
        check=True,
        capture_output=True,
    )
    faces = [
        FaceObservation(0.0, 0.32, 0.45, 0.12, 0.18),
        FaceObservation(0.5, 0.33, 0.45, 0.12, 0.18),
        FaceObservation(1.0, 0.32, 0.45, 0.12, 0.18),
    ]
    rendered, manifest = prepare_podcast_portrait(source, output, faces, 2.0)
    assert rendered == output
    assert manifest["applied"] is True
    assert manifest["speaker_tracking"] == "primary-face-aware; horizontal and vertical face/head margins validated; crop shifts only when needed; fixed crop size; no zoom"
    assert manifest["face_observations_used"] == len(faces)
    details = probe_video(output)
    assert details["width"] == 720
    assert details["height"] == 1280
    assert details["has_audio"] is True
    assert 1.9 <= details["duration"] <= 2.1


def test_viral_opening_title_is_static_and_does_not_create_a_zoom():
    graph = build_filter_complex(
        [], 1080, 1920,
        include_captions=False,
        opening_title="Why apps keep you scrolling",
    )
    assert "WHY APPS KEEP YOU SCROLLING" in graph
    assert "box=1:boxcolor=black@0.68" in graph
    assert "enable='between(t,0,2.8)'" in graph
    assert "scale=" not in graph
    assert "zoom" not in graph



def test_face_safe_crop_keeps_the_entire_face_box_inside_the_frame():
    from video_editor.visual import FaceObservation, _face_safe_crop_left

    face = FaceObservation(0.0, 0.80, 0.50, 0.15, 0.24)
    crop_left = _face_safe_crop_left(face, frame_width=1000, crop_width=320)
    assert crop_left is not None
    centre = face.x * 1000
    half = face.width * 1000 / 2
    padding = max(12, half * 0.25)
    assert crop_left <= centre - half - padding
    assert crop_left + 320 >= centre + half + padding


def test_face_safe_crop_refuses_to_cut_off_multiple_visible_speakers():
    from video_editor.visual import FaceObservation, build_face_crop_x_expression

    # This represents the union of two face boxes whose total width cannot fit
    # in a narrow 9:16 crop. The caller must use the full-source fallback.
    combined = FaceObservation(0.0, 0.50, 0.50, 0.62, 0.28)
    assert build_face_crop_x_expression([combined], frame_width=1000, crop_width=320) is None



def test_face_crop_expression_switches_for_a_later_speaker_position():
    from video_editor.visual import FaceObservation, build_face_crop_x_expression

    observations = [
        FaceObservation(0.0, 0.25, 0.50, 0.12, 0.20),
        FaceObservation(1.0, 0.75, 0.50, 0.12, 0.20),
    ]
    expression = build_face_crop_x_expression(observations, frame_width=1000, crop_width=320)
    assert expression is not None
    assert "0.500" in expression


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="FFmpeg is not installed")
def test_podcast_portrait_without_face_detections_preserves_complete_source(tmp_path):
    from video_editor.engine import prepare_podcast_portrait

    source = tmp_path / "portrait-with-speaker-band.mp4"
    output = tmp_path / "must-not-centre-crop.mp4"
    _write_embedded_speaker_source(source, duration=1.0)
    rendered, manifest = prepare_podcast_portrait(source, output, (), 1.0)
    assert rendered == source
    assert manifest["applied"] is False
    assert "preserved the complete original portrait canvas" in manifest["reason"]
    assert manifest["safe_face_crop"] is True



def test_create_edit_plan_allows_slow_cpu_ollama_and_reports_timeout(monkeypatch):
    from types import SimpleNamespace
    from urllib.error import URLError

    from video_editor import engine

    def timeout_request(*args, **kwargs):
        raise URLError(TimeoutError("timed out"))

    monkeypatch.setattr(engine.urllib.request, "urlopen", timeout_request)
    transcript = [SimpleNamespace(start=0.0, end=1.0, text="The speaker explains the point.")]
    with pytest.raises(RuntimeError, match="did not return within 900 seconds"):
        engine.create_edit_plan(transcript, 1.0, [])



@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="FFmpeg is not installed")
def test_podcast_portrait_falls_back_when_face_headroom_does_not_fit_panel(tmp_path):
    from video_editor.engine import prepare_podcast_portrait
    from video_editor.visual import FaceObservation

    source = tmp_path / "embedded-landscape.mp4"
    output = tmp_path / "unsafe-vertical-face-crop.mp4"
    _write_embedded_speaker_source(source, duration=2.0)
    # The detected face centre is in the panel, but the full face/head box
    # plus margin would cross the panel's top and bottom boundaries.
    faces = [FaceObservation(0.5, 0.55, 0.50, 0.05, 0.60)]
    rendered, manifest = prepare_podcast_portrait(source, output, faces, 2.0)

    assert rendered == source
    assert manifest["applied"] is False
    assert manifest["safe_face_crop"] is True
    assert manifest["vertical_face_bounds_checked"] is True
    assert "preserved the complete original portrait canvas" in manifest["reason"]


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="FFmpeg is not installed")
def test_native_portrait_with_narrow_texture_band_is_preserved_unchanged(tmp_path):
    source = tmp_path / "native-portrait.mp4"
    output = tmp_path / "must-stay-native-portrait.mp4"
    subprocess.run(
        [
            "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
            "-f", "lavfi", "-i", "color=c=black:s=360x640:r=12:d=2",
            "-f", "lavfi", "-i", "color=c=gray:s=360x143:r=12:d=2,noise=alls=80:allf=t+u:all_seed=7",
            "-filter_complex", "[0:v][1:v]overlay=0:248[v]",
            "-map", "[v]", "-an", "-c:v", "libx264", "-pix_fmt", "yuv420p",
            str(source),
        ],
        check=True,
        capture_output=True,
    )
    from video_editor.engine import prepare_podcast_portrait

    rendered, manifest = prepare_podcast_portrait(source, output, (), 2.0)

    assert rendered == source
    assert manifest["applied"] is False
    assert "preserved source framing" in manifest["reason"]
