import json

from video_editor.editorial import PunchInCue
from video_editor.visual import (
    build_face_crop_x_expression,
    build_face_crop_y_expression,
    detect_primary_content_band,
    _select_primary_face_rectangle,
    FaceObservation,
    VisualAnalysis,
    apply_face_focus,
    choose_frame_timestamps,
    face_focus_at,
    parse_scene_times,
    parse_vision_response,
)


def test_parse_scene_times_filters_clip_edges_and_near_duplicates():
    log = (
        "pts_time:0.10 pts_time:4.20 pts_time:4.80 "
        "pts_time:9.75 pts_time:99.00"
    )
    assert parse_scene_times(log, 10.0) == (4.2,)


def test_choose_frame_timestamps_prioritises_scene_intervals_and_caps_samples():
    timestamps = choose_frame_timestamps(60, [10, 20, 30, 40, 50], max_frames=6)
    assert len(timestamps) == 6
    assert all(0 < value < 60 for value in timestamps)
    assert tuple(sorted(timestamps)) == timestamps


def test_parse_vision_response_maps_ordered_images_to_timestamps():
    content = json.dumps({
        "frames": [
            {
                "description": "A presenter speaks to camera.",
                "shot_type": "talking_head",
                "content_type": "interview",
                "visual_format": "talking_head",
                "visible_subjects": ["one person"],
                "composition": "centre",
                "visual_interest": "The face is clearly visible.",
            },
            {
                "description": "A close view of a phone screen.",
                "shot_type": "object_closeup",
                "visible_subjects": ["phone"],
                "composition": "right",
            },
        ]
    })
    frames = parse_vision_response(content, [2.5, 7.0])
    assert frames[0].timestamp == 2.5
    assert frames[0].shot_type == "talking_head"
    assert frames[0].content_type == "interview"
    assert frames[0].visual_format == "talking_head"
    assert frames[1].content_type == "other"
    assert frames[1].visual_format == "unknown"
    assert frames[1].description == "A close view of a phone screen."
    assert frames[1].visual_interest == ""


def test_parse_vision_response_rejects_invalid_json():
    try:
        parse_vision_response("not json", [1.0])
    except ValueError as exc:
        assert "valid JSON" in str(exc)
    else:
        raise AssertionError("invalid JSON must be rejected")


def test_face_focus_uses_nearby_median_and_defaults_to_center():
    observations = [
        FaceObservation(10, 0.40, 0.42, 0.1, 0.2),
        FaceObservation(11, 0.44, 0.45, 0.1, 0.2),
        FaceObservation(12, 0.90, 0.90, 0.1, 0.2),
    ]
    assert face_focus_at(observations, 10.5) == (0.44, 0.45)
    assert face_focus_at(observations, 30) == (0.5, 0.5)


def test_apply_face_focus_attaches_face_position_to_punch_in():
    cue = PunchInCue(10, 14, 1.08, "Emphasise speaker")
    focused = apply_face_focus(
        [cue],
        [FaceObservation(12, 0.32, 0.38, 0.1, 0.2)],
    )
    assert focused[0].focus_x == 0.32
    assert focused[0].focus_y == 0.38
    assert focused[0].start == cue.start


def test_visual_analysis_manifest_and_planner_context_are_compact():
    analysis = VisualAnalysis(
        scene_changes=(5.0,),
        frames=(),
        faces=(FaceObservation(5.0, 0.4, 0.5, 0.1, 0.2),),
        vision_model="qwen3-vl:2b",
        vision_status="completed",
    )
    assert analysis.to_dict()["vision_model"] == "qwen3-vl:2b"
    assert analysis.planner_context()["face_positions"][0]["center_x"] == 0.4


def test_face_aware_zoom_uses_detected_focal_point_in_ffmpeg_crop():
    from video_editor.engine import build_filter_complex

    graph = build_filter_complex(
        [],
        1080,
        1920,
        punch_ins=[PunchInCue(2, 5, 1.08, "Keep speaker in view", 0.35, 0.40)],
        include_captions=False,
    )
    assert "0.3500*iw-ow/2" in graph
    assert "0.4000*ih-oh/2" in graph


def test_frame_extraction_uses_opencv_on_a_real_synthetic_video(tmp_path):
    import base64
    import shutil
    import subprocess

    import pytest
    from video_editor.visual import _extract_samples_and_faces

    if not shutil.which("ffmpeg"):
        pytest.skip("FFmpeg is not installed")
    video = tmp_path / "visual-sample.mp4"
    subprocess.run(
        [
            "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
            "-f", "lavfi", "-i", "testsrc2=size=360x640:rate=12:duration=3",
            "-c:v", "libx264", "-pix_fmt", "yuv420p", str(video),
        ],
        check=True,
        capture_output=True,
    )
    images, faces = _extract_samples_and_faces(video, 3.0, [0.5, 1.5])
    assert [round(item["timestamp"], 1) for item in images] == [0.5, 1.5]
    assert all(base64.b64decode(item["image"]) for item in images)
    assert isinstance(faces, tuple)


def test_visual_analysis_preserves_edit_when_opencv_sampling_fails(monkeypatch, tmp_path):
    import video_editor.visual as visual

    monkeypatch.setattr(visual, "detect_scene_changes", lambda *args, **kwargs: (2.0,))

    def fail_sampling(*args, **kwargs):
        raise RuntimeError("synthetic OpenCV decode failure")

    monkeypatch.setattr(visual, "_extract_samples_and_faces", fail_sampling)
    result = visual.analyze_video(
        tmp_path / "input.mp4",
        10.0,
        model="qwen3-vl:2b",
        ollama_url="http://127.0.0.1:11434",
    )
    assert result.vision_status == "no_frames"
    assert result.faces == ()
    assert any("synthetic OpenCV decode failure" in warning for warning in result.warnings)


def test_parse_vision_response_rejects_missing_frame_descriptions():
    try:
        parse_vision_response(json.dumps({"frames": []}), [1.0])
    except ValueError as exc:
        assert "0 frame descriptions for 1 sampled images" in str(exc)
    else:
        raise AssertionError("missing frame descriptions must be rejected")


def test_vision_descriptions_are_batched_and_keep_order(monkeypatch):
    import video_editor.visual as visual

    calls = []

    class FakeResponse:
        def __init__(self, payload):
            self.payload = payload

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def read(self):
            return json.dumps({"message": {"content": json.dumps(self.payload)}}).encode()

    def fake_urlopen(request, timeout):
        body = json.loads(request.data.decode())
        calls.append((len(body["messages"][0]["images"]), timeout, body["keep_alive"]))
        count = len(body["messages"][0]["images"])
        return FakeResponse({
            "frames": [{"description": f"visible frame {i + 1}"} for i in range(count)]
        })

    monkeypatch.setattr(visual.urllib.request, "urlopen", fake_urlopen)
    images = [
        {"timestamp": 1.0, "image": "a"},
        {"timestamp": 2.0, "image": "b"},
        {"timestamp": 3.0, "image": "c"},
    ]
    warnings = []
    frames = visual.describe_frames_with_ollama(
        images, model="qwen3-vl:2b", ollama_url="http://localhost:11434",
        batch_size=2, warnings=warnings,
    )

    assert [frame.timestamp for frame in frames] == [1.0, 2.0, 3.0]
    assert [frame.index for frame in frames] == [0, 1, 2]
    assert [call[0] for call in calls] == [2, 1]
    assert all(call[2] == "5m" for call in calls)
    assert warnings == []


def test_vision_batch_failure_preserves_successful_descriptions(monkeypatch):
    import urllib.error
    import video_editor.visual as visual

    calls = 0

    class FakeResponse:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def read(self):
            return json.dumps({
                "message": {
                    "content": json.dumps({"frames": [{"description": "A close-up of a phone"}]})
                }
            }).encode()

    def fake_urlopen(request, timeout):
        nonlocal calls
        calls += 1
        if calls == 1:
            raise urllib.error.URLError("synthetic vision timeout")
        return FakeResponse()

    monkeypatch.setattr(visual.urllib.request, "urlopen", fake_urlopen)
    images = [
        {"timestamp": 1.0, "image": "a"},
        {"timestamp": 2.0, "image": "b"},
        {"timestamp": 3.0, "image": "c"},
    ]
    warnings = []
    frames = visual.describe_frames_with_ollama(
        images, model="qwen3-vl:2b", ollama_url="http://localhost:11434",
        batch_size=2, warnings=warnings,
    )

    assert [frame.timestamp for frame in frames] == [3.0]
    assert [frame.index for frame in frames] == [2]
    assert len(warnings) == 1
    assert "Vision batch 1" in warnings[0]
    assert "synthetic vision timeout" in warnings[0]



def test_face_crop_expression_switches_between_persistent_speaker_positions():
    observations = [
        FaceObservation(0.0, 0.55, 0.40, 0.12, 0.18),
        FaceObservation(1.0, 0.54, 0.40, 0.12, 0.18),
        FaceObservation(2.0, 0.56, 0.40, 0.12, 0.18),
        FaceObservation(10.0, 0.34, 0.40, 0.12, 0.18),
        FaceObservation(11.0, 0.35, 0.40, 0.12, 0.18),
        FaceObservation(12.0, 0.34, 0.40, 0.12, 0.18),
        FaceObservation(20.0, 0.55, 0.40, 0.12, 0.18),
        FaceObservation(21.0, 0.56, 0.40, 0.12, 0.18),
        FaceObservation(22.0, 0.55, 0.40, 0.12, 0.18),
    ]
    expression = build_face_crop_x_expression(observations, 1080, 320)
    assert expression.count("if(lt(t") == 2
    assert r"\," in expression
    assert "434" in expression
    assert "207" in expression


def test_detect_primary_content_band_finds_sharp_foreground_not_blurred_padding(tmp_path):
    import cv2
    import numpy as np

    video = tmp_path / "letterboxed.mp4"
    height, width = 568, 320
    rng = np.random.default_rng(4)
    noise = rng.integers(0, 80, size=(height, width, 3), dtype=np.uint8)
    background = cv2.GaussianBlur(noise, (0, 0), sigmaX=18)
    yy, xx = np.indices((180, width))
    checker = ((xx // 4 + yy // 4) % 2 * 210 + 20).astype(np.uint8)
    checker = cv2.cvtColor(checker, cv2.COLOR_GRAY2BGR)
    writer = cv2.VideoWriter(
        str(video), cv2.VideoWriter_fourcc(*"mp4v"), 5, (width, height)
    )
    assert writer.isOpened()
    for _ in range(10):
        frame = background.copy()
        frame[194:374] = checker
        writer.write(frame)
    writer.release()

    band = detect_primary_content_band(video, 2.0)
    assert band is not None
    top, band_height = band
    assert 190 <= top <= 225
    assert 145 <= band_height <= 185



def test_vertical_face_bounds_require_headroom_inside_the_crop():
    from video_editor.visual import FaceObservation, _face_fits_vertical_crop

    safely_inside = FaceObservation(0.0, 0.50, 0.50, 0.10, 0.20)
    too_high = FaceObservation(0.0, 0.50, 0.30, 0.10, 0.20)
    too_low = FaceObservation(0.0, 0.50, 0.70, 0.10, 0.20)

    assert _face_fits_vertical_crop(safely_inside, 1000, 200, 600)
    assert not _face_fits_vertical_crop(too_high, 1000, 300, 400)
    assert not _face_fits_vertical_crop(too_low, 1000, 300, 400)


def test_content_band_detector_rejects_narrow_detail_strip_in_portrait_source(tmp_path):
    import cv2
    import numpy as np

    video = tmp_path / "portrait-with-narrow-detail-strip.mp4"
    width, height = 360, 640
    writer = cv2.VideoWriter(
        str(video), cv2.VideoWriter_fourcc(*"mp4v"), 12, (width, height)
    )
    assert writer.isOpened()
    rng = np.random.default_rng(7)
    for _ in range(24):
        frame = np.zeros((height, width, 3), dtype=np.uint8)
        # A high-detail centre strip is deliberately too wide/thin to be a
        # plausible 16:9 landscape panel. Texture-only detection used to
        # mistake this for the speaker panel and zoom into it.
        frame[248:391] = rng.integers(
            0, 256, size=(143, width, 3), dtype=np.uint8
        )
        writer.write(frame)
    writer.release()

    assert detect_primary_content_band(video, 2.0) is None


def test_primary_face_selection_tracks_the_largest_face_instead_of_unioning_every_detection():
    rectangles = [
        (90, 40, 34, 36),
        (410, 70, 86, 94),
        (255, 55, 52, 58),
    ]

    selected = _select_primary_face_rectangle(rectangles, frame_width=640)

    assert selected == (410, 70, 86, 94)
    assert selected[2] < 100


def test_vertical_face_crop_expression_shifts_only_when_the_next_face_needs_headroom():
    observations = [
        FaceObservation(0.0, 0.50, 0.28, 0.10, 0.10),
        FaceObservation(1.0, 0.50, 0.72, 0.10, 0.10),
    ]

    expression = build_face_crop_y_expression(
        observations, frame_height=1000, crop_height=400, preferred_top=200
    )

    assert expression is not None
    assert expression.startswith(r"if(lt(t\\,0.500)\\,200\\,")
    assert "520" in expression


def test_vertical_face_crop_expression_rejects_a_face_taller_than_the_crop():
    too_tall = [FaceObservation(0.0, 0.50, 0.50, 0.10, 0.80)]

    assert build_face_crop_y_expression(
        too_tall, frame_height=1000, crop_height=300, preferred_top=350
    ) is None
