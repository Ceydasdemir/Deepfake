"""Analysis tests with the stand-in detector; face detection is the real MTCNN unless stubbed."""
import glob
import io
import os
import sys
import tempfile
import time
from pathlib import Path

import cv2
import numpy as np
import pytest
from PIL import Image

os.environ["DEEPFAKE_UI_DEMO"] = "1"
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import backend as be  # noqa: E402
from demo_model import DemoDetector  # noqa: E402


def png(brightness=200, size=(320, 240)):
    buf = io.BytesIO()
    Image.new("RGB", size, (brightness,) * 3).save(buf, "PNG")
    return buf.getvalue()


def mp4(tmp_path, brightness, fps=10):
    path = tmp_path / "v.mp4"
    w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (160, 120))
    for b in brightness:
        w.write(np.full((120, 160, 3), int(b), np.uint8))
    w.release()
    return path.read_bytes()


@pytest.fixture
def any_face(monkeypatch):
    """Every frame brighter than 10 has one face in the middle."""
    class Stub:
        def one(self, im):
            if np.asarray(im).mean() < 10:
                return None, None
            return np.array([[im.width * .25, im.height * .2, im.width * .75, im.height * .8]]), np.array([.99])

        def detect(self, x):
            return tuple(zip(*map(self.one, x))) if isinstance(x, list) else self.one(x)
    monkeypatch.setattr(be.fp, "mtcnn", Stub())


def run(name, data):
    job = be.Job(DemoDetector, name, data)
    end = time.time() + 60
    while not job.done and time.time() < end:
        time.sleep(0.02)
    assert job.done
    return job


@pytest.mark.parametrize("brightness,label", [(230, "FAKE"), (20, "REAL"), (142, "INCONCLUSIVE")])
def test_image(any_face, brightness, label):
    job = run("a.PNG", png(brightness))
    assert job.error is None and job.stage == 3
    assert job.result["label"] == label
    assert set(job.result["overlays"]) == ({"FAKE", "REAL"} if label == "INCONCLUSIVE" else {label})
    assert {o.size for o in job.result["overlays"].values()} == {job.result["face"].size} == {(256, 230)}


def test_video(any_face, tmp_path):
    r = run("v.mp4", mp4(tmp_path, np.linspace(30, 220, 60))).result
    assert r["kind"] == "video" and len(r["top_frames"]) == 5 and r["frames_used"] == 32
    assert [f.size for f in r["marked_frames"]] == [(160, 120)] * 5


@pytest.mark.parametrize("name,make,code", [
    ("a.gif", lambda t: b"x", "bad_format"),
    ("a.mov", lambda t: b"x", "bad_format"),
    ("a.jpg", lambda t: b"not an image", "unreadable"),
    ("a.jpg", lambda t: png()[:200], "unreadable"),
    ("a.png", lambda t: b"0" * (10 * 1024 * 1024 + 1), "image_too_large"),
    ("a.mp4", lambda t: b"not a video", "unreadable"),
    ("a.mp4", lambda t: b"0" * (100 * 1024 * 1024 + 1), "too_large"),
    ("a.mp4", lambda t: mp4(t, [100] * 320), "too_long"),
])
def test_rejected(tmp_path, name, make, code):
    job = run(name, make(tmp_path))
    assert job.result is None and job.error == be.MESSAGES[code]


def test_no_face_with_real_mtcnn(tmp_path):
    assert run("a.png", png()).error == be.MESSAGES["no_face"]
    assert run("a.mp4", mp4(tmp_path, [120] * 30)).error == be.MESSAGES["no_face"]


def test_model_failure_is_reported(any_face):
    def broken():
        raise RuntimeError("no weights")
    job = be.Job(broken, "a.png", png())
    job._thread.join(10)
    assert job.error == be.MESSAGES["failed"]


def test_exif_rotation():
    im = Image.new("RGB", (40, 20))
    exif = im.getexif()
    exif[0x0112] = 6
    buf = io.BytesIO()
    im.save(buf, "JPEG", exif=exif)
    assert be.open_image(buf.getvalue()).size == (20, 40)


def test_no_temporary_video_is_kept(any_face, tmp_path):
    good, bad = mp4(tmp_path, [120] * 20), b"not a video"
    for data in (good, bad):
        run("v.mp4", data)
    assert glob.glob(os.path.join(tempfile.gettempdir(), "dfui_*")) == []


def test_examples(tmp_path):
    for folder, name in (("real", "a.png"), ("fake", "b.png"), ("fake", ".hidden.png"), ("fake", "notes.txt"),
                         ("no_face", "c.jpg")):
        (tmp_path / folder).mkdir(exist_ok=True)
        (tmp_path / folder / name).write_bytes(png())
    assert [(p.name, t) for p, t in be.list_examples(tmp_path)] == [("a.png", "REAL"), ("b.png", "FAKE"),
                                                                  ("c.jpg", None)]
    assert be.example_preview(tmp_path / "real/a.png")[0].size == (400, 340)
    long = tmp_path / "long.mp4"
    long.write_bytes(mp4(tmp_path, [100] * 320))
    assert be.example_preview(long) == (None, be.MESSAGES["too_long"])


def test_example_title():
    assert be.example_title(Path("1_News_presenter.jpg")) == "News presenter"
    assert be.example_title(Path("astronaut.jpg")) == "Astronaut"


def test_padding_is_cut_off():
    image = Image.new("RGB", (400, 400), "white")
    face, box = be.fp.crop_face(image, (100, 50, 200, 250))
    cut = be.without_padding(face, box)
    assert cut.height == 256 and cut.width < 256 and np.asarray(cut).min() > 200


def test_bars_of_video_faces_are_cut_off():
    narrow, wide = np.zeros((256, 256, 3), np.uint8), np.zeros((256, 256, 3), np.uint8)
    narrow[:, 40:216] = wide[:, 20:236] = 200
    faces = be.without_bars([Image.fromarray(narrow), Image.fromarray(wide)])
    assert {f.size for f in faces} == {(176, 256)}
    black = Image.new("RGB", (256, 256))
    assert be.without_bars([black])[0].size == (256, 256)


def test_still(tmp_path):
    assert be.still("a.png", png()).size == (320, 240)
    assert be.still("v.mp4", mp4(tmp_path, [120] * 20)).size == (160, 120)
    assert be.still("v.mp4", b"not a video") is None and be.still("a.gif", b"x") is None


def test_pdf_report(any_face, tmp_path):
    from report import make_pdf
    for name, data in (("ağız_$x$.png", png()), ("b.png", png(142)), ("v.mp4", mp4(tmp_path, [120] * 40))):
        r = run(name, data).result
        pdf = make_pdf(r, name, "Likely real", "#15803D", "notice", (0.4, 0.6))
        assert pdf.startswith(b"%PDF")
