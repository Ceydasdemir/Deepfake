"""
backend.py

Everything behind the web interface that does not draw anything: model loading, file validation,
image / video analysis and the background job. Reuses the team modules without changing them:
    image_detection/src   face_preprocessing.py, detector_api.py   (Emine Eda Çelik)
    video_detection/src   video_pipeline.py                        (Aysu Temizer)
"""
import importlib
import io
import logging
import os
import re
import sys
import tempfile
import threading
import time
import uuid
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageOps

UI_DIR = Path(__file__).resolve().parent
ROOT = UI_DIR.parent
for _p in (ROOT / "image_detection/src", ROOT / "video_detection/src"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))


def _import_team_modules():
    """face_preprocessing builds MTCNN on import. facenet-pytorch reads its bundled weights with
    torch.load(path), which recent PyTorch versions refuse because the files use the old format.
    The weights are part of the installed package, so the old loading behaviour is allowed for
    this import only."""
    key = "TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"
    old = os.environ.get(key)
    os.environ[key] = "1"
    try:
        import detector_api
        import face_preprocessing
        import ffpp_dataset_prep
        import video_pipeline
    finally:
        if old is None:
            del os.environ[key]
        else:
            os.environ[key] = old
    return detector_api, face_preprocessing, ffpp_dataset_prep, video_pipeline


api, fp, fpp, vp = _import_team_modules()

log = logging.getLogger("deepfake_ui")


def _optional(name):
    try:
        return importlib.import_module(name)
    except ModuleNotFoundError as e:
        if e.name != name:
            raise
        return None


# Image XAI of Ceyda Daşdemir (FR4), in image_detection/src. The demo model is not an Xception and does not use it.
hirescam = _optional("image_xai")

DFB_REPO = Path(os.environ.get("DFB_REPO", UI_DIR / "models/DeepfakeBench"))
CHECKPOINT = Path(os.environ.get("DETECTOR_CHECKPOINT", UI_DIR / "models/xception_best.pth"))
DEMO = os.environ.get("DEEPFAKE_UI_DEMO") == "1"

IMAGE_EXT = (".jpg", ".jpeg", ".png")
VIDEO_EXT = vp.ALLOWED_EXT
MAX_IMAGE_MB = 10          # C9
MAX_VIDEO_MB = vp.MAX_MB

STAGES = ("File validation", "Face detection", "Deepfake analysis", "Completed")   # FR10

MESSAGES = {               # FR13
    "bad_format": "This file type is not supported. Please upload a JPG, JPEG or PNG image, or an MP4 video.",
    "image_too_large": f"The image is larger than {MAX_IMAGE_MB} MB.",
    "too_large": f"The video is larger than {MAX_VIDEO_MB:.0f} MB.",
    "too_long": f"The video is longer than {vp.MAX_SECONDS:.0f} seconds.",
    "unreadable": "The file could not be read. It may be damaged, or its content may not match its extension.",
    "no_face": "No detectable face was found. Please use a file where a face is clearly visible.",
    "failed": "The analysis could not be completed. Please try again or use another file.",
}


class AnalysisError(Exception):
    def __init__(self, code):
        self.code = code
        super().__init__(MESSAGES[code])


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------
def missing_files():
    """Model files that still have to be put in place, as (description, path)."""
    if DEMO:
        return []
    out = []
    if not (DFB_REPO / "training/networks/xception.py").is_file():
        out.append(("DeepfakeBench source code", DFB_REPO))
    if not CHECKPOINT.is_file():
        out.append(("Trained detector (xception_best.pth)", CHECKPOINT))
    return out


_detector = None
_load_lock = threading.Lock()


def get_detector():
    """The detector shared by all analyses; loaded once."""
    global _detector
    with _load_lock:
        if _detector is None:
            _detector = load_detector()
        return _detector


def warm_up():
    """Loads the detector while the start page is open, so that the first analysis does not wait for it."""
    if not missing_files():
        threading.Thread(target=_try_to_load, daemon=True).start()


def _try_to_load():
    try:
        get_detector()
    except Exception:                       # the first analysis tries again and reports the problem
        log.exception("The detector could not be loaded in advance")


def load_detector():
    if DEMO:
        from demo_model import DemoDetector
        return DemoDetector()
    det = api.load_detector(DFB_REPO, CHECKPOINT)
    # Most trained weights were decayed to denormal numbers (below 1.2e-38). They do not change the
    # scores, but a CPU computes them very slowly (about 15x on the test machine), so they become 0.
    with torch.no_grad():
        for p in det.parameters():
            p[p.abs() < torch.finfo(p.dtype).tiny] = 0
    return det


# ---------------------------------------------------------------------------
# Validation (FR8, C9)
# ---------------------------------------------------------------------------
def media_kind(name):
    ext = Path(name).suffix.lower()
    if ext in IMAGE_EXT:
        return "image"
    if ext in VIDEO_EXT:
        return "video"
    raise AnalysisError("bad_format")


def open_image(data):
    if len(data) > MAX_IMAGE_MB * 1024 * 1024:
        raise AnalysisError("image_too_large")
    try:
        img = Image.open(io.BytesIO(data))
        if img.format not in ("JPEG", "PNG"):
            raise AnalysisError("unreadable")
        # phone photos store their rotation in EXIF; without this the face lies on its side
        return ImageOps.exif_transpose(img).convert("RGB")
    except (OSError, SyntaxError, ValueError, Image.DecompressionBombError):
        raise AnalysisError("unreadable") from None


def check_video_size(data):
    if len(data) > MAX_VIDEO_MB * 1024 * 1024:
        raise AnalysisError("too_large")


# ---------------------------------------------------------------------------
# Analysis
# ---------------------------------------------------------------------------
def color_overlay(face, heat):
    from pytorch_grad_cam.utils.image import show_cam_on_image
    return Image.fromarray(show_cam_on_image(np.asarray(face, dtype=np.float32) / 255, heat, use_rgb=True))


def gradcam_heat(det, tensor, target):
    """Plain Grad-CAM, based on image_detection/docs/XAI_integration.md; only used without image_xai.py."""
    from pytorch_grad_cam import GradCAM
    from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
    with GradCAM(model=det, target_layers=[api.gradcam_target_layer(det)]) as cam:
        return cam(input_tensor=tensor.to(det.device), targets=[ClassifierOutputTarget(target)])[0]


def explain_image(det, face, tensor, p_fake):
    """-> {"FAKE" and/or "REAL": heatmap overlay}: the class that was decided, or both for an inconclusive
    score. A class without a usable heatmap is left out."""
    if DEMO or not hirescam:
        label = api.decide(p_fake)
        heats = {side: gradcam_heat(det, tensor, api.FAKE_CLASS if side == "FAKE" else 1 - api.FAKE_CLASS)
                 for side in ("FAKE", "REAL") if label in (side, "INCONCLUSIVE")}
    else:
        maps = hirescam.explain(det, {"tensor": tensor, "p_fake": p_fake, "face": face})["maps"]
        heats = {side: maps[side]["heatmap"] for side in ("FAKE", "REAL") if maps.get(side)}
    return {side: color_overlay(face, heat) for side, heat in heats.items()}


def without_padding(crop, box):
    """Cuts off the black bars that face_preprocessing.crop_face adds to make the crop square."""
    w, h = box[2] - box[0], box[3] - box[1]
    size = crop.width
    nw, nh = max(1, round(size * min(1, w / h))), max(1, round(size * min(1, h / w)))
    x, y = round((size - nw) / 2), round((size - nh) / 2)
    return crop.crop((x, y, x + nw, y + nh))


def analyze_image(det, data, progress):
    """Same steps as detector_api.predict_image, split up so that each stage can be reported."""
    progress(0)
    image = open_image(data)
    progress(1)
    out = fp.preprocess_face(image, return_box=True)
    if out is None:
        raise AnalysisError("no_face")
    face, tensor, info = out
    progress(2)
    extra, overlays = {}, {}
    p_fake = None
    try:
        if DEMO or not hirescam:
            p_fake = api.predict_tensor(det, tensor)
            overlays = explain_image(det, face, tensor.unsqueeze(0), p_fake)
            if not DEMO:
                extra["xai_method"] = "Grad-CAM"
        else:
            from face_regions import describe_peak
            p_fake, maps = hirescam.heatmaps(det, tensor.unsqueeze(0))
            extra["xai_method"] = hirescam.METHOD
            extra["xai_layer"] = "Xception " + hirescam.LAYER
            extra["xai_regions"] = {}
            for side, heat in maps.items():
                if heat is None:
                    continue
                overlays[side] = color_overlay(face, heat)
                visible = without_padding(Image.fromarray(heat), info["box"])
                extra["xai_regions"][side] = describe_peak(visible, info["box"], info.get("landmarks"))
    except Exception:
        log.exception("Image explanation failed")
        if p_fake is None:
            p_fake = api.predict_tensor(det, tensor)
    return {**extra, "kind": "image", "p_fake": p_fake, "label": api.decide(p_fake), "image": image,
            "box": info["box"], "num_faces": info["num_faces"],
            "face": without_padding(face, info["box"]),
            "overlays": {side: without_padding(o, info["box"]) for side, o in overlays.items()}}


@contextmanager
def temporary_video(data):
    """OpenCV needs a file, so a video is written under a random name in the private temp folder of this
    process user and deleted as soon as the work with it ends (NFR8)."""
    fd, path = tempfile.mkstemp(prefix=f"dfui_{uuid.uuid4().hex}_", suffix=".mp4")
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
        yield path
    finally:
        os.unlink(path)


def still(name, data):
    """The photo, or the first frame of a video, to show during the analysis; None if it cannot be read."""
    try:
        if media_kind(name) == "image":
            return open_image(data)
        with temporary_video(data) as path:
            vp.validate_video(path)
            frames, _ = api.read_video_frames(path, n_frames=1)
        return frames[0] if frames else None
    except (AnalysisError, vp.VideoError):
        return None                         # the analysis reports the problem


def without_bars(faces):
    """Cuts the black bars off the square face crops of a video, by the same amount for all of them."""
    def bar(face, axis):
        filled = np.flatnonzero(np.asarray(face).max(axis=(axis, 2)) > 12)
        return min(filled[0], face.width - 1 - filled[-1]) if filled.size else 0
    x, y = (max(bar(f, axis) for f in faces) for axis in (0, 1))
    size = faces[0].width
    if max(x, y) > size / 3:
        return faces                        # a dark picture, not bars
    return [f.crop((x, y, size - x, size - y)) for f in faces]


VIDEO_STAGE = {"validation": 0, "sampling": 1, "tracking": 1, "scoring": 2, "temporal": 2}


def mark_face(image, box):
    marked = image.copy()
    ImageDraw.Draw(marked).rectangle(box, outline="#2563EB", width=max(3, marked.width // 120))
    return marked


def marked_frames(path, result):
    """The top frames in full, each with a box around the face that was followed (FR9)."""
    top = [t["pos"] for t in result["top_frames"]]
    frames, index = fpp.read_frames(path, [result["frame_index"][pos] for pos in top])
    frames = dict(zip(index, frames))
    out = []
    for pos in top:
        img = mark_face(frames[result["frame_index"][pos]], result["boxes"][pos])
        img.thumbnail((960, 960))
        out.append(img)
    return out


def analyze_video(det, data, progress):
    check_video_size(data)
    try:
        with temporary_video(data) as path:
            r = vp.analyze_video(det, path,
                                 progress=lambda s, i: s in VIDEO_STAGE and progress(VIDEO_STAGE[s]))
            r["marked_frames"] = marked_frames(path, r)
    except vp.VideoError as e:
        raise AnalysisError(e.code) from None
    return {"kind": "video", **r}


# ---------------------------------------------------------------------------
# Example files for the start page
# ---------------------------------------------------------------------------
def list_examples(root=UI_DIR / "examples"):
    """[(path, "REAL", "FAKE" or None)], sorted by file name; what a file is known to be comes from its folder.
    None: a file without a face, which shows how the system rejects one."""
    found = [(p, truth) for folder, truth in (("real", "REAL"), ("fake", "FAKE"), ("no_face", None)) for p in (root / folder).glob("*")
             if p.suffix.lower() in IMAGE_EXT + VIDEO_EXT and not p.name.startswith(".")]
    return sorted(found, key=lambda e: e[0].name.casefold())


def example_title(path):
    """'1_News_presenter.jpg' -> 'News presenter'; the number only sets the order."""
    title = re.sub(r"^\d+_", "", path.stem).replace("_", " ")
    return title[:1].upper() + title[1:]


def around_face(img, aspect):
    """The part of a picture around its face, or the whole picture if no face is found."""
    out = fp.preprocess_face(img, return_box=True)
    if out is None:
        return img
    x1, y1, x2, y2 = out[2]["box"]
    h = min(img.height, img.width / aspect, 2.6 * (y2 - y1))
    w = h * aspect
    x = min(max(0, (x1 + x2 - w) / 2), img.width - w)
    y = min(max(0, (y1 + y2 - h) / 2), img.height - h)
    return img.crop((round(x), round(y), round(x + w), round(y + h)))


def example_preview(path):
    """-> (thumbnail or None, reason why the file cannot be analysed or None)"""
    try:
        if media_kind(path.name) == "image":
            img = open_image(path.read_bytes())
        else:
            vp.validate_video(path)
            frames, _ = api.read_video_frames(path, n_frames=1)
            if not frames:
                raise AnalysisError("unreadable")
            img = frames[0]
    except (AnalysisError, vp.VideoError) as e:
        return None, MESSAGES[e.code]
    return ImageOps.fit(around_face(img, 400 / 340), (400, 340), centering=(0.5, 0.35)), None


# ---------------------------------------------------------------------------
# Background job: keeps the interface responsive during the analysis (NFR9)
# ---------------------------------------------------------------------------
_model_lock = threading.Lock()      # one analysis at a time on the shared model


class Job:
    def __init__(self, get_detector, name, data, truth=None):
        self.name = name
        self.data = data           # kept in memory to show the file next to its result
        self.seconds = None        # duration of the analysis
        self.truth = truth         # "REAL" / "FAKE" for the example files, None for uploads
        self.report = None         # PDF, made when the results are shown
        self.stage = 0
        self.result = None
        self.error = None           # user-facing message
        self._thread = threading.Thread(target=self._run, args=(get_detector,), daemon=True)
        self._thread.start()

    @property
    def done(self):
        return not self._thread.is_alive()

    def _run(self, get_detector):
        try:
            kind = media_kind(self.name)
            with _model_lock:
                run = analyze_image if kind == "image" else analyze_video
                detector = get_detector()
                start = time.perf_counter()
                self.result = run(detector, self.data, self._progress)
                self.seconds = time.perf_counter() - start
            self.stage = len(STAGES) - 1
        except AnalysisError as e:
            self.error = str(e)
        except Exception:
            log.exception("Analysis failed")
            self.error = MESSAGES["failed"]

    def _progress(self, stage):
        self.stage = stage
