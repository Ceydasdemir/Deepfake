"""Compare the integrated path with the original API on private demo files."""
from pathlib import Path
import sys
from unittest.mock import patch

UI = Path(__file__).resolve().parents[2] / "web_ui"
sys.path.insert(0, str(UI))
import backend as web

if __name__ == "__main__":
    if web.DEMO or not web.hirescam:
        raise RuntimeError("The real detector and HiResCAM are required.")
    files = sorted((UI / "examples").glob("*/*_example.png"))
    if not files:
        raise FileNotFoundError("No local example PNGs were found.")
    det = web.api.load_detector(web.DFB_REPO, web.CHECKPOINT)
    for path in files:
        data = path.read_bytes()
        ref = web.api.predict_image(det, web.open_image(data))
        if ref is None:
            raise ValueError(f"No face in {path.name}")
        detector = web.fp.mtcnn
        calls = []
        handle = det.backbone.block11.register_forward_hook(lambda *_: calls.append(1))
        try:
            with patch.object(detector, "detect", wraps=detector.detect) as detect:
                result = web.analyze_image(det, data, lambda step: None)
                assert detect.call_count == 1, "Repeated face detection"
        finally:
            handle.remove()
        assert len(calls) == 1, "Unexpected number of Xception passes"
        assert abs(result["p_fake"] - ref["p_fake"]) < 1e-4, path.name
        assert result["label"] == ref["label"], path.name
        expected = {"REAL", "FAKE"} if ref["label"] == "INCONCLUSIVE" else {ref["label"]}
        assert set(result["overlays"]) == expected, path.name
        assert result["xai_method"] == "HiResCAM"
        print(path.name, result["label"], result["xai_regions"])
    print("All local examples passed.")
