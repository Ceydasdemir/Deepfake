import cv2
import numpy as np
import pytest
import torch
import torch.nn as nn

import video_pipeline as vp
import tall


class BrightnessDetector(nn.Module):
    """Fake image model: brighter face -> higher P(fake). Input in [-1, 1]."""
    device = torch.device("cpu")

    def forward(self, x):
        m = x.mean(dim=(1, 2, 3)) * 4
        return torch.stack([-m, m], dim=1)


def write_video(path, brightness, fps=10, size=(160, 120)):
    w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
    for b in brightness:
        w.write(np.full((size[1], size[0], 3), int(b), np.uint8))
    w.release()
    return path


@pytest.fixture
def det():
    return BrightnessDetector().eval()


def test_validation(tmp_path):
    ok = write_video(tmp_path / "a.mp4", [100] * 50)
    assert vp.validate_video(ok)["total_frames"] == 50
    with pytest.raises(vp.VideoError) as e:
        vp.validate_video(write_video(tmp_path / "b.avi", [100] * 5))
    assert e.value.code == "bad_format"
    with pytest.raises(vp.VideoError) as e:
        vp.validate_video(write_video(tmp_path / "long.mp4", [100] * 320))   # 32 s
    assert e.value.code == "too_long"


def test_sampling():
    u = vp.sample_indices(300, 32)
    assert len(u) == 32 and u[0] == 0 and u[-1] == 299
    assert vp.sample_indices(10, 32) == list(range(10))
    c = vp.sample_indices(300, 32, "clips")
    assert len(c) == 32 and c[:4] == [0, 1, 2, 3] and c[-1] == 299


def test_baseline_and_top_frames(tmp_path, det):
    bright = np.linspace(30, 220, 60)
    path = write_video(tmp_path / "v.mp4", bright)
    stages = []
    r = vp.analyze_video(det, path, progress=lambda s, i: stages.append(s))
    assert stages == ["validation", "sampling", "tracking", "scoring", "done"]
    assert r["frames_sampled"] == 32 and r["frames_used"] == 32
    assert r["p_fake"] == pytest.approx(np.mean(r["frame_p_fake"]))
    assert r["method"] == "frame_average" and r["label"] in ("REAL", "FAKE", "INCONCLUSIVE")
    top = r["top_frames"]
    assert len(top) == 5 and [t["rank"] for t in top] == [1, 2, 3, 4, 5]
    assert top[0]["p_fake"] == max(r["frame_p_fake"])
    assert all(a["p_fake"] >= b["p_fake"] for a, b in zip(top, top[1:]))
    assert top[0]["time_s"] == pytest.approx(top[0]["frame_index"] / 10)
    assert len(r["faces"]) == 32 and r["faces"][0].size == (256, 256)


def test_tracking_lost_and_no_face(tmp_path, det):
    bright = [120] * 20 + [0] * 20 + [120] * 20      # face missing in the middle
    r = vp.analyze_video(det, write_video(tmp_path / "gap.mp4", bright))
    assert r["lost_index"] and r["frames_used"] + len(r["lost_index"]) == r["frames_sampled"]
    assert r["warnings"][0]["code"] == "tracking_lost"
    with pytest.raises(vp.VideoError) as e:
        vp.analyze_video(det, write_video(tmp_path / "dark.mp4", [0] * 30))
    assert e.value.code == "no_face"


def test_tall_thumbnails_and_plugin(tmp_path, det):
    crops = torch.arange(4, dtype=torch.float32).view(4, 1, 1, 1).expand(4, 3, 256, 256)
    th = tall.make_thumbnail(crops, grid=2, out_size=256)
    assert th.shape == (3, 256, 256)
    assert th[0, 0, 0] == 0 and th[0, 0, 255] == 1 and th[0, 255, 0] == 2 and th[0, 255, 255] == 3
    assert tall.split_clips([0, 1, 2, 3, 10, 11, 12, 13, 20, 21]) == [[0, 1, 2, 3], [4, 5, 6, 7]]

    path = write_video(tmp_path / "t.mp4", np.linspace(30, 220, 200))
    r = vp.analyze_video(det, path, temporal_model=tall.TALLModel(BrightnessDetector(), device="cpu"),
                         sampling="clips")
    assert r["method"] == "tall" and r["p_fake"] == r["p_fake_temporal"]
    assert r["p_fake_baseline"] == pytest.approx(np.mean(r["frame_p_fake"]))


def test_evaluate(tmp_path, det):
    import pandas as pd
    import evaluate_video as ev
    rows = []
    for i, (lab, b) in enumerate([(0, 40), (0, 60), (1, 200), (1, 220), (1, 0)]):
        p = write_video(tmp_path / f"{i}.mp4", [b] * 40)
        rows.append(dict(method="original" if lab == 0 else "Deepfakes", video_name=str(i),
                         label=lab, video_path=str(p)))
    out = tmp_path / "res.csv"
    res, _ = ev.evaluate(det, pd.DataFrame(rows), out, max_videos=3)
    assert len(res) == 3
    res, _ = ev.evaluate(det, pd.DataFrame(rows), out)            # resumes, adds the other 2
    assert len(res) == 5
    table, failed = ev.summarize(res)
    assert failed == {"no_face": 1}
    assert table.loc[table.subset == "all", "auc"].item() == 1.0
