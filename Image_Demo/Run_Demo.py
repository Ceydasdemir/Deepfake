"""Launch the image demo in a private working directory, without editing the repository."""
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import venv

HERE = Path(__file__).resolve().parent
CACHE = Path.home() / "DeepfakeImageReview"
REV = "f188b1c105465e2e5377eb536a95022ae0e4522d"
FILES = {
    "image_detection/src": "detector_api.py face_preprocessing.py face_regions.py ffpp_dataset_prep.py image_xai.py",
    "image_detection/tests": "check_demo.py test_regions.py",
    "image_detection/results": "test_metrics.csv test_per_method.csv",
    "video_detection/src": "video_pipeline.py",
    "web_ui": "app.py backend.py accuracy_page.py heatmap_view.py report.py demo_model.py requirements.txt",
    "web_ui/static": "hero.jpg inter-latin-wght-normal.woff2 inter-latin-ext-wght-normal.woff2 Inter-LICENSE.txt",
    "web_ui/.streamlit": "config.toml",
    "web_ui/examples/real": "astronaut.jpg",
    "web_ui/examples/no_face": "5_Rocket.jpg",
}


def assemble(root):
    for directory, names in FILES.items():
        folder = root / directory
        folder.mkdir(parents=True, exist_ok=True)
        for name in names.split():
            shutil.copyfile(HERE / name, folder / name)
    for label in ("real", "fake"):
        folder = root / "web_ui/examples" / label
        folder.mkdir(exist_ok=True)
        for photo in (HERE / "private_examples" / label).glob("*_example.png"):
            shutil.copyfile(photo, folder / photo.name)


def run(*cmd, **kwargs):
    subprocess.run(list(map(str, cmd)), check=True, **kwargs)


def main():
    if sys.version_info < (3, 10):
        sys.exit("Use Python 3.10 or newer.")
    weights = HERE / "xception_best.pth"
    if not weights.is_file():
        sys.exit("Place the trusted team checkpoint xception_best.pth beside Run_Demo.py.")
    CACHE.mkdir(exist_ok=True)
    bench = CACHE / REV
    if not (bench / "training/networks/xception.py").is_file():
        run("git", "init", bench)
        run("git", "fetch", "--depth", "1", "https://github.com/SCLBD/DeepfakeBench.git", REV, cwd=bench)
        run("git", "checkout", "--detach", REV, cwd=bench)
    env = CACHE / ("venv-%d.%d" % sys.version_info[:2])
    py = env / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    if not py.exists():
        venv.create(env, with_pip=True)
    req = HERE / "requirements.txt"
    marker = env / "installed.txt"
    if not marker.exists() or marker.read_bytes() != req.read_bytes():
        run(py, "-m", "pip", "install", "-r", req)
        run(py, "-m", "pip", "install", "--no-deps", "facenet-pytorch==2.6.0")
        shutil.copyfile(req, marker)
    settings = dict(os.environ, DFB_REPO=str(bench), DETECTOR_CHECKPOINT=str(weights), DEEPFAKE_UI_DEMO="0")
    with tempfile.TemporaryDirectory(dir=CACHE) as tmp:
        root = Path(tmp)
        assemble(root)
        ui = root / "web_ui"
        tests = root / "image_detection/tests"
        run(py, tests / "test_regions.py", cwd=ui, env=settings)
        if "--check" in sys.argv:
            run(py, tests / "check_demo.py", cwd=ui, env=settings)
        else:
            run(py, "-m", "streamlit", "run", "app.py", "--server.address=127.0.0.1",
                "--server.port=8506", "--browser.gatherUsageStats=false", cwd=ui, env=settings)


if __name__ == "__main__":
    main()
