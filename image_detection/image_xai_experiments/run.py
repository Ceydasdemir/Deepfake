"""Run one experiment from a local checkout with private project inputs."""

import argparse
import io
import sys
from pathlib import Path
from zipfile import ZipFile

import pandas as pd
from PIL import Image, ImageOps

METHODS = ["Deepfakes", "Face2Face", "FaceSwap", "NeuralTextures"]


def sample(group):
    return (
        group.sort_values("path")
        .sample(frac=1, random_state=42)
        .drop_duplicates("video_name")
    )


class Crops:
    def __init__(self, folder, archive):
        meta = pd.read_csv(folder / "metadata.csv", dtype={"video_name": str})
        self.meta = meta[meta.split == "test"].copy()
        self.meta["path"] = self.meta.path.str.replace(chr(92), "/", regex=False)
        fake = self.meta[self.meta.label == 1]
        self.fake = pd.concat(
            [
                sample(fake[fake.method == m]).sample(n=50, random_state=43)
                for m in METHODS
            ]
        )
        real = self.meta[self.meta.label == 0]
        self.real = sample(real)
        manifest = folder / "perturbation_bias_results.csv"
        if manifest.exists():
            paths = pd.read_csv(manifest, usecols=["path"]).path
            first = real.set_index("path", drop=False, verify_integrity=True).loc[paths]
            if len(first) != 100 or first.video_name.nunique() != 100:
                raise ValueError("Expected 100 unique real control videos")
            reserve = real[~real.video_name.isin(first.video_name)].sort_values("path")
            self.real = pd.concat(
                [
                    first,
                    reserve.sample(frac=1, random_state=2026).drop_duplicates(
                        "video_name"
                    ),
                ]
            )
        else:
            print(
                "Using a new seeded real sample. Historical real-image and SBI scores can differ."
            )
        if len(self.real) < 100:
            raise ValueError("At least 100 distinct real videos are required")
        self.archive = archive
        self.members = {}
        for name in archive.namelist():
            path = name.replace(chr(92), "/")
            if "test/" in path and "__MACOSX" not in path:
                key = path[path.index("test/") :]
                if key in self.members:
                    raise ValueError("Duplicate test entry")
                self.members[key] = name

    @staticmethod
    def box(row):
        size = int(row.x2 - row.x1), int(row.y2 - row.y1)
        return ImageOps.pad(Image.new("L", size, 255), (256, 256), color=0).getbbox()

    def read(self, row):
        with Image.open(io.BytesIO(self.archive.read(self.members[row.path]))) as im:
            if im.size != (256, 256):
                raise ValueError("Expected a 256 by 256 crop")
            return im.convert("RGB")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment", choices=["cam", "controls", "sbi", "pairs"])
    parser.add_argument("data", type=Path, help="Private project data directory")
    parser.add_argument("bench", type=Path, help="DeepfakeBench checkout")
    args = parser.parse_args()
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
    import detector_api as api

    det = api.load_detector(args.bench, args.data / "xception_best.pth")
    det.eval()
    with ZipFile(args.data / "ffpp_crops_c23.zip") as archive:
        crops = Crops(args.data, archive)
        if args.experiment == "sbi":
            import sbi

            data = pd.DataFrame(
                sbi.evaluate(
                    det, crops, args.data / "shape_predictor_81_face_landmarks.dat"
                )
            )
            print(data.mean())
            print("Mean IoU target met:", data.iou.mean() >= 0.30)
        elif args.experiment == "pairs":
            import pairs

            data = pd.DataFrame(pairs.evaluate(det, crops)).dropna()
            if data.empty:
                raise ValueError("No complete matched pairs")
            print("Complete pairs:", len(data))
            print(data.mean())
        else:
            import masking

            rows, stats = masking.evaluate(det, crops, args.experiment == "controls")
            data = pd.DataFrame(rows)
            fake = data[data.method != "random"]
            print(
                fake.groupby(["layer", "method", "mode"]).agg(
                    images=("success", "size"),
                    usable=("usable", "sum"),
                    passed=("success", "sum"),
                    rate=("success", "mean"),
                )
            )
            print(pd.DataFrame(stats).groupby("group").mean())
            if args.experiment == "controls":
                print("ROAD margin passes:", fake.margin_pass.sum())
                print(
                    data[data.method == "random"]
                    .groupby("mode")[["original", "edited"]]
                    .mean()
                )


if __name__ == "__main__":
    main()
