"""One-page PDF of a result. Uses matplotlib, which the project already needs."""
import io
import textwrap
from datetime import datetime

from matplotlib.figure import Figure
from matplotlib.patches import Rectangle
from PIL import ImageDraw

NAVY, BLUE, GREY, LIGHT = "#0B1F44", "#2563EB", "#475569", "#DBE7FB"


def percent(p):
    """A score with one decimal that never reads as exactly 0% or 100%."""
    return "<0.1%" if p < 0.0005 else ">99.9%" if p > 0.9995 else f"{p:.1%}"


def _image(fig, img, x, y, w, h, title):
    ax = fig.add_axes([x, y, w, h], anchor="N")
    ax.imshow(img)
    ax.axis("off")
    ax.set_title(title, fontsize=9, color=GREY)


def make_pdf(result, name, verdict, color, notice, band):
    fig = Figure(figsize=(8.27, 11.69))                 # A4

    def text(y, s, size=10, c=NAVY, weight="normal", x=0.08, width=92, **kw):
        fig.text(x, y, textwrap.fill(s, width), fontsize=size, color=c, weight=weight, va="top",
                 parse_math=False, **kw)

    text(0.955, "Deepfake Detection", 20, weight="bold")
    text(0.885, "File: " + textwrap.shorten(name, 80, placeholder="…"), 10, GREY)
    text(0.867, datetime.now().strftime("Analysed on %d.%m.%Y at %H:%M"), 10, GREY)

    p = result["p_fake"]
    text(0.825, verdict, 20, color, "bold")
    text(0.825, f"Fake score {percent(p)}", 16, x=0.92, ha="right")
    ax = fig.add_axes([0.08, 0.765, 0.84, 0.014], xlim=(0, 1), ylim=(0, 1))
    ax.axis("off")
    ax.add_patch(Rectangle((0, 0), 1, 1, color=LIGHT))
    ax.add_patch(Rectangle((band[0], 0), band[1] - band[0], 1, color="#94A3B8"))
    ax.plot([p], [0.5], "o", color=color, markersize=11, markeredgecolor="white", clip_on=False)
    text(0.758, "Real", 9, GREY)
    text(0.758, f"Inconclusive ({band[0]:.0%} to {band[1]:.0%})", 9, GREY, x=0.5, ha="center")
    text(0.758, "Fake", 9, GREY, x=0.92, ha="right")

    if result["kind"] == "image":
        marked = result["image"].copy()
        ImageDraw.Draw(marked).rectangle(result["box"], outline=BLUE, width=max(3, marked.width // 120))
        images = [(marked, "Detected face"), (result["face"], "Face given to the model")]
        maps = [(img, f"Heatmap for {side.lower()}") for side, img in result["overlays"].items()]
        images = images[:3 - len(maps)] + maps
        for i, (img, title) in enumerate(images):
            _image(fig, img, 0.08 + i * 0.29, 0.44, 0.26, 0.26, title)
        rule = Rectangle((0.08, 0.435), 0.84, 0.0013, transform=fig.transFigure, color=LIGHT)
        fig.add_artist(rule)
        text(0.416, "Image explanation", 13, weight="bold")
        if not maps:
            text(0.385, "No usable heatmap was available for this image.", 10, GREY)
        else:
            if result.get("label") == "INCONCLUSIVE":
                text(0.385, "The result is inconclusive. Each map shows evidence for the class shown.", 10, GREY)
            else:
                target = next(iter(result["overlays"]))
                text(0.385, f"Warm colours highlight areas that supported the {target} prediction.", 10, GREY)
            for i, side in enumerate(result["overlays"]):
                y = 0.356 - 0.024 * i
                text(y, side, 10, BLUE, "bold")
                peak = result.get("xai_regions", {}).get(side)
                message = f"The heatmap peaks {peak}." if peak else "No single peak region was identified."
                text(y, message, x=0.215)
        text(0.288, "Analysis details", 12, weight="bold")
        fields = [("Model", "model_info"), ("Analysis time", "run_time")]
        if maps:
            fields += [("Explanation method", "xai_method"), ("Target layer", "xai_layer")]
        for i, (title, key) in enumerate(fields):
            x = 0.08 if i % 2 == 0 else 0.58
            y = 0.258 - 0.055 * (i // 2)
            text(y, title, 9, GREY, x=x)
            text(y - 0.018, result.get(key) or "Unavailable", weight="bold", x=x)
    else:
        text(0.715, "Frames with the highest fake scores", 12, weight="bold")
        for i, t in enumerate(result["top_frames"]):
            _image(fig, result["faces"][t["pos"]], 0.08 + i * 0.172, 0.565, 0.152, 0.108,
                   f"{t['p_fake']:.1%} at {t['time_s']:.1f} s")
        text(0.54, "Fake score over time", 12, weight="bold")
        ax = fig.add_axes([0.13, 0.32, 0.79, 0.19], ylim=(0, 1))
        ax.axhspan(*band, color="#94A3B8", alpha=0.25, lw=0)
        ax.plot(result["timestamps"], result["frame_p_fake"], "-o", color=BLUE, lw=1.5, ms=4, clip_on=False)
        ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
        ax.set_xlabel("Time (seconds)", fontsize=9, color=GREY)
        ax.tick_params(labelsize=8, colors=GREY)
        ax.spines[["top", "right"]].set_visible(False)

    text(0.13, notice, 9, GREY, width=105)
    buf = io.BytesIO()
    fig.savefig(buf, format="pdf")
    return buf.getvalue()
