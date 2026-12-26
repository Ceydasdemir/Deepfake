"""
app.py - web interface of the deepfake detection system (FR7, FR8, FR10-FR13).

    bash web_ui/start.sh        or        cd web_ui; streamlit run app.py

Three screens (SC8): Upload -> Analysis -> Results.
"""
import base64
import html
import io
import sys

import altair as alt
import pandas as pd
import streamlit as st
from PIL import Image

NOTICE = ("This is a statistical estimate and can be wrong. The score and the highlighted regions or frames "
          "are not proof that a file was manipulated.")

st.set_page_config(page_title="Deepfake Detection", page_icon="🔍", layout="wide")
st.html("""
<style>
.stMainBlockContainer {max-width:1200px; padding-top:1.5rem; padding-bottom:2.5rem}
.brand {font-size:20px; font-weight:700; letter-spacing:-.01em; display:flex; align-items:center; gap:10px}
.brand i {width:14px; height:14px; border-radius:50%; border:4px solid #2563EB; box-sizing:content-box}
.st-key-top {border-bottom:1px solid #DBE7FB; padding-bottom:12px}
.st-key-top [data-testid="stBaseButton-secondary"] {background:#DBE7FB; font-weight:600}
.st-key-hero {background:#0B1F44; border-radius:18px; padding:26px 40px}
.st-key-hero [data-testid="stWidgetLabel"] p, .st-key-hero [data-testid="stFileUploaderFile"] * {color:#C9D8F5}
.hero h1 {font-size:46px; font-weight:750; letter-spacing:-.025em; margin:0; padding:0; line-height:1.1; color:#fff}
.hero p {margin:12px 0 0; font-size:18px; line-height:1.5; color:#C9D8F5}
.page h1 {font-size:36px; font-weight:750; letter-spacing:-.02em; margin:0; padding:0; line-height:1.2}
.page p {margin:6px 0 0; font-size:17px; color:#475569}
.shot {margin:0; text-align:center; color:#C9D8F5; font-size:14px}
.shot img {display:block; margin:0 auto 10px; height:280px; max-width:100%; object-fit:contain; border-radius:12px}
.steps {display:flex; gap:8px; margin:4px 0}
.steps div {flex:1; border-top:4px solid #DBE7FB; padding-top:6px; font-size:14px; color:#64748B}
.steps div.on {border-color:#2563EB; color:#0B1F44; font-weight:600}
.h {font-size:23px; font-weight:700; letter-spacing:-.01em; margin-top:14px; line-height:1.25}
.how {display:grid; grid-template-columns:repeat(auto-fit, minmax(240px, 1fr)); gap:16px}
.how > div {background:#fff; border:1px solid #DBE7FB; border-radius:12px; padding:20px 22px; font-size:15px; color:#475569}
.how b {display:flex; align-items:center; gap:10px; font-size:17px; color:#0B1F44; margin-bottom:8px}
.how b i {width:30px; height:30px; border-radius:50%; background:#2563EB; color:#fff; font-style:normal; font-size:15px;
        display:flex; align-items:center; justify-content:center; flex:none}
.foot {border-top:1px solid #DBE7FB; margin-top:20px; padding-top:16px; font-size:14px; color:#475569}
.verdict {background:#fff; border:1px solid #DBE7FB; border-radius:14px; overflow:hidden}
.verdict .top {display:flex; align-items:center; gap:14px; padding:18px 24px; background:var(--c); color:#fff}
.verdict .icon {width:40px; height:40px; border-radius:50%; background:#fff; color:var(--c); flex:none;
                display:flex; align-items:center; justify-content:center; font-size:22px; font-weight:800}
.verdict .title {font-size:30px; font-weight:750; letter-spacing:-.01em; line-height:1.2}
.verdict .body {padding:20px 24px 22px; font-size:16px; color:#475569}
.verdict .score {font-size:56px; font-weight:750; letter-spacing:-.03em; line-height:1.05; color:#0B1F44;
                 font-variant-numeric:tabular-nums}
.verdict .score small {font-size:17px; font-weight:500; letter-spacing:0; color:#475569; margin-left:8px}
.verdict .truth {margin-top:14px; padding-top:12px; border-top:1px solid #DBE7FB; color:#0B1F44}
.scale {position:relative; height:10px; border-radius:5px; background:#DBE7FB; margin:22px 10px 10px}
.scale .band {position:absolute; top:0; bottom:0; background:#94A3B8}
.scale .dot {position:absolute; top:-6px; width:22px; height:22px; margin-left:-11px; border-radius:50%;
             background:var(--c); border:3px solid #fff; box-shadow:0 0 0 1px var(--c); box-sizing:border-box}
.ends {display:flex; justify-content:space-between; font-size:14px}
.tag {font-size:15px; font-weight:600; color:var(--c)}
.tag small {display:block; font-size:14px; font-weight:400; color:#475569}
[class*="st-key-example_"], [class*="st-key-card_"] {background:#fff; border-radius:12px}
.facts {display:grid; grid-template-columns:max-content 1fr; gap:8px 32px; font-size:15px; color:#475569}
.facts b {font-weight:500; color:#0B1F44; overflow-wrap:anywhere}
.scan {position:relative; width:fit-content; margin:0 auto; border-radius:12px; overflow:hidden; background:#0B1F44}
.scan img {display:block; max-height:360px; max-width:100%}
.scan::after {content:""; position:absolute; left:0; right:0; top:0; height:30%;
              background:linear-gradient(transparent, rgba(37,99,235,.45)); border-bottom:2px solid #93B8FF;
              animation:scan 1.8s ease-in-out infinite alternate}
@keyframes scan {from {transform:translateY(-100%)} to {transform:translateY(233%)}}
@media (prefers-reduced-motion:reduce) {.scan::after {animation:none; opacity:0}}
[data-testid="stFileUploaderDropzone"] {background:#fff; border:2px dashed #93B8FF; border-radius:12px; min-height:100px;
              justify-content:center; align-items:center; flex-direction:column; gap:10px}
[data-testid="stFileUploaderDropzone"]::before {content:"Drop a photo or video here, or"; color:#0B1F44; font-size:16px}
[data-testid="stFileUploaderDropzone"]:has([data-testid^="stFileChip"])::before {display:none}
/* the uploader would show the server limit here; the real limits are in its label */
[data-testid="stFileUploaderDropzoneInstructions"] {display:none}
@media (max-width:640px) {
  .st-key-hero {padding:24px 20px} .hero h1 {font-size:34px} .shot img {height:240px}
}
.verdict {container-type:inline-size}
.verdict .score {display:flex; flex-wrap:wrap; align-items:baseline; gap:4px 9px;
  font-size:clamp(27px,13cqi,54px); white-space:nowrap}
.verdict .score small {white-space:nowrap; margin:0; font-size:15px; line-height:1.3}
.verdict .ends {display:grid; grid-template-columns:1fr minmax(0,auto) 1fr;
  column-gap:6px; align-items:start; font-size:clamp(12px,4cqi,14px); line-height:1.35}
.verdict .ends span:nth-child(2) {text-align:center}
.verdict .ends span:last-child {text-align:right}
.verdict .ends .limits {display:block; white-space:nowrap}
.verdict .top {padding:16px clamp(10px,5cqi,24px); gap:10px}
.verdict .title {font-size:clamp(17px,8cqi,30px); overflow-wrap:anywhere}
.verdict .icon {width:clamp(26px,11cqi,40px); height:clamp(26px,11cqi,40px)}
@container (max-width:320px) {
  .verdict .body {padding:16px 14px}
  .verdict .score {flex-direction:column; align-items:flex-start}
}
@container (max-width:215px) {
  .verdict .ends {grid-template-columns:1fr 1fr}
  .verdict .ends span:nth-child(2) {grid-row:2; grid-column:1 / -1}
}
</style>
""")

if "backend" not in sys.modules:
    wait = st.empty()
    wait.info("**Starting.** The first start can take a few minutes because the analysis libraries are being "
              "prepared. Please leave this page open. Later starts are faster.", icon="⏳")
    import backend as be
    wait.empty()
else:
    import backend as be
import heatmap_view  # noqa: E402
import accuracy_page  # noqa: E402
from report import make_pdf, percent  # noqa: E402

LO, HI = be.api.INCONCLUSIVE
VERDICT = {   # label -> (icon, title, explanation, color)
    "REAL": ("✓", "Likely real", "The model did not find strong signs of manipulation.", "#15803D"),
    "FAKE": ("!", "Likely fake", "The model found signs of manipulation in the face.", "#C2410C"),
    "INCONCLUSIVE": ("?", "Inconclusive", "The score is too close to the middle for a reliable decision.", "#475569"),
}


@st.cache_resource(show_spinner=False)
def warm_up():
    be.warm_up()


@st.cache_data(show_spinner=False)
def example_preview(path, mtime):
    return be.example_preview(path)


def go(screen, **values):
    st.session_state.update(screen=screen, visit=st.session_state.get("visit", 0) + 1, **values)


def analyse(name, data, truth=None, example=None):
    go("analysis", job=be.Job(be.get_detector, name, data, truth), example=example, error=None)
    st.rerun()


def analyse_example(i):
    path, truth = be.list_examples()[i]
    analyse(path.name, path.read_bytes(), truth, i)


def data_uri(img, height):
    img = img.copy()
    img.thumbnail((4 * height, height))
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=90)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


def heading(text):
    st.html(f'<div class="h">{text}</div>')


def header():
    """Name of the system and the two pages. The detection page keeps its current file."""
    on_accuracy = st.session_state.screen == "accuracy"
    with st.container(horizontal=True, vertical_alignment="center", key="top"):
        st.html('<div class="brand"><i></i>Deepfake Detection</div>')
        if st.button("Detection", type="tertiary" if on_accuracy else "secondary", key="nav_detect") and on_accuracy:
            go(st.session_state.get("back", "upload"))
            st.rerun()
        if st.button("Accuracy", type="secondary" if on_accuracy else "tertiary",
                     key="nav_accuracy") and not on_accuracy:
            go("accuracy", back=st.session_state.screen)
            st.rerun()


def step_bar(step):
    names = ("1. Upload", "2. Analysis", "3. Results")
    st.html('<div class="steps">' + "".join(
        f'<div class="{"on" if i <= step else ""}">{n}</div>' for i, n in enumerate(names)) + "</div>")


def demo_warning():
    if be.DEMO:
        st.warning("**Demo mode.** The trained model is not loaded. Scores and heatmaps are placeholders "
                   "and say nothing about the file.")


# ---------------------------------------------------------------------------
# 1) Upload
# ---------------------------------------------------------------------------
def upload_card():
    """Title and uploader on the left; the chosen file, or a picture of a result, on the right."""
    left, right = st.columns([7, 4], gap="large", vertical_alignment="center")
    with left:
        st.html("""<div class="hero"><h1>Is this face real or fake?</h1>
<p>Upload a photo or a short video with a visible face. The system estimates whether the face was manipulated
and shows what the estimate is based on.</p></div>""")
        if st.session_state.get("error"):
            st.error(st.session_state.error)
        file = st.file_uploader(
            f"Photo (JPG, JPEG, PNG, up to {be.MAX_IMAGE_MB} MB) or video (MP4, up to "
            f"{be.vp.MAX_SECONDS:.0f} seconds and {be.MAX_VIDEO_MB:.0f} MB)",
            on_change=lambda: go("upload", error=None))
        if file is not None:
            data = file.getvalue()
            try:
                if be.media_kind(file.name) == "image":
                    right.html(f'<div class="shot"><img src="{data_uri(be.open_image(data), 660)}" alt="Chosen photo">'
                               "</div>")
                else:
                    be.check_video_size(data)
                    right.video(data)
            except be.AnalysisError as e:
                st.error(str(e))
                return
            if st.button("Analyse", type="primary", icon=":material/search:", size="large", width="stretch"):
                analyse(file.name, data)
            return
    with Image.open(be.UI_DIR / "static/hero.jpg") as img:
        right.html(f'<figure class="shot"><img src="{data_uri(img, 660)}" alt="A face, half covered by a heatmap">'
                   "Example of a heatmap: warm colours show what the decision is based on.</figure>")


PER_ROW = 5


def example_cards():
    examples = list(enumerate(be.list_examples()))
    if not examples:
        return
    heading("Or try an example")
    example_row(examples[:PER_ROW])
    if len(examples) > PER_ROW:
        with st.expander("More examples"):
            for start in range(PER_ROW, len(examples), PER_ROW):
                example_row(examples[start:start + PER_ROW])


def example_row(examples):
    for col, (i, (path, truth)) in zip(st.columns(PER_ROW), examples):
        thumb, problem = example_preview(path, path.stat().st_mtime)
        with col.container(border=True, key=f"example_{i}"):
            if thumb is not None:
                st.image(thumb, width="stretch")
            kind = "video" if path.suffix.lower() in be.VIDEO_EXT else "photo"
            tag = f"{truth.capitalize()} {kind}" if truth else "No face"
            st.html(f'<div class="tag" style="--c:{VERDICT[truth or "INCONCLUSIVE"][3]}">{tag}'
                    f'<small>{html.escape(be.example_title(path))}</small></div>')
            if problem:
                st.caption(problem)
            elif st.button("Analyse", key=f"run_example_{i}", width="stretch"):
                analyse_example(i)


def how_it_works():
    heading("How it works")
    st.html("""<div class="how">
<div><b><i>1</i>Find the face</b>The system finds the face in the photo. In a video it follows the same face
through up to 32 frames.</div>
<div><b><i>2</i>Look for traces</b>A neural network (Xception), trained on real and manipulated videos from
FaceForensics++, gives each face a fake score.</div>
<div><b><i>3</i>Show the reason</b>A heatmap marks the regions that mattered most for the decision. For videos, the most
suspicious frames are shown.</div></div>""")


def upload_screen():
    demo_warning()
    missing = be.missing_files()
    if missing:
        st.error("The detection model is not installed yet, so files cannot be analysed.")
        for what, path in missing:
            st.markdown(f"- {what}, expected at `{path}`")
        st.markdown("The setup steps are in `web_ui/README.md`.")
    else:
        warm_up()
        with st.container(key="hero"):
            upload_card()
        example_cards()
    how_it_works()
    st.html("""<div class="foot">Files are processed on the computer that runs this application. The temporary copy of
a video is deleted when its analysis ends.</div>""")


# ---------------------------------------------------------------------------
# 2) Analysis
# ---------------------------------------------------------------------------
@st.fragment(run_every=0.5)
def analysis_status():
    job = st.session_state.job
    if job.done:
        if job.error:
            go("upload", error=job.error)
        else:
            go("results")
        st.rerun()
    st.progress(job.stage / (len(be.STAGES) - 1))
    for i, name in enumerate(be.STAGES):
        if i < job.stage:
            st.markdown(f":green[✓] {name}")
        elif i == job.stage:
            st.markdown(f":blue[●] **{name}…**")
        else:
            st.markdown(f":gray[○ {name}]")


def analysis_screen():
    job = st.session_state.job
    step_bar(1)
    demo_warning()
    left, right = st.columns(2, gap="large", vertical_alignment="center")
    picture = be.still(job.name, job.data)
    if picture is not None:
        left.html(f'<div class="scan"><img src="{data_uri(picture, 720)}" alt="File being analysed"></div>')
    with right.container(border=True, key="card_status"):
        st.html('<div class="h" style="margin:0">Analysing your file</div>')
        analysis_status()
        st.caption("Videos can take a minute or more on a computer without a GPU.")


# ---------------------------------------------------------------------------
# 3) Results
# ---------------------------------------------------------------------------
def verdict_card(job):
    r = job.result
    icon, title, text, color = VERDICT[r["label"]]
    p = r["p_fake"] * 100
    st.html(f"""
<div class="verdict" style="--c:{color}">
  <div class="top"><div class="icon">{icon}</div><div class="title">{title}</div></div>
  <div class="body"><div class="score">{html.escape(percent(r["p_fake"]))}<small>fake score</small></div>
    <div class="scale"><div class="band" style="left:{LO * 100}%; width:{(HI - LO) * 100}%"></div>
      <div class="dot" style="left:{p}%"></div></div>
    <div class="ends"><span>Real</span><span>Inconclusive <b class="limits">{LO:.0%}–{HI:.0%}</b></span><span>Fake</span></div>
    <div style="margin-top:16px">{text}</div>{truth_note(job)}</div>
</div>""")


def truth_note(job):
    if job.truth is None or be.DEMO:
        return ""
    label = job.result["label"]
    outcome = ("✓ Correct." if label == job.truth
               else "The model could not decide." if label == "INCONCLUSIVE" else "✗ Wrong.")
    return f'<div class="truth"><b>{outcome}</b> This example is known to be {job.truth.lower()}.</div>'


def actions(job):
    _, title, _, color = VERDICT[job.result["label"]]
    if job.report is None:
        notice = ("DEMO MODE: placeholder scores, not a real result. " if be.DEMO else "") + NOTICE
        pdf_result = dict(job.result, run_time=f"{job.seconds:.1f} seconds",
                          model_info="Demo placeholder" if be.DEMO else "Xception / FaceForensics++ (c23)")
        job.report = make_pdf(pdf_result, job.name, title, color, notice, (LO, HI))
    with st.container(horizontal=True):
        if st.button("New analysis", type="primary"):
            go("upload", job=None, example=None)
            st.rerun()
        example, count = st.session_state.get("example"), len(be.list_examples())
        if example is not None and count > 1 and st.button("Next example"):
            analyse_example((example + 1) % count)
        st.download_button("Save as PDF", job.report, "deepfake_result.pdf", "application/pdf",
                           icon=":material/download:", on_click="ignore")


def details(job):
    r = job.result
    rows = [("File", job.name), ("Model", "Demo placeholder" if be.DEMO else "Xception, trained on FaceForensics++ (c23)")]
    if r["kind"] == "image":
        if r.get("overlays") and r.get("xai_method"):
            rows.append(("Explanation method", r["xai_method"]))
            if r.get("xai_layer"):
                rows.append(("Target layer", r["xai_layer"]))
            rows.append(("Available maps", " / ".join(r["overlays"])))
        rows += [("Photo size", f"{r['image'].width} × {r['image'].height} pixels"), ("Faces found", str(r["num_faces"]))]
    else:
        rows += [("Frames analysed", f"{r['frames_used']} of {r['frames_sampled']} sampled")]
    rows += [("Analysis time", f"{job.seconds:.1f} seconds on this computer")]
    with st.expander("Analysis details"):
        st.html('<div class="facts">' + "".join(f"<span>{k}</span><b>{html.escape(v)}</b>" for k, v in rows) + "</div>")


def image_results(r):
    with st.container(border=True, key="card_explain"):
        st.html('<div class="h" style="margin:0">What the decision is based on</div>')
        marked = be.mark_face(r["image"], r["box"])
        left, right = st.columns([2, 3], gap="medium")
        left.image(marked, caption="Your photo, with the analysed face in the box", width="stretch")
        with right:
            if not r["overlays"]:
                st.info("The heatmap could not be created for this image.")
            else:
                side = next(iter(r["overlays"]))
                if len(r["overlays"]) > 1:
                    side = st.segmented_control("Show evidence for",
                                                list(r["overlays"]), default=side, format_func=str.capitalize,
                                                required=True)
                heatmap_view.show(r["face"], r["overlays"][side])
        if r["overlays"]:
            peak = r.get("xai_regions", {}).get(side)
            method = r.get("xai_method", "Heatmap")
            st.markdown(f"**{method} · {side}**")
            if r["label"] == "INCONCLUSIVE":
                st.write("The result is inconclusive. This map shows evidence for the selected class.")
            else:
                st.write(f"Warm colours show which areas supported the **{side.lower()}** prediction.")
            st.caption(f"The heatmap peaks {peak}." if peak else "No single peak region was identified.")
            st.caption("Move the slider to compare the photo and the heatmap.")
        if r["num_faces"] > 1:
            st.info(f"{r['num_faces']} faces were found. Only the one detected with the highest confidence, "
                    "marked with a box, was analysed.")


def frame_chart(df):
    x = alt.X("time:Q", title="Time (seconds)", axis=alt.Axis(grid=False, tickCount=10))
    y = alt.Y("score:Q", title="Fake score", scale=alt.Scale(domain=[0, 1]),
              axis=alt.Axis(format=".0%", values=[0, .2, .4, .6, .8, 1], labelOverlap=False, gridColor="#E2E8F0"))
    tip = [alt.Tooltip("time:Q", title="Second", format=".2f"),
           alt.Tooltip("score:Q", title="Fake score", format=".1%"),
           alt.Tooltip("frame:Q", title="Frame")]
    band = alt.Chart(pd.DataFrame({"lo": [LO], "hi": [HI]})).mark_rect(color="#94A3B8", opacity=0.22).encode(
        y=alt.Y("lo:Q", title="Fake score"), y2="hi:Q")
    base = alt.Chart(df).encode(x=x, y=y)
    return (band + base.mark_line(color="#2563EB", strokeWidth=2)
            + base.mark_circle(color="#2563EB", size=70, opacity=1).encode(tooltip=tip)).properties(height=330, background="white")


def video_results(job, chart_place):
    r = job.result
    df = pd.DataFrame({"time": r["timestamps"], "frame": r["frame_index"], "score": r["frame_p_fake"]})
    with chart_place.container(border=True, key="card_explain"):
        st.html('<div class="h" style="margin:0">Score over time</div>')
        st.altair_chart(frame_chart(df), width="stretch")
        how = ("the average of these frame scores" if r["method"] == "frame_average"
               else f"the output of the temporal model ({r['method']})")
        st.caption(f"Each point is one analysed frame. The grey band is the inconclusive range. The video score is {how}.")
    heading("Frames with the highest fake scores")
    if r["label"] == "REAL":
        st.write("All sampled frames are ranked. The video is still likely real, so these frames are **not** "
                 "signs of manipulation by themselves.")
    faces = be.without_bars([r["faces"][t["pos"]] for t in r["top_frames"]])
    st.write("The box marks the face that the system followed through the video. Below it is the face given to the model.")
    for col, t, frame, face in zip(st.columns(be.vp.TOP_K), r["top_frames"], r["marked_frames"], faces):
        col.image(frame, width="stretch")
        col.image(face, width="stretch")
        col.markdown(f"**{html.escape(percent(t['p_fake']))}** at {t['time_s']:.1f} s")
    with st.expander("Play the video"):
        st.video(job.data, width=640)
    with st.expander("Show frame scores as a table"):
        st.dataframe(df, hide_index=True, column_config={
            "time": st.column_config.NumberColumn("Second", format="%.2f"), "frame": "Frame",
            "score": st.column_config.NumberColumn("Fake score", format="percent")})


def results_screen():
    job = st.session_state.job
    r = job.result
    step_bar(2)
    demo_warning()
    for w in r.get("warnings", ()):
        st.warning(w["message"])
    left, right = st.columns([5, 7], gap="medium")
    with left:
        verdict_card(job)
        st.caption(NOTICE)
        actions(job)
    if r["kind"] == "image":
        with right:
            image_results(r)
    else:
        video_results(job, right)
    details(job)


def accuracy_screen():
    st.html('<div class="page"><h1>How accurate is it?</h1></div>')
    accuracy_page.show()


SCREENS = {"accuracy": accuracy_screen, "upload": upload_screen, "analysis": analysis_screen, "results": results_screen}
st.session_state.setdefault("screen", "upload")
header()
SCREENS[st.session_state.screen]()
# a new screen starts at its top, also when the button that opened it was further down
st.html(f"""<script>/* {st.session_state.get("visit", 0)} */
document.querySelector('[data-testid="stMain"]')?.scrollTo(0, 0)</script>""", unsafe_allow_javascript=True)
