"""The heatmap with a slider that fades it out, so that the face under it can be seen."""
import base64
import io

import streamlit as st

HTML = """
<figure>
  <div class="stack"><img class="face" alt="Face given to the model"><img class="heat" alt="Heatmap on the face"></div>
  <div class="legend"><span>Little influence</span><i></i><span>Strong influence</span></div>
  <label><span>Photo</span><input type="range" min="0" max="100" value="100" aria-label="Heatmap strength">
  <span>Heatmap</span></label>
</figure>
"""

CSS = """
figure {margin:0; font-family:var(--st-font); font-size:14px; color:#475569}
.stack {position:relative; height:310px; border-radius:10px; overflow:hidden; background:#0B1F44}
.stack img {position:absolute; inset:0; width:100%; height:100%; object-fit:contain}
.legend, label {display:flex; align-items:center; gap:10px; margin-top:12px}
.legend i {flex:1; height:8px; border-radius:4px;
           background:linear-gradient(90deg, #00007F, #0000FF, #00FFFF, #FFFF00, #FF0000, #7F0000)}
input {flex:1; min-width:0; height:24px; margin:0; accent-color:#2563EB; cursor:pointer}
figure {container-type:inline-size}
.legend {display:grid; grid-template-columns:1fr 1fr; gap:5px 4px; font-size:13px; line-height:1.35}
.legend i {display:block; grid-column:1 / -1; grid-row:1; width:100%; height:9px}
.legend span:last-child {text-align:right}
label {font-size:13px; gap:6px}
label input {width:0; flex:1 1 0%}
@container (max-width:185px) {
  label {display:grid; grid-template-columns:1fr 1fr; gap:3px}
  label input {grid-row:1; grid-column:1 / -1; width:100%}
  label span:last-child {text-align:right}
}
"""

JS = """
export default function({data, parentElement}) {
  const get = s => parentElement.querySelector(s);
  const range = get("input"), heat = get(".heat");
  get(".face").src = data.face;
  if (heat.getAttribute("src") !== data.heat) { heat.src = data.heat; range.value = 100; }
  const fade = () => { heat.style.opacity = range.value / 100; };
  range.oninput = fade;
  fade();
}
"""

_view = st.components.v2.component("heatmap_view", html=HTML, css=CSS, js=JS)


def _data_uri(img):
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=92)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


def show(face, overlay):
    _view(data={"face": _data_uri(face), "heat": _data_uri(overlay)}, key="heatmap")
