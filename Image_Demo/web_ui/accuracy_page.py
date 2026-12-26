"""The "Accuracy" page: how well the image model works, with the numbers read from the repository."""
import altair as alt
import pandas as pd
import streamlit as st

import backend as be

RESULTS = be.ROOT / "image_detection/results"

def _recall_chart(methods):
    base = alt.Chart(methods).encode(
        x=alt.X("fake_recall:Q", scale=alt.Scale(domain=[0, 1]), title=None,
                axis=alt.Axis(format=".0%", values=[0, .25, .5, .75, 1], gridColor="#E2E8F0")),
        y=alt.Y("method:N", sort="-x", title=None, axis=alt.Axis(labelFontSize=14, labelLimit=200)),
        tooltip=[alt.Tooltip("method:N", title="Method"), alt.Tooltip("fake_recall:Q", title="Detected", format=".1%"),
                 alt.Tooltip("frame_auc:Q", title="AUC", format=".3f")])
    return (base.mark_bar(color="#2563EB", size=20, cornerRadiusEnd=4)
            + base.mark_text(align="left", dx=6, fontSize=14, color="#0B1F44").encode(
                text=alt.Text("fake_recall:Q", format=".1%"))).properties(height=190, background="white")


def show():
    test = pd.read_csv(RESULTS / "test_metrics.csv", index_col=0)
    methods = pd.read_csv(RESULTS / "test_per_method.csv")
    frame, video = test.loc["frame-level"], test.loc["video-level"]

    st.write(f"Measured on {frame[['tn', 'fp', 'fn', 'tp']].sum():,.0f} face images from the FaceForensics++ test set, "
             "which were not used for training.")
    tiles = [("Correct decisions", f"{frame.accuracy:.1%}"), ("Fakes detected", f"{frame.recall:.1%}"),
             ("False alarms", f"{frame.fp / (frame.fp + frame.tn):.1%}"), ("AUC", f"{frame.auc:.3f}")]
    left, right = st.columns([5, 7], gap="medium")
    with left:
        for i in (0, 2):
            for j, col in enumerate(st.columns(2), i):
                with col.container(border=True, key=f"card_metric_{j}"):
                    st.metric(*tiles[j])
    with right.container(border=True, key="card_methods"):
        st.markdown("**Fakes detected, by manipulation method**")
        st.altair_chart(_recall_chart(methods), width="stretch")
    worst = methods.loc[methods.fake_recall.idxmin()]
    st.caption(f"{worst.method} is the hardest method for the model. False alarms are real faces that were called fake. "
               "An image counts as fake from a score of 50%. AUC: 0.5 is guessing, 1 is perfect. When the scores of a "
               f"video's face images are averaged, the AUC is {video.auc:.3f}.")
