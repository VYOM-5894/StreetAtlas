from pathlib import Path
import streamlit as st
import numpy as np
import pandas as pd
from features import encoder, open_rgb
from model import predict

st.set_page_config(page_title="StreetAtlas", layout="wide")
st.markdown("**STREETATLAS  /  VISUAL GEOLOCATION**")
st.title("Where was this photo taken?")
runs = {"Bundled model": Path(".")}
runs.update({p.parent.name: p.parent for p in sorted(Path("runs").glob("*/best.npz"))})
folder = runs[st.selectbox("Model", runs)] if len(runs)>1 else Path(".")
with np.load(folder/"best.npz") as saved:
    model = dict(saved)
st.caption(f"CLIP ViT-B/32   ·   {len(model['centers'])} geographic cells   ·   CPU inference")
photo, report = st.columns([1, 1.2], gap="large")

@st.cache_resource
def load_clip():
    return encoder()

with photo:
    st.subheader("Analyze a street photo")
    upload = st.file_uploader("Choose a working copy", type=["jpg","jpeg","png","webp"])
    st.info("Treat results as regional leads. A prediction can miss by thousands of kilometres.")
    if upload:
        try:
            image = open_rgb(upload)
            st.image(image, use_container_width=True)
            with st.spinner("Extracting visual features on CPU…"):
                points, names, probs = predict(model, load_clip()([image]))
            lat, lon = points[0]
            st.subheader(f"{names[0]} · {lat:.2f}°, {lon:.2f}°")
            st.write(f"Top cell score {probs[0]:.1%} · Country is the cell’s majority label.")
            if st.checkbox("Show map (loads external tiles)"):
                st.map(pd.DataFrame({"lat":[lat], "lon":[lon]}), zoom=3)
        except OSError as exc:
            st.error(f"Check image format and access to the CLIP model. {exc}")
with report:
    st.subheader("Model performance")
    if (folder/"metrics.csv").exists():
        data = pd.read_csv(folder/"metrics.csv")
        m = data[data.method=="model"].iloc[0]
        a,b,c = st.columns(3)
        a.metric("Test images", f"{m.images:,.0f}")
        b.metric("Country accuracy", f"{m.country_accuracy:.2%}")
        c.metric("Median error", f"{m.median_km:,.0f} km")
    st.write("Validation GeoScore by epoch")
    st.line_chart(pd.read_csv(folder/"history.csv").set_index("epoch")["validation_geoscore"],color="#00877A",height=230)
    if (folder/"confusions.csv").exists():
        with st.expander("Most frequent country errors"):
            st.dataframe(pd.read_csv(folder/"confusions.csv").head(10),hide_index=True)
