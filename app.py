"""Optional dashboard:  streamlit run app.py   (run `python main.py all` first)"""
import pandas as pd
import streamlit as st
from src.config import OUT_DIR, FEATURES, CLASS_NAMES
from src.predict import predict_df

st.set_page_config(page_title="Landslide Susceptibility", layout="wide")
st.title("Landslide Susceptibility Prediction System")

tab1, tab2 = st.tabs(["Susceptibility map", "Check a single location"])

with tab1:
    m = OUT_DIR / "susceptibility_map.png"
    if m.exists():
        st.image(str(m)); 
        if (OUT_DIR / "input_factors.png").exists():
            st.image(str(OUT_DIR / "input_factors.png"))
        if (OUT_DIR / "feature_importance.png").exists():
            st.image(str(OUT_DIR / "feature_importance.png"), width=500)
    else:
        st.warning("Run `python main.py all` first.")

with tab2:
    c1, c2 = st.columns(2)
    v = {
        "elevation": c1.slider("Elevation (m)", 300, 2700, 1500),
        "slope": c1.slider("Slope (°)", 0, 60, 25),
        "aspect": c1.slider("Aspect (°)", 0, 360, 180),
        "curvature": c1.slider("Curvature", -1.0, 1.0, 0.0),
        "rainfall": c2.slider("Annual rainfall (mm)", 600, 3500, 2000),
        "dist_river": c2.slider("Distance to river (m)", 0, 3000, 500),
        "dist_road": c2.slider("Distance to road (m)", 0, 3000, 300),
        "ndvi": c2.slider("NDVI", 0.05, 0.9, 0.5),
        "geology": c2.selectbox("Geology (0 hard … 3 weak)", [0, 1, 2, 3], index=2),
    }
    res = predict_df(pd.DataFrame([v])[FEATURES]).iloc[0]
    st.metric("Landslide susceptibility", f"{res['susceptibility']:.0%}", res["class"])
