import os
import pickle
import pandas as pd
import sklearn
import streamlit as st
import streamlit.components.v1 as components
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "1")

st.set_page_config(page_title="F1 Pit-Window & Tyre-Degradation Predictor", layout="wide")


def train_fallback_bundle(df: pd.DataFrame) -> dict:
    features = ["lap", "lap_time", "stint", "s1", "s2", "s3", "pos", "compound"]
    num_cols = ["lap", "lap_time", "stint", "s1", "s2", "s3", "pos"]
    cat_cols = ["compound"]
    X = df[features]
    y = df["pit_window"]
    preprocessor = ColumnTransformer([
        ("num", Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())]), num_cols),
        ("cat", Pipeline([("imputer", SimpleImputer(strategy="most_frequent")), ("ohe", OneHotEncoder(handle_unknown="ignore"))]), cat_cols),
    ])
    pipe = Pipeline([
        ("preprocessor", preprocessor),
        ("model", XGBClassifier(n_estimators=200, max_depth=4, learning_rate=0.05, eval_metric="logloss", random_state=42)),
    ])
    pipe.fit(X, y)
    return {
        "model": pipe,
        "model_name": "XGBClassifier",
        "features": features,
        "metrics": {},
        "sklearn_version": sklearn.__version__,
    }


@st.cache_resource
def load_assets():
    df = pd.read_csv("cleaned_f1_laps.csv")
    try:
        with open("f1_strategy_model.pkl", "rb") as f:
            bundle = pickle.load(f)
        if bundle.get("sklearn_version") != sklearn.__version__:
            bundle = train_fallback_bundle(df)
    except Exception:
        bundle = train_fallback_bundle(df)
    return df, bundle


df, bundle = load_assets()
model = bundle["model"]

st.title("F1 Pit-Window & Tyre-Degradation Predictor")

with st.sidebar:
    st.header("Model Overview")
    st.write(f"Active model: {bundle.get('model_name', 'XGBClassifier')}")
    st.write(f"Training laps: {len(df)}")
    st.write("Dataset: Full 2025 F1 Season (28 events)")
    show_3d = st.checkbox("Show 3D F1 Car Reference", value=True)

if show_3d:
    with st.container(border=True):
        st.subheader("3D Formula 1 Car Reference")
        components.iframe(
            "https://sketchfab.com/models/8db1dd4a65e8416c828a99b05be16c45/embed?autostart=0&ui_infos=0&ui_theme=dark",
            height=360,
        )

with st.container(border=True):
    st.subheader("Race Telemetry Inputs")
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        lap = st.number_input("Lap Number", min_value=1, max_value=70, value=22)
        stint = st.number_input("Stint Number", min_value=1, max_value=6, value=1)
    with c2:
        lap_time = st.number_input("Lap Time (s)", min_value=60.0, max_value=150.0, value=82.5, step=0.1)
        pos = st.number_input("Track Position", min_value=1, max_value=20, value=4)
    with c3:
        s1 = st.number_input("Sector 1 (s)", min_value=15.0, max_value=60.0, value=28.0, step=0.1)
        s2 = st.number_input("Sector 2 (s)", min_value=15.0, max_value=60.0, value=23.5, step=0.1)
    with c4:
        s3 = st.number_input("Sector 3 (s)", min_value=15.0, max_value=60.0, value=31.0, step=0.1)
        compounds = sorted(df["compound"].dropna().unique().tolist())
        compound = st.selectbox("Tyre Compound", compounds)

    if st.button("Predict Pit Window", type="primary"):
        row = pd.DataFrame([{
            "lap": lap,
            "lap_time": lap_time,
            "stint": stint,
            "s1": s1,
            "s2": s2,
            "s3": s3,
            "pos": pos,
            "compound": compound,
        }])
        pred = int(model.predict(row)[0])
        prob = float(model.predict_proba(row)[0][1])
        m1, m2 = st.columns(2)
        m1.metric("Pit Window Status", "Pit Window Open" if pred == 1 else "Stay Out")
        m2.metric("Pit Window Probability", f"{prob:.1%}")
