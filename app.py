
import streamlit as st
import pandas as pd
import numpy as np
import textwrap
from io import StringIO

st.set_page_config(page_title="Greyhound Predictor — Demo", layout="centered", page_icon="🐕")

# ---- Styling ----
st.markdown(
    """
    <style>
    .big-title {font-size:28px; font-weight:600; color:#0f172a;}
    .muted {color: #6b7280;}
    .card {background: #ffffff; border-radius:12px; padding:14px; box-shadow: 0 6px 18px rgba(15, 23, 42, 0.06);}
    </style>
    """,
    unsafe_allow_html=True,
)

# ---- Header ----
st.markdown('<div class="big-title">Greyhound Predictor — Demo</div>', unsafe_allow_html=True)
st.markdown('<div class="muted">Polished single-file demo. Select a demo meeting or paste a race URL. Predictions are model-free heuristics for demo only.</div>')

st.write("---")

# ---- Demo data ----
@st.cache_data
def load_demo_meetings():
    # Each race is a list of dicts: trap, name, last_runs (string)
    meetings = {
        "WENTWORTH Park — 2025-08-12": [
            {"trap":"1","name":"Flash Rocket","last_runs":"1-2-1-3-1"},
            {"trap":"2","name":"Blue Jet","last_runs":"2-1-4-2-2"},
            {"trap":"3","name":"Stormy Ace","last_runs":"3-5-2-1-4"},
            {"trap":"4","name":"Silver Bolt","last_runs":"4-3-1-2-6"},
            {"trap":"5","name":"Night Rider","last_runs":"5-4-3-5-2"},
            {"trap":"6","name":"Rapid Ace","last_runs":"2-2-1-1-1"},
            {"trap":"7","name":"Canyon King","last_runs":"6-6-5-4-3"},
            {"trap":"8","name":"Velvet Run","last_runs":"3-1-2-2-1"},
        ],
        "SANDOWN Park — 2025-08-12": [
            {"trap":"1","name":"Sugar Rush","last_runs":"2-2-1-1-3"},
            {"trap":"2","name":"Tiger Flash","last_runs":"1-1-2-2-1"},
            {"trap":"3","name":"Lunar Dash","last_runs":"5-3-4-6-5"},
            {"trap":"4","name":"Echo Storm","last_runs":"3-2-2-1-4"},
            {"trap":"5","name":"Copper Top","last_runs":"4-4-3-3-2"},
            {"trap":"6","name":"Rocket Punch","last_runs":"1-2-1-1-1"},
        ]
    }
    return meetings

meetings = load_demo_meetings()

# ---- Sidebar controls ----
st.sidebar.header("Demo Controls")
choice = st.sidebar.selectbox("Choose demo meeting", options=["-- pick a demo meeting --"] + list(meetings.keys()))
st.sidebar.markdown("Or paste a race URL (demo mode will parse very simply):")
race_url = st.sidebar.text_input("Race URL (optional)")

st.sidebar.markdown("---")
st.sidebar.markdown("**Quick tips**")
st.sidebar.markdown("- This is a polished demo (no live API).")
st.sidebar.markdown("- To enable live feeds, provide TOPAZ_API_KEY in production.")
st.sidebar.markdown("- You can upload a CSV (`trap,name,last_runs`) to test custom races.")

# ---- Fetch racecard ----
def make_df_from_list(runners):
    df = pd.DataFrame(runners)
    # ensure columns exist
    for c in ["trap","name","last_runs"]:
        if c not in df.columns:
            df[c] = ""
    return df[["trap","name","last_runs"]]

def parse_demo_url(url):
    # super-simple parser: returns one of the demo meetings if text matches
    url = (url or "").lower()
    for k in meetings:
        if k.split()[0].lower() in url or k.split()[0].lower().replace("park","") in url:
            return make_df_from_list(meetings[k])
    return None

df = None
uploaded = st.file_uploader("Upload CSV (optional) — columns: trap,name,last_runs", type=["csv"])
if uploaded is not None:
    try:
        df = pd.read_csv(uploaded)
        st.success("CSV loaded")
    except Exception as e:
        st.error("Failed to read CSV: " + str(e))

if df is None and race_url:
    parsed = parse_demo_url(race_url)
    if parsed is not None:
        df = parsed
        st.info("Parsed demo race from URL (demo parser).")
    else:
        st.warning("Demo parser couldn't extract a race from that URL. Try a demo meeting or upload CSV.")

if df is None and choice and choice != "-- pick a demo meeting --":
    df = make_df_from_list(meetings[choice])

if df is None:
    st.info("Pick a demo meeting or upload a CSV to get predictions.")
    st.stop()

# ---- Feature engineering & scoring (lightweight, explainable) ----
def parse_form(form_str):
    # Accepts strings like '1-2-3-1' and returns list of ints
    try:
        nums = [int(s) for s in str(form_str).replace("|", "-").split("-") if s.strip().isdigit()]
        return nums
    except Exception:
        return []

def featurize(df):
    X = pd.DataFrame()
    X["trap"] = pd.to_numeric(df["trap"], errors="coerce").fillna(0).astype(int)
    X["name_len"] = df["name"].str.len().fillna(0)
    recent_runs = []
    recent_wins = []
    avg_finish = []
    for s in df["last_runs"]:
        seq = parse_form(s)
        recent_runs.append(len(seq))
        recent_wins.append(sum(1 for x in seq if x==1))
        avg_finish.append(float(np.mean(seq)) if seq else 99.0)
    X["recent_runs"] = recent_runs
    X["recent_wins"] = recent_wins
    X["recent_avg_finish"] = avg_finish
    return X

def score_heuristic(X):
    # Simple explainable formula combining recent_wins, avg finish, and trap bias (demo)
    score = (X["recent_wins"] * 2.5) + ((10 - X["recent_avg_finish"]) * 0.6) - (X["trap"] * 0.15)
    # convert to probabilities
    score_adj = np.maximum(score, 0)  # clip negative
    probs = score_adj / (score_adj.sum() + 1e-9)
    return probs

X = featurize(df)
probs = score_heuristic(X)
df = df.copy()
df["win_prob"] = probs
df = df.sort_values("win_prob", ascending=False).reset_index(drop=True)

# ---- UI: top pick + table + chart ----
col1, col2 = st.columns([2,1])
with col1:
    top = df.iloc[0]
    st.markdown("### 🔥 Top Pick")
    st.markdown(f"**{top['name']}** (trap {top['trap']})")
    st.markdown(f"**Win probability:** {top['win_prob']:.2%}")
    st.markdown(f"**Last runs:** {top['last_runs']}")
with col2:
    st.markdown("### Race Summary")
    st.metric("Runners", len(df))
    st.metric("Demo", "Polished single-file")

st.write("---")
st.markdown("### Predictions")
st.dataframe(df[["trap","name","last_runs","win_prob"]].assign(win_prob=lambda d: d["win_prob"].map("{:.2%}".format)))

st.markdown("### Probability chart")
chart_df = df.set_index("name")["win_prob"]
st.bar_chart(chart_df)

# ---- Betting suggestions (demo only) ----
st.markdown("---")
st.markdown("### Suggested simple bets (demo logic)")
# simple suggestions: if top prob > threshold, suggest win bet
suggestions = []
if top["win_prob"] >= 0.35:
    suggestions.append(f"Main: Back **{top['name']}** to Win (prob {top['win_prob']:.2%})")
else:
    suggestions.append("Model is uncertain — consider a small each-way or multi selection.")

# Quinella/Trifecta picks by top probabilities
quinella = df.head(2)["name"].tolist()
trifecta = df.head(3)["name"].tolist()
suggestions.append("Quinella suggestion: " + " + ".join(quinella))
suggestions.append("Trifecta (top 3): " + " > ".join(trifecta))

for s in suggestions:
    st.markdown("- " + s)

# ---- Export predictions ----
st.markdown("---")
csv = df[["trap","name","last_runs","win_prob"]].to_csv(index=False)
st.download_button("Download predictions CSV", data=csv, file_name="predictions.csv", mime="text/csv")

# ---- Footer / next steps ----
st.write("---")
st.markdown(textwrap.dedent("""
**Next steps (optional upgrades):**
- Plug in Topaz / official racing API for live racecards.
- Add historical DB and train an XGBoost / LightGBM model for better accuracy.
- Add bookmaker odds comparisons and staking (Kelly) recommendations.
- Secure admin area and deploy on AWS or DigitalOcean when moving to production.

**Disclaimer:** This demo provides illustrative predictions only. Not financial or betting advice.
"""))
