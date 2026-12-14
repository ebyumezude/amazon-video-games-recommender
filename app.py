import json
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

from engine import rank, score

st.set_page_config(page_title="Game Shelf", page_icon="🎮", layout="wide")


@st.cache_resource
def load():
    with np.load("model/scores.npz") as archive:
        return pd.read_csv("model/games.csv"), dict(archive)


games, model = load()
stats = json.loads(Path("model/stats.json").read_text())
st.caption("GAME SHELF    /    AMAZON REVIEWS 2023")
st.title("Find your next game")
discover, report = st.tabs(["Discover", "Model results"])
with discover:
    labels = games.title + " · " + games.platform
    labels = labels.where(~labels.duplicated(False), labels + " · " + games.asin)
    choices = st.multiselect("Games you enjoyed", labels.tolist(), default=labels.iloc[[6, 8]].tolist(),
                             max_selections=10, placeholder="Search by title")
    platform, method, count = st.columns([2, 2, 1])
    system = platform.selectbox("Show games for", ["All platforms"] + sorted(games.platform.unique()))
    algorithm = method.selectbox("Recommendation method", ["Hybrid", "Item", "SVD", "Text"])
    k = count.selectbox("Results", [5, 10, 20], index=1)
    selected = labels.isin(choices).to_numpy()
    hidden = selected.copy()
    if system != "All platforms":
        hidden |= games.platform.ne(system).to_numpy()
    if choices:
        values = score(selected.astype("f"), model)[algorithm]
        hidden |= values <= 0
        st.subheader("Your matches")
    else:
        values = games.likes.to_numpy()
        st.subheader("Popular before 2020")
        st.caption("Add a favorite to personalize the list.")
    order = rank(values, hidden, k)
    if not len(order):
        st.info("No matches here. Try another platform or add a favorite.")
    reasons = {"Item": "Shared fans", "Text": "Similar descriptions", "SVD": "Similar rating patterns"}
    for i, idx in enumerate(order, 1):
        with st.container(border=True):
            st.caption(f"{i:02}   /   {games.platform[idx]}   ·   {games.likes[idx]:,} positive reviewers")
            st.write(games.title[idx])
            if choices:
                keys = list(reasons) if algorithm == "Hybrid" else [algorithm]
                key, seed = max(((key, j) for key in keys for j in np.flatnonzero(selected)),
                                key=lambda pair: model[pair[0]][pair[1], idx])
                st.caption(f"{reasons[key]} with {games.title[seed]}")
    st.caption("Historical Amazon listings. Editions and platform labels may vary.")
with report:
    st.subheader("Which models found later favorites?")
    st.write(f"Tested on {stats['evaluated']:,} reviewers using a January 2020 cutoff. Higher is better.")
    results = pd.read_csv("model/metrics.csv", index_col=0)
    st.dataframe(results)
    st.caption("Precision measures hits per slot. Recall measures the share of later favorites found. "
               "NDCG gives more credit to earlier hits.")
    st.subheader("Star ratings across game reviews")
    st.bar_chart(pd.Series(stats["ratings"], index=range(1, 6), name="Reviews"), color="#4ddac3")
    st.write(f"{stats['games_reviews']:,} game reviews across all years. The model uses "
             f"{stats['likes']:,} distinct positive reviewer–game pairs from before 2020.")
