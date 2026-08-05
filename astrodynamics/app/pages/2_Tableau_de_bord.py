import os

import matplotlib.pyplot as plt
import numpy as np
import requests
import streamlit as st

API_URL = os.environ.get("API_URL", "http://127.0.0.1:8000")

# Palette Okabe-Ito (sans danger pour le daltonisme), une couleur fixe par action —
# jamais réassignée selon le rang, pour rester cohérente d'un graphique à l'autre.
ACTION_COLORS = {
    "Ne rien faire": "#56B4E9",
    "Propulseur gauche": "#E69F00",
    "Propulseur principal": "#009E73",
    "Propulseur droit": "#D55E00",
}
CIRCUMSTANCE_ORDER = [
    "Ascension",
    "Descente lente / stationnaire",
    "Descente rapide",
    "Contact au sol",
]
SUCCESS_THRESHOLD = 200

st.set_page_config(page_title="Tableau de bord — Eagle-1", page_icon="📊", layout="wide")
st.title("Tableau de bord — performances de l'agent")
st.caption(
    "Toutes les données proviennent de `GET /stats/summary` (API) : parties jouées depuis "
    "l'onglet GUI et évaluations par lot lancées ci-dessous."
)


def fetch_summary():
    resp = requests.get(f"{API_URL}/stats/summary", timeout=10)
    resp.raise_for_status()
    return resp.json()


with st.form("evaluate_form"):
    n_episodes = st.number_input("Nombre d'épisodes à évaluer", min_value=1, max_value=100, value=20)
    submitted = st.form_submit_button("Lancer une évaluation")
    if submitted:
        with st.spinner(f"Évaluation sur {n_episodes} épisodes..."):
            resp = requests.post(f"{API_URL}/evaluate", json={"n_episodes": int(n_episodes)}, timeout=300)
            resp.raise_for_status()
            st.success(f"Terminé : {resp.json()}")

try:
    summary = fetch_summary()
except requests.RequestException as exc:
    st.error(f"Impossible de joindre l'API sur {API_URL} : {exc}")
    st.stop()

if summary["n_episodes"] == 0:
    st.info(
        "Aucune partie enregistrée pour l'instant. Jouez une partie depuis « Rejouer une "
        "partie » ou lancez une évaluation ci-dessus."
    )
    st.stop()

st.divider()
c1, c2, c3, c4 = st.columns(4)
c1.metric("Parties jouées", summary["n_episodes"])
c2.metric("Récompense moyenne", f"{summary['mean_reward']:.1f}")
c3.metric("Écart-type", f"{summary['std_reward']:.1f}")
c4.metric("Taux de réussite (≥ 200)", f"{summary['success_rate_pct']:.0f} %")

st.divider()
left, right = st.columns(2)

with left:
    st.subheader("Récompense par partie (ordre chronologique)")
    rewards_by_ep = summary["rewards_by_episode"]
    x = np.arange(1, len(rewards_by_ep) + 1)
    y = np.array([e["total_reward"] for e in rewards_by_ep])

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(x, y, color="#4C72B0", linewidth=2, marker="o", markersize=4)
    ax.axhline(SUCCESS_THRESHOLD, color="#B00020", linestyle="--", linewidth=2, label="Seuil de réussite (200)")
    ax.set_xlabel("Partie #")
    ax.set_ylabel("Récompense totale")
    ax.legend(frameon=False)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    st.pyplot(fig)

with right:
    st.subheader("Distribution des récompenses")
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.hist(y, bins=min(20, max(5, len(y) // 2)), color="#4C72B0", edgecolor="white")
    ax.axvline(SUCCESS_THRESHOLD, color="#B00020", linestyle="--", linewidth=2, label="Seuil (200)")
    ax.axvline(y.mean(), color="#333333", linestyle="-", linewidth=2, label=f"Moyenne ({y.mean():.0f})")
    ax.set_xlabel("Récompense totale de l'épisode")
    ax.set_ylabel("Nombre d'épisodes")
    ax.legend(frameon=False)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    st.pyplot(fig)

st.divider()
st.subheader("Décisions de l'IA selon la circonstance")
st.caption(
    "Calculé uniquement à partir des parties jouées via « Rejouer une partie » (les "
    "évaluations par lot ne conservent pas la trace pas-à-pas, pour rester légères en RAM)."
)

circumstance_counts = summary["circumstance_action_counts"]
if not circumstance_counts:
    st.info("Jouez au moins une partie depuis l'onglet GUI pour peupler ce graphique.")
else:
    circumstances = [c for c in CIRCUMSTANCE_ORDER if c in circumstance_counts]
    action_names = list(ACTION_COLORS.keys())

    fig, ax = plt.subplots(figsize=(10, 4.5))
    n_actions = len(action_names)
    bar_width = 0.8 / n_actions
    x = np.arange(len(circumstances))

    for i, action_name in enumerate(action_names):
        counts = [circumstance_counts[c].get(action_name, 0) for c in circumstances]
        ax.bar(
            x + i * bar_width - 0.4 + bar_width / 2,
            counts,
            width=bar_width,
            color=ACTION_COLORS[action_name],
            label=action_name,
        )

    ax.set_xticks(x)
    ax.set_xticklabels(circumstances)
    ax.set_ylabel("Nombre de pas de temps")
    ax.legend(frameon=False, ncols=2)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    st.pyplot(fig)
