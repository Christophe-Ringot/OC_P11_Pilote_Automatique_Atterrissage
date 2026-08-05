import os

import requests
import streamlit as st

API_URL = os.environ.get("API_URL", "http://127.0.0.1:8000")

st.set_page_config(page_title="Eagle-1 — Mission AstroDynamics", page_icon="🚀")

st.title("Eagle-1 — Pilote automatique d'atterrissage")
st.markdown(
    """
Cette application est le frontend de l'étape 3 du projet. Elle ne contient **aucune logique
de Reinforcement Learning** : tout (chargement du modèle, simulation de l'environnement,
choix des actions) est exécuté par l'API FastAPI. Cette app se contente d'appeler l'API et
d'afficher ce qu'elle renvoie.

Utilisez le menu à gauche :
- **Rejouer une partie** — lance une partie pilotée par l'agent et affiche l'animation.
- **Tableau de bord** — suit les performances de l'agent sur l'ensemble des parties jouées.
"""
)

st.divider()

try:
    resp = requests.get(f"{API_URL}/health", timeout=3)
    resp.raise_for_status()
    health = resp.json()
    st.success(f"API connectée ({API_URL})")
    st.json(health)
except requests.RequestException as exc:
    st.error(
        f"Impossible de joindre l'API sur {API_URL}.\n\n"
        f"Lancez-la avec `uvicorn api.main:app --reload --port 8000` depuis le dossier `astrodynamics/`.\n\n"
        f"Erreur : {exc}"
    )
