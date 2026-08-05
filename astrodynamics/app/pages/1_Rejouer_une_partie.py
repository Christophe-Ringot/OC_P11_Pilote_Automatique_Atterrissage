import os

import requests
import streamlit as st

API_URL = os.environ.get("API_URL", "http://127.0.0.1:8000")

st.set_page_config(page_title="Rejouer une partie — Eagle-1", page_icon="🎮")
st.title("Rejouer une partie")
st.caption(
    "Cette page ne fait qu'appeler l'API (`POST /episodes`) : la simulation de l'atterrissage "
    "et le choix des actions sont entièrement exécutés côté serveur."
)

col1, col2 = st.columns([1, 1])
with col1:
    if st.button("Lancer une nouvelle partie", type="primary"):
        with st.spinner("L'agent pilote Eagle-1..."):
            try:
                resp = requests.post(f"{API_URL}/episodes", json={}, timeout=120)
                resp.raise_for_status()
                st.session_state["last_episode"] = resp.json()
            except requests.RequestException as exc:
                st.error(f"Erreur lors de l'appel à l'API : {exc}")

with col2:
    try:
        episodes = requests.get(f"{API_URL}/episodes", params={"source": "gui"}, timeout=5).json()
    except requests.RequestException:
        episodes = []
    if episodes:
        options = {
            f"Partie #{e['episode_id']} — reward {e['total_reward']:.0f} ({e['created_at'][:19]})": e
            for e in reversed(episodes)
        }
        choice = st.selectbox("Ou revoir une partie précédente", list(options.keys()))
        if st.button("Afficher cette partie"):
            st.session_state["last_episode"] = options[choice]

episode = st.session_state.get("last_episode")
if episode:
    st.divider()
    m1, m2, m3 = st.columns(3)
    m1.metric("Récompense totale", f"{episode['total_reward']:.1f}")
    m2.metric("Durée (pas)", episode["length"])
    m3.metric("Atterrissage réussi (≥ 200)", "✅" if episode["total_reward"] >= 200 else "❌")

    gif_url = episode.get("gif_url") or f"/episodes/{episode['episode_id']}/gif"
    st.image(f"{API_URL}{gif_url}", caption=f"Partie #{episode['episode_id']}")

    if episode.get("action_counts"):
        st.subheader("Actions prises pendant cette partie")
        st.bar_chart(episode["action_counts"])
else:
    st.info("Cliquez sur « Lancer une nouvelle partie » pour voir Eagle-1 atterrir.")
