"""Partie 6 — Interface web du chatbot RAG (streamlit run app.py)."""
import os

import streamlit as st

# Question 25 : en ligne, la clé (et le modèle de chat choisi) sont dans st.secrets ; on les copie dans
# os.environ AVANT d'importer main.py. En local, sans .streamlit/secrets.toml, l'accès à st.secrets lève
# une exception : on garde le .env.
try:
    for key in ("MISTRAL_API_KEY", "OPENAI_API_KEY", "CHAT_MODEL", "CHAT_MIN_INTERVAL"):
        if key in st.secrets:
            os.environ[key] = str(st.secrets[key])
except Exception:
    pass

from main import CHAT_MODEL, PROVIDER, _http_status, get_retriever, rag_answer  # noqa: E402

st.set_page_config(page_title="Chatbot RAG — IA générative")
st.title("Chatbot RAG sur l'IA générative")
st.caption("Des réponses fondées sur le corpus, avec leurs sources à vérifier.")
st.caption(f"Corpus : 12 pages Wikipédia en français · modèle : {CHAT_MODEL} ({PROVIDER})")


@st.cache_resource(show_spinner="Chargement de la base vectorielle...")
def load_retriever():
    # construit (ou recharge) la base une seule fois, et non à chaque interaction
    return get_retriever()


def show_extras(sources, passages):
    if sources:
        st.markdown("**Sources :** " + " · ".join(f"[{title}]({url})" for title, url in sources))
    if passages:
        with st.expander("Passages récupérés"):
            for i, (title, text) in enumerate(passages, 1):
                st.markdown(f"**[{i}] {title}**")
                st.text(text)


retriever = load_retriever()
if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg["role"] == "assistant":
            show_extras(msg["sources"], msg["passages"])

if question := st.chat_input("Posez une question sur l'IA générative"):
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        try:
            with st.spinner("Recherche des passages et génération de la réponse..."):
                answer, docs = rag_answer(question, retriever=retriever, stream=False)
        except Exception as e:
            # pas de réponse inventée : on signale l'erreur, la question pourra être reposée
            if _http_status(e) == 429:
                st.error("Le service Mistral refuse la requête (limite de débit ou quota atteint, erreur 429). Réessayez plus tard.")
            else:
                st.error(f"Erreur pendant la génération de la réponse : {type(e).__name__}")
            st.stop()
        sources = list(dict.fromkeys((d.metadata["title"], d.metadata["source"]) for d in docs))
        passages = [(d.metadata["title"], d.page_content) for d in docs]
        st.markdown(answer)
        show_extras(sources, passages)
    st.session_state.messages.append({"role": "assistant", "content": answer,
                                      "sources": sources, "passages": passages})
