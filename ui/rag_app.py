"""Interface Streamlit pour interroger le RAG du TP7 et visualiser ses réponses.

Lancement (l'API doit tourner dans un autre terminal) :
    python -m streamlit run ui\\rag_app.py --server.port 8502

L'interface appelle l'API FastAPI :
    GET  /v1/rag/stats  : état de l'index
    POST /v1/rag/ask    : question -> réponse citée ou abstention
"""

import os

import httpx
import streamlit as st

DELAI_S = 300  # un appel au modèle peut prendre plus d'une minute sur un processeur


# ---------------------------------------------------------------------------
# Appels à l'API
# ---------------------------------------------------------------------------

def lire_stats(api: str) -> dict:
    r = httpx.get(f"{api}/v1/rag/stats", timeout=10)
    r.raise_for_status()
    return r.json()


def champs_de_la_requete(api: str) -> set[str]:
    """Lit /openapi.json pour savoir quels champs POST /v1/rag/ask accepte.

    Ainsi, les options (filtre par TP, nombre de passages) ne s'affichent
    que si votre API les connaît vraiment.
    """
    try:
        spec = httpx.get(f"{api}/openapi.json", timeout=10).json()
        schema = spec["paths"]["/v1/rag/ask"]["post"]["requestBody"]["content"]["application/json"]["schema"]
        if "$ref" in schema:
            nom = schema["$ref"].split("/")[-1]
            schema = spec["components"]["schemas"][nom]
        return set(schema.get("properties", {}))
    except Exception:
        return {"question"}


def poser(api: str, corps: dict) -> dict:
    r = httpx.post(f"{api}/v1/rag/ask", json=corps, timeout=DELAI_S)
    r.raise_for_status()
    return r.json()


# ---------------------------------------------------------------------------
# Affichage d'une réponse
# ---------------------------------------------------------------------------

def afficher(question: str, resultat: dict) -> None:
    answer = resultat.get("answer", {})
    abstention = answer.get("hors_corpus", False)

    st.markdown(f"**Question :** {question}")
    if abstention:
        st.warning(answer.get("reponse", ""), icon="🚫")
    else:
        st.success(answer.get("reponse", ""), icon="✅")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Abstention", "oui" if abstention else "non")
    c2.metric("Modèle appelé", "oui" if resultat.get("llm_appele") else "non (seuil)")
    c3.metric("Citations rejetées", resultat.get("citations_rejetees", 0))
    latence = resultat.get("latence_s")
    c4.metric("Latence", f"{latence:.1f} s" if isinstance(latence, (int, float)) else "n.d.")
    st.caption(f"Confiance déclarée par le modèle : {answer.get('confiance', 'n.d.')} "
               "(une valeur donnée par le modèle, pas une mesure)")

    citations = answer.get("citations", [])
    st.subheader(f"Citations vérifiées par le code ({len(citations)})")
    if not citations:
        st.write("Aucune citation.")
    for c in citations:
        st.markdown(f"**{c.get('source', '?')}**, section « {c.get('section', '?')} »")
        st.code(c.get("extrait", ""), language=None)

    sources = resultat.get("sources", [])
    st.subheader(f"Passages retrouvés ({len(sources)})")
    if sources:
        st.dataframe(
            sources,
            hide_index=True,
            column_config={
                "score": st.column_config.ProgressColumn(
                    "score", min_value=0.0, max_value=1.0, format="%.2f"
                ),
            },
        )
        st.caption("Le modèle n'a lu que ces passages. Un score se compare aux autres, il ne se lit jamais seul.")

    st.caption("JSON complet renvoyé par l'API (cliquer pour déplier) :")
    st.json(resultat, expanded=False)


# ---------------------------------------------------------------------------
# Page
# ---------------------------------------------------------------------------

st.set_page_config(page_title="RAG du cours", page_icon="📚", layout="wide")
st.title("Assistant du cours (RAG local)")

if "historique" not in st.session_state:
    st.session_state.historique = []

with st.sidebar:
    st.header("Connexion")
    api = st.text_input("Adresse de l'API", os.getenv("API_URL", "http://localhost:8000")).rstrip("/")
    try:
        stats = lire_stats(api)
        st.success("API joignable")
        st.metric("Chunks dans l'index", stats.get("chunks", "?"))
        st.write(f"Modèle : `{stats.get('modele_llm', '?')}`")
        st.write(f"Local : `{stats.get('local', '?')}`")
        if stats.get("chunks") == 0:
            st.error("Index vide : lancer python -m rag.ingest, puis redémarrer l'API.")
    except Exception:
        st.error("API injoignable. Dans un autre terminal : uvicorn api.main:app --port 8000")

    champs = champs_de_la_requete(api)
    options = {}
    if "tp" in champs:
        tp = st.text_input("Limiter à un TP (ex. TP7), vide = tous", "")
        if tp.strip():
            options["tp"] = tp.strip()
    if "k" in champs:
        options["k"] = st.slider("Nombre de passages (k)", 1, 8, 4)

    if st.session_state.historique and st.button("Effacer l'historique"):
        st.session_state.historique = []

with st.form("question"):
    question = st.text_area("Votre question", placeholder="Quelle commande télécharge le modèle de langage ?")
    envoyer = st.form_submit_button("Interroger")

if envoyer:
    if len(question.strip()) < 3:
        st.error("La question doit contenir au moins 3 caractères (l'API répondrait 422).")
    else:
        with st.spinner("Recherche des passages, puis réponse du modèle (souvent 20 à 60 s)..."):
            try:
                resultat = poser(api, {"question": question.strip(), **options})
                st.session_state.historique.insert(0, (question.strip(), resultat))
            except httpx.ConnectError:
                st.error("API injoignable. Dans un autre terminal : uvicorn api.main:app --port 8000")
            except httpx.ReadTimeout:
                st.error(f"Pas de réponse en {DELAI_S} s : Ollama est peut-être occupé ou arrêté.")
            except httpx.HTTPStatusError as e:
                st.error(f"L'API a répondu {e.response.status_code} : {e.response.text[:300]}")

if st.session_state.historique:
    derniere_q, dernier_r = st.session_state.historique[0]
    afficher(derniere_q, dernier_r)

    if len(st.session_state.historique) > 1:
        st.divider()
        st.subheader("Questions précédentes")
        for q, r in st.session_state.historique[1:]:
            etat = "abstention" if r.get("answer", {}).get("hors_corpus") else "réponse"
            with st.expander(f"{q}  ({etat})"):
                afficher(q, r)
