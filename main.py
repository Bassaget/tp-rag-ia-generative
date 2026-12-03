"""
TP : Chatbot basé sur un RAG (Retrieval-Augmented Generation)
Version complétée : parties 1 à 4, bonus 31 (MMR) et 33 (citations).
"""

import json
import os
import sys
import time
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path

import requests
from dotenv import load_dotenv
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

load_dotenv()

# --- Configuration (fournie) -----------------------------------------------------
# Fournisseur : "openai" ou "mistral". Par défaut, détecté selon la clé présente dans .env.
PROVIDER = os.getenv("LLM_PROVIDER") or ("openai" if os.getenv("OPENAI_API_KEY") else "mistral")
PROVIDER = PROVIDER.strip().lower()
DEFAULT_MODELS = {
    "openai": ("gpt-6-luna", "text-embedding-3-small"),
    "mistral": ("mistral-small-latest", "mistral-embed"),
}
if PROVIDER not in DEFAULT_MODELS:
    raise ValueError(f"LLM_PROVIDER inconnu : '{PROVIDER}' (attendu : openai ou mistral)")
CHAT_MODEL = os.getenv("CHAT_MODEL", DEFAULT_MODELS[PROVIDER][0])
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", DEFAULT_MODELS[PROVIDER][1])
# Une base par fournisseur : des embeddings de modèles différents ne sont pas compatibles
PERSIST_DIR = os.getenv("CHROMA_DIR", f"chroma_db_{PROVIDER}")

PAGES = [
    "Intelligence_artificielle_générative",
    "Transformeur_génératif_préentraîné",
    "Google_Gemini",
    "Grand_modèle_de_langage",
    "ChatGPT",
    "LLaMA",
    "Réseaux_antagonistes_génératifs",
    "Apprentissage_auto-supervisé",
    "Apprentissage_par_renforcement",
    "DALL-E",
    "Midjourney",
    "Stable_Diffusion"
]


# --- Modèles (fournis) : utilisez get_embeddings() et get_llm() dans votre code ---

def get_embeddings():
    """Renvoie le modèle d'embeddings du fournisseur choisi."""
    if PROVIDER == "mistral":
        from langchain_mistralai import MistralAIEmbeddings
        from tokenizers import Regex, Tokenizer, models, pre_tokenizers
        # Sans tokenizer fourni, langchain-mistralai tente d'en télécharger un sur Hugging Face
        # (dépôt protégé, échoue derrière un proxy). Il ne sert qu'à grouper les textes par lots :
        # on utilise un tokenizer local « 1 caractère = 1 token », qui surestime volontairement.
        tokenizer = Tokenizer(models.WordLevel({"[UNK]": 0}, unk_token="[UNK]"))
        tokenizer.pre_tokenizer = pre_tokenizers.Split(Regex(r"[\s\S]"), behavior="isolated")
        # max_retries / wait_time : l'offre gratuite limite le débit, on réessaie en cas d'erreur 429
        return MistralAIEmbeddings(model=EMBEDDING_MODEL, tokenizer=tokenizer,
                                   max_retries=10, wait_time=5)
    from langchain_openai import OpenAIEmbeddings
    return OpenAIEmbeddings(model=EMBEDDING_MODEL)


def get_llm():
    """Renvoie le modèle de chat du fournisseur choisi."""
    if PROVIDER == "mistral":
        from langchain_mistralai import ChatMistralAI
        return ChatMistralAI(model=CHAT_MODEL, temperature=0, max_retries=5)
    from langchain_openai import ChatOpenAI
    return ChatOpenAI(model=CHAT_MODEL)


# User-Agent descriptif, comme le demande la politique d'utilisation de l'API Wikimedia
USER_AGENT = "TP-RAG-ECE/1.0 (projet etudiant de chatbot RAG sur 12 pages Wikipedia; python-requests)"
# Copie locale des pages téléchargées : on ne les redemande pas à chaque construction de la base
WIKI_CACHE_DIR = Path(os.getenv("WIKI_CACHE_DIR", "wiki_cache"))


def get_wikipedia_page(title: str):
    """
    Retrieve the full text content of a Wikipedia page.

    :param title: str - Title of the Wikipedia page.
    :return: str - Full text content of the page as raw string.
    """
    URL = "https://fr.wikipedia.org/w/api.php"
    params = {
        "action": "query",
        "format": "json",
        "titles": title,
        "prop": "extracts",
        "explaintext": True,
        "redirects": 1,  # suit les redirections (sinon une page redirigée revient vide)
    }
    headers = {"User-Agent": USER_AGENT}

    response = requests.get(URL, params=params, headers=headers, timeout=30)
    response.raise_for_status()
    data = response.json()

    page = next(iter(data["query"]["pages"].values()))
    return page["extract"] if "extract" in page else None


def fetch_wikipedia_page(title, max_attempts=4, max_wait=60):
    """
    get_wikipedia_page avec gestion du débit limité : en cas d'erreur 429 ou 503, on respecte
    l'en-tête Retry-After s'il est fourni, sinon on attend 5, 10, 20 s (jamais plus de max_wait).
    Après max_attempts essais, l'erreur est relancée.
    """
    for attempt in range(1, max_attempts + 1):
        try:
            return get_wikipedia_page(title)
        except requests.HTTPError as e:
            status = e.response.status_code if e.response is not None else None
            if status not in (429, 503) or attempt == max_attempts:
                raise
            retry_after = e.response.headers.get("Retry-After", "")
            wait = int(retry_after) if retry_after.isdigit() else 5 * 2 ** (attempt - 1)
            wait = min(wait, max_wait)
            print(f"{title} : HTTP {status} (Retry-After : {retry_after or 'absent'}), "
                  f"essai {attempt}/{max_attempts}, nouvelle tentative dans {wait} s")
            time.sleep(wait)


def load_documents():
    """
    Partie 1 — Télécharge toutes les pages de PAGES et renvoie une liste de Document
    (texte + métadonnées "title" et "source").
    Les pages déjà téléchargées sont relues dans WIKI_CACHE_DIR ; les pages vides ou en erreur
    sont ignorées avec un message.
    """
    documents = []
    WIKI_CACHE_DIR.mkdir(exist_ok=True)
    for title in PAGES:
        source = f"https://fr.wikipedia.org/wiki/{title}"
        cache_file = WIKI_CACHE_DIR / f"{title}.json"
        if cache_file.exists():
            text = json.loads(cache_file.read_text(encoding="utf-8"))["text"]
        else:
            try:
                text = fetch_wikipedia_page(title)
            except requests.RequestException as e:
                print(f"Page ignorée (erreur réseau) : {title} ({e})")
                continue
            finally:
                time.sleep(1)  # au plus une requête par seconde
            if text:
                cache_file.write_text(json.dumps({
                    "title": title, "source": source, "n_chars": len(text),
                    "fetched_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                    "text": text,
                }, ensure_ascii=False), encoding="utf-8")
        if not text:
            print(f"Page ignorée (vide) : {title}")
            continue
        documents.append(Document(page_content=text,
                                  metadata={"title": title.replace("_", " "), "source": source}))
    return documents


def split_documents(documents, chunk_size=1000, chunk_overlap=200):
    """Partie 2 — Découpe les documents en chunks (les métadonnées sont recopiées dans chaque chunk)."""
    splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    return splitter.split_documents(documents)


def get_retriever(k=4, search_type="similarity"):
    """
    Parties 2 et 3 — Découpe les documents, calcule les embeddings, les stocke dans
    Chroma (persisté dans PERSIST_DIR) et renvoie un retriever.
    search_type="mmr" : recherche Maximal Marginal Relevance (question 31).
    """
    vectorstore = Chroma(collection_name="wikipedia_ia_generative", embedding_function=get_embeddings(),
                         persist_directory=PERSIST_DIR)
    n_stored = vectorstore._collection.count()
    if n_stored > 0:
        # Question 12 : la base existe déjà sur le disque, on ne recalcule pas les embeddings
        print(f"Base existante rechargée depuis {PERSIST_DIR} ({n_stored} chunks)")
    else:
        documents = load_documents()
        if len(documents) < len(PAGES):
            # on ne persiste pas une base incomplète : elle serait rechargée telle quelle ensuite
            raise RuntimeError(f"Corpus incomplet : {len(documents)}/{len(PAGES)} pages. "
                               "Relancer plus tard (les pages déjà téléchargées sont gardées en cache).")
        chunks = split_documents(documents)
        print(f"{len(documents)} pages découpées en {len(chunks)} chunks, calcul des embeddings...")
        vectorstore.add_documents(chunks)
    search_kwargs = {"k": k}
    if search_type == "mmr":
        search_kwargs["fetch_k"] = 20
    return vectorstore.as_retriever(search_type=search_type, search_kwargs=search_kwargs)


def format_docs(docs):
    """Partie 4 — Concatène les chunks récupérés en un seul texte de contexte."""
    return "\n\n---\n\n".join(
        f"[{i}] Page « {doc.metadata.get('title', '?')} »\n{doc.page_content}" for i, doc in enumerate(docs, 1))


# Question 14 : prompt du RAG
SYSTEM_PROMPT = (
    "Tu es un assistant qui répond à des questions sur l'intelligence artificielle générative. "
    "Réponds en français, uniquement à partir du contexte fourni ci-dessous. "
    "Si la réponse ne figure pas dans le contexte, dis que tu ne sais pas.\n\n"
    "Contexte :\n{context}"
)
PROMPT = ChatPromptTemplate.from_messages([("system", SYSTEM_PROMPT), ("human", "{question}")])

# Question 17 : même prompt sans la consigne « uniquement à partir du contexte » (ni l'abstention qui va avec)
PROMPT_SANS_CONTRAINTE = ChatPromptTemplate.from_messages([
    ("system", "Tu es un assistant qui répond à des questions sur l'intelligence artificielle générative. "
               "Réponds en français.\n\nContexte :\n{context}"),
    ("human", "{question}"),
])

# Question 33 (bonus) : citer le numéro du passage après chaque affirmation
PROMPT_CITATIONS = ChatPromptTemplate.from_messages([
    ("system", SYSTEM_PROMPT + "\n\nAprès chaque affirmation, indique entre crochets le numéro du passage "
               "du contexte qui la justifie, par exemple [1] ou [2][3]."),
    ("human", "{question}"),
])


# --- Limites de débit de l'API (erreur 429) ----------------------------------------
# ChatMistralAI(max_retries=5) ne réessaie que les erreurs réseau (httpx.RequestError / StreamError,
# voir _create_retry_decorator dans langchain_mistralai/chat_models.py) : une réponse 429 devient
# MistralAIRateLimitError et remonte tout de suite. En streaming, l'erreur arrive même pendant
# l'itération, en dehors de ce mécanisme. On espace donc les appels et on réessaie ici.
CHAT_MIN_INTERVAL = float(os.getenv("CHAT_MIN_INTERVAL", "2"))  # secondes au minimum entre deux appels
RATE_LIMIT_ATTEMPTS = 5      # essais au total
RATE_LIMIT_MAX_WAIT = 60     # attente maximale entre deux essais (secondes)
_last_chat_call = 0.0


def _http_status(exc):
    response = getattr(exc, "response", None)
    return getattr(response, "status_code", None) or getattr(exc, "status_code", None)


def _retry_wait(exc, attempt):
    """
    Attente avant le prochain essai, ou None s'il ne faut pas réessayer (avec la raison).
    - quota explicitement nul (en-tête x-ratelimit-limit-... : 0) : réessayer ne sert à rien ;
    - Retry-After plus long que RATE_LIMIT_MAX_WAIT : on abandonne plutôt que de réessayer trop tôt ;
    - sinon Retry-After s'il est donné, ou 2, 4, 8, 16 s.
    """
    headers = getattr(getattr(exc, "response", None), "headers", None) or {}
    for name, value in headers.items():
        if name.lower().startswith("x-ratelimit-limit") and str(value).strip() == "0":
            return None, f"quota nul pour ce modèle ({name}: 0), inutile de réessayer"
    try:
        wait = float(headers.get("retry-after") or headers.get("Retry-After"))
    except (TypeError, ValueError):
        return min(2.0 ** attempt, RATE_LIMIT_MAX_WAIT), None
    if wait > RATE_LIMIT_MAX_WAIT:
        return None, f"le serveur demande d'attendre {wait:.0f} s, réessayer plus tard"
    return max(wait, 0.0), None


def _throttle():
    global _last_chat_call
    wait = _last_chat_call + CHAT_MIN_INTERVAL - time.monotonic()
    if wait > 0:
        time.sleep(wait)
    _last_chat_call = time.monotonic()


def run_chain(chain, inputs, on_token=None):
    """
    Exécute la chaîne (invoke, ou stream si on_token est donné) avec reprise bornée sur 429 / 503.
    En streaming, on ne réessaie que si aucun token n'a encore été affiché : sinon le début de la
    réponse serait affiché deux fois, et l'erreur est remontée telle quelle.
    """
    for attempt in range(1, RATE_LIMIT_ATTEMPTS + 1):
        _throttle()
        parts = []
        try:
            if on_token is None:
                return chain.invoke(inputs)
            for token in chain.stream(inputs):
                parts.append(token)
                on_token(token)
            return "".join(parts)
        except Exception as e:
            status = _http_status(e)
            if status not in (429, 503) or parts or attempt == RATE_LIMIT_ATTEMPTS:
                raise
            wait, reason = _retry_wait(e, attempt)
            if wait is None:
                print(f"[API] HTTP {status} : {reason}. Abandon.", file=sys.stderr, flush=True)
                raise
            print(f"[API] HTTP {status} (limite de débit), essai {attempt}/{RATE_LIMIT_ATTEMPTS}, "
                  f"nouvel essai dans {wait:.0f} s", file=sys.stderr, flush=True)
            time.sleep(wait)


@lru_cache(maxsize=1)
def _default_retriever():
    return get_retriever()


def rag_answer(query, retriever=None, stream=True, prompt=PROMPT):
    """
    Partie 4 — Récupère les chunks pertinents, interroge le LLM et affiche
    la réponse puis ses sources.
    stream=False : pas d'affichage dans le terminal (utilisé par app.py).
    Renvoie (réponse, documents utilisés).
    """
    retriever = retriever or _default_retriever()
    docs = retriever.invoke(query)
    chain = prompt | get_llm() | StrOutputParser()
    inputs = {"context": format_docs(docs), "question": query}
    sources = list(dict.fromkeys(doc.metadata["source"] for doc in docs))
    if not stream:
        return run_chain(chain, inputs), docs
    answer = run_chain(chain, inputs, on_token=lambda token: print(token, end="", flush=True))
    print("\n\nSources :")
    for source in sources:
        print(" -", source)
    return answer, docs


if __name__ == "__main__":
    print(f'Fournisseur : {PROVIDER} (chat : {CHAT_MODEL}, embeddings : {EMBEDDING_MODEL})')
    print('Building retriever...')
    retriever = get_retriever()

    try:
        while True:
            print('-' * 50)
            print('Posez une question :')
            question = input('> ')
            print()
            rag_answer(question, retriever)
            print('\n')

    except (KeyboardInterrupt, EOFError):
        print("\nExiting...")
