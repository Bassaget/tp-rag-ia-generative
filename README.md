# TP : Chatbot basé sur un RAG

Chatbot qui répond à des questions sur l'IA générative à partir de 12 pages Wikipédia en français
(LangChain, Chroma, Mistral AI, Streamlit).

## Accès

- Application : https://bassaget-tp-rag-ia-generative.streamlit.app/
- Code : https://github.com/Bassaget/tp-rag-ia-generative

Déployé avec Python 3.12. La clé Mistral est configurée dans les secrets privés de Streamlit.

## Fichiers

| Fichier | Rôle |
|---|---|
| `main.py` | chargement des pages, découpage, base Chroma, chaîne RAG, chatbot en terminal |
| `app.py` | interface web Streamlit |
| `requirements.txt` | dépendances Python |
| `.env.template` | modèle du fichier de configuration (clé API) |
| `Dockerfile`, `.dockerignore` | image Docker (question 28, optionnelle) |

## Installation

```
python -m venv .venv
source .venv/bin/activate      # Windows : .venv\Scripts\activate
pip install -r requirements.txt
cp .env.template .env          # puis renseigner MISTRAL_API_KEY (ou OPENAI_API_KEY)
```

Le fournisseur est choisi selon la clé présente dans `.env` (OpenAI en priorité, sinon Mistral).
Par défaut, le code du sujet utilise `mistral-small-latest` pour le chat et `mistral-embed` pour les
embeddings. Avec notre clé, `mistral-small-latest` renvoyait une erreur 429 avec un quota nul : nous
avons utilisé un autre modèle de chat de Mistral, `ministral-14b-2512`, via la variable `CHAT_MODEL`
(déjà renseignée dans `.env.template`). Les embeddings restent `mistral-embed`.

## Lancement

```
python main.py            # chatbot dans le terminal
streamlit run app.py      # interface web
```

Au premier lancement, les 12 pages sont téléchargées (et gardées dans `wiki_cache/`), puis la base
vectorielle est construite dans `chroma_db_<fournisseur>/`. Aux lancements suivants, la base est
rechargée depuis le disque sans recalculer les embeddings. Si Wikipédia limite le débit (erreur 429),
le programme attend puis réessaie ; s'il manque encore des pages, la base n'est pas construite et il
suffit de relancer plus tard.

Notre accès à Ministral 14B est limité à 2 requêtes par minute (en-têtes API vérifiés le 3 décembre
2026). La configuration fournie espace donc les appels d'au moins 32 s (`CHAT_MIN_INTERVAL`).
Ce délai peut être adapté aux limites du compte utilisé. Une erreur 429 est réessayée jusqu'à
5 fois (attente `Retry-After` si l'API la
donne, sinon 2, 4, 8, 16 s). On ne réessaie pas si l'API indique un quota nul ou demande d'attendre plus
de 60 s : l'erreur est alors affichée, il faut réessayer plus tard.

## Déploiement (Streamlit Community Cloud)

Sur https://share.streamlit.io : *Create app*, indiquer le dépôt, la branche `main` et le fichier
`app.py`, choisir Python 3.12 et ajouter la clé dans *Advanced settings > Secrets* :

```
MISTRAL_API_KEY = "votre-cle-mistral"
CHAT_MODEL = "ministral-14b-2512"
CHAT_MIN_INTERVAL = "32"
```

`app.py` copie ce secret dans les variables d'environnement avant d'importer `main.py` ; en local,
c'est le fichier `.env` qui est utilisé.

## Docker (optionnel)

```
docker build -t tp-rag .
docker run -p 8501:8501 --env-file .env tp-rag
```

Le lancement Docker n'a pas été testé ; les vérifications ont été faites avec l'environnement Python local.
