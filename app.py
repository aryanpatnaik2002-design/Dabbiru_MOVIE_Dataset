"""
Movie Metadata RAG Assistant
----------------------------
Flask web app that performs Retrieval-Augmented Generation (RAG)
over the movies_metadata.csv dataset using TF-IDF retrieval and
an Ollama-hosted LLM (minimax-m2.1:cloud) for grounded answers.

Run: python app.py
URL: http://127.0.0.1:5005
"""

import os
import requests
import pandas as pd
from flask import Flask, render_template, request
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


# -----------------------------
# Configuration
# -----------------------------
CSV_URL = "https://hiperc.buffalostate.edu/courses/movies_metadata.csv"
LOCAL_CSV = "movies_metadata.csv"  # optional local cache fallback
OLLAMA_URL = "http://localhost:11434/api/generate"
OLLAMA_MODEL = "minimax-m2.1:cloud"
TOP_K = 5

app = Flask(__name__)

# Globals populated by init_app()
movies_df: pd.DataFrame | None = None
tfidf_vectorizer: TfidfVectorizer | None = None
tfidf_matrix = None


# -----------------------------
# RAG Pipeline
# -----------------------------
def load_movies() -> pd.DataFrame:
    """Load and clean the movies dataset from the provided URL.

    Keeps useful columns (title, overview, genres, release_date, vote_average),
    drops rows missing a title or overview, and builds a combined search_text
    field used for TF-IDF retrieval.
    """
    # Prefer remote URL; fall back to a local cached copy if download fails
    try:
        df = pd.read_csv(CSV_URL, low_memory=False)
    except Exception as e:
        if os.path.exists(LOCAL_CSV):
            print(f"[load_movies] Remote load failed ({e}); using local cache.")
            df = pd.read_csv(LOCAL_CSV, low_memory=False)
        else:
            raise

    keep_cols = ["title", "overview", "genres", "release_date", "vote_average"]
    cols = [c for c in keep_cols if c in df.columns]
    df = df[cols].copy()

    # Clean: require title + overview
    df = df.dropna(subset=["title", "overview"])
    df["title"] = df["title"].astype(str).str.strip()
    df["overview"] = df["overview"].astype(str).str.strip()
    df = df[df["title"] != ""]
    df = df[df["overview"] != ""]

    if "genres" in df.columns:
        df["genres"] = df["genres"].astype(str).fillna("")
    else:
        df["genres"] = ""

    if "release_date" in df.columns:
        df["release_date"] = df["release_date"].astype(str).fillna("")
    else:
        df["release_date"] = ""

    if "vote_average" in df.columns:
        df["vote_average"] = pd.to_numeric(df["vote_average"], errors="coerce").fillna(0.0)
    else:
        df["vote_average"] = 0.0

    # Combined retrieval text
    df["search_text"] = (
        df["title"].fillna("") + " . " +
        df["genres"].fillna("") + " . " +
        df["overview"].fillna("")
    )

    df = df.reset_index(drop=True)
    return df


def build_index(df: pd.DataFrame):
    """Build a TF-IDF matrix over the dataframe's search_text column."""
    vec = TfidfVectorizer(
        stop_words="english",
        max_features=50_000,
        ngram_range=(1, 2),
    )
    matrix = vec.fit_transform(df["search_text"].values)
    return vec, matrix


def retrieve_movies(question: str, top_k: int = TOP_K) -> list[dict]:
    """Retrieve top-k movie rows most similar to the question using cosine similarity."""
    if not question or not question.strip():
        return []
    q_vec = tfidf_vectorizer.transform([question])
    sims = cosine_similarity(q_vec, tfidf_matrix).flatten()
    if sims.size == 0:
        return []

    top_idx = sims.argsort()[::-1][:top_k]
    rows = []
    for idx in top_idx:
        score = float(sims[idx])
        if score <= 0:
            continue
        r = movies_df.iloc[int(idx)]
        rows.append({
            "title": r.get("title", ""),
            "overview": r.get("overview", ""),
            "genres": r.get("genres", ""),
            "release_date": r.get("release_date", ""),
            "vote_average": float(r.get("vote_average", 0.0) or 0.0),
            "score": round(score, 4),
        })
    return rows


def build_context(rows: list[dict]) -> str:
    """Build a compact, numbered context block from retrieved rows for the LLM."""
    if not rows:
        return "(no movies retrieved)"
    parts = []
    for i, r in enumerate(rows, start=1):
        parts.append(
            f"[{i}] Title: {r['title']}\n"
            f"    Genres: {r['genres']}\n"
            f"    Release Date: {r['release_date']}\n"
            f"    Vote Avg: {r['vote_average']}\n"
            f"    Overview: {r['overview']}"
        )
    return "\n\n".join(parts)


def ask_ollama(question: str, context: str) -> str:
    """POST a grounded prompt to Ollama /api/generate using minimax-m2.1:cloud."""
    prompt = (
        "You are a helpful Movie Metadata assistant. Answer the user's question using ONLY "
        "the retrieved movie context provided below. Cite movie titles when appropriate. "
        "If the retrieved context does not contain enough information to answer, reply: "
        "\"The retrieved context does not contain enough information to answer that.\" "
        "Do NOT invent movies or facts that are not in the context.\n\n"
        f"Retrieved Context:\n{context}\n\n"
        f"User Question: {question}\n\n"
        "Concise grounded answer:"
    )

    payload = {
        "model": OLLAMA_MODEL,
        "prompt": prompt,
        "stream": False,
    }

    try:
        resp = requests.post(OLLAMA_URL, json=payload, timeout=180)
        resp.raise_for_status()
        data = resp.json()
        return (data.get("response") or "(empty response from model)").strip()
    except requests.exceptions.ConnectionError:
        return (
            "ERROR: Could not connect to Ollama at http://localhost:11434. "
            "Start it with `ollama serve` and ensure the model is pulled: "
            "`ollama run minimax-m2.1:cloud`."
        )
    except requests.exceptions.Timeout:
        return "ERROR: Request to Ollama timed out. Try again or check the Ollama service."
    except requests.exceptions.HTTPError as e:
        return f"ERROR: Ollama HTTP error: {e} | Response: {getattr(e.response, 'text', '')[:300]}"
    except ValueError:
        return "ERROR: Ollama returned an unparseable (non-JSON) response."
    except Exception as e:  # noqa: BLE001
        return f"ERROR: Ollama request failed: {e}"


# -----------------------------
# Flask route
# -----------------------------
@app.route("/", methods=["GET", "POST"])
def home():
    question = ""
    rows: list[dict] = []
    answer = ""
    error = ""
    context_preview = ""

    if request.method == "POST":
        question = (request.form.get("question") or "").strip()
        if not question:
            error = "Please enter a movie-related question."
        else:
            rows = retrieve_movies(question, top_k=TOP_K)
            if not rows:
                error = "No matching movies were found in the dataset for that query."
            else:
                context = build_context(rows)
                context_preview = context
                answer = ask_ollama(question, context)

    return render_template(
        "index.html",
        question=question,
        rows=rows,
        answer=answer,
        error=error,
        context_preview=context_preview,
        model=OLLAMA_MODEL,
        top_k=TOP_K,
        dataset_size=(len(movies_df) if movies_df is not None else 0),
    )


# -----------------------------
# App init
# -----------------------------
def init_app() -> None:
    """Load the dataset and build the TF-IDF index at startup."""
    global movies_df, tfidf_vectorizer, tfidf_matrix
    print("[init] Loading movies dataset...")
    movies_df = load_movies()
    print(f"[init] Loaded {len(movies_df):,} movies.")
    print("[init] Building TF-IDF index...")
    tfidf_vectorizer, tfidf_matrix = build_index(movies_df)
    print("[init] Index ready.")


if __name__ == "__main__":
    init_app()
    app.run(host="127.0.0.1", port=5005, debug=False)
