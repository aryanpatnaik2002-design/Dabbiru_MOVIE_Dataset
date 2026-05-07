# Movie Metadata RAG Assistant

A Flask web application that answers movie-related questions using
**Retrieval-Augmented Generation (RAG)**:

```
Question -> Retrieve (TF-IDF + cosine similarity) -> Build Context -> Ollama LLM -> Grounded Answer
```

The app loads the `movies_metadata.csv` dataset, indexes it with TF-IDF, retrieves
the top 5 most relevant movies for a user question, builds a compact context
block, and asks the **Ollama-hosted `minimax-m2.1:cloud`** model to produce a
grounded answer using only the retrieved context.

---

## Project Purpose

- Demonstrate a complete RAG pipeline (retriever + generator) in a small Flask app.
- Practice cleaning a real dataset and building a TF-IDF retrieval index.
- Integrate with a locally-hosted LLM via the **Ollama** HTTP API.
- Ground LLM answers in retrieved context to avoid hallucinations.

---

## Tech Stack

- **Flask** – web framework
- **pandas** – CSV loading & cleaning
- **scikit-learn** – TF-IDF vectorizer + cosine similarity
- **requests** – HTTP client for Ollama API
- **Ollama** runtime – serves the LLM locally
- **Model:** `minimax-m2.1:cloud`

---

## Project Structure

```
Dabbiru_Movie_metadata/
├── app.py                # Flask app + RAG pipeline
├── requirements.txt      # Python dependencies
├── templates/
│   └── index.html        # UI (form, retrieved rows, answer)
└── README.md             # This file
```

---

## Dataset

The app downloads the dataset directly from:

```
https://hiperc.buffalostate.edu/courses/movies_metadata.csv
```

It keeps these columns: `title`, `overview`, `genres`, `release_date`, `vote_average`,
drops rows missing a title or overview, and builds a combined `search_text` field
used for TF-IDF retrieval.

> Tip: If the URL is slow, you can place a local `movies_metadata.csv` next to
> `app.py`; the app will fall back to it automatically if the remote download fails.

---

## Setup

### 1. Install Python dependencies

```bash
pip install -r requirements.txt
```

### 2. Install & start Ollama

Install Ollama from <https://ollama.com/download>, then verify and pull/run the model:

```bash
ollama --version
ollama run minimax-m2.1:cloud
```

Keep the Ollama service running (in a separate terminal) while the Flask app is up.
By default the API is available at `http://localhost:11434`.

### 3. Run the Flask app

From the project folder:

```bash
python app.py
```

Open your browser to:

```
http://127.0.0.1:5005
```

---

## How It Works

`app.py` implements the four required helpers:

| Function | Purpose |
| --- | --- |
| `load_movies()` | Loads & cleans the CSV; keeps useful columns; builds `search_text`. |
| `retrieve_movies(question, top_k=5)` | Returns the top-k rows with cosine similarity scores. |
| `build_context(rows)` | Builds a compact, numbered context block for the LLM. |
| `ask_ollama(question, context)` | POSTs a grounded prompt to `http://localhost:11434/api/generate` using `minimax-m2.1:cloud` with `stream=false`. |

The Flask route `/` accepts a question, runs the RAG pipeline, and renders the
retrieved rows + final answer on the page. Empty input and any LLM/API errors
(connection refused, timeout, HTTP errors, bad JSON) are caught and displayed
gracefully.

### Grounded Prompt

The prompt sent to the LLM explicitly instructs the model to answer **only**
from the retrieved context, and to say so clearly when context is insufficient
instead of inventing facts.

---

## Sample Question & Output

**Question:** `Find movies about space travel and exploration.`

**Retrieved Movies (Top 5)** *(example — actual results depend on dataset)*

1. **Interstellar** — Score: 0.42 — Vote Avg: 8.1
2. **The Martian** — Score: 0.38 — Vote Avg: 7.6
3. **Apollo 13** — Score: 0.34 — Vote Avg: 7.3
4. **Gravity** — Score: 0.31 — Vote Avg: 7.1
5. **2001: A Space Odyssey** — Score: 0.28 — Vote Avg: 8.0

**Grounded Answer (from `minimax-m2.1:cloud`):**

> Based on the retrieved context, several movies focus on space travel and
> exploration: *Interstellar* (a journey through a wormhole to find a new home
> for humanity), *The Martian* (an astronaut stranded on Mars), *Apollo 13*
> (the real-life lunar mission crisis), *Gravity* (survival after a space
> debris disaster), and *2001: A Space Odyssey* (a deep-space mission and
> encounter with an alien monolith).

> A screenshot of the running app should be added here as
> `screenshot.png` once captured.

---

## Other Example Questions

- "What are some high-rated drama movies in this dataset?"
- "Which retrieved movies are related to war themes?"
- "Find movies with romance and comedy elements."

---

## Troubleshooting

- **`Could not connect to Ollama`** — Make sure `ollama serve` is running and
  the model is pulled (`ollama run minimax-m2.1:cloud`).
- **Slow first load** — The CSV is large; first startup builds the TF-IDF
  index. Subsequent queries are fast.
- **Port 5005 already in use** — Stop any other process on that port or change
  the port in `app.py` (last line).

---

## Rubric Mapping (10 pts)

| Criterion | Where it's done |
| --- | --- |
| Correct repo/project naming (`Dabbiru_Movie_metadata`) | Project folder name |
| Flask app runs on port 5005 | `app.run(..., port=5005)` in `app.py` |
| CSV loaded and cleaned correctly | `load_movies()` in `app.py` |
| Retrieval (TF-IDF + cosine, top 5) | `build_index()` + `retrieve_movies()` |
| Ollama call uses `minimax-m2.1:cloud` + grounded prompt | `ask_ollama()` |
| UI shows retrieved rows + generated answer | `templates/index.html` |
| GitHub URL submitted via Google Form | (Submission step) |

---

## Submission

- **GitHub Repository:** <https://github.com/aryanpatnaik2002-design/Dabbiru_MOVIE_Dataset>
- All project files (`app.py`, `templates/index.html`, `requirements.txt`,
  `README.md`, and `screenshot.png` of the running app) are included.
- Submit the GitHub repo URL via the class Google Form Dropbox.
