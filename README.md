# Búho de Guardia

A medical study app with two modes. **Flashcards** let you flip each card to reveal the answer, and **Quiz** lets you answer interactive multiple-choice questions. The app uses Streamlit, Groq, and BM25 to stay lightweight and can be deployed on Hugging Face Spaces or Streamlit Community Cloud.

## Run locally

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
export GROQ_API_KEY="gsk_..."
streamlit run app.py
```

You can set `GROQ_MODEL` to select a model. The default is `openai/gpt-oss-120b`.

## Study materials

The app includes three default documents from `data/`. You can upload one additional `.txt` or `.md` file from the sidebar. The app keeps the file in memory for the current tab's session. If you close or reload the tab, or open the app in another tab, the app shows the three default documents again.

BM25 retrieves excerpts from the documents available in the session, and Groq uses them to generate flashcards or quiz questions. The app shows which sources it used. Generating a study session requires `GROQ_API_KEY`.

## Retrieval (MiniRAG)

MiniRAG uses `rank-bm25` to split documents into paragraph-based chunks, build an in-memory index, and retrieve the excerpts with the strongest lexical matches. This approach suits the app's small document collection and keeps the installation lightweight by avoiding the need for vector databases and embedding models. ChromaDB, sentence-transformers, and torch are unnecessary.

## Hugging Face Spaces

Create a Space with the **Streamlit** SDK, upload the project files, and add `GROQ_API_KEY` as a Secret. You can also add `GROQ_MODEL` as an optional Variable.

Study progress lasts for the current session. The app is for study purposes only.
# mini-agent-buho-de-guardia
