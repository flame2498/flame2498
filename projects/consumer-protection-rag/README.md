# Consumer protection document assistant

An assistant for searching consumer notices, including scanned PDFs. It remembers which document a follow-up refers to and asks for clarification when the reference is ambiguous. The included examples describe a fictional shop.

[Search and answer logic](consumer_search.py) · [Streamlit app](app.py) · [Tests](test_search.py) · [Portfolio](https://github.com/flame2498)

## Try a conversation

| Question | Local answer from the demo |
| --- | --- |
| When does the returns team acknowledge a damaged item request? | The returns team acknowledges a damaged item request within two working days. |
| Who signed it? | Signed by the Aster customer care team. |

Both answers are extracted from the [returns example](examples/Returns_Advisory.txt). Start a fresh conversation with just “Who signed it?” and the app asks you to specify a document.

## Run locally

Use Python 3.12 and a Python build with SQLite FTS5. These commands start the offline demo on macOS or Linux.

```bash
git clone https://github.com/flame2498/flame2498.git
cd flame2498/projects/consumer-protection-rag
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python index.py
python -m unittest -v
python -m streamlit run app.py
```

To use another collection, put your PDF, TXT or Markdown files in `Data/raw` and run `python index.py Data/raw`. Rebuilding replaces the local page index. Run `python index.py` to return to the examples.

## How it works

1. [Indexing](index.py) reads digital text first. For scanned pages, PyMuPDF runs OCR and stores a page image locally. Identical files are indexed once.
2. SQLite FTS5 ranks overlapping passages. Optional semantic search combines these matches with MiniLM results from a local Qdrant collection using reciprocal rank fusion.
3. A follow-up can reuse the previous document. Questions about authorship also search signature pages.
4. Local mode returns a matching sentence. With Gemini enabled, the app sends the question, a relevant prior topic, selected excerpts and up to two scan images to the model. Internal evidence IDs help keep subsequent turns on topic.

### Optional modes

- **Gemini generation.** Install `python -m pip install -r requirements-gemini.txt`. Set `GEMINI_MODEL` to an available Gemini model ID and `GEMINI_API_KEY` in your local environment. Restart the app and select **Generate answers with Gemini**. Only use documents you are permitted to send to the provider.
- **Vector search.** Install `python -m pip install -r requirements-dense.txt`. Stop the running app, run `python index.py --dense` for the demo or `python index.py Data/raw --dense` for your own collection, then restart. The first build downloads MiniLM. Enable **Include MiniLM search** in the sidebar.

## Limits

OCR may misread scans. A keyword match can return a loosely related sentence, and a generated answer can be wrong. Check important details against the original notice. This project demonstrates document retrieval and does not offer legal advice.

The [test suite](test_search.py) covers follow-up questions, duplicate documents, missing matches, native PDFs, OCR, scoped vector results and generation with a simulated model. The live model and embedding downloads are optional.
