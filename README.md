# Company Policy Q&A Assistant

A small retrieval-augmented generation (RAG) service that answers employee questions using only the 10 Kestrel Nova policy documents in `data/policies/`. Every answer cites the document, section and exact text it relies on. If the documents do not contain the answer, the service says so instead of guessing.

It exposes `GET /health` and `POST /ask`, following `API_CONTRACT.md`.

## Setup

You need Python 3.12 (tested on 3.12.10) and a free Groq API key from https://console.groq.com/keys.

```powershell
python -m venv .venv
.\.venv\Scripts\python -m pip install -r requirements.txt
copy .env.example .env
```

On macOS or Linux, use `.venv/bin/python` and `cp .env.example .env`.

Open `.env` and set `GROQ_API_KEY`. The key is only read from the environment; `.env` is in `.gitignore`.

| Variable | Default | Purpose |
|---|---|---|
| `GROQ_API_KEY` | (required) | Groq API key |
| `GROQ_MODEL` | `openai/gpt-oss-120b` | LLM used to write answers |
| `PORT` | `8000` | Port the service listens on |

## Running the service

```powershell
.\.venv\Scripts\python -m app.main
```

The first start downloads the embedding model (about 70 MB) into `.cache/`, which takes a minute or two; later starts load it from disk in a few seconds. On Windows you may see warnings about symlinks from the Hugging Face cache; they are harmless.

Try it from a second terminal:

```powershell
Invoke-RestMethod http://localhost:8000/health
Invoke-RestMethod -Method Post -Uri http://localhost:8000/ask -ContentType "application/json" -Body '{"question": "How much paternity leave do I get?"}'
```

or with curl:

```bash
curl -X POST http://localhost:8000/ask -H "Content-Type: application/json" -d '{"question": "How much paternity leave do I get?"}'
```

## Models used

| Role | Model | Where it runs |
|---|---|---|
| Embeddings | `BAAI/bge-small-en-v1.5` (384 dimensions, quantized ONNX build) via [fastembed](https://github.com/qdrant/fastembed) | Locally, on the CPU |
| Answer generation | `openai/gpt-oss-120b` via the Groq API, `temperature=0`, strict JSON schema output | Groq (free tier) |

## Design choices

### How documents are split

Each policy is split into one chunk per top-level section (`## 4. Accommodation`), giving 48 chunks of 60 to 343 characters. Subsections (`###`) stay inside their parent section.

- The API contract cites by top-level section number, so a section is the natural unit: every chunk maps to exactly one citable `doc_id#section`.
- The policies are short and each section covers one rule, so fixed-size splitting would only risk cutting a rule in half.
- The chunk text is kept exactly as written. Quotes are checked word for word, so the text the model sees must be the text in the file.

The line under each title (policy number, version, effective date, owner) is not inside a numbered section, so it is not indexed. Questions such as "who owns the travel policy?" are therefore refused; see Known limitations.

### Embedding model

`bge-small-en-v1.5` is small enough to run on a laptop CPU, is trained for matching questions to passages, and embeds queries and passages slightly differently, which suits question answering. Running it through fastembed (ONNX) avoids installing PyTorch, which keeps setup quick for anyone running this service.

Each chunk is embedded as `"<document title>: <section heading>\n<section text>"`, so a line like "maximum NGN 80,000 per night" carries the context that it is about travel and accommodation. Search is cosine similarity over an in-memory NumPy matrix; with 48 chunks no vector database is needed.

### How many chunks are retrieved

Each question retrieves **8 chunks**. I labelled the chunk(s) that answer each of the 12 answerable test questions and measured retrieval:

| k | Mean recall | All needed chunks found |
|---|---|---|
| 1 | 0.750 | 8 / 12 |
| 3 | 0.875 | 10 / 12 |
| 5 | 0.875 | 10 / 12 |
| 6 | 1.000 | 12 / 12 |
| 8 | 1.000 | 12 / 12 |

Mean reciprocal rank is 0.889. Two answers rank 6th: question 4 ("Which days am I expected to be in the office?" against a section about "anchor days", which shares almost no words with the question) and the approval rule needed for question 11. k = 6 is the minimum that finds everything; I use 8 for headroom on unseen questions, since 8 short chunks are only about 2,000 characters of context.

Run `python -m scripts.eval_retrieval` to reproduce these numbers.

### How refusal works

A similarity cutoff cannot decide refusals here. The best score for question 13 (pensions, not in the documents) is 0.681, higher than the best score for question 7 (a lost laptop, which is answerable) at 0.679. Similarity measures whether text is on the same topic, not whether it answers the question.

Refusal is therefore decided in two layers:

1. **The model:** it receives the 8 chunks, each labelled `[doc_id#section]`, and must return `answered`, `answer` and `citations` (enforced by a strict JSON schema). The prompt tells it to use only the excerpts, to set `answered` to false when they do not contain the answer, and to copy quotes word for word.
2. **The code checks every citation.** A citation is kept only if its quote appears word for word, ignoring `*`, `#`, `-` and extra spaces, in a chunk that was actually retrieved, from the document the model named. If the model names the wrong section of the right document (it sometimes writes the heading instead of the number), the section is corrected from where the quote was found. If the model refuses, the answer is empty, or no citation survives, the response is a refusal with the fixed text and an empty citation list. The model's own wording is never shown when it refuses, so a guess cannot leak through.

This check is stricter than the contract's: it compares each quote against one section rather than the whole file, so any quote it accepts will also pass the graders' check.

### Errors

- `422` with `{"error": "..."}` when `question` is missing, empty or blank, over 1,000 characters, not a string, or the body is not valid JSON.
- `500` with `{"error": "..."}` when Groq fails or anything unexpected happens. Details are written to the server log, never to the response.
- The Groq client times out after 25 seconds with one retry, so a request stays under the 60-second limit.

## Project layout

| Path | Contents |
|---|---|
| `app/ingest.py` | Loading the policies and splitting them into sections |
| `app/retrieval.py` | Embeddings and cosine-similarity search |
| `app/llm.py` | Groq client and the JSON schema for answers |
| `app/answer.py` | Prompt, context building, citation checks and refusals |
| `app/main.py` | FastAPI service |
| `app/metrics.py`, `app/evaluation.py` | Retrieval metrics and answer grading |
| `scripts/evaluate.py` | Runs the 15 test questions against the service and writes `results.csv` |
| `scripts/eval_retrieval.py` | Measures retrieval recall for different k |
| `scripts/ask.py`, `scripts/try_search.py` | Asking one question, or inspecting search results, from the terminal |
| `data/` | Policies, test questions, retrieval labels, expected facts and manual outcome reviews |

## Tests

```powershell
.\.venv\Scripts\python -m pip install -r requirements-dev.txt
.\.venv\Scripts\python -m pytest
```

The 82 tests use fake embedders and a fake LLM, so they need no network, model download or API key. They cover chunking, search, metrics, citation checking, refusals and every case in the API contract.

## Evaluation

With the service running:

```powershell
.\.venv\Scripts\python -m scripts.evaluate
```

This sends the 15 questions to `POST /ask` (8 seconds apart, to stay inside Groq's free-tier limits) and writes `results.csv`. Each outcome is first suggested automatically: answers must match the expected facts in `data/expected_answers.json` and cite the expected documents. I then read every answer against the policies and recorded my own judgement in `data/outcome_overrides.csv` where it differed. `python -m scripts.evaluate --rescore` regrades the saved answers without calling the model again.

| id | Outcome | Notes |
|---|---|---|
| 1 to 6, 8, 9, 11, 12 | correct | Question 12: minor overstatement ("will be deducted" where the policy says "where possible") |
| 7 | partially_correct | Also says to file a police report; the policy requires that only for theft, and the question is about a lost laptop |
| 10 | partially_correct | Opens with "No", but the policy says Compliance decides whether the gift may be kept |
| 13, 14, 15 | correct_refusal | |

The two failures have the same cause: the model claimed more than the source says. The automatic fact check cannot catch this, because it checks that the right facts are present, not that nothing wrong was added; it took a manual read.

Answers also vary between runs even at `temperature=0`. In an earlier run, question 11 was graded `partially_correct`; in the run reported here it is correct.

## Known limitations

[WRITEUP.md](WRITEUP.md) discusses the failures, what I would improve and these limitations in more detail.

- The metadata line of each policy (number, version, effective date, owner) is not indexed, so questions about it are refused.
- Retrieval relies on meaning alone, so questions phrased very differently from the policy text rank the right section lower (question 4 ranks it 6th). Adding keyword search (hybrid retrieval) would help.
- The model can overstate a policy, as in questions 7 and 10. The citation check confirms the quotes are real, not that the answer follows from them.
- The service depends on Groq's free tier: about 30 requests per minute and a per-minute token limit. Heavy use returns `500` errors until the limit resets.

## Summary

| | Count |
|---|---|
| Correct answers | 10 |
| Correct refusals | 3 |
| Failures | 2 (both `partially_correct`: questions 7 and 10) |
