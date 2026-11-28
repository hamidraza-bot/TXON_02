# TXON_02 — Text Keyword Search & Document Q&A

**TXON Internship · Level-01 (Beginner) · Week 2**

A command-line tool that answers questions about a folder of plain-text
documents — and refuses to answer when the documents don't contain the
answer. It retrieves the most relevant paragraphs first, then answers
**strictly from that retrieved context**, either with an LLM (OpenAI) or
by quoting the source lines directly (extractive mode, no API key needed).

The sample documents in `docs/` describe real, verifiable work by
Hamid Raza: n8n automation workflows, the Aria AI voice receptionist,
and AI chatbots / lead capture.

## What it does

1. **Loads** every `.txt` file from a folder (default `docs/`) and splits
   each document into paragraphs.
2. **Retrieves** the most relevant paragraphs for your question:
   - **TF-IDF + cosine similarity** with scikit-learn (`TfidfVectorizer`),
     when scikit-learn is installed.
   - **Pure-Python keyword fallback** (IDF-weighted token-overlap scoring)
     when scikit-learn is not installed — no extra dependency required.
3. **Answers** in one of two modes:
   - **LLM mode** (default): the retrieved paragraphs + your question are
     sent to an OpenAI model with a strict "answer only from the context"
     instruction. Needs `OPENAI_API_KEY`.
   - **Extractive mode** (`--extractive`): no API key. The answer is the
     most relevant lines quoted directly from the documents, each with its
     source file and paragraph number.
4. **Refuses honestly**: if the best paragraph is barely relevant, or it
   only shares a word or two with the question, the tool prints
   `I couldn't find that in the provided documents.` instead of guessing.

## Tech stack

| Piece | Technology |
|---|---|
| Language | Python 3.10+ (developed/tested on 3.12) |
| Retrieval | scikit-learn `TfidfVectorizer` + cosine similarity (optional) |
| Fallback retrieval | Pure Python (standard library only) |
| LLM | OpenAI API (`openai` package, model `gpt-4o-mini` by default) |
| Documents | Plain `.txt` files, split into paragraphs |

## Setup

```bash
git clone <your-repo-url>
cd TXON_02

# (recommended) create a virtual environment
python3 -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

pip install -r requirements.txt

# Only needed for LLM mode — copy the example and add your own key
cp .env.example .env            # then edit .env and set OPENAI_API_KEY
export OPENAI_API_KEY="sk-..."  # or set it in your shell
```

`scikit-learn` is **optional**. If it is not installed, `qa.py` prints a
note and uses the pure-Python keyword fallback automatically. Only the
`openai` package is required for LLM mode; extractive mode needs no
third-party packages at all.

## How to run

### Extractive mode (no API key)

```bash
python qa.py --extractive --question "What does Aria do?"
```

```
Loaded 16 paragraphs from 3 document(s).

Question: What does Aria do?

Retrieved sources (method: tfidf (scikit-learn)):
  [1] 02-aria-ai-voice-receptionist.txt ¶3  (score 0.256)
  [2] 02-aria-ai-voice-receptionist.txt ¶5  (score 0.171)
  [3] 02-aria-ai-voice-receptionist.txt ¶2  (score 0.158)

Answer (extractive — quoted from the documents):
  "Aria saves the lead's details to Google Sheets so the business has a record of who called and what they asked for."  — 02-aria-ai-voice-receptionist.txt ¶3
  "After a call, Aria also sends a summary of the conversation by email through Gmail, so the business owner can read what happened without listening to a recording."  — 02-aria-ai-voice-receptionist.txt ¶3
  "When a caller rings, Aria greets them, listens to what they need, and answers their questions in a natural conversation."  — 02-aria-ai-voice-receptionist.txt ¶2
  "It can book appointments for the caller and take down their details as a lead."  — 02-aria-ai-voice-receptionist.txt ¶2
```

More examples:

```bash
# How many workflows are in the library?
python qa.py --extractive --question "How many n8n workflows are in the templates library?"
# -> "The library contains seven workflows." — 01-n8n-automation-workflows.txt ¶2

# Retrieve more context per question
python qa.py --extractive --top-k 5 --question "What is Hamid's hourly rate on Upwork?"
# -> "He offers AI agents, chatbots, and n8n workflows at a rate of 20 US dollars per hour."

# Use a different folder of documents
python qa.py --extractive --docs ./my-docs --question "What does Aria do?"

# No --question? You are prompted interactively
python qa.py --extractive
```

### LLM mode (needs `OPENAI_API_KEY`)

```bash
export OPENAI_API_KEY="sk-..."
python qa.py --question "What does Aria do?"
python qa.py --question "How does Aria log its calls?" --model gpt-4o-mini
```

### The refusal case — a question the documents do NOT answer

```bash
python qa.py --extractive --question "What is Hamid's monthly revenue from freelance clients?"
```

```
Question: What is Hamid's monthly revenue from freelance clients?

Retrieved sources (method: tfidf (scikit-learn)):
  [1] 03-ai-chatbots-lead-capture.txt ¶5  (score 0.261)
  [2] 01-n8n-automation-workflows.txt ¶5  (score 0.242)
  [3] 03-ai-chatbots-lead-capture.txt ¶1  (score 0.084)

Answer: I couldn't find that in the provided documents.
(Best paragraph scored 0.261 with 40% of the question's key words covered — below the thresholds; refusing rather than guessing.)
```

The documents mention freelance work and an hourly rate, but nothing
about monthly revenue — so the tool refuses instead of inventing a number.

## How retrieval and the strict-context prompt work

### Retrieval

- Documents are split into paragraphs at blank lines. Titles and heading
  underlines are dropped; each paragraph keeps its source file and
  paragraph number (`02-aria-ai-voice-receptionist.txt ¶3`).
- **TF-IDF path:** `TfidfVectorizer` (with a small custom stopword list
  shared with the fallback, so both paths treat a question the same way)
  turns paragraphs and the question into vectors; cosine similarity ranks
  them and the top `--top-k` are kept.
- **Keyword fallback path:** the question is tokenised (lowercased,
  stopwords removed); each matching token contributes its inverse
  document frequency, so rare words count more than common ones. The
  score is normalised by the question's total IDF, roughly a 0–1 scale.
- **Refusal rule:** the answer is refused when the best paragraph's score
  is below `0.08`, **or** when it covers less than half of the question's
  content words. The second check matters on a small corpus: a question
  can share one ordinary word with a paragraph ("freelance") and still
  score above the threshold while being about something the documents
  never mention ("monthly revenue").

### The strict-context prompt (LLM mode)

The exact system prompt sent to the model (see `SYSTEM_PROMPT` in
`qa.py`):

> You are a document question-answering assistant. Answer the user's
> question using ONLY the information in the context provided below. Do
> not use any outside knowledge, and do not invent facts, numbers, names,
> or details that are not in the context. If the answer is not in the
> context, say exactly: "I couldn't find that in the provided documents."
> Keep the answer short and factual, and mention which document(s) the
> information came from.

The user message sent with it is:

```
Context from the documents:
[Source: <file> ¶<n>]
<paragraph text>
...

Question: <question>

Answer using ONLY the context above.
```

`temperature` is set to `0.0` to keep answers deterministic and to
discourage invented details.

## Project structure

```
TXON_02/
├── qa.py                  # CLI: load, retrieve, answer (LLM + extractive)
├── docs/
│   ├── 01-n8n-automation-workflows.txt    # n8n templates library (7 workflows)
│   ├── 02-aria-ai-voice-receptionist.txt  # Aria: 24/7 calls, booking, Sheets, Gmail
│   └── 03-ai-chatbots-lead-capture.txt    # AI chatbots, lead capture, about Hamid
├── requirements.txt       # openai; scikit-learn (optional — fallback exists)
├── .env.example           # OPENAI_API_KEY= (no real value)
├── .gitignore             # venv/, __pycache__/, .env, *.pyc
├── LICENSE                # MIT, copyright (c) 2026 Hamid Raza
└── README.md              # this file
```

## Limitations (honest)

- **Small corpus, simple retrieval.** TF-IDF is keyword-based: it matches
  words, not meaning. A question phrased with synonyms the documents
  don't use ("earnings" instead of "rate") may retrieve poorly or be
  refused. There is no semantic/embedding search and no re-ranking.
- **Extractive answers quote, they don't synthesise.** The extractive
  mode returns the most relevant sentences verbatim; it cannot combine
  facts from several paragraphs into one flowing answer — that is what
  LLM mode is for.
- **The refusal thresholds are tuned for these sample documents**
  (score `0.08`, coverage `50%`). On a larger or very different document
  set they may need adjusting.
- **LLM mode was not tested with a live API key** (none was available),
  so the OpenAI call path is code-reviewed only. The no-key error path
  was tested and exits cleanly with instructions.
- **Sample documents are summaries, not source material.** They describe
  Hamid's real work in plain language but are written for this task; no
  clients, statistics, or credentials are claimed anywhere in them.

## Tested

Tested on Python 3.12.3 (Linux), 28 Nov 2026:

- `python3 -m py_compile qa.py` — passes.
- Extractive mode, **TF-IDF path** (scikit-learn 1.9.1 in a venv), 4
  questions: "What does Aria do?" (correct Aria facts quoted),
  "How many n8n workflows are in the templates library?" ("seven
  workflows"), "What is Hamid's hourly rate on Upwork?" ("20 US dollars
  per hour"), and the unanswerable "What is Hamid's monthly revenue from
  freelance clients?" (correctly refused).
- Extractive mode, **pure-Python fallback path** (system Python with no
  sklearn installed), same 3 core questions: identical correct answers
  and the same refusal.
- Interactive prompt (no `--question`), `--top-k`, and `--docs` flags —
  all work.
- LLM mode without `OPENAI_API_KEY` — exits with a clear error telling
  the user to set the key or use `--extractive`.
- LLM mode with a live key — **not tested** (no key available).

## License

MIT — see [LICENSE](LICENSE). Copyright (c) 2026 Hamid Raza.
