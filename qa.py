#!/usr/bin/env python3
"""
TXON_02 — Text Keyword Search & Document Q&A
================================================
TXON Internship, Level-01 (Beginner), Week 2.

A small command-line question-answering tool over a folder of plain-text
documents:

1. Load every ``.txt`` file from a folder (default: ``docs/``).
2. Split each document into paragraphs.
3. Retrieve the most relevant paragraphs for a question:
   - Preferred path: TF-IDF (scikit-learn ``TfidfVectorizer``) +
     cosine similarity.
   - Fallback path: pure-Python keyword matching (token-overlap scoring
     weighted by inverse document frequency), used automatically when
     scikit-learn is not installed.
4. Answer the question:
   - LLM mode (default): the retrieved paragraphs and the question are
     passed to an OpenAI model with a strict instruction to answer ONLY
     from the provided context — and to say so clearly when the answer
     is not in the documents. Requires the ``OPENAI_API_KEY``
     environment variable.
   - Extractive mode (``--extractive``): no API key needed. The answer
     is the most relevant lines quoted directly from the documents,
     each with its source file and paragraph reference.

Usage:
    python qa.py --question "What does Aria do?"
    python qa.py --question "What does Aria do?" --extractive
    python qa.py --docs ./docs --top-k 5 --extractive
    python qa.py                        # interactive prompt
"""

from __future__ import annotations

import argparse
import math
import os
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

DEFAULT_DOCS_DIR = "docs"
DEFAULT_TOP_K = 3
DEFAULT_MODEL = "gpt-4o-mini"

# Minimum relevance score for a retrieved paragraph to count as an answer.
# Below this, the tool refuses instead of guessing.
#   * TF-IDF path: cosine similarity (0.0 – 1.0)
#   * Fallback path: overlap score, normalised to roughly the same range
MIN_RELEVANCE_SCORE = 0.08

REFUSAL = "I couldn't find that in the provided documents."

# The exact prompt sent to the LLM in LLM mode. It is the core of the
# "answer strictly from context" behaviour: the model is told to use ONLY
# the context below, and to refuse when the answer is not there.
SYSTEM_PROMPT = (
    "You are a document question-answering assistant. Answer the user's "
    "question using ONLY the information in the context provided below. "
    "Do not use any outside knowledge, and do not invent facts, numbers, "
    "names, or details that are not in the context. If the answer is not "
    "in the context, say exactly: \"I couldn't find that in the provided "
    "documents.\" Keep the answer short and factual, and mention which "
    "document(s) the information came from."
)

# Common English words that carry no meaning for keyword matching.
# Kept small and generic on purpose.
STOPWORDS = {
    "a", "an", "the", "and", "or", "but", "if", "then", "else", "when",
    "at", "by", "for", "with", "about", "against", "between", "into",
    "through", "during", "before", "after", "above", "below", "to", "from",
    "up", "down", "in", "out", "on", "off", "over", "under", "again",
    "further", "once", "here", "there", "all", "any", "both", "each",
    "few", "more", "most", "other", "some", "such", "no", "nor", "not",
    "only", "own", "same", "so", "than", "too", "very", "can", "will",
    "just", "should", "now", "is", "am", "are", "was", "were", "be",
    "been", "being", "have", "has", "had", "having", "do", "does", "did",
    "doing", "would", "could", "ought", "i", "you", "he", "she", "it",
    "we", "they", "them", "their", "what", "which", "who", "whom",
    "this", "that", "these", "those", "of", "as", "how", "why",
    "s", "t",  # fragments left over from splitting contractions ("it's" -> "it", "s")
}


# ---------------------------------------------------------------------------
# Data model
# ---------------------------------------------------------------------------

@dataclass
class Paragraph:
    """One paragraph of one source document."""

    text: str
    source: str          # file name, e.g. "02-aria-voice-receptionist.txt"
    index: int           # 1-based paragraph number within its file
    score: float = 0.0   # relevance score for the current question

    @property
    def ref(self) -> str:
        """Human-readable source reference, e.g. ``file.txt ¶2``."""
        return f"{self.source} ¶{self.index}"


# ---------------------------------------------------------------------------
# Document loading
# ---------------------------------------------------------------------------

def load_documents(docs_dir: Path) -> list[Paragraph]:
    """Load every ``.txt`` file in *docs_dir* and split it into paragraphs.

    Paragraphs are blocks of text separated by one or more blank lines.
    Very short fragments (under 20 characters) are skipped — they are
    usually stray headings or formatting artefacts, not content.
    """
    if not docs_dir.is_dir():
        print(f"Error: docs folder not found: {docs_dir}", file=sys.stderr)
        sys.exit(1)

    files = sorted(docs_dir.glob("*.txt"))
    if not files:
        print(f"Error: no .txt files found in {docs_dir}", file=sys.stderr)
        sys.exit(1)

    paragraphs: list[Paragraph] = []
    for file in files:
        text = file.read_text(encoding="utf-8")
        blocks = re.split(r"\n\s*\n", text.strip())
        para_no = 0
        for block in blocks:
            # Drop heading underlines ("====", "----") and Markdown-style
            # headings, then collapse wrapped lines into one flowing line
            # so quotes print cleanly on a single line.
            lines = [
                line.strip()
                for line in block.splitlines()
                if not re.fullmatch(r"[=\-#]{2,}", line.strip())
                and not line.strip().startswith("#")
            ]
            block = " ".join(lines).strip()
            if len(block) < 20:
                continue
            # Skip bare titles: short blocks with no sentence-ending
            # punctuation (e.g. "Aria — AI Voice Receptionist").
            if len(block) < 80 and not re.search(r"[.!?]", block):
                continue
            para_no += 1
            paragraphs.append(Paragraph(text=block, source=file.name, index=para_no))

    if not paragraphs:
        print(f"Error: no usable paragraphs found in {docs_dir}", file=sys.stderr)
        sys.exit(1)

    print(f"Loaded {len(paragraphs)} paragraphs from {len(files)} document(s).")
    return paragraphs


# ---------------------------------------------------------------------------
# Retrieval — TF-IDF path (scikit-learn)
# ---------------------------------------------------------------------------

def retrieve_tfidf(paragraphs: list[Paragraph], question: str, top_k: int) -> list[Paragraph]:
    """Rank paragraphs with TF-IDF + cosine similarity (scikit-learn).

    Raises ImportError when scikit-learn is not installed, so the caller
    can fall back to the pure-Python matcher.
    """
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics.pairwise import cosine_similarity

    corpus = [p.text for p in paragraphs]
    # Use the same stopword list as the pure-Python fallback, so both
    # retrieval paths treat a question the same way. (sklearn's built-in
    # "english" list does NOT drop "does", which let a one-word question
    # like "What does Aria do?" match paragraphs through the word "does".)
    vectorizer = TfidfVectorizer(stop_words=sorted(STOPWORDS))
    doc_matrix = vectorizer.fit_transform(corpus)
    query_vector = vectorizer.transform([question])
    similarities = cosine_similarity(query_vector, doc_matrix)[0]

    ranked = sorted(
        (Paragraph(text=p.text, source=p.source, index=p.index, score=float(s))
         for p, s in zip(paragraphs, similarities)),
        key=lambda p: p.score,
        reverse=True,
    )
    return ranked[:top_k]


# ---------------------------------------------------------------------------
# Retrieval — pure-Python fallback (no dependencies)
# ---------------------------------------------------------------------------

def tokenize(text: str) -> list[str]:
    """Lowercase, split on non-letters/digits, drop stopwords."""
    tokens = re.findall(r"[a-z0-9]+", text.lower())
    return [t for t in tokens if t not in STOPWORDS]


def retrieve_keyword(paragraphs: list[Paragraph], question: str, top_k: int) -> list[Paragraph]:
    """Rank paragraphs by IDF-weighted token overlap with the question.

    Pure Python — no third-party packages. Each question token that also
    appears in a paragraph contributes that token's inverse document
    frequency (rare words count more than common ones). The raw score is
    normalised by the total IDF of the question tokens so the result is
    roughly on a 0–1 scale, comparable to the TF-IDF cosine score.
    """
    question_tokens = set(tokenize(question))
    if not question_tokens:
        return [Paragraph(text=p.text, source=p.source, index=p.index, score=0.0)
                for p in paragraphs[:top_k]]

    # Document frequency: in how many paragraphs does each token appear?
    doc_count = len(paragraphs)
    df: dict[str, int] = {}
    para_tokens: list[set[str]] = []
    for p in paragraphs:
        tokens = set(tokenize(p.text))
        para_tokens.append(tokens)
        for token in tokens:
            df[token] = df.get(token, 0) + 1

    # IDF with smoothing so a token in every paragraph still counts a little.
    idf = {t: math.log((doc_count + 1) / (df.get(t, 0) + 1)) + 1.0
           for t in question_tokens}
    total_idf = sum(idf.values())

    ranked: list[Paragraph] = []
    for p, tokens in zip(paragraphs, para_tokens):
        overlap = question_tokens & tokens
        raw = sum(idf[t] for t in overlap)
        score = raw / total_idf if total_idf else 0.0
        ranked.append(Paragraph(text=p.text, source=p.source, index=p.index, score=score))

    ranked.sort(key=lambda p: p.score, reverse=True)
    return ranked[:top_k]


# ---------------------------------------------------------------------------
# Retrieval dispatcher
# ---------------------------------------------------------------------------

def retrieve(paragraphs: list[Paragraph], question: str, top_k: int) -> tuple[list[Paragraph], str]:
    """Retrieve the top-k paragraphs, preferring TF-IDF, else the fallback.

    Returns (ranked_paragraphs, method_name) where method_name is
    ``"tfidf"`` or ``"keyword-fallback"``.
    """
    try:
        return retrieve_tfidf(paragraphs, question, top_k), "tfidf (scikit-learn)"
    except ImportError:
        print("Note: scikit-learn not installed — using pure-Python keyword fallback.")
        return retrieve_keyword(paragraphs, question, top_k), "keyword fallback (pure Python)"


# ---------------------------------------------------------------------------
# Answering — extractive mode (no API key)
# ---------------------------------------------------------------------------

def question_coverage(question: str, paragraph: Paragraph) -> float:
    """Fraction of the question's content words that appear in a paragraph.

    Used alongside the relevance score for the refusal decision: a
    question can share one common word with a paragraph (and still score
    above the threshold on a tiny corpus) while being about something the
    documents never mention — e.g. "monthly revenue" matching a paragraph
    only through the word "freelance". Low coverage means the documents
    do not really cover the question, so the tool refuses instead.
    """
    question_tokens = set(tokenize(question))
    if not question_tokens:
        return 0.0
    paragraph_tokens = set(tokenize(paragraph.text))
    return len(question_tokens & paragraph_tokens) / len(question_tokens)


# ---------------------------------------------------------------------------
# Answering — extractive mode (no API key)
# ---------------------------------------------------------------------------

def answer_extractive(results: list[Paragraph], question: str) -> str:
    """Build an answer by quoting the best lines from the retrieved text.

    Inside each paragraph, sentences are ranked by how many of the
    question's content words they contain, so the most on-topic sentence
    is quoted first. Every quote carries its source reference.
    """
    question_tokens = set(tokenize(question))
    lines: list[str] = []
    for para in results:
        sentences = [re.sub(r"\s+", " ", s).strip()
                     for s in re.split(r"(?<=[.!?])\s+", para.text) if s.strip()]
        # Drop fragments the splitter creates from numbered lists
        # ("1." on its own) and other stubs too short to be an answer.
        sentences = [s for s in sentences
                     if not re.fullmatch(r"\d+\.", s) and len(s) >= 15]
        # Rank sentences: most overlapping question words first, then
        # earliest in the paragraph for a stable, readable order.
        scored = sorted(
            enumerate(sentences),
            key=lambda pair: (-len(question_tokens & set(tokenize(pair[1]))), pair[0]),
        )
        for _, sentence in scored[:2]:
            lines.append(f"  \"{sentence}\"  — {para.ref}")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Answering — LLM mode (OpenAI)
# ---------------------------------------------------------------------------

def answer_with_llm(results: list[Paragraph], question: str, model: str) -> str:
    """Ask an OpenAI model to answer strictly from the retrieved context."""
    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        print(
            "Error: OPENAI_API_KEY is not set.\n"
            "  Set it first:  export OPENAI_API_KEY='sk-...'\n"
            "  Or run with --extractive for the no-API-key mode.",
            file=sys.stderr,
        )
        sys.exit(1)

    try:
        from openai import OpenAI
    except ImportError:
        print("Error: the 'openai' package is not installed. Run: pip install -r requirements.txt",
              file=sys.stderr)
        sys.exit(1)

    context = "\n\n".join(
        f"[Source: {p.ref}]\n{p.text}" for p in results
    )
    user_message = (
        f"Context from the documents:\n{context}\n\n"
        f"Question: {question}\n\n"
        "Answer using ONLY the context above."
    )

    client = OpenAI(api_key=api_key)
    response = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_message},
        ],
        temperature=0.0,  # deterministic, and discourages inventing details
    )
    return response.choices[0].message.content.strip()


# ---------------------------------------------------------------------------
# Output helpers
# ---------------------------------------------------------------------------

def show_retrieved(results: list[Paragraph], method: str) -> None:
    """Print the retrieved sources with their relevance scores."""
    print(f"\nRetrieved sources (method: {method}):")
    for i, para in enumerate(results, start=1):
        preview = " ".join(para.text.split())[:110]
        print(f"  [{i}] {para.ref}  (score {para.score:.3f})")
        print(f"      {preview}...")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="TXON_02 — Ask questions about a folder of .txt documents.",
        epilog="Example: python qa.py --question 'What does Aria do?' --extractive",
    )
    parser.add_argument(
        "--docs", default=DEFAULT_DOCS_DIR,
        help=f"Folder of .txt documents (default: {DEFAULT_DOCS_DIR})",
    )
    parser.add_argument(
        "--question", "-q", default=None,
        help="Question to ask. If omitted, you will be prompted interactively.",
    )
    parser.add_argument(
        "--top-k", type=int, default=DEFAULT_TOP_K,
        help=f"How many paragraphs to retrieve (default: {DEFAULT_TOP_K})",
    )
    parser.add_argument(
        "--extractive", action="store_true",
        help="Answer by quoting the most relevant lines directly (no API key needed).",
    )
    parser.add_argument(
        "--model", default=DEFAULT_MODEL,
        help=f"OpenAI model for LLM mode (default: {DEFAULT_MODEL})",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)

    question = args.question
    if not question:
        question = input("Ask a question about the documents: ").strip()
    if not question:
        print("Error: no question given.", file=sys.stderr)
        sys.exit(1)

    paragraphs = load_documents(Path(args.docs))
    results, method = retrieve(paragraphs, question, args.top_k)

    print(f"\nQuestion: {question}")
    show_retrieved(results, method)

    # Refusal: if even the best paragraph is barely relevant, or if it
    # only shares a word or two with the question (low coverage), the
    # honest answer is that the documents do not cover the question.
    # Refusing beats inventing an answer.
    coverage = question_coverage(question, results[0]) if results else 0.0
    if not results or results[0].score < MIN_RELEVANCE_SCORE or coverage < 0.5:
        print(f"\nAnswer: {REFUSAL}")
        print(f"(Best paragraph scored {results[0].score:.3f} with "
              f"{coverage:.0%} of the question's key words covered — below "
              f"the thresholds; refusing rather than guessing.)")
        return

    if args.extractive:
        print("\nAnswer (extractive — quoted from the documents):")
        print(answer_extractive(results, question))
    else:
        print(f"\nAnswer (LLM mode, model: {args.model}):")
        print(answer_with_llm(results, question, args.model))


if __name__ == "__main__":
    main()
