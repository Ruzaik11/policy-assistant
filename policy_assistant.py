"""
Life Insurance Policy Assistant
--------------------------------
A small retrieval-augmented generation (RAG) app.

It reads PDF policy documents from ./docs, finds the passages relevant to a
question using BM25 keyword ranking, and asks an LLM to answer using ONLY those
passages -- citing the source document and page, and declining when the answer
isn't in the documents.

Retrieval runs locally and free (no API cost). Only the answers call the LLM,
so a full demo costs a few cents.

Run in terminal:  python3 policy_assistant.py --cli
Run the web UI:   streamlit run policy_assistant.py   (optional; see README)
"""

from __future__ import annotations

import argparse
import glob
import os
import re
import sys
import warnings
from pathlib import Path

# Silence a harmless warning from Apple's Python (LibreSSL vs OpenSSL).
warnings.filterwarnings("ignore", message=".*OpenSSL.*")

from dotenv import load_dotenv
from pypdf import PdfReader
from rank_bm25 import BM25Okapi

load_dotenv()

# ---- Configuration -----------------------------------------------------------
DOCS_DIR = Path("docs")
CHUNK_CHARS = 450
CHUNK_OVERLAP = 80
TOP_K = 5

SYSTEM_PROMPT = (
    "You are a life insurance policy assistant. Answer questions using ONLY the "
    "context passages provided. If the answer is not in the context, say you don't "
    "have that information and suggest contacting a licensed advisor. Never invent "
    "coverage details, amounts, dates, or terms. Write in plain, friendly language, "
    "define any insurance jargon you use, and cite the source like [document, p.X]. "
    "Be concise."
)


# ---- PDF loading & chunking --------------------------------------------------
def _split(text: str) -> list[str]:
    """Split text into overlapping character windows."""
    chunks, start = [], 0
    while start < len(text):
        piece = text[start : start + CHUNK_CHARS].strip()
        if piece:
            chunks.append(piece)
        start += CHUNK_CHARS - CHUNK_OVERLAP
    return chunks


def load_chunks(docs_dir: Path) -> list[dict]:
    """Return a list of {text, source, page} from every PDF in docs_dir."""
    chunks: list[dict] = []
    for pdf_path in sorted(glob.glob(str(docs_dir / "*.pdf"))):
        name = Path(pdf_path).name
        try:
            reader = PdfReader(pdf_path)
        except Exception as exc:
            print(f"  ! Skipping {name}: {exc}")
            continue
        for page_num, page in enumerate(reader.pages, start=1):
            text = (page.extract_text() or "").strip()
            for piece in _split(text):
                chunks.append({"text": piece, "source": name, "page": page_num})
    return chunks


# ---- Retrieval (BM25, local & free) ------------------------------------------
_SUFFIXES = ("ational", "ization", "iveness", "fulness", "ousness", "ing",
             "edly", " ment", "ness", "tion", "sion", "ible", "able", "al",
             "ed", "ly", "es", "er", "s")


def _stem(word: str) -> str:
    """Crude, dependency-free stemmer so 'renew/renewed/renewal' etc. match."""
    if word.endswith("ies") and len(word) > 4:
        return word[:-3] + "y"
    for suf in _SUFFIXES:
        suf = suf.strip()
        if word.endswith(suf) and len(word) - len(suf) >= 3:
            return word[: -len(suf)]
    return word


def _tokenize(text: str) -> list[str]:
    return [_stem(w) for w in re.findall(r"[a-z0-9]+", text.lower())]


def build_index() -> tuple[BM25Okapi, list[dict]]:
    chunks = load_chunks(DOCS_DIR)
    if not chunks:
        raise SystemExit(
            "No readable PDFs found in ./docs — add 3-5 policy PDFs and run again."
        )
    bm25 = BM25Okapi([_tokenize(c["text"]) for c in chunks])
    return bm25, chunks


def retrieve(query: str, bm25: BM25Okapi, meta: list[dict], k: int = TOP_K):
    scores = bm25.get_scores(_tokenize(query))
    top = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:k]
    return [(meta[i], float(scores[i])) for i in top]


# ---- LLM answer generation ---------------------------------------------------
def answer(query: str, passages) -> str:
    context = "\n\n".join(
        f"[{p['source']}, p.{p['page']}]\n{p['text']}" for p, _ in passages
    )
    user_msg = f"Context passages:\n\n{context}\n\nQuestion: {query}"
    provider = os.getenv("LLM_PROVIDER", "anthropic").lower()

    if provider == "anthropic":
        from anthropic import Anthropic

        client = Anthropic()  # reads ANTHROPIC_API_KEY from environment
        resp = client.messages.create(
            model=os.getenv("ANTHROPIC_MODEL", "claude-haiku-4-5-20251001"),
            max_tokens=600,
            system=SYSTEM_PROMPT,
            messages=[{"role": "user", "content": user_msg}],
        )
        return resp.content[0].text

    if provider == "openai":
        from openai import OpenAI

        client = OpenAI()  # reads OPENAI_API_KEY from environment
        resp = client.chat.completions.create(
            model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
            max_tokens=600,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_msg},
            ],
        )
        return resp.choices[0].message.content

    raise SystemExit(f"Unknown LLM_PROVIDER '{provider}' (use 'anthropic' or 'openai').")


# ---- Interfaces --------------------------------------------------------------
def run_cli() -> None:
    print("Indexing documents in ./docs ...")
    bm25, meta = build_index()
    print(f"Ready — indexed {len(meta)} passages. Ask a question (Ctrl-C to quit).")
    while True:
        try:
            q = input("\n> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not q:
            continue
        hits = retrieve(q, bm25, meta)
        print("\n" + answer(q, hits))
        srcs = ", ".join(f"{p['source']} p.{p['page']}" for p, _ in hits)
        print(f"\n— sources: {srcs}")


def run_streamlit() -> None:
    import streamlit as st

    st.set_page_config(page_title="Policy Assistant", page_icon="📄")
    st.title("📄 Life Insurance Policy Assistant")
    st.caption("Retrieval-augmented answers grounded only in your policy PDFs.")

    bm25, meta = build_index()
    st.success(f"Indexed {len(meta)} passages from your documents.")

    q = st.text_input("Ask about coverage, terms, or claims:")
    if q:
        hits = retrieve(q, bm25, meta)
        with st.spinner("Thinking..."):
            reply = answer(q, hits)
        st.markdown(reply)
        with st.expander("Sources used"):
            for p, score in hits:
                st.markdown(f"**{p['source']} — p.{p['page']}**  ·  score {score:.2f}")
                st.caption(p["text"][:300] + "…")


def _in_streamlit() -> bool:
    # True only when launched via `streamlit run` (streamlit is already imported then).
    # Avoids importing streamlit in CLI mode, which would emit a spurious warning.
    return "streamlit" in sys.modules


if _in_streamlit():
    run_streamlit()
elif __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Local RAG policy assistant")
    parser.add_argument("--cli", action="store_true", help="run in the terminal")
    args = parser.parse_args()
    if args.cli:
        run_cli()
    else:
        print(
            "Terminal: python3 policy_assistant.py --cli\n"
            "Web UI:   streamlit run policy_assistant.py"
        )