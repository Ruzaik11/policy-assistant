# Life Insurance Policy Assistant (RAG)

A small **retrieval-augmented generation (RAG)** app: it reads PDF policy documents,
finds the passages relevant to a question, and asks an LLM to answer **using only those
passages** — citing the source document and page, and declining when the answer isn't
in the documents.

Document embeddings run **locally and free** (via `fastembed`); only the final answers
call an LLM API, so a full demo costs a few cents.

---

## Setup (about 10 minutes)

1. **Install Python 3.10+**, then install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

2. **Add your API key.** Copy the template and edit it:
   ```bash
   cp .env.example .env
   ```
   Open `.env` and paste your key. Default is Anthropic (Claude). To use OpenAI instead,
   set `LLM_PROVIDER=openai` and fill `OPENAI_API_KEY`.

   - Anthropic keys: https://console.anthropic.com  (Billing → add ~$5 credit)
   - OpenAI keys: https://platform.openai.com

3. **Add documents.** A fictional sample PDF is already in `./docs` so you can test right
   away. For a stronger portfolio piece, download a few **public** insurance brochures /
   FAQ PDFs (e.g. from an insurer's website) into `./docs` and delete the sample.

---

## Run it

**Web UI (best for demos and screenshots):**
```bash
streamlit run policy_assistant.py
```

**Terminal:**
```bash
python policy_assistant.py --cli
```

The first run downloads a ~130 MB embedding model once, then caches it.

---

## Try these questions

- "What's the waiting period before coverage starts?"
- "How do I file a claim?"
- "Is suicide covered?"
- "How long is the term?"
- **Off-topic test:** "What's the weather today?" → it should decline and point you to
  an advisor. **Screenshot this one** — graceful refusal proves the answers are *grounded*,
  not made up.

---

## How it works (the 30-second interview version)

1. **Ingest** – split each PDF page into overlapping text chunks.
2. **Embed** – convert chunks into vectors locally with `fastembed` (free).
3. **Retrieve** – embed the question and pull the top-matching chunks by cosine similarity.
4. **Generate** – hand only those chunks to the LLM with a strict "answer only from
   context, cite sources, otherwise decline" instruction.

That last step is what makes it a *grounded* assistant rather than a chatbot that
guesses — and it's the difference employers care about.

---

## Put it on GitHub (10 more minutes, big payoff)

```bash
git init && git add . && git commit -m "RAG policy assistant"
```
Create a public repo and push. A working, linkable repo is far more convincing than a
resume bullet alone. **Do not commit your `.env`** — a `.gitignore` is included.

---

## Resume line (for a new "AI Projects" section)

> **Life Insurance Policy Assistant — Python, RAG.** Built a retrieval-augmented
> document assistant that answers coverage, terms, and claims questions grounded in
> policy PDFs — local embeddings + vector search + an LLM, with source citations and
> guardrails that decline when information isn't in the source. Self-directed project.
