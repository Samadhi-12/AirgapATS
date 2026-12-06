# AirgapATS — 100% Local, Explainable ATS Resume Analyzer

**AirgapATS** is a privacy-first, zero-API-cost Applicant Tracking System (ATS) resume analyzer and data science skill-gap platform. Everything runs locally on your machine using **Next.js 16 + TypeScript**, **Ollama** (`http://127.0.0.1:11434`), **Zod v4** structured decoding, and local vector embeddings (`nomic-embed-text`).

---

## Architecture (4-Stage Explainable Pipeline)

1. **Deterministic Parsing & PDF Forensics (`src/lib/parser.ts`)**
   - Extracts clean text, embedded hyperlinks (`mailto:`, LinkedIn, GitHub), and PDF geometry via `unpdf` (`extractText`, `inspectPages`, `extractLinks`, `extractTextItems`) and DOCX via `mammoth`.
   - Detects scanned/image-only PDFs, invisible OCR text ratios, and multi-column parsing hazards.
   - Runs an 8-check, 100-point deterministic ATS format & quantification audit (machine-readable text, optimal 250–1,250 word window, contact info, standard section headers, metric density, and action-verb variety).
   - Extracts bullet points deterministically (`extractBulletPoints`) so the LLM never wastes tokens echoing verbatim bullets.

2. **Schema-Enforced Local Extraction (`src/lib/schemas.ts` & `src/lib/ollama.ts`)**
   - Uses Zod v4 native `z.toJSONSchema()` with Ollama's constrained JSON `format` option, `temperature: 0`, and `think: false` (for reasoning models like `qwen3`) to extract hard skills, soft skills, domain keywords, years of experience, seniority level, job titles, and education.
   - Includes a SHA-256 **in-memory JD LRU cache** so screening multiple resumes against the same job description reuses extracted JD entities, document vectors, and skill vectors immediately.

3. **Semantic Vector Matching (`src/lib/ollama.ts` & `src/lib/scorer.ts`)**
   - Generates document and batched skill embeddings via `nomic-embed-text` (safely clamped within its 2,048-token window).
   - Resolves JD skills in three tiers:
     - **Exact / Canonical Match (1.0 credit)** — e.g. `React.js` ↔ `React`, `Postgres` ↔ `PostgreSQL`, `k8s` ↔ `Kubernetes`.
     - **Conceptual Vector Match (0.65 credit)** — cosine similarity `>= 0.72` between skill embeddings (e.g. `Container Orchestration` ≈ `Kubernetes`).
     - **Missing (0.0 credit)** — surfaced cleanly in the Skill Gap breakdown and Keyword Frequency Matrix.

4. **Auditable Scoring & Grounded Coaching (`src/lib/scorer.ts` & `src/components/AnalyzerDashboard.tsx`)**
   - Computes the 0–100 score deterministically across four weighted pillars (**Hard Skills**, **Semantic Alignment**, **Experience & Role Fit**, **ATS Format & Quantification**) with presets for **Balanced**, **Data Science & ML**, and **Software Engineering**.
   - Runs a final grounded LLM pass (with automatic deterministic fallback if skipped or timed out) to generate targeted CAR/STAR bullet rewrites without fabricating metrics.

---

## Step-by-Step Running Guide (Linux)

### Step 1: Start Ollama & Verify Local Models

```bash
# Install Ollama if not already installed
curl -fsSL https://ollama.com/install.sh | sh

# Start the local Ollama daemon (skip if systemd service is already running)
ollama serve

# In another terminal, check installed models:
ollama list

# Required embedding model (274 MB)
ollama pull nomic-embed-text

# Recommended chat/extraction LLM (~5 GB)
ollama pull qwen3:8b

# Or for 8 GB RAM / faster CPU-only runs:
# ollama pull llama3.1:latest
# ollama pull phi4-mini
```

> AirgapATS automatically detects all installed Ollama chat models via `/api/health` and lets you switch models in the header dropdown.

### Step 2: Configure Environment & Install Dependencies

```bash
cp .env.example .env.local
npm install
```

Optional `.env.local` overrides:

```env
OLLAMA_HOST=http://127.0.0.1:11434
OLLAMA_LLM_MODEL=qwen3:8b
OLLAMA_EMBED_MODEL=nomic-embed-text
```

### Step 3: Run Development or Production Server

**Development mode (hot reload):**

```bash
npm run dev
```

**Production mode (recommended for fastest UI & API response):**

```bash
npm run build
npm run start
```

Open `http://localhost:3000` in your browser.

### Step 4: Quick Usage Walkthrough

1. Verify the top-right status indicator says **Ollama Connected** and **Embed: nomic-embed-text**.
2. Click **Load Sample Data Scientist Case** (or upload your own `.pdf`, `.docx`, `.txt`, or `.md` resume and paste a target Job Description).
3. Choose a **Scoring Weight Profile** (`Balanced`, `Data Science & ML`, or `Software Eng`).
4. Click **Run Explainable Analysis** (uncheck *Generate AI bullet rewrite coaching* for a faster scoring-only pass on CPU-only laptops).
5. Inspect the 0–100 score ring, mathematical pillar audit table, skill gaps, keyword frequency matrix, ATS format checks, and bullet rewrites—then export to **Markdown** or **JSON**.

---

## Troubleshooting

- **"Ollama Offline" in header**: Run `ollama serve` (or `sudo systemctl start ollama`) and click **Refresh**.
- **Missing embedding model**: Run `ollama pull nomic-embed-text`.
- **Slow CPU inference**: Use a smaller installed chat model (e.g., `qwen2.5:0.5b` or `phi4-mini`) from the **LLM** dropdown, or uncheck *Generate AI bullet rewrite coaching* for scoring-only runs.
- **Scanned PDF warning**: Export your resume directly as a text-selectable PDF or `.docx` rather than a scanned image PDF.

---

## Scripts

- `npm run dev` — Start Next.js development server (Turbopack)
- `npm run build` — Build production bundle
- `npm run start` — Serve production build
- `npm test` — Run Vitest unit tests (`parser` and `scorer`)
- `npm run typecheck` — Run `tsc --noEmit`
- `npm run lint` — Run ESLint (`eslint-config-next`)

---

## API Endpoints

- `GET /api/health` — Checks local Ollama connectivity, installed models, embedding readiness, and JD cache size.
- `POST /api/analyze` — Accepts `multipart/form-data` (`resumeFile` or `resumeText`, `jobDescription`, optional `model`, `preset`, `includeRewrites`) and returns the full explainable breakdown, keyword matrix, PDF forensics, stage telemetry, and rewrite suggestions.
