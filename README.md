# AirgapATS — 100% Local, Explainable ATS Resume Analyzer

**AirgapATS** is a privacy-first, zero-API-cost Applicant Tracking System (ATS) resume analyzer and data science skill-gap platform. Everything runs locally on your machine using **Next.js 16 + TypeScript**, **Ollama** (`http://127.0.0.1:11434`), **Zod v4** structured decoding, and local vector embeddings (`nomic-embed-text`).

---

## Architecture (4-Stage Explainable Pipeline)

1. **Deterministic Parsing & PDF Forensics (`src/lib/parser.ts`)**
   - Extracts clean text, embedded hyperlinks (`mailto:`, LinkedIn, GitHub), and PDF geometry via `unpdf` (`extractText`, `inspectPages`, `extractLinks`, `extractTextItems`) and DOCX via `mammoth`.
   - Detects scanned/image-only PDFs, invisible OCR text ratios, and multi-column parsing hazards.
   - Runs an 8-check, 100-point deterministic ATS format & quantification audit (machine-readable text, optimal 250–1,250 word window, contact info, standard section headers, metric density, and action-verb variety).

2. **Schema-Enforced Local Extraction (`src/lib/schemas.ts` & `src/lib/ollama.ts`)**
   - Uses Zod v4 native `z.toJSONSchema()` with Ollama's constrained JSON `format` option and `temperature: 0` to extract hard skills, soft skills, domain keywords, years of experience, seniority level, job titles, education, and resume bullets.
   - Includes a SHA-256 **in-memory JD LRU cache** so screening multiple resumes against the same job description reuses extracted JD entities, document vectors, and skill vectors immediately.

3. **Semantic Vector Matching (`src/lib/ollama.ts` & `src/lib/scorer.ts`)**
   - Generates document and batched skill embeddings via `nomic-embed-text`.
   - Resolves JD skills in three tiers:
     - **Exact / Canonical Match (1.0 credit)** — e.g. `React.js` ↔ `React`, `Postgres` ↔ `PostgreSQL`, `k8s` ↔ `Kubernetes`.
     - **Conceptual Vector Match (0.65 credit)** — cosine similarity $\ge 0.72$ between skill embeddings (e.g. `Container Orchestration` $\approx$ `Kubernetes`).
     - **Missing (0.0 credit)** — surfaced cleanly in the Skill Gap breakdown and Keyword Frequency Matrix.

4. **Auditable Scoring & Grounded Coaching (`src/lib/scorer.ts` & `src/components/AnalyzerDashboard.tsx`)**
   - Computes the 0–100 score deterministically across four weighted pillars (**Hard Skills**, **Semantic Alignment**, **Experience & Role Fit**, **ATS Format & Quantification**) with presets for **Balanced**, **Data Science & ML**, and **Software Engineering**.
   - Runs a final grounded LLM pass to generate targeted CAR/STAR bullet rewrites without fabricating metrics.

---

## Local Setup (Linux)

### 1. Install Ollama & Pull Local Models

```bash
curl -fsSL https://ollama.com/install.sh | sh

# Recommended extraction & rewrite LLM (~5 GB)
ollama pull qwen3:8b

# Lightweight alternative for 8 GB RAM / CPU-only laptops
# ollama pull phi4-mini

# Local embedding model (274 MB)
ollama pull nomic-embed-text
```

> AirgapATS automatically detects all locally installed Ollama chat models via `/api/health` and lets you switch models directly in the header dropdown.

### 2. Configure & Run

```bash
cp .env.example .env.local
npm install
npm run dev
```

Open `http://localhost:3000`.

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

