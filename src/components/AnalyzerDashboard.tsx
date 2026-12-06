"use client";

import {
  useCallback,
  useEffect,
  useId,
  useMemo,
  useRef,
  useState,
  useSyncExternalStore,
} from "react";
import {
  Activity,
  AlertTriangle,
  Check,
  CheckCircle2,
  ClipboardCopy,
  Cpu,
  Download,
  FileText,
  History,
  Lock,
  RefreshCw,
  ShieldCheck,
  Sparkles,
  Trash2,
  Upload,
  XCircle,
} from "lucide-react";
import { SAMPLE_JD_TEXT, SAMPLE_RESUME_TEXT } from "@/lib/sampleData";
import type { ScoringPreset } from "@/lib/schemas";
import type { AnalyzeResponse, HealthResponse, HistoryEntry } from "@/lib/types";
import { ScoreRing } from "./ScoreRing";

const HISTORY_STORAGE_KEY = "airgap_ats_history_v1";
const EMPTY_HISTORY: HistoryEntry[] = [];
const historyListeners = new Set<() => void>();
let cachedHistoryRaw: string | null = null;
let cachedHistoryParsed: HistoryEntry[] = EMPTY_HISTORY;

function subscribeHistory(listener: () => void): () => void {
  historyListeners.add(listener);
  return () => {
    historyListeners.delete(listener);
  };
}

function getHistorySnapshot(): HistoryEntry[] {
  if (typeof window === "undefined") return EMPTY_HISTORY;
  try {
    const raw = window.localStorage.getItem(HISTORY_STORAGE_KEY);
    if (raw === cachedHistoryRaw) return cachedHistoryParsed;
    cachedHistoryRaw = raw;
    if (!raw) {
      cachedHistoryParsed = EMPTY_HISTORY;
      return EMPTY_HISTORY;
    }
    const parsed = JSON.parse(raw);
    cachedHistoryParsed = Array.isArray(parsed)
      ? (parsed as HistoryEntry[]).slice(0, 12)
      : EMPTY_HISTORY;
    return cachedHistoryParsed;
  } catch {
    return EMPTY_HISTORY;
  }
}

function getHistoryServerSnapshot(): HistoryEntry[] {
  return EMPTY_HISTORY;
}

function writeHistorySnapshot(entries: HistoryEntry[]): void {
  try {
    const next = entries.slice(0, 12);
    const raw = JSON.stringify(next);
    cachedHistoryRaw = raw;
    cachedHistoryParsed = next;
    window.localStorage.setItem(HISTORY_STORAGE_KEY, raw);
    for (const listener of historyListeners) listener();
  } catch {
    // Ignore storage quota errors
  }
}

function formatReportAsMarkdown(data: AnalyzeResponse): string {
  const lines: string[] = [
    `# AirgapATS Analysis Report`,
    ``,
    `- **Generated:** ${new Date(data.timestamp).toLocaleString()}`,
    `- **Source:** ${data.fileName} (${data.sourceType.toUpperCase()})`,
    `- **Models Used:** \`${data.modelsUsed.chatModel}\` + \`${data.modelsUsed.embedModel}\``,
    `- **Overall Score:** **${data.score.totalScore}/100** (${data.score.grade})`,
    ``,
    `## Executive Verdict`,
    data.feedback.overall_verdict,
    ``,
    `## Explainable Score Breakdown (${data.score.preset} preset)`,
    `| Pillar | Weight | Raw Score | Weighted Points | Evidence |`,
    `| :--- | ---: | ---: | ---: | :--- |`,
    ...data.score.pillars.map(
      (p) =>
        `| ${p.label} | ${Math.round(p.weight * 100)}% | ${p.rawScore}/100 | ${p.weightedPoints} | ${p.formula} |`
    ),
    ``,
    `## Skill Gap Analysis`,
    `- **Exact Matched (${data.score.explainability.matchedSkills.length}):** ${data.score.explainability.matchedSkills.join(", ") || "None"}`,
    `- **Conceptual Semantic Matches (${data.score.explainability.conceptualMatches.length}):** ${
      data.score.explainability.conceptualMatches
        .map(
          (m) =>
            `${m.jdSkill} ≈ ${m.matchedResumeSkill} (${Math.round(m.similarity * 100)}%)`
        )
        .join("; ") || "None"
    }`,
    `- **Missing Skills (${data.score.explainability.missingSkills.length}):** ${data.score.explainability.missingSkills.join(", ") || "None"}`,
    ``,
    `## ATS Format & Structure Audit (${data.formatAudit.score}/100)`,
    ...data.formatAudit.checks.map(
      (c) =>
        `- [${c.passed ? "x" : " "}] **${c.label}** (${c.pointsEarned}/${c.maxPoints} pts): ${c.detail}`
    ),
    ``,
    `## Suggested Bullet Rewrites`,
    ...data.feedback.rewrite_suggestions.flatMap((r, i) => [
      `### ${i + 1}. Target Skill: ${r.target_skill}`,
      `- **Original:** ${r.original_bullet}`,
      `- **Why weak:** ${r.weakness_reason}`,
      `- **Rewrite:** ${r.rewritten_bullet}`,
      ``,
    ]),
  ];
  return lines.join("\n");
}

function triggerDownload(filename: string, content: string, mime: string): void {
  const blob = new Blob([content], { type: mime });
  const url = URL.createObjectURL(blob);
  const anchor = document.createElement("a");
  anchor.href = url;
  anchor.download = filename;
  document.body.append(anchor);
  anchor.click();
  anchor.remove();
  URL.revokeObjectURL(url);
}

export function AnalyzerDashboard() {
  const formId = useId();
  const jdTextareaRef = useRef<HTMLTextAreaElement>(null);
  const resumeTextareaRef = useRef<HTMLTextAreaElement>(null);
  const fileInputRef = useRef<HTMLInputElement>(null);
  const abortControllerRef = useRef<AbortController | null>(null);

  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [healthLoading, setHealthLoading] = useState(true);
  const [selectedModel, setSelectedModel] = useState<string>("");

  const [inputMode, setInputMode] = useState<"file" | "text">("file");
  const [resumeFile, setResumeFile] = useState<File | null>(null);
  const [resumeText, setResumeText] = useState("");
  const [jobDescription, setJobDescription] = useState("");
  const [preset, setPreset] = useState<ScoringPreset>("balanced");
  const [includeRewrites, setIncludeRewrites] = useState(true);

  const [jdError, setJdError] = useState<string | null>(null);
  const [resumeError, setResumeError] = useState<string | null>(null);
  const [serverError, setServerError] = useState<string | null>(null);
  const [statusMessage, setStatusMessage] = useState<string>("");

  const [isAnalyzing, setIsAnalyzing] = useState(false);
  const [result, setResult] = useState<AnalyzeResponse | null>(null);
  const [copiedIndex, setCopiedIndex] = useState<number | null>(null);
  const history = useSyncExternalStore(
    subscribeHistory,
    getHistorySnapshot,
    getHistoryServerSnapshot
  );
  const [isDragging, setIsDragging] = useState(false);

  const loadHealth = useCallback(async (modelOverride?: string) => {
    try {
      const qs = modelOverride
        ? `?model=${encodeURIComponent(modelOverride)}`
        : "";
      const res = await fetch(`/api/health${qs}`, { cache: "no-store" });
      const data = (await res.json()) as HealthResponse;
      setHealth(data);
      if (!modelOverride && data.resolvedChatModel) {
        setSelectedModel((prev) => prev || data.resolvedChatModel || "");
      }
    } catch {
      setHealth({
        ok: false,
        host: "http://127.0.0.1:11434",
        installedModels: [],
        chatModels: [],
        resolvedChatModel: null,
        preferredChatModel: "qwen3:8b",
        embedModel: "nomic-embed-text",
        embedReady: false,
        jdCacheSize: 0,
        cache: { entries: 0, maxEntries: 50 },
        error: "Could not reach local Next.js /api/health endpoint.",
      });
    } finally {
      setHealthLoading(false);
    }
  }, []);

  const fetchHealth = useCallback(
    async (modelOverride?: string) => {
      setHealthLoading(true);
      await loadHealth(modelOverride);
    },
    [loadHealth]
  );

  useEffect(() => {
    let active = true;
    const run = async () => {
      try {
        const res = await fetch("/api/health", { cache: "no-store" });
        const data = (await res.json()) as HealthResponse;
        if (!active) return;
        setHealth(data);
        if (data.resolvedChatModel) {
          setSelectedModel((prev) => prev || data.resolvedChatModel || "");
        }
      } catch {
        if (!active) return;
        setHealth({
          ok: false,
          host: "http://127.0.0.1:11434",
          installedModels: [],
          chatModels: [],
          resolvedChatModel: null,
          preferredChatModel: "qwen3:8b",
          embedModel: "nomic-embed-text",
          embedReady: false,
          jdCacheSize: 0,
          cache: { entries: 0, maxEntries: 50 },
          error: "Could not reach local Next.js /api/health endpoint.",
        });
      } finally {
        if (active) setHealthLoading(false);
      }
    };
    void run();
    return () => {
      active = false;
    };
  }, []);

  const jdWordCount = useMemo(
    () => jobDescription.trim().split(/\s+/).filter(Boolean).length,
    [jobDescription]
  );

  const resumeWordCount = useMemo(
    () => resumeText.trim().split(/\s+/).filter(Boolean).length,
    [resumeText]
  );

  const handleSelectFile = (file: File | null) => {
    if (!file) {
      setResumeFile(null);
      return;
    }
    const lower = file.name.toLowerCase();
    const validExt =
      lower.endsWith(".pdf") ||
      lower.endsWith(".docx") ||
      lower.endsWith(".txt") ||
      lower.endsWith(".md");
    const validMime =
      file.type === "application/pdf" ||
      file.type.includes("wordprocessingml") ||
      file.type.startsWith("text/");

    if (!validExt && !validMime) {
      setResumeFile(null);
      setResumeError(
        "Unsupported file format. Please choose a PDF, DOCX, TXT, or MD file."
      );
      return;
    }
    if (file.size === 0) {
      setResumeFile(null);
      setResumeError("Selected file is empty.");
      return;
    }
    if (file.size > 10 * 1024 * 1024) {
      setResumeFile(null);
      setResumeError("Selected file exceeds the 10 MB limit.");
      return;
    }
    setResumeFile(file);
    setResumeError(null);
  };

  const handleLoadSample = () => {
    setInputMode("text");
    setResumeFile(null);
    setResumeText(SAMPLE_RESUME_TEXT);
    setJobDescription(SAMPLE_JD_TEXT);
    setPreset("data_science");
    setResumeError(null);
    setJdError(null);
    setServerError(null);
    setStatusMessage(
      "Loaded sample Senior Data Scientist resume and job description."
    );
  };

  const validateInputs = (): boolean => {
    let valid = true;
    let firstInvalid: HTMLElement | null = null;

    if (inputMode === "file") {
      if (!resumeFile) {
        setResumeError("Select a PDF, DOCX, TXT, or MD resume file to analyze.");
        valid = false;
        firstInvalid = fileInputRef.current;
      } else {
        setResumeError(null);
      }
    } else {
      if (resumeText.trim().length < 40) {
        setResumeError(
          "Paste at least 40 characters of resume text so the analyzer can extract structure."
        );
        valid = false;
        firstInvalid = resumeTextareaRef.current;
      } else {
        setResumeError(null);
      }
    }

    if (jobDescription.trim().length < 40) {
      setJdError(
        "Enter a Job Description with at least 40 characters to benchmark against."
      );
      valid = false;
      if (!firstInvalid) firstInvalid = jdTextareaRef.current;
    } else {
      setJdError(null);
    }

    if (!valid && firstInvalid) {
      firstInvalid.focus();
    }
    return valid;
  };

  const handleSubmit = async (e: React.FormEvent<HTMLFormElement>) => {
    e.preventDefault();
    setServerError(null);

    if (!validateInputs()) {
      return;
    }

    setIsAnalyzing(true);
    setStatusMessage(
      "Running local parsing, structured extraction, and semantic vector matching via Ollama..."
    );

    const controller = new AbortController();
    abortControllerRef.current = controller;

    try {
      const payload = new FormData();
      if (inputMode === "file" && resumeFile) {
        payload.append("resumeFile", resumeFile);
      } else {
        payload.append("resumeText", resumeText);
      }
      payload.append("jobDescription", jobDescription);
      payload.append("preset", preset);
      payload.append("includeRewrites", String(includeRewrites));
      if (selectedModel) {
        payload.append("model", selectedModel);
      }

      const response = await fetch("/api/analyze", {
        method: "POST",
        body: payload,
        signal: controller.signal,
      });

      const data = await response.json();
      if (!response.ok) {
        throw new Error(
          typeof data?.error === "string"
            ? data.error
            : `Analysis failed with status ${response.status}.`
        );
      }

      const analyzed = data as AnalyzeResponse;
      setResult(analyzed);
      setStatusMessage(
        `Analysis complete. Score: ${analyzed.score.totalScore} out of 100 (${analyzed.score.grade}).`
      );

      const newEntry: HistoryEntry = {
        analysisId: analyzed.analysisId,
        timestamp: analyzed.timestamp,
        fileName: analyzed.fileName,
        targetRole:
          analyzed.jdData.job_titles[0] ||
          jobDescription.trim().split("\n")[0]?.slice(0, 48) ||
          "Target Role",
        totalScore: analyzed.score.totalScore,
        grade: analyzed.score.grade,
        chatModel: analyzed.modelsUsed.chatModel,
      };

      writeHistorySnapshot([newEntry, ...history]);

      void fetchHealth(selectedModel);
    } catch (err) {
      if (err instanceof DOMException && err.name === "AbortError") {
        setStatusMessage("Analysis canceled.");
      } else {
        const msg =
          err instanceof Error ? err.message : "Failed to complete analysis.";
        setServerError(msg);
        setStatusMessage(`Analysis error: ${msg}`);
      }
    } finally {
      abortControllerRef.current = null;
      setIsAnalyzing(false);
    }
  };

  const handleCancelAnalysis = () => {
    abortControllerRef.current?.abort();
  };

  const handleCopyRewrite = async (text: string, idx: number) => {
    try {
      await navigator.clipboard.writeText(text);
      setCopiedIndex(idx);
      setStatusMessage("Copied rewritten bullet point to clipboard.");
      setTimeout(() => setCopiedIndex(null), 1800);
    } catch {
      setStatusMessage("Clipboard access unavailable.");
    }
  };

  const handleClearHistory = () => {
    try {
      cachedHistoryRaw = null;
      cachedHistoryParsed = EMPTY_HISTORY;
      window.localStorage.removeItem(HISTORY_STORAGE_KEY);
      for (const listener of historyListeners) listener();
    } catch {
      // Ignore
    }
    setStatusMessage("Cleared local analysis history.");
  };

  const jdErrorId = `${formId}-jd-error`;
  const jdHintId = `${formId}-jd-hint`;
  const resumeErrorId = `${formId}-resume-error`;
  const resumeHintId = `${formId}-resume-hint`;

  return (
    <div className="min-h-screen flex flex-col">
      <a href="#main-content" className="skip-link visually-hidden">
        Skip to analyzer workspace
      </a>

      {/* Polite global live region for non-intrusive screen reader status updates */}
      <div role="status" aria-live="polite" className="visually-hidden">
        {statusMessage}
      </div>

      {/* Top Header & Local Ollama Telemetry Bar */}
      <header className="border-b border-[var(--border-default)] bg-[var(--surface-card)]">
        <div className="mx-auto max-w-7xl px-4 py-4 sm:px-6 lg:px-8 flex flex-wrap items-center justify-between gap-4">
          <div className="flex items-center gap-3">
            <div
              className="flex h-11 w-11 items-center justify-center rounded-xl bg-[var(--accent)] text-[var(--accent-contrast)]"
              aria-hidden="true"
            >
              <ShieldCheck className="h-6 w-6" />
            </div>
            <div>
              <div className="flex items-center gap-2">
                <h1 className="text-xl font-bold tracking-tight">AirgapATS</h1>
                <span className="inline-flex items-center gap-1 rounded-full border border-[var(--border-default)] px-2.5 py-0.5 text-xs font-semibold">
                  <Lock className="h-3 w-3" aria-hidden="true" />
                  100% Local
                </span>
              </div>
              <p className="text-xs text-[var(--text-muted)]">
                Zero-API, explainable ATS scoring &amp; semantic skill vector
                analytics via Ollama
              </p>
            </div>
          </div>

          {/* Local Model & Server Status Controls */}
          <div className="flex flex-wrap items-center gap-3">
            <div className="flex items-center gap-2 rounded-lg ats-subtle px-3 py-2 text-xs">
              <span
                className="inline-block h-2.5 w-2.5 rounded-full"
                style={{
                  backgroundColor: health?.ok
                    ? "var(--status-success)"
                    : "var(--status-danger)",
                }}
                aria-hidden="true"
              />
              <span className="font-medium">
                {healthLoading
                  ? "Checking Ollama..."
                  : health?.ok
                    ? "Ollama Connected"
                    : "Ollama Offline"}
              </span>
              {health?.ok && (
                <span className="text-[var(--text-muted)] hidden sm:inline">
                  | Embed:{" "}
                  {health.embedReady ? health.embedModel : "Missing embedder"}
                </span>
              )}
            </div>

            <div className="flex items-center gap-2">
              <label
                htmlFor={`${formId}-model-select`}
                className="text-xs font-semibold text-[var(--text-muted)]"
              >
                LLM
              </label>
              <select
                id={`${formId}-model-select`}
                value={selectedModel}
                onChange={(e) => setSelectedModel(e.target.value)}
                disabled={!health?.chatModels?.length}
                className="ats-input rounded-lg px-2.5 py-1.5 text-xs font-medium min-h-[38px]"
              >
                {health?.chatModels?.length ? (
                  health.chatModels.map((modelName) => (
                    <option key={modelName} value={modelName}>
                      {modelName}
                    </option>
                  ))
                ) : (
                  <option value="">No local chat models</option>
                )}
              </select>
            </div>

            <button
              type="button"
              onClick={() => void fetchHealth(selectedModel)}
              className="inline-flex items-center gap-1.5 rounded-lg border border-[var(--border-default)] px-3 py-2 text-xs font-semibold hover:opacity-85 min-h-[38px]"
              aria-label="Refresh local Ollama status"
            >
              <RefreshCw
                className={`h-3.5 w-3.5 ${healthLoading ? "animate-spin" : ""}`}
                aria-hidden="true"
              />
              Refresh
            </button>
          </div>
        </div>
      </header>

      <main
        id="main-content"
        tabIndex={-1}
        className="mx-auto w-full max-w-7xl flex-1 px-4 py-6 sm:px-6 lg:px-8 space-y-6"
      >
        {/* Ollama Setup Banner if offline or embedder missing */}
        {health && (!health.ok || !health.embedReady || !health.resolvedChatModel) && (
          <div
            role="alert"
            className="ats-card p-4 border-l-4"
            style={{ borderInlineStartColor: "var(--status-warning)" }}
          >
            <div className="flex items-start gap-3">
              <AlertTriangle
                className="h-5 w-5 shrink-0 mt-0.5"
                style={{ color: "var(--status-warning)" }}
                aria-hidden="true"
              />
              <div className="text-sm space-y-1">
                <p className="font-semibold">Local Ollama Model Check</p>
                <p className="text-[var(--text-muted)]">
                  {!health.ok
                    ? `Cannot reach Ollama at ${health.host}. Start the daemon with "ollama serve".`
                    : !health.embedReady
                      ? `Embedding model "${health.embedModel}" is missing. Run: ollama pull ${health.embedModel}`
                      : `No chat model found. Run: ollama pull qwen3:8b (or phi4-mini)`}
                </p>
              </div>
            </div>
          </div>
        )}

        {/* Input Form Section */}
        <section aria-labelledby={`${formId}-heading`} className="ats-card p-5 sm:p-6">
          <div className="flex flex-wrap items-center justify-between gap-3 mb-5">
            <div>
              <h2 id={`${formId}-heading`} className="text-lg font-bold">
                1. Resume &amp; Target Job Description
              </h2>
              <p className="text-sm text-[var(--text-muted)]">
                All files, text, and vectors stay on your machine at{" "}
                <code>{health?.host ?? "http://127.0.0.1:11434"}</code>.
              </p>
            </div>
            <button
              type="button"
              onClick={handleLoadSample}
              className="inline-flex items-center gap-2 rounded-lg border border-[var(--border-default)] px-3.5 py-2 text-xs font-semibold hover:opacity-85 min-h-[40px]"
            >
              <Sparkles className="h-4 w-4" aria-hidden="true" />
              Load Sample Data Scientist Case
            </button>
          </div>

          <form
            aria-labelledby={`${formId}-heading`}
            onSubmit={handleSubmit}
            noValidate
            className="space-y-6"
          >
            <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
              {/* Left Column: Resume Input */}
              <div className="space-y-3">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <span className="text-sm font-semibold">
                    Candidate Resume <span aria-hidden="true">*</span>
                  </span>
                  <div
                    role="group"
                    aria-label="Resume input method"
                    className="inline-flex rounded-lg ats-subtle p-1"
                  >
                    <button
                      type="button"
                      onClick={() => {
                        setInputMode("file");
                        setResumeError(null);
                      }}
                      aria-pressed={inputMode === "file"}
                      className={`rounded-md px-3 py-1.5 text-xs font-semibold transition ${
                        inputMode === "file"
                          ? "bg-[var(--surface-card)] shadow-xs"
                          : "text-[var(--text-muted)]"
                      }`}
                    >
                      Upload File
                    </button>
                    <button
                      type="button"
                      onClick={() => {
                        setInputMode("text");
                        setResumeError(null);
                      }}
                      aria-pressed={inputMode === "text"}
                      className={`rounded-md px-3 py-1.5 text-xs font-semibold transition ${
                        inputMode === "text"
                          ? "bg-[var(--surface-card)] shadow-xs"
                          : "text-[var(--text-muted)]"
                      }`}
                    >
                      Paste Text
                    </button>
                  </div>
                </div>

                {inputMode === "file" ? (
                  <div>
                    <label
                      htmlFor={`${formId}-file`}
                      className="block text-xs text-[var(--text-muted)] mb-1.5"
                    >
                      Upload PDF, DOCX, TXT, or Markdown (max 10 MB)
                    </label>
                    <div
                      onDragOver={(e) => {
                        e.preventDefault();
                        setIsDragging(true);
                      }}
                      onDragLeave={() => setIsDragging(false)}
                      onDrop={(e) => {
                        e.preventDefault();
                        setIsDragging(false);
                        const dropped = e.dataTransfer.files?.[0] ?? null;
                        if (dropped) handleSelectFile(dropped);
                      }}
                      className={`rounded-xl border-2 border-dashed p-6 text-center transition ${
                        isDragging
                          ? "border-[var(--accent)] ats-subtle"
                          : "border-[var(--border-default)]"
                      }`}
                    >
                      <Upload
                        className="mx-auto h-8 w-8 text-[var(--text-muted)] mb-2"
                        aria-hidden="true"
                      />
                      <p className="text-sm font-medium mb-2">
                        {resumeFile
                          ? `Selected: ${resumeFile.name} (${Math.round(resumeFile.size / 1024)} KB)`
                          : "Drag and drop your resume here, or choose a file"}
                      </p>
                      <input
                        ref={fileInputRef}
                        id={`${formId}-file`}
                        name="resumeFile"
                        type="file"
                        accept=".pdf,.docx,.txt,.md,application/pdf,application/vnd.openxmlformats-officedocument.wordprocessingml.document,text/plain,text/markdown"
                        aria-invalid={resumeError ? "true" : "false"}
                        aria-describedby={
                          resumeError
                            ? `${resumeHintId} ${resumeErrorId}`
                            : resumeHintId
                        }
                        onChange={(e) => {
                          const picked = e.target.files?.[0] ?? null;
                          handleSelectFile(picked);
                        }}
                        className="block w-full text-xs text-[var(--text-muted)] file:mr-3 file:rounded-lg file:border file:border-[var(--border-default)] file:bg-[var(--surface-subtle)] file:px-3 file:py-2 file:text-xs file:font-semibold"
                      />
                      <p
                        id={resumeHintId}
                        className="mt-2 text-xs text-[var(--text-muted)]"
                      >
                        Includes PDF forensics: scanned image detection,
                        embedded links, and multi-column risk check.
                      </p>
                    </div>
                  </div>
                ) : (
                  <div>
                    <label
                      htmlFor={`${formId}-resume-text`}
                      className="block text-xs text-[var(--text-muted)] mb-1.5"
                    >
                      Paste plain-text resume ({resumeWordCount} words)
                    </label>
                    <textarea
                      ref={resumeTextareaRef}
                      id={`${formId}-resume-text`}
                      name="resumeText"
                      rows={11}
                      required={inputMode === "text"}
                      minLength={40}
                      value={resumeText}
                      onChange={(e) => {
                        setResumeText(e.target.value);
                        if (e.target.value.trim().length >= 40) {
                          setResumeError(null);
                        }
                      }}
                      onBlur={() => {
                        if (resumeText.trim().length > 0 && resumeText.trim().length < 40) {
                          setResumeError(
                            "Paste at least 40 characters of resume text."
                          );
                        }
                      }}
                      aria-invalid={resumeError ? "true" : "false"}
                      aria-describedby={
                        resumeError
                          ? `${resumeHintId} ${resumeErrorId}`
                          : resumeHintId
                      }
                      placeholder="Paste full resume text including Summary, Experience, Skills, and Education..."
                      className="ats-input w-full rounded-xl p-3 text-sm leading-relaxed"
                    />
                    <p
                      id={resumeHintId}
                      className="mt-1 text-xs text-[var(--text-muted)]"
                    >
                      Tip: Keep section headings clear (Experience, Skills,
                      Education) for accurate audit scoring.
                    </p>
                  </div>
                )}

                {resumeError && (
                  <p
                    id={resumeErrorId}
                    className="flex items-center gap-1.5 text-xs font-semibold"
                    style={{ color: "var(--status-danger)" }}
                  >
                    <XCircle className="h-4 w-4 shrink-0" aria-hidden="true" />
                    <span>{resumeError}</span>
                  </p>
                )}
              </div>

              {/* Right Column: Job Description + Scoring Preset */}
              <div className="space-y-4">
                <div>
                  <div className="flex items-center justify-between mb-1.5">
                    <label
                      htmlFor={`${formId}-jd`}
                      className="text-sm font-semibold"
                    >
                      Target Job Description <span aria-hidden="true">*</span>
                    </label>
                    <span className="text-xs text-[var(--text-muted)] tabular-nums">
                      {jdWordCount} words
                    </span>
                  </div>
                  <p
                    id={jdHintId}
                    className="text-xs text-[var(--text-muted)] mb-1.5"
                  >
                    Repeated runs against the same JD reuse cached local
                    extractions &amp; embeddings automatically.
                  </p>
                  <textarea
                    ref={jdTextareaRef}
                    id={`${formId}-jd`}
                    name="jobDescription"
                    rows={9}
                    required
                    minLength={40}
                    value={jobDescription}
                    onChange={(e) => {
                      setJobDescription(e.target.value);
                      if (e.target.value.trim().length >= 40) {
                        setJdError(null);
                      }
                    }}
                    onBlur={() => {
                      if (
                        jobDescription.trim().length > 0 &&
                        jobDescription.trim().length < 40
                      ) {
                        setJdError(
                          "Enter at least 40 characters for the Job Description."
                        );
                      }
                    }}
                    aria-invalid={jdError ? "true" : "false"}
                    aria-describedby={
                      jdError ? `${jdHintId} ${jdErrorId}` : jdHintId
                    }
                    placeholder="Paste the complete target Job Description (responsibilities, required skills, years of experience)..."
                    className="ats-input w-full rounded-xl p-3 text-sm leading-relaxed"
                  />
                  {jdError && (
                    <p
                      id={jdErrorId}
                      className="mt-1.5 flex items-center gap-1.5 text-xs font-semibold"
                      style={{ color: "var(--status-danger)" }}
                    >
                      <XCircle className="h-4 w-4 shrink-0" aria-hidden="true" />
                      <span>{jdError}</span>
                    </p>
                  )}
                </div>

                {/* Scoring Weight Preset Fieldset */}
                <fieldset className="rounded-xl border border-[var(--border-default)] p-3.5">
                  <legend className="px-1.5 text-xs font-semibold text-[var(--text-muted)]">
                    Scoring Weight Profile
                  </legend>
                  <div className="grid grid-cols-1 sm:grid-cols-3 gap-2 pt-1">
                    {(
                      [
                        {
                          value: "balanced",
                          title: "Balanced",
                          sub: "40/25/15/20",
                        },
                        {
                          value: "data_science",
                          title: "Data Science & ML",
                          sub: "42/28/15/15",
                        },
                        {
                          value: "engineering",
                          title: "Software Eng",
                          sub: "45/22/15/18",
                        },
                      ] as const
                    ).map((option) => (
                      <label
                        key={option.value}
                        className={`flex items-center gap-2 rounded-lg border px-3 py-2 text-xs cursor-pointer min-h-[44px] ${
                          preset === option.value
                            ? "border-[var(--accent)] ats-subtle font-semibold"
                            : "border-[var(--border-default)]"
                        }`}
                      >
                        <input
                          type="radio"
                          name="preset"
                          value={option.value}
                          checked={preset === option.value}
                          onChange={() => setPreset(option.value)}
                        />
                        <span>
                          <span className="block">{option.title}</span>
                          <span className="text-[11px] text-[var(--text-muted)]">
                            {option.sub}
                          </span>
                        </span>
                      </label>
                    ))}
                  </div>
                </fieldset>
              </div>
            </div>

            {serverError && (
              <div
                role="alert"
                className="rounded-xl border p-3.5 text-sm flex items-start gap-2.5"
                style={{
                  borderColor: "var(--status-danger)",
                  color: "var(--status-danger)",
                }}
              >
                <XCircle className="h-5 w-5 shrink-0 mt-0.5" aria-hidden="true" />
                <span>{serverError}</span>
              </div>
            )}

            <div className="flex flex-wrap items-center justify-between gap-4 pt-2 border-t border-[var(--border-default)]">
              <label className="inline-flex items-center gap-2.5 text-sm cursor-pointer min-h-[44px]">
                <input
                  type="checkbox"
                  checked={includeRewrites}
                  onChange={(e) => setIncludeRewrites(e.target.checked)}
                  className="h-4 w-4"
                />
                <span>
                  Generate AI bullet rewrite coaching{" "}
                  <span className="text-xs text-[var(--text-muted)]">
                    (uncheck for faster scoring-only pass)
                  </span>
                </span>
              </label>

              <div className="flex flex-wrap items-center gap-3">
                {isAnalyzing && (
                  <button
                    type="button"
                    onClick={handleCancelAnalysis}
                    className="inline-flex items-center justify-center gap-1.5 rounded-xl border border-[var(--border-default)] px-4 py-3 text-sm font-semibold hover:opacity-85 min-h-[48px]"
                  >
                    Cancel
                  </button>
                )}
                <button
                  type="submit"
                  disabled={isAnalyzing}
                  className="inline-flex items-center justify-center gap-2 rounded-xl bg-[var(--accent)] text-[var(--accent-contrast)] px-6 py-3 text-sm font-bold shadow-sm hover:opacity-90 disabled:opacity-60 min-h-[48px] min-w-[210px]"
                >
                  {isAnalyzing ? (
                    <>
                      <RefreshCw
                        className="h-4 w-4 animate-spin"
                        aria-hidden="true"
                      />
                      Analyzing Locally...
                    </>
                  ) : (
                    <>
                      <Activity className="h-4 w-4" aria-hidden="true" />
                      Run Explainable Analysis
                    </>
                  )}
                </button>
              </div>
            </div>
          </form>
        </section>

        {/* Results Dashboard */}
        {result && (
          <div className="space-y-6">
            {/* Score Hero + Telemetry + Export */}
            <section
              aria-labelledby="score-summary-heading"
              className="ats-card p-6"
            >
              <div className="flex flex-wrap items-start justify-between gap-4 mb-6">
                <div>
                  <h2 id="score-summary-heading" className="text-xl font-bold">
                    2. Explainable ATS Score &amp; Telemetry
                  </h2>
                  <p className="text-xs text-[var(--text-muted)] mt-1">
                    Evaluated <strong>{result.fileName}</strong> with{" "}
                    <code>{result.modelsUsed.chatModel}</code> +{" "}
                    <code>{result.modelsUsed.embedModel}</code>
                  </p>
                </div>

                <div className="flex flex-wrap gap-2">
                  <button
                    type="button"
                    onClick={() =>
                      triggerDownload(
                        `airgap-ats-${result.score.totalScore}.md`,
                        formatReportAsMarkdown(result),
                        "text/markdown"
                      )
                    }
                    className="inline-flex items-center gap-1.5 rounded-lg border border-[var(--border-default)] px-3 py-2 text-xs font-semibold hover:opacity-85 min-h-[40px]"
                  >
                    <Download className="h-3.5 w-3.5" aria-hidden="true" />
                    Export Markdown
                  </button>
                  <button
                    type="button"
                    onClick={() =>
                      triggerDownload(
                        `airgap-ats-${result.score.totalScore}.json`,
                        JSON.stringify(result, null, 2),
                        "application/json"
                      )
                    }
                    className="inline-flex items-center gap-1.5 rounded-lg border border-[var(--border-default)] px-3 py-2 text-xs font-semibold hover:opacity-85 min-h-[40px]"
                  >
                    <Download className="h-3.5 w-3.5" aria-hidden="true" />
                    Export JSON
                  </button>
                </div>
              </div>

              <div className="grid grid-cols-1 md:grid-cols-[auto_1fr] gap-6 items-center">
                <div className="flex flex-col items-center gap-2">
                  <ScoreRing
                    score={result.score.totalScore}
                    grade={result.score.grade}
                  />
                  <span className="inline-flex items-center rounded-full ats-subtle px-3 py-1 text-xs font-bold">
                    {result.score.grade}
                  </span>
                </div>

                <div className="space-y-4">
                  <p className="text-sm leading-relaxed">
                    {result.feedback.overall_verdict}
                  </p>

                  {/* Pipeline Stage Telemetry */}
                  <div className="flex flex-wrap gap-2 text-xs">
                    <span className="rounded-md ats-subtle px-2.5 py-1 font-medium tabular-nums">
                      Total: {(result.telemetry.totalMs / 1000).toFixed(2)}s
                    </span>
                    <span className="rounded-md ats-subtle px-2.5 py-1 tabular-nums">
                      Parse &amp; Audit: {result.telemetry.parseMs}ms
                    </span>
                    <span className="rounded-md ats-subtle px-2.5 py-1 tabular-nums">
                      Extract &amp; Embed: {result.telemetry.extractEmbedMs}ms
                    </span>
                    <span className="rounded-md ats-subtle px-2.5 py-1 tabular-nums">
                      Vector &amp; Math: {result.telemetry.scoreMs}ms
                    </span>
                    <span className="rounded-md ats-subtle px-2.5 py-1 tabular-nums">
                      Coaching: {result.telemetry.feedbackMs}ms
                    </span>
                    <span className="rounded-md ats-subtle px-2.5 py-1 font-semibold">
                      JD Cache:{" "}
                      {result.telemetry.jdCacheHit ? "HIT (instant)" : "MISS"}
                    </span>
                  </div>

                  {/* Strengths & Priority Gaps */}
                  <div className="grid grid-cols-1 sm:grid-cols-2 gap-3 pt-1">
                    <div className="rounded-xl ats-subtle p-3.5">
                      <h3 className="text-xs font-bold uppercase tracking-wider mb-2">
                        Key Strengths
                      </h3>
                      <ul className="space-y-1.5 text-xs">
                        {result.feedback.strengths.map((item, i) => (
                          <li key={i} className="flex items-start gap-1.5">
                            <CheckCircle2
                              className="h-3.5 w-3.5 shrink-0 mt-0.5"
                              style={{ color: "var(--status-success)" }}
                              aria-hidden="true"
                            />
                            <span>{item}</span>
                          </li>
                        ))}
                      </ul>
                    </div>

                    <div className="rounded-xl ats-subtle p-3.5">
                      <h3 className="text-xs font-bold uppercase tracking-wider mb-2">
                        Priority Gaps
                      </h3>
                      <ul className="space-y-1.5 text-xs">
                        {result.feedback.priority_gaps.length > 0 ? (
                          result.feedback.priority_gaps.map((item, i) => (
                            <li key={i} className="flex items-start gap-1.5">
                              <AlertTriangle
                                className="h-3.5 w-3.5 shrink-0 mt-0.5"
                                style={{ color: "var(--status-warning)" }}
                                aria-hidden="true"
                              />
                              <span>{item}</span>
                            </li>
                          ))
                        ) : (
                          <li className="text-[var(--text-muted)]">
                            No critical gaps identified.
                          </li>
                        )}
                      </ul>
                    </div>
                  </div>
                </div>
              </div>

              {/* Auditable Point-by-Point Math Table */}
              <div className="mt-6 overflow-x-auto">
                <table className="w-full text-left border-collapse text-sm">
                  <caption className="text-left text-xs font-bold uppercase tracking-wider text-[var(--text-muted)] mb-2">
                    Deterministic Score Audit ({result.score.preset} weights)
                  </caption>
                  <thead>
                    <tr className="border-b border-[var(--border-default)] text-xs text-[var(--text-muted)]">
                      <th scope="col" className="py-2 pr-4">
                        Pillar
                      </th>
                      <th scope="col" className="py-2 px-3">
                        Weight
                      </th>
                      <th scope="col" className="py-2 px-3 w-40">
                        Score
                      </th>
                      <th scope="col" className="py-2 px-3">
                        Contribution
                      </th>
                      <th scope="col" className="py-2 pl-3">
                        Mathematical Evidence
                      </th>
                    </tr>
                  </thead>
                  <tbody>
                    {result.score.pillars.map((pillar) => (
                      <tr
                        key={pillar.id}
                        className="border-b border-[var(--border-default)] last:border-b-0"
                      >
                        <th scope="row" className="py-3 pr-4 font-semibold">
                          {pillar.label}
                        </th>
                        <td className="py-3 px-3 tabular-nums">
                          {Math.round(pillar.weight * 100)}%
                        </td>
                        <td className="py-3 px-3">
                          <div className="flex items-center gap-2">
                            <progress
                              value={pillar.rawScore}
                              max={100}
                              data-tier={
                                pillar.rawScore >= 80
                                  ? "strong"
                                  : pillar.rawScore >= 60
                                    ? "competitive"
                                    : pillar.rawScore >= 45
                                      ? "needs-tailoring"
                                      : "low"
                              }
                              aria-label={`${pillar.label}: ${pillar.rawScore} out of 100`}
                              className="pillar-bar"
                            />
                            <span className="text-xs font-bold tabular-nums w-9 text-right">
                              {pillar.rawScore}
                            </span>
                          </div>
                        </td>
                        <td className="py-3 px-3 font-bold tabular-nums">
                          +{pillar.weightedPoints} pts
                        </td>
                        <td className="py-3 pl-3 text-xs text-[var(--text-muted)]">
                          {pillar.formula}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </section>

            {/* Skill Gap & Conceptual Vector Matching + Profile Fit */}
            <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
              <section
                aria-labelledby="skills-heading"
                className="ats-card p-6 lg:col-span-2 space-y-5"
              >
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <h2 id="skills-heading" className="text-lg font-bold">
                    3. Skill Gap &amp; Vector Similarity Breakdown
                  </h2>
                  <span className="text-xs text-[var(--text-muted)] tabular-nums">
                    Document Cosine:{" "}
                    <strong>{result.score.breakdown.rawCosineSimilarity}</strong>
                  </span>
                </div>

                {/* Exact Matches */}
                <div>
                  <h3 className="text-xs font-bold uppercase tracking-wider text-[var(--text-muted)] mb-2">
                    Exact &amp; Canonical Matches (
                    {result.score.explainability.matchedSkills.length})
                  </h3>
                  <div className="flex flex-wrap gap-2">
                    {result.score.explainability.matchedSkills.length > 0 ? (
                      result.score.explainability.matchedSkills.map((skill) => (
                        <span
                          key={skill}
                          className="inline-flex items-center gap-1 rounded-full border px-3 py-1 text-xs font-semibold"
                          style={{ borderColor: "var(--status-success)" }}
                        >
                          <Check
                            className="h-3.5 w-3.5"
                            style={{ color: "var(--status-success)" }}
                            aria-hidden="true"
                          />
                          {skill}
                        </span>
                      ))
                    ) : (
                      <span className="text-xs text-[var(--text-muted)]">
                        No exact technical skill overlaps detected.
                      </span>
                    )}
                  </div>
                </div>

                {/* Conceptual Semantic Matches */}
                {result.score.explainability.conceptualMatches.length > 0 && (
                  <div>
                    <h3 className="text-xs font-bold uppercase tracking-wider text-[var(--text-muted)] mb-2">
                      Conceptual Vector Matches via{" "}
                      {result.modelsUsed.embedModel} (
                      {result.score.explainability.conceptualMatches.length})
                    </h3>
                    <div className="flex flex-wrap gap-2">
                      {result.score.explainability.conceptualMatches.map((m) => (
                        <span
                          key={m.jdSkill}
                          className="inline-flex items-center gap-1.5 rounded-full border px-3 py-1 text-xs font-medium"
                          style={{ borderColor: "var(--accent)" }}
                        >
                          <Cpu
                            className="h-3.5 w-3.5"
                            style={{ color: "var(--accent)" }}
                            aria-hidden="true"
                          />
                          <span>
                            <strong>{m.jdSkill}</strong> ≈{" "}
                            {m.matchedResumeSkill} (
                            {Math.round(m.similarity * 100)}%)
                          </span>
                        </span>
                      ))}
                    </div>
                  </div>
                )}

                {/* Missing Hard Skills */}
                <div>
                  <h3 className="text-xs font-bold uppercase tracking-wider text-[var(--text-muted)] mb-2">
                    Missing Required Skills (
                    {result.score.explainability.missingSkills.length})
                  </h3>
                  <div className="flex flex-wrap gap-2">
                    {result.score.explainability.missingSkills.length > 0 ? (
                      result.score.explainability.missingSkills.map((skill) => (
                        <span
                          key={skill}
                          className="inline-flex items-center gap-1 rounded-full border px-3 py-1 text-xs font-semibold"
                          style={{ borderColor: "var(--status-danger)" }}
                        >
                          <XCircle
                            className="h-3.5 w-3.5"
                            style={{ color: "var(--status-danger)" }}
                            aria-hidden="true"
                          />
                          {skill}
                        </span>
                      ))
                    ) : (
                      <span className="text-xs font-medium">
                        100% of extracted JD hard skills are covered!
                      </span>
                    )}
                  </div>
                </div>

                {/* Domain Keywords */}
                <div className="pt-3 border-t border-[var(--border-default)] grid grid-cols-1 sm:grid-cols-2 gap-4 text-xs">
                  <div>
                    <h3 className="font-bold uppercase tracking-wider text-[var(--text-muted)] mb-1.5">
                      Matched Domain Keywords
                    </h3>
                    <p>
                      {result.score.explainability.matchedDomainKeywords.join(
                        ", "
                      ) || "None detected"}
                    </p>
                  </div>
                  <div>
                    <h3 className="font-bold uppercase tracking-wider text-[var(--text-muted)] mb-1.5">
                      Missing Domain Keywords
                    </h3>
                    <p>
                      {result.score.explainability.missingDomainKeywords.join(
                        ", "
                      ) || "None"}
                    </p>
                  </div>
                </div>
              </section>

              {/* Candidate vs JD Profile & PDF Forensics */}
              <section
                aria-labelledby="profile-heading"
                className="ats-card p-6 space-y-4"
              >
                <h2 id="profile-heading" className="text-lg font-bold">
                  4. Profile &amp; Forensics
                </h2>

                <dl className="space-y-3 text-sm">
                  <div className="rounded-xl ats-subtle p-3">
                    <dt className="text-xs text-[var(--text-muted)]">
                      Experience Years
                    </dt>
                    <dd className="font-bold mt-0.5 tabular-nums">
                      {result.resumeData.years_of_experience} yrs candidate vs{" "}
                      {result.jdData.years_of_experience} yrs target
                    </dd>
                  </div>

                  <div className="rounded-xl ats-subtle p-3">
                    <dt className="text-xs text-[var(--text-muted)]">
                      Seniority &amp; Titles
                    </dt>
                    <dd className="mt-0.5 text-xs">
                      <span className="font-semibold capitalize">
                        {result.resumeData.seniority_level.replace("_", " ")}
                      </span>{" "}
                      — {result.resumeData.job_titles.slice(0, 3).join(", ") || "Unspecified"}
                    </dd>
                  </div>

                  <div className="rounded-xl ats-subtle p-3">
                    <dt className="text-xs text-[var(--text-muted)]">
                      Education Extracted
                    </dt>
                    <dd className="mt-0.5 text-xs">
                      {result.resumeData.education.join(" • ") || "Not listed"}
                    </dd>
                  </div>

                  {result.pdfForensics && (
                    <div className="rounded-xl ats-subtle p-3">
                      <dt className="text-xs text-[var(--text-muted)]">
                        PDF Structural Forensics
                      </dt>
                      <dd className="mt-1 text-xs space-y-1">
                        <div>
                          Pages: <strong>{result.pdfForensics.totalPages}</strong>{" "}
                          | Images:{" "}
                          <strong>{result.pdfForensics.imageCount}</strong>
                        </div>
                        <div>
                          Scan Risk:{" "}
                          <strong>
                            {result.pdfForensics.isLikelyScanned ? "High" : "Low"}
                          </strong>{" "}
                          | Multi-Column:{" "}
                          <strong>
                            {result.pdfForensics.multiColumnRisk
                              ? "Detected"
                              : "Single-Column"}
                          </strong>
                        </div>
                      </dd>
                    </div>
                  )}
                </dl>
              </section>
            </div>

            {/* Data Science Keyword Frequency Matrix + Format Audit */}
            <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
              <section
                aria-labelledby="matrix-heading"
                className="ats-card p-6"
              >
                <h2 id="matrix-heading" className="text-lg font-bold mb-1">
                  5. Keyword Frequency &amp; Density Matrix
                </h2>
                <p className="text-xs text-[var(--text-muted)] mb-4">
                  Term occurrence count in Job Description vs. Candidate Resume.
                </p>

                <div className="overflow-x-auto max-h-96 overflow-y-auto">
                  <table className="w-full text-left border-collapse text-xs">
                    <caption className="visually-hidden">
                      Keyword occurrence comparison between job description and
                      resume
                    </caption>
                    <thead>
                      <tr className="border-b border-[var(--border-default)] text-[var(--text-muted)]">
                        <th scope="col" className="py-2 pr-3">
                          Term
                        </th>
                        <th scope="col" className="py-2 px-2 text-right">
                          JD
                        </th>
                        <th scope="col" className="py-2 px-2 text-right">
                          Resume
                        </th>
                        <th scope="col" className="py-2 pl-3">
                          Status
                        </th>
                      </tr>
                    </thead>
                    <tbody>
                      {result.score.explainability.keywordMatrix.map((row) => (
                        <tr
                          key={row.term}
                          className="border-b border-[var(--border-default)] last:border-b-0"
                        >
                          <th scope="row" className="py-2 pr-3 font-medium">
                            {row.term}
                          </th>
                          <td className="py-2 px-2 text-right tabular-nums">
                            {row.jdCount}
                          </td>
                          <td className="py-2 px-2 text-right font-bold tabular-nums">
                            {row.resumeCount}
                          </td>
                          <td className="py-2 pl-3">
                            <span className="inline-flex items-center gap-1 capitalize font-semibold">
                              {row.status === "exact" ? (
                                <>
                                  <Check
                                    className="h-3 w-3"
                                    style={{ color: "var(--status-success)" }}
                                    aria-hidden="true"
                                  />
                                  Exact
                                </>
                              ) : row.status === "conceptual" ? (
                                <>
                                  <Cpu
                                    className="h-3 w-3"
                                    style={{ color: "var(--accent)" }}
                                    aria-hidden="true"
                                  />
                                  Conceptual
                                </>
                              ) : (
                                <>
                                  <XCircle
                                    className="h-3 w-3"
                                    style={{ color: "var(--status-danger)" }}
                                    aria-hidden="true"
                                  />
                                  Missing
                                </>
                              )}
                            </span>
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </section>

              <section
                aria-labelledby="audit-heading"
                className="ats-card p-6 space-y-4"
              >
                <div className="flex items-center justify-between">
                  <h2 id="audit-heading" className="text-lg font-bold">
                    6. Deterministic ATS Format Audit
                  </h2>
                  <span className="text-sm font-bold tabular-nums">
                    {result.formatAudit.score} / 100
                  </span>
                </div>

                {result.formatAudit.advisories.length > 0 && (
                  <div
                    className="rounded-xl border p-3 text-xs space-y-1"
                    style={{ borderColor: "var(--status-warning)" }}
                  >
                    {result.formatAudit.advisories.map((adv, idx) => (
                      <p key={idx} className="flex items-start gap-2">
                        <AlertTriangle
                          className="h-4 w-4 shrink-0 mt-0.5"
                          style={{ color: "var(--status-warning)" }}
                          aria-hidden="true"
                        />
                        <span>{adv}</span>
                      </p>
                    ))}
                  </div>
                )}

                <ul className="space-y-2.5 text-xs">
                  {result.formatAudit.checks.map((check) => (
                    <li
                      key={check.id}
                      className="rounded-xl ats-subtle p-3 flex items-start justify-between gap-3"
                    >
                      <div className="flex items-start gap-2">
                        {check.passed ? (
                          <CheckCircle2
                            className="h-4 w-4 shrink-0 mt-0.5"
                            style={{ color: "var(--status-success)" }}
                            aria-hidden="true"
                          />
                        ) : (
                          <AlertTriangle
                            className="h-4 w-4 shrink-0 mt-0.5"
                            style={{ color: "var(--status-warning)" }}
                            aria-hidden="true"
                          />
                        )}
                        <div>
                          <p className="font-semibold">{check.label}</p>
                          <p className="text-[var(--text-muted)] mt-0.5">
                            {check.detail}
                          </p>
                        </div>
                      </div>
                      <span className="font-bold tabular-nums shrink-0">
                        {check.pointsEarned}/{check.maxPoints}
                      </span>
                    </li>
                  ))}
                </ul>
              </section>
            </div>

            {/* AI Rewrite Coaching Studio */}
            <section
              aria-labelledby="rewrites-heading"
              className="ats-card p-6 space-y-4"
            >
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div>
                  <h2 id="rewrites-heading" className="text-lg font-bold">
                    7. Grounded Bullet Rewrite Studio
                  </h2>
                  <p className="text-xs text-[var(--text-muted)]">
                    Targeted CAR/STAR rewrites grounded in your actual resume
                    bullets and missing JD terminology.
                  </p>
                </div>
              </div>

              {result.feedback.rewrite_suggestions.length > 0 ? (
                <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
                  {result.feedback.rewrite_suggestions.map((item, idx) => (
                    <article
                      key={idx}
                      className="rounded-xl border border-[var(--border-default)] p-4 space-y-3 flex flex-col justify-between"
                    >
                      <div className="space-y-2.5 text-xs">
                        <div className="flex items-center justify-between gap-2">
                          <span className="inline-flex items-center gap-1 rounded-full ats-subtle px-2.5 py-1 font-semibold">
                            <FileText
                              className="h-3 w-3"
                              aria-hidden="true"
                            />
                            Target: {item.target_skill}
                          </span>
                        </div>

                        <div>
                          <p className="font-bold uppercase tracking-wider text-[11px] text-[var(--text-muted)]">
                            Original Bullet
                          </p>
                          <p className="mt-0.5 opacity-80">
                            {item.original_bullet}
                          </p>
                        </div>

                        <div>
                          <p className="font-bold uppercase tracking-wider text-[11px] text-[var(--text-muted)]">
                            Audit Finding
                          </p>
                          <p className="mt-0.5">{item.weakness_reason}</p>
                        </div>

                        <div className="rounded-lg ats-subtle p-3">
                          <p className="font-bold uppercase tracking-wider text-[11px] mb-1">
                            Suggested Rewrite
                          </p>
                          <p className="text-sm font-medium leading-relaxed">
                            {item.rewritten_bullet}
                          </p>
                        </div>
                      </div>

                      <div className="pt-1">
                        <button
                          type="button"
                          onClick={() =>
                            void handleCopyRewrite(item.rewritten_bullet, idx)
                          }
                          className="inline-flex items-center gap-1.5 rounded-lg border border-[var(--border-default)] px-3 py-1.5 text-xs font-semibold hover:opacity-85 min-h-[36px]"
                        >
                          {copiedIndex === idx ? (
                            <>
                              <Check className="h-3.5 w-3.5" aria-hidden="true" />
                              Copied
                            </>
                          ) : (
                            <>
                              <ClipboardCopy
                                className="h-3.5 w-3.5"
                                aria-hidden="true"
                              />
                              Copy Rewrite
                            </>
                          )}
                        </button>
                      </div>
                    </article>
                  ))}
                </div>
              ) : (
                <p className="text-sm text-[var(--text-muted)]">
                  No rewrite suggestions generated for this run (either rewrites
                  were disabled or your bullets already align strongly).
                </p>
              )}
            </section>
          </div>
        )}

        {/* Local Browser History */}
        {history.length > 0 && (
          <section aria-labelledby="history-heading" className="ats-card p-6">
            <div className="flex items-center justify-between gap-3 mb-4">
              <div className="flex items-center gap-2">
                <History className="h-5 w-5" aria-hidden="true" />
                <h2 id="history-heading" className="text-base font-bold">
                  Local Iteration History (Browser Only)
                </h2>
              </div>
              <button
                type="button"
                onClick={handleClearHistory}
                className="inline-flex items-center gap-1.5 rounded-lg border border-[var(--border-default)] px-3 py-1.5 text-xs font-semibold hover:opacity-85 min-h-[36px]"
              >
                <Trash2 className="h-3.5 w-3.5" aria-hidden="true" />
                Clear
              </button>
            </div>

            <div className="overflow-x-auto">
              <table className="w-full text-left border-collapse text-xs">
                <caption className="visually-hidden">
                  Recent local resume analysis runs stored in browser storage
                </caption>
                <thead>
                  <tr className="border-b border-[var(--border-default)] text-[var(--text-muted)]">
                    <th scope="col" className="py-2 pr-3">
                      Time
                    </th>
                    <th scope="col" className="py-2 px-3">
                      Resume
                    </th>
                    <th scope="col" className="py-2 px-3">
                      Target Role
                    </th>
                    <th scope="col" className="py-2 px-3">
                      Model
                    </th>
                    <th scope="col" className="py-2 pl-3 text-right">
                      Score
                    </th>
                  </tr>
                </thead>
                <tbody>
                  {history.map((entry) => (
                    <tr
                      key={entry.analysisId}
                      className="border-b border-[var(--border-default)] last:border-b-0"
                    >
                      <td className="py-2 pr-3 text-[var(--text-muted)] whitespace-nowrap">
                        {new Date(entry.timestamp).toLocaleTimeString()}
                      </td>
                      <td className="py-2 px-3 font-medium">{entry.fileName}</td>
                      <td className="py-2 px-3">{entry.targetRole}</td>
                      <td className="py-2 px-3">
                        <code>{entry.chatModel}</code>
                      </td>
                      <td className="py-2 pl-3 text-right font-bold tabular-nums">
                        {entry.totalScore}/100 ({entry.grade})
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </section>
        )}
      </main>
    </div>
  );
}

