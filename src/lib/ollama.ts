import { createHash } from "node:crypto";
import { Ollama } from "ollama";
import { z } from "zod";
import {
  ExtractedDataSchema,
  ExtractedLlmSchema,
  RewriteFeedbackSchema,
  type ExtractedData,
  type RewriteFeedback,
} from "./schemas";
import { extractBulletPoints } from "./parser";
import type { AtsScoreResult } from "./scorer";

export const DEFAULT_OLLAMA_HOST =
  process.env.OLLAMA_HOST || "http://127.0.0.1:11434";
export const DEFAULT_LLM_MODEL = process.env.OLLAMA_LLM_MODEL || "qwen3:8b";
export const DEFAULT_EMBED_MODEL =
  process.env.OLLAMA_EMBED_MODEL || "nomic-embed-text";

const KEEP_ALIVE = "30m";

export const ollamaClient = new Ollama({ host: DEFAULT_OLLAMA_HOST });

interface CachedJdEntry {
  extracted: ExtractedData;
  embedding: number[];
  skillVectors: Map<string, number[]>;
  cachedAt: number;
}

const MAX_JD_CACHE_ENTRIES = 50;
const jdCache = new Map<string, CachedJdEntry>();

const PREFERRED_CHAT_FALLBACKS = [
  DEFAULT_LLM_MODEL,
  "qwen3:8b",
  "llama3.1:latest",
  "llama3.1",
  "phi4-mini",
  "llama3:latest",
  "qwen2.5:7b",
  "qwen2.5:0.5b",
];

function stripThinkAndFences(raw: string): string {
  const withoutThink = raw.replace(/<think>[\s\S]*?<\/think>/gi, "").trim();
  const fenceMatch = withoutThink.match(/```(?:json)?\s*([\s\S]*?)\s*```/i);
  if (fenceMatch?.[1]) {
    return fenceMatch[1].trim();
  }
  return withoutThink;
}

function hashKey(parts: string[]): string {
  return createHash("sha256").update(parts.join("::")).digest("hex");
}

function setBoundedCache(key: string, value: CachedJdEntry): void {
  if (jdCache.size >= MAX_JD_CACHE_ENTRIES) {
    const oldestKey = jdCache.keys().next().value;
    if (oldestKey) jdCache.delete(oldestKey);
  }
  jdCache.set(key, value);
}

export interface OllamaHealthReport {
  ok: boolean;
  host: string;
  installedModels: string[];
  chatModels: string[];
  resolvedChatModel: string | null;
  preferredChatModel: string;
  embedModel: string;
  embedReady: boolean;
  jdCacheSize: number;
  error?: string;
}

/**
 * Checks local Ollama availability, installed models, and embedding model readiness.
 */
export async function checkOllamaHealth(
  requestedChatModel?: string
): Promise<OllamaHealthReport> {
  try {
    const list = await ollamaClient.list();
    const installedModels = list.models.map((m) => m.name);
    const chatModels = installedModels.filter(
      (name) => !name.includes("embed")
    );

    const embedReady = installedModels.some(
      (name) =>
        name === DEFAULT_EMBED_MODEL ||
        name.startsWith(`${DEFAULT_EMBED_MODEL}:`)
    );

    let resolvedChatModel: string | null = null;
    if (requestedChatModel && chatModels.includes(requestedChatModel)) {
      resolvedChatModel = requestedChatModel;
    } else {
      for (const candidate of PREFERRED_CHAT_FALLBACKS) {
        const match = chatModels.find(
          (m) => m === candidate || m.startsWith(`${candidate}:`)
        );
        if (match) {
          resolvedChatModel = match;
          break;
        }
      }
      if (!resolvedChatModel && chatModels.length > 0) {
        resolvedChatModel = chatModels[0];
      }
    }

    return {
      ok: true,
      host: DEFAULT_OLLAMA_HOST,
      installedModels,
      chatModels,
      resolvedChatModel,
      preferredChatModel: DEFAULT_LLM_MODEL,
      embedModel: DEFAULT_EMBED_MODEL,
      embedReady,
      jdCacheSize: jdCache.size,
    };
  } catch (err) {
    return {
      ok: false,
      host: DEFAULT_OLLAMA_HOST,
      installedModels: [],
      chatModels: [],
      resolvedChatModel: null,
      preferredChatModel: DEFAULT_LLM_MODEL,
      embedModel: DEFAULT_EMBED_MODEL,
      embedReady: false,
      jdCacheSize: jdCache.size,
      error:
        err instanceof Error
          ? err.message
          : "Unable to connect to local Ollama server.",
    };
  }
}

function isThinkingModel(model: string): boolean {
  return /^(?:qwen3|deepseek-r1|gpt-oss)/i.test(model);
}

/**
 * Extracts structured ATS entities using Ollama constrained JSON decoding + Zod v4 validation.
 */
export async function extractStructuredData(
  text: string,
  type: "resume" | "jd",
  model: string
): Promise<ExtractedData> {
  const jsonSchema = z.toJSONSchema(ExtractedLlmSchema) as Record<
    string,
    unknown
  >;

  const systemPrompt =
    type === "resume"
      ? [
          "You are a precision ATS Resume Parser.",
          "Extract structured candidate data strictly from the provided resume text.",
          "Normalize technical skill names (e.g., 'React.js' -> 'React', 'PostgreSQL/Postgres' -> 'PostgreSQL').",
          "Keep hard_skills and soft_skills distinct and concise. Never invent skills, degrees, or years not supported by the text. Return valid JSON only.",
        ].join(" ")
      : [
          "You are a precision ATS Job Description Parser.",
          "Extract required and preferred technical skills, domain keywords, years of experience, target job titles, and education requirements strictly from the job description.",
          "Normalize technical skill names consistently. Return valid JSON only.",
        ].join(" ");

  const response = await ollamaClient.chat({
    model,
    format: jsonSchema,
    keep_alive: KEEP_ALIVE,
    ...(isThinkingModel(model) ? { think: false } : {}),
    options: { temperature: 0, num_ctx: 4096, num_predict: 1500 },
    messages: [
      { role: "system", content: systemPrompt },
      { role: "user", content: text.slice(0, 12000) },
    ],
  });

  const cleaned = stripThinkAndFences(response.message.content);
  const parsed = ExtractedLlmSchema.parse(JSON.parse(cleaned));
  return ExtractedDataSchema.parse({
    ...parsed,
    bullet_points: extractBulletPoints(text),
  });
}

/**
 * Generates embeddings in a single batched local Ollama request.
 */
export async function getEmbeddingsBatch(
  inputs: string[],
  embedModel = DEFAULT_EMBED_MODEL
): Promise<number[][]> {
  const sanitized = inputs.map((item) => item.trim()).filter(Boolean);
  if (sanitized.length === 0) return [];

  const response = await ollamaClient.embed({
    model: embedModel,
    input: sanitized,
    keep_alive: KEEP_ALIVE,
  });

  return response.embeddings;
}

/**
 * Builds a skill->vector lookup map for semantic skill gap matching in one batch call.
 */
export async function embedSkillList(
  skills: string[],
  embedModel = DEFAULT_EMBED_MODEL
): Promise<Map<string, number[]>> {
  const unique = Array.from(
    new Set(skills.map((s) => s.trim()).filter(Boolean))
  ).slice(0, 45);
  const map = new Map<string, number[]>();
  if (unique.length === 0) return map;

  const vectors = await getEmbeddingsBatch(unique, embedModel);
  unique.forEach((skill, idx) => {
    if (vectors[idx]) {
      map.set(skill, vectors[idx]);
    }
  });
  return map;
}

/**
 * Retrieves or computes cached JD extraction, document embedding, and JD skill vectors.
 */
export async function getOrComputeJdArtifacts(
  jdText: string,
  chatModel: string,
  embedModel = DEFAULT_EMBED_MODEL
): Promise<{
  extracted: ExtractedData;
  embedding: number[];
  skillVectors: Map<string, number[]>;
  cacheHit: boolean;
}> {
  const key = hashKey([chatModel, embedModel, jdText.trim()]);
  const cached = jdCache.get(key);
  if (cached) {
    return {
      extracted: cached.extracted,
      embedding: cached.embedding,
      skillVectors: cached.skillVectors,
      cacheHit: true,
    };
  }

  const [extracted, docVectors] = await Promise.all([
    extractStructuredData(jdText, "jd", chatModel),
    getEmbeddingsBatch([jdText.slice(0, 8000)], embedModel),
  ]);

  const skillVectors = await embedSkillList(extracted.hard_skills, embedModel);
  const embedding = docVectors[0] ?? [];

  setBoundedCache(key, {
    extracted,
    embedding,
    skillVectors,
    cachedAt: Date.now(),
  });

  return {
    extracted,
    embedding,
    skillVectors,
    cacheHit: false,
  };
}

/**
 * Generates grounded, actionable bullet rewrites and executive feedback based on computed score gaps.
 */
export async function generateRewriteFeedback(params: {
  resumeData: ExtractedData;
  jdData: ExtractedData;
  score: AtsScoreResult;
  model: string;
}): Promise<RewriteFeedback> {
  const { resumeData, jdData, score, model } = params;
  const jsonSchema = z.toJSONSchema(RewriteFeedbackSchema) as Record<
    string,
    unknown
  >;

  const promptPayload = {
    total_score: score.totalScore,
    grade: score.grade,
    pillar_scores: score.breakdown,
    matched_skills: score.explainability.matchedSkills.slice(0, 15),
    conceptual_matches: score.explainability.conceptualMatches.slice(0, 8),
    missing_skills: score.explainability.missingSkills.slice(0, 12),
    format_issues: score.explainability.formatIssues.slice(0, 6),
    target_roles: jdData.job_titles.slice(0, 4),
    candidate_bullets: resumeData.bullet_points.slice(0, 8),
  };

  const response = await ollamaClient.chat({
    model,
    format: jsonSchema,
    keep_alive: KEEP_ALIVE,
    ...(isThinkingModel(model) ? { think: false } : {}),
    options: { temperature: 0.2, num_ctx: 4096, num_predict: 1500 },
    messages: [
      {
        role: "system",
        content: [
          "You are an expert Technical Recruiter and ATS Resume Coach.",
          "Given the deterministic ATS score breakdown and candidate bullet points, produce concise, high-signal feedback.",
          "For rewrite_suggestions, pick up to 4 real bullets from candidate_bullets that lack metrics or miss JD terminology, and rewrite them using the Action + Context + Quantifiable Impact pattern (use bracketed placeholders like [X%] only when the metric is missing—never fabricate fake numbers).",
          "Return valid JSON only.",
        ].join(" "),
      },
      {
        role: "user",
        content: JSON.stringify(promptPayload),
      },
    ],
  });

  const cleaned = stripThinkAndFences(response.message.content);
  const parsed = JSON.parse(cleaned);
  return RewriteFeedbackSchema.parse(parsed);
}

export function getJdCacheStats(): { entries: number; maxEntries: number } {
  return { entries: jdCache.size, maxEntries: MAX_JD_CACHE_ENTRIES };
}

