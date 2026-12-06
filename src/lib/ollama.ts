import { createHash } from "node:crypto";
import http from "node:http";
import https from "node:https";
import { Ollama, type ChatRequest } from "ollama";
import { z } from "zod";
import { extractBulletPoints } from "./parser";
import {
  ExtractedDataSchema,
  ExtractedLlmSchema,
  RewriteFeedbackSchema,
  type ExtractedData,
  type RewriteFeedback,
} from "./schemas";
import type { AtsScoreResult } from "./scorer";

export const DEFAULT_OLLAMA_HOST =
  process.env.OLLAMA_HOST || "http://127.0.0.1:11434";
export const DEFAULT_LLM_MODEL = process.env.OLLAMA_LLM_MODEL || "qwen3:8b";
export const DEFAULT_EMBED_MODEL =
  process.env.OLLAMA_EMBED_MODEL || "nomic-embed-text";

const KEEP_ALIVE = "30m";
const OLLAMA_SOCKET_TIMEOUT_MS = 15 * 60 * 1000; // 15 minutes for CPU-only 8B models

/**
 * Custom Node http/https fetch adapter for Ollama to avoid undici's 300s HeadersTimeoutError
 * when loading large models or running long CPU-only prompts.
 */
const localOllamaFetch: typeof fetch = (input, init) => {
  const urlStr =
    typeof input === "string"
      ? input
      : input instanceof URL
        ? input.toString()
        : input.url;
  const parsedUrl = new URL(urlStr);
  const transport = parsedUrl.protocol === "https:" ? https : http;
  const method = (init?.method ?? "GET").toUpperCase();

  const headersObj: Record<string, string> = {};
  if (init?.headers) {
    const h = new Headers(init.headers);
    h.forEach((value, key) => {
      headersObj[key] = value;
    });
  }

  return new Promise<Response>((resolve, reject) => {
    const req = transport.request(
      parsedUrl,
      {
        method,
        headers: headersObj,
        timeout: OLLAMA_SOCKET_TIMEOUT_MS,
      },
      (res) => {
        const resHeaders = new Headers();
        for (const [key, val] of Object.entries(res.headers)) {
          if (Array.isArray(val)) {
            for (const item of val) resHeaders.append(key, item);
          } else if (typeof val === "string") {
            resHeaders.set(key, val);
          }
        }

        const body = new ReadableStream<Uint8Array>({
          start(controller) {
            res.on("data", (chunk: Buffer) => {
              controller.enqueue(new Uint8Array(chunk));
            });
            res.on("end", () => {
              controller.close();
            });
            res.on("error", (err) => {
              controller.error(err);
            });
          },
          cancel() {
            res.destroy();
          },
        });

        resolve(
          new Response(body, {
            status: res.statusCode ?? 200,
            statusText: res.statusMessage ?? "OK",
            headers: resHeaders,
          })
        );
      }
    );

    req.on("timeout", () => {
      req.destroy(
        new Error(
          `Ollama request timed out after ${OLLAMA_SOCKET_TIMEOUT_MS / 1000}s.`
        )
      );
    });
    req.on("error", reject);

    if (init?.signal) {
      if (init.signal.aborted) {
        req.destroy(new Error("Request aborted"));
        return;
      }
      init.signal.addEventListener(
        "abort",
        () => {
          req.destroy(new Error("Request aborted"));
        },
        { once: true }
      );
    }

    if (init?.body !== undefined && init?.body !== null) {
      if (typeof init.body === "string") {
        req.write(init.body);
      } else if (init.body instanceof ArrayBuffer) {
        req.write(Buffer.from(init.body));
      } else if (ArrayBuffer.isView(init.body)) {
        req.write(
          Buffer.from(
            init.body.buffer,
            init.body.byteOffset,
            init.body.byteLength
          )
        );
      }
    }
    req.end();
  });
};

export const ollamaClient = new Ollama({
  host: DEFAULT_OLLAMA_HOST,
  fetch: localOllamaFetch,
});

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
  const firstBrace = withoutThink.indexOf("{");
  const lastBrace = withoutThink.lastIndexOf("}");
  if (firstBrace !== -1 && lastBrace > firstBrace) {
    return withoutThink.slice(firstBrace, lastBrace + 1);
  }
  return withoutThink;
}

function repairTruncatedJson(input: string): string {
  let trimmed = input.trim();
  if (!trimmed.startsWith("{")) return trimmed;

  let inString = false;
  let escaped = false;
  const stack: string[] = [];
  for (let i = 0; i < trimmed.length; i++) {
    const ch = trimmed[i];
    if (escaped) {
      escaped = false;
      continue;
    }
    if (ch === "\\" && inString) {
      escaped = true;
      continue;
    }
    if (ch === "\"") {
      inString = !inString;
      continue;
    }
    if (!inString) {
      if (ch === "{") stack.push("}");
      else if (ch === "[") stack.push("]");
      else if (ch === "}" || ch === "]") stack.pop();
    }
  }

  if (inString) trimmed += "\"";
  trimmed = trimmed.replace(/,\s*$/, "").replace(/:\s*$/, ": null");
  while (stack.length > 0) {
    trimmed += stack.pop();
  }
  return trimmed;
}

function parseJsonObject<T>(raw: string, schema: z.ZodType<T>): T {
  const cleaned = stripThinkAndFences(raw);
  try {
    return schema.parse(JSON.parse(cleaned));
  } catch {
    const repaired = repairTruncatedJson(cleaned);
    return schema.parse(JSON.parse(repaired));
  }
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

function isThinkingModel(model: string): boolean {
  return /^(?:qwen3|deepseek-r1|gpt-oss)/i.test(model);
}

/**
 * Streams an Ollama chat request and buffers its message content so HTTP headers
 * arrive immediately and never hit idle header timeouts on CPU inference.
 */
async function chatStreamToText(
  request: Omit<ChatRequest, "stream">
): Promise<string> {
  const stream = await ollamaClient.chat({
    ...request,
    stream: true,
  });
  let content = "";
  for await (const chunk of stream) {
    if (chunk.message?.content) {
      content += chunk.message.content;
    }
  }
  return content;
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
          "List up to 20 concise hard_skills, up to 6 soft_skills, and up to 12 domain_keywords. Never invent skills, degrees, or years not supported by the text. Return complete, valid JSON only.",
        ].join(" ")
      : [
          "You are a precision ATS Job Description Parser.",
          "Extract required and preferred technical skills (up to 20), domain keywords (up to 12), years of experience, target job titles, and education requirements strictly from the job description.",
          "Normalize technical skill names consistently. Return complete, valid JSON only.",
        ].join(" ");

  const runChat = async (numPredict: number) =>
    chatStreamToText({
      model,
      format: jsonSchema,
      keep_alive: KEEP_ALIVE,
      ...(isThinkingModel(model) ? { think: false } : {}),
      options: {
        temperature: 0,
        num_ctx: 4096,
        num_predict: numPredict,
        repeat_penalty: 1.15,
      },
      messages: [
        { role: "system", content: systemPrompt },
        { role: "user", content: text.slice(0, 12000) },
      ],
    });

  let content = await runChat(900);
  let parsed: z.infer<typeof ExtractedLlmSchema>;
  try {
    parsed = parseJsonObject(content, ExtractedLlmSchema);
  } catch {
    content = await runChat(1400);
    parsed = parseJsonObject(content, ExtractedLlmSchema);
  }

  return ExtractedDataSchema.parse({
    hard_skills: parsed.hard_skills.slice(0, 35),
    soft_skills: parsed.soft_skills.slice(0, 12),
    years_of_experience: Math.min(60, Math.max(0, parsed.years_of_experience)),
    job_titles: parsed.job_titles.slice(0, 10),
    education: parsed.education.slice(0, 8),
    domain_keywords: parsed.domain_keywords.slice(0, 20),
    seniority_level: parsed.seniority_level,
    bullet_points: extractBulletPoints(text),
  });
}

/**
 * Generates embeddings in a single batched local Ollama request.
 * Clamps inputs to stay safely within nomic-embed-text's 2048-token context window.
 */
export async function getEmbeddingsBatch(
  inputs: string[],
  embedModel = DEFAULT_EMBED_MODEL
): Promise<number[][]> {
  const sanitized = inputs
    .map((item) => item.trim().slice(0, 5500))
    .filter(Boolean);
  if (sanitized.length === 0) return [];

  try {
    const response = await ollamaClient.embed({
      model: embedModel,
      input: sanitized,
      keep_alive: KEEP_ALIVE,
    });
    return response.embeddings;
  } catch (err) {
    const message = err instanceof Error ? err.message : "";
    if (/context|length|token/i.test(message)) {
      const shorter = sanitized.map((item) => item.slice(0, 3000));
      const retry = await ollamaClient.embed({
        model: embedModel,
        input: shorter,
        keep_alive: KEEP_ALIVE,
      });
      return retry.embeddings;
    }
    throw err;
  }
}

/**
 * Builds a skill->vector lookup map for semantic skill gap matching in one batch call.
 */
export async function embedSkillList(
  skills: string[],
  embedModel = DEFAULT_EMBED_MODEL
): Promise<Map<string, number[]>> {
  const unique = Array.from(
    new Set(skills.map((s) => s.trim().slice(0, 120)).filter(Boolean))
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
 * Runs sequentially on local Ollama to prevent single-slot CPU contention and model thrashing.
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

  const extracted = await extractStructuredData(jdText, "jd", chatModel);
  const batchInputs = [
    jdText.slice(0, 5500),
    ...extracted.hard_skills
      .map((s) => s.trim().slice(0, 120))
      .filter(Boolean)
      .slice(0, 45),
  ];
  const vectors = await getEmbeddingsBatch(batchInputs, embedModel);
  const embedding = vectors[0] ?? [];
  const skillVectors = new Map<string, number[]>();
  const uniqueSkills = batchInputs.slice(1);
  uniqueSkills.forEach((skill, idx) => {
    const vec = vectors[idx + 1];
    if (vec) skillVectors.set(skill, vec);
  });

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

  const content = await chatStreamToText({
    model,
    format: jsonSchema,
    keep_alive: KEEP_ALIVE,
    ...(isThinkingModel(model) ? { think: false } : {}),
    options: {
      temperature: 0.2,
      num_ctx: 4096,
      num_predict: 1000,
      repeat_penalty: 1.15,
    },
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

  const parsed = parseJsonObject(content, RewriteFeedbackSchema);
  return {
    overall_verdict: parsed.overall_verdict,
    strengths: parsed.strengths.slice(0, 5),
    priority_gaps: parsed.priority_gaps.slice(0, 5),
    rewrite_suggestions: parsed.rewrite_suggestions.slice(0, 4),
  };
}

export function getJdCacheStats(): { entries: number; maxEntries: number } {
  return { entries: jdCache.size, maxEntries: MAX_JD_CACHE_ENTRIES };
}
