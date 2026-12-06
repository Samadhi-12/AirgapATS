import { randomUUID } from "node:crypto";
import { NextRequest, NextResponse } from "next/server";
import {
  checkOllamaHealth,
  extractStructuredData,
  generateRewriteFeedback,
  getEmbeddingsBatch,
  getOrComputeJdArtifacts,
} from "@/lib/ollama";
import {
  auditAtsFormat,
  extractUrlsFromText,
  normalizeExtractedText,
  parseResumeFile,
  type ParsedResumeResult,
} from "@/lib/parser";
import { ScoringPresetSchema, type RewriteFeedback } from "@/lib/schemas";
import { calculateAtsScore } from "@/lib/scorer";

export const runtime = "nodejs";
export const dynamic = "force-dynamic";

export async function POST(request: NextRequest) {
  const totalStart = performance.now();

  try {
    const formData = await request.formData();
    const file = formData.get("resumeFile");
    const pastedResume = formData.get("resumeText");
    const rawJd = formData.get("jobDescription");
    const requestedModel = formData.get("model");
    const rawPreset = formData.get("preset");
    const includeRewrites = formData.get("includeRewrites") !== "false";

    const jdText =
      typeof rawJd === "string" ? normalizeExtractedText(rawJd) : "";
    if (jdText.length < 40) {
      return NextResponse.json(
        {
          error:
            "Please provide a Job Description with at least 40 characters.",
        },
        { status: 400 }
      );
    }

    const presetParse = ScoringPresetSchema.safeParse(
      typeof rawPreset === "string" ? rawPreset : "balanced"
    );
    const preset = presetParse.success ? presetParse.data : "balanced";

    // Stage 1: Deterministic Parsing & Structural Audit
    const parseStart = performance.now();
    let parsedResume: ParsedResumeResult;
    let fileName = "pasted-resume.txt";

    if (file instanceof File && file.size > 0) {
      fileName = file.name || "resume";
      const arrayBuffer = await file.arrayBuffer();
      const buffer = Buffer.from(arrayBuffer);
      try {
        parsedResume = await parseResumeFile(buffer, file.type, fileName);
      } catch (parseErr) {
        const msg =
          parseErr instanceof Error
            ? parseErr.message
            : "Failed to parse uploaded file.";
        const status = /empty|limit|unsupported/i.test(msg) ? 400 : 422;
        return NextResponse.json({ error: msg }, { status });
      }
    } else if (
      typeof pastedResume === "string" &&
      pastedResume.trim().length > 0
    ) {
      const normalized = normalizeExtractedText(pastedResume);
      parsedResume = {
        text: normalized,
        links: extractUrlsFromText(normalized),
        sourceType: "text",
      };
    } else {
      return NextResponse.json(
        {
          error:
            "Please upload a PDF/DOCX/TXT resume or paste your resume text.",
        },
        { status: 400 }
      );
    }

    if (parsedResume.text.length < 30) {
      return NextResponse.json(
        {
          error:
            "Could not extract readable text from the resume. If this is a scanned PDF image, export a text-selectable PDF or DOCX.",
        },
        { status: 422 }
      );
    }

    const formatAudit = auditAtsFormat(parsedResume.text, {
      links: parsedResume.links,
      pdfForensics: parsedResume.pdfForensics,
    });
    const parseMs = Math.round(performance.now() - parseStart);

    // Verify Local Ollama Readiness
    const health = await checkOllamaHealth(
      typeof requestedModel === "string" && requestedModel.trim()
        ? requestedModel.trim()
        : undefined
    );

    if (!health.ok) {
      return NextResponse.json(
        {
          error: `Local Ollama server is unreachable at ${health.host}. Start it with "ollama serve".`,
        },
        { status: 503 }
      );
    }

    if (!health.resolvedChatModel) {
      return NextResponse.json(
        {
          error: `No local chat LLM found in Ollama. Run "ollama pull ${health.preferredChatModel}" (or "ollama pull phi4-mini").`,
        },
        { status: 503 }
      );
    }

    if (!health.embedReady) {
      return NextResponse.json(
        {
          error: `Embedding model "${health.embedModel}" is not installed. Run "ollama pull ${health.embedModel}".`,
        },
        { status: 503 }
      );
    }

    const chatModel = health.resolvedChatModel;
    const embedModel = health.embedModel;

    // Stage 2 & 3: Sequential LLM extraction + batched embeddings (prevents CPU slot thrashing)
    const extractStart = performance.now();
    const jdArtifacts = await getOrComputeJdArtifacts(
      jdText,
      chatModel,
      embedModel
    );
    const resumeData = await extractStructuredData(
      parsedResume.text,
      "resume",
      chatModel
    );

    const resumeSkillList = Array.from(
      new Set(
        [...resumeData.hard_skills, ...resumeData.domain_keywords]
          .map((s) => s.trim().slice(0, 120))
          .filter(Boolean)
      )
    ).slice(0, 45);
    const resumeVectors = await getEmbeddingsBatch(
      [parsedResume.text.slice(0, 5500), ...resumeSkillList],
      embedModel
    );
    const resumeDocVector = resumeVectors[0] ?? [];
    const resumeSkillVectors = new Map<string, number[]>();
    resumeSkillList.forEach((skill, idx) => {
      const vec = resumeVectors[idx + 1];
      if (vec) resumeSkillVectors.set(skill, vec);
    });
    const extractEmbedMs = Math.round(performance.now() - extractStart);

    // Stage 4a: Deterministic Auditable Scoring
    const scoreStart = performance.now();
    const score = calculateAtsScore({
      resume: resumeData,
      jd: jdArtifacts.extracted,
      resumeText: parsedResume.text,
      jdText,
      resumeVec: resumeDocVector,
      jdVec: jdArtifacts.embedding,
      formatAudit,
      resumeSkillVectors,
      jdSkillVectors: jdArtifacts.skillVectors,
      preset,
    });
    const scoreMs = Math.round(performance.now() - scoreStart);

    // Stage 4b: Lightweight Grounded Rewrite Coaching
    const feedbackStart = performance.now();
    let feedback: RewriteFeedback = {
      overall_verdict: `Scored ${score.totalScore}/100 (${score.grade}) using local deterministic and semantic analysis.`,
      strengths: score.explainability.matchedSkills
        .slice(0, 4)
        .map((s) => `Direct alignment on ${s}`),
      priority_gaps: score.explainability.missingSkills
        .slice(0, 4)
        .map((s) => `Add concrete evidence for ${s}`),
      rewrite_suggestions: [],
    };

    if (includeRewrites) {
      try {
        feedback = await generateRewriteFeedback({
          resumeData,
          jdData: jdArtifacts.extracted,
          score,
          model: chatModel,
        });
      } catch (rewriteErr) {
        console.warn("Rewrite coaching pass failed, using deterministic summary:", rewriteErr);
      }
    }
    const feedbackMs = Math.round(performance.now() - feedbackStart);
    const totalMs = Math.round(performance.now() - totalStart);

    return NextResponse.json({
      analysisId: randomUUID(),
      timestamp: new Date().toISOString(),
      fileName,
      sourceType: parsedResume.sourceType,
      modelsUsed: {
        chatModel,
        embedModel,
      },
      telemetry: {
        parseMs,
        extractEmbedMs,
        scoreMs,
        feedbackMs,
        totalMs,
        jdCacheHit: jdArtifacts.cacheHit,
      },
      pdfForensics: parsedResume.pdfForensics ?? null,
      formatAudit,
      resumeData,
      jdData: jdArtifacts.extracted,
      score,
      feedback,
    });
  } catch (err) {
    console.error("Analysis failed:", err);
    const message =
      err instanceof Error ? err.message : "Unexpected analysis error.";
    return NextResponse.json({ error: message }, { status: 500 });
  }
}

