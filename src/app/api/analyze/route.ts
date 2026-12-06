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
import { assembleJobDescription } from "@/lib/sampleData";
import { ScoringPresetSchema, type RewriteFeedback } from "@/lib/schemas";
import { calculateAtsScore } from "@/lib/scorer";
import type { AnalyzeResponse, AnalyzeStreamEvent } from "@/lib/types";

export const runtime = "nodejs";
export const dynamic = "force-dynamic";

function buildDeterministicFallbackFeedback(
  score: ReturnType<typeof calculateAtsScore>
): RewriteFeedback {
  return {
    overall_verdict: `Scored ${score.totalScore}/100 (${score.grade}) across hard skills, semantic alignment, experience fit, and ATS formatting.`,
    strengths: score.explainability.matchedSkills
      .slice(0, 4)
      .map((s) => `Direct alignment on ${s}`),
    priority_gaps: score.explainability.missingSkills
      .slice(0, 4)
      .map((s) => `Add concrete evidence for ${s}`),
    rewrite_suggestions: [],
  };
}

export async function POST(request: NextRequest) {
  const totalStart = performance.now();

  let formData: FormData;
  try {
    formData = await request.formData();
  } catch {
    return NextResponse.json(
      { error: "Invalid multipart form payload." },
      { status: 400 }
    );
  }

  const file = formData.get("resumeFile");
  const pastedResume = formData.get("resumeText");
  const rawJd = formData.get("jobDescription");
  const jobRole =
    typeof formData.get("jobRole") === "string"
      ? String(formData.get("jobRole")).trim()
      : "";
  const jobOverview =
    typeof formData.get("jobOverview") === "string"
      ? String(formData.get("jobOverview")).trim()
      : "";
  const jobResponsibilities =
    typeof formData.get("jobResponsibilities") === "string"
      ? String(formData.get("jobResponsibilities")).trim()
      : "";
  const jobRequirements =
    typeof formData.get("jobRequirements") === "string"
      ? String(formData.get("jobRequirements")).trim()
      : "";

  const requestedModel = formData.get("model");
  const rawPreset = formData.get("preset");
  const includeRewrites = formData.get("includeRewrites") !== "false";
  const wantStream = formData.get("stream") === "true";

  const structuredJdText = assembleJobDescription({
    jobRole,
    jobOverview,
    jobResponsibilities,
    jobRequirements,
  });

  const jdText = normalizeExtractedText(
    structuredJdText.length >= 40
      ? structuredJdText
      : typeof rawJd === "string"
        ? rawJd
        : ""
  );

  if (jdText.length < 40) {
    return NextResponse.json(
      {
        error:
          "Please fill in the Job Role and Requirements & Qualifications (at least 40 characters total).",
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
        error: "Please upload a PDF/DOCX/TXT resume or paste your resume text.",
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
  const analysisId = randomUUID();

  const runPipeline = async (
    emit: (event: AnalyzeStreamEvent) => void
  ): Promise<AnalyzeResponse> => {
    emit({
      type: "stage",
      stage: "parse",
      status: "done",
      label: `Parsed ${fileName} & ran 8-check ATS format audit (${formatAudit.score}/100)`,
      elapsedMs: parseMs,
    });

    const extractStart = performance.now();

    emit({
      type: "stage",
      stage: "jd",
      status: "running",
      label: `Extracting Job Description structure via ${chatModel}...`,
    });
    const jdStart = performance.now();
    const jdArtifacts = await getOrComputeJdArtifacts(
      jdText,
      chatModel,
      embedModel
    );
    // Ensure explicit UI Job Role is always preserved in jdData.job_titles
    if (
      jobRole &&
      !jdArtifacts.extracted.job_titles.some(
        (t) => t.toLowerCase() === jobRole.toLowerCase()
      )
    ) {
      jdArtifacts.extracted.job_titles = [
        jobRole,
        ...jdArtifacts.extracted.job_titles,
      ].slice(0, 10);
    }
    emit({
      type: "stage",
      stage: "jd",
      status: "done",
      label: jdArtifacts.cacheHit
        ? "Loaded Job Description artifacts from local cache"
        : `Extracted ${jdArtifacts.extracted.hard_skills.length} JD skills via ${chatModel}`,
      elapsedMs: Math.round(performance.now() - jdStart),
    });

    emit({
      type: "stage",
      stage: "resume",
      status: "running",
      label: `Extracting candidate profile & skills via ${chatModel}...`,
    });
    const resStart = performance.now();
    const resumeData = await extractStructuredData(
      parsedResume.text,
      "resume",
      chatModel
    );
    emit({
      type: "stage",
      stage: "resume",
      status: "done",
      label: `Extracted ${resumeData.hard_skills.length} resume skills (${resumeData.years_of_experience} yrs exp)`,
      elapsedMs: Math.round(performance.now() - resStart),
    });

    emit({
      type: "stage",
      stage: "embed",
      status: "running",
      label: `Computing semantic vectors via ${embedModel}...`,
    });
    const embedStart = performance.now();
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
    emit({
      type: "stage",
      stage: "embed",
      status: "done",
      label: `Computed ${resumeVectors.length} local embedding vectors`,
      elapsedMs: Math.round(performance.now() - embedStart),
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
    emit({
      type: "stage",
      stage: "score",
      status: "done",
      label: `Computed deterministic ATS score: ${score.totalScore}/100 (${score.grade})`,
      elapsedMs: scoreMs,
    });

    let feedback = buildDeterministicFallbackFeedback(score);

    const partialResult: AnalyzeResponse = {
      analysisId,
      timestamp: new Date().toISOString(),
      fileName,
      sourceType: parsedResume.sourceType,
      modelsUsed: { chatModel, embedModel },
      telemetry: {
        parseMs,
        extractEmbedMs,
        scoreMs,
        feedbackMs: 0,
        totalMs: Math.round(performance.now() - totalStart),
        jdCacheHit: jdArtifacts.cacheHit,
      },
      pdfForensics: parsedResume.pdfForensics ?? null,
      formatAudit,
      resumeData,
      jdData: jdArtifacts.extracted,
      score,
      feedback,
    };

    if (includeRewrites) {
      // Emit immediate score dashboard while rewrites generate
      emit({ type: "partial", data: partialResult });
      emit({
        type: "stage",
        stage: "rewrites",
        status: "running",
        label: `Generating grounded bullet rewrites via ${chatModel}...`,
      });
    }

    const feedbackStart = performance.now();
    if (includeRewrites) {
      try {
        feedback = await generateRewriteFeedback({
          resumeData,
          jdData: jdArtifacts.extracted,
          score,
          model: chatModel,
        });
      } catch (rewriteErr) {
        console.warn(
          "Rewrite coaching pass failed, using deterministic summary:",
          rewriteErr
        );
      }
    }
    const feedbackMs = Math.round(performance.now() - feedbackStart);
    const totalMs = Math.round(performance.now() - totalStart);

    if (includeRewrites) {
      emit({
        type: "stage",
        stage: "rewrites",
        status: "done",
        label: `Generated ${feedback.rewrite_suggestions.length} bullet rewrite suggestions`,
        elapsedMs: feedbackMs,
      });
    }

    return {
      ...partialResult,
      telemetry: {
        parseMs,
        extractEmbedMs,
        scoreMs,
        feedbackMs,
        totalMs,
        jdCacheHit: jdArtifacts.cacheHit,
      },
      feedback,
    };
  };

  if (wantStream) {
    const encoder = new TextEncoder();
    const stream = new ReadableStream<Uint8Array>({
      async start(controller) {
        const send = (event: AnalyzeStreamEvent) => {
          controller.enqueue(encoder.encode(`${JSON.stringify(event)}\n`));
        };
        try {
          const finalData = await runPipeline(send);
          send({ type: "complete", data: finalData });
        } catch (err) {
          console.error("Streaming analysis failed:", err);
          send({
            type: "error",
            error:
              err instanceof Error ? err.message : "Unexpected analysis error.",
            status: 500,
          });
        } finally {
          controller.close();
        }
      },
    });

    return new Response(stream, {
      status: 200,
      headers: {
        "Content-Type": "application/x-ndjson; charset=utf-8",
        "Cache-Control": "no-cache, no-transform",
      },
    });
  }

  try {
    const finalData = await runPipeline(() => {});
    return NextResponse.json(finalData);
  } catch (err) {
    console.error("Analysis failed:", err);
    const message =
      err instanceof Error ? err.message : "Unexpected analysis error.";
    return NextResponse.json({ error: message }, { status: 500 });
  }
}
