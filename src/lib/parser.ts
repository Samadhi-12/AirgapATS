import {
  extractLinks,
  extractText,
  extractTextItems,
  getDocumentProxy,
  inspectPages,
} from "unpdf";
import mammoth from "mammoth";

export interface PdfForensics {
  totalPages: number;
  imageCount: number;
  maxImageCoverage: number;
  invisibleTextRatio: number;
  isLikelyScanned: boolean;
  multiColumnRisk: boolean;
}

export interface ParsedResumeResult {
  text: string;
  links: string[];
  sourceType: "pdf" | "docx" | "text";
  pdfForensics?: PdfForensics;
}

export interface FormatCheckItem {
  id: string;
  label: string;
  passed: boolean;
  pointsEarned: number;
  maxPoints: number;
  detail: string;
}

export interface FormatAudit {
  score: number; // 0-100
  checks: FormatCheckItem[];
  issues: string[];
  passedChecks: string[];
  advisories: string[];
  wordCount: number;
  metricCount: number;
  actionVerbCount: number;
  detectedSections: string[];
  detectedLinks: string[];
}

const MAX_FILE_BYTES = 10 * 1024 * 1024; // 10 MB

const ACTION_VERBS = [
  "accelerated",
  "architected",
  "automated",
  "built",
  "configured",
  "created",
  "decreased",
  "delivered",
  "deployed",
  "designed",
  "developed",
  "engineered",
  "established",
  "evaluated",
  "executed",
  "expanded",
  "forecasted",
  "implemented",
  "improved",
  "increased",
  "launched",
  "led",
  "mentored",
  "migrated",
  "modeled",
  "optimized",
  "orchestrated",
  "pipelined",
  "predicted",
  "reduced",
  "refactored",
  "scaled",
  "shipped",
  "streamlined",
  "trained",
  "transformed",
  "validated",
];

/**
 * Normalizes extracted resume or JD text while preserving line structure for section detection.
 */
export function normalizeExtractedText(raw: string): string {
  return raw
    .replace(/\u0000/g, "")
    .replace(/\uFB01/g, "fi")
    .replace(/\uFB02/g, "fl")
    .replace(/\r\n?/g, "\n")
    .replace(/[ \t]+/g, " ")
    .replace(/\n{3,}/g, "\n\n")
    .trim();
}

function detectMultiColumnLayout(
  items: Array<{ str: string; x: number; y: number; width: number }>
): boolean {
  if (items.length < 30) return false;
  const nonEmpty = items.filter((item) => item.str.trim().length > 2);
  if (nonEmpty.length < 25) return false;

  const xs = nonEmpty.map((item) => item.x);
  const minX = Math.min(...xs);
  const maxX = Math.max(...xs);
  const span = maxX - minX;
  if (span < 180) return false;

  const midpoint = minX + span * 0.48;
  // Group items into approximate horizontal lines (within 4pt Y tolerance)
  const lines = new Map<number, { left: number; right: number }>();
  for (const item of nonEmpty) {
    const bucket = Math.round(item.y / 4);
    const entry = lines.get(bucket) ?? { left: 0, right: 0 };
    if (item.x < midpoint) {
      entry.left += 1;
    } else {
      entry.right += 1;
    }
    lines.set(bucket, entry);
  }

  let dualColumnLines = 0;
  for (const entry of lines.values()) {
    if (entry.left >= 1 && entry.right >= 1) {
      dualColumnLines += 1;
    }
  }

  return lines.size >= 10 && dualColumnLines / lines.size >= 0.38;
}

/**
 * Extracts text, hyperlinks, and structural forensics from PDF, DOCX, or plain text/Markdown.
 */
export async function parseResumeFile(
  buffer: Buffer,
  mimeType: string,
  fileName = ""
): Promise<ParsedResumeResult> {
  if (buffer.byteLength === 0) {
    throw new Error("Uploaded file is empty.");
  }
  if (buffer.byteLength > MAX_FILE_BYTES) {
    throw new Error("File exceeds the 10 MB limit.");
  }

  const lowerName = fileName.toLowerCase();
  const isPdf =
    mimeType === "application/pdf" ||
    lowerName.endsWith(".pdf") ||
    buffer.subarray(0, 5).toString("ascii") === "%PDF-";

  if (isPdf) {
    const pdf = await getDocumentProxy(new Uint8Array(buffer));
    try {
      const [textResult, inspectionResult, linksResult, itemsResult] =
        await Promise.all([
          extractText(pdf, { mergePages: true }),
          inspectPages(pdf),
          extractLinks(pdf),
          extractTextItems(pdf),
        ]);

      const totalPages = inspectionResult.totalPages;
      const totalTextLength = inspectionResult.pages.reduce(
        (sum, page) => sum + page.textLength,
        0
      );
      const totalInvisible = inspectionResult.pages.reduce(
        (sum, page) => sum + page.invisibleTextLength,
        0
      );
      const imageCount = inspectionResult.pages.reduce(
        (sum, page) => sum + page.imageCount,
        0
      );
      const maxImageCoverage = inspectionResult.pages.reduce(
        (max, page) => Math.max(max, page.imageCoverage),
        0
      );
      const invisibleTextRatio =
        totalTextLength > 0 ? totalInvisible / totalTextLength : 0;

      const isLikelyScanned =
        (imageCount > 0 &&
          (totalTextLength < 120 ||
            (maxImageCoverage > 0.7 && totalTextLength < 400))) ||
        totalTextLength < 40;

      const firstPageItems = itemsResult.items[0] ?? [];
      const multiColumnRisk = detectMultiColumnLayout(firstPageItems);

      const flattenedLinks = Array.from(
        new Set(linksResult.links.flat().filter(Boolean))
      );

      return {
        text: normalizeExtractedText(
          Array.isArray(textResult.text)
            ? textResult.text.join("\n")
            : textResult.text
        ),
        links: flattenedLinks,
        sourceType: "pdf",
        pdfForensics: {
          totalPages,
          imageCount,
          maxImageCoverage: Number(maxImageCoverage.toFixed(2)),
          invisibleTextRatio: Number(invisibleTextRatio.toFixed(2)),
          isLikelyScanned,
          multiColumnRisk,
        },
      };
    } finally {
      await pdf.cleanup();
    }
  }

  const isDocx =
    mimeType.includes("wordprocessingml") || lowerName.endsWith(".docx");
  if (isDocx) {
    const { value } = await mammoth.extractRawText({ buffer });
    const normalized = normalizeExtractedText(value);
    return {
      text: normalized,
      links: extractUrlsFromText(normalized),
      sourceType: "docx",
    };
  }

  const isPlainText =
    mimeType.startsWith("text/") ||
    lowerName.endsWith(".txt") ||
    lowerName.endsWith(".md");
  if (isPlainText) {
    const normalized = normalizeExtractedText(buffer.toString("utf-8"));
    return {
      text: normalized,
      links: extractUrlsFromText(normalized),
      sourceType: "text",
    };
  }

  throw new Error(
    "Unsupported file format. Please upload a PDF, DOCX, TXT, or MD file."
  );
}

export function extractUrlsFromText(text: string): string[] {
  const matches = text.match(/https?:\/\/[^\s)>,]+/gi) ?? [];
  return Array.from(new Set(matches));
}

/**
 * Deterministically extracts bullet points verbatim (including wrapped continuation lines) in <1ms.
 */
export function extractBulletPoints(text: string, maxBullets = 15): string[] {
  const lines = text.split("\n");
  const bullets: string[] = [];
  let currentBullet = "";

  const flushBullet = () => {
    const cleaned = currentBullet.replace(/\s+/g, " ").trim();
    if (cleaned.length >= 25 && cleaned.length <= 360) {
      bullets.push(cleaned);
    }
    currentBullet = "";
  };

  for (const rawLine of lines) {
    const trimmed = rawLine.trim();
    if (!trimmed) {
      if (currentBullet) flushBullet();
      continue;
    }

    const bulletMatch = trimmed.match(/^(?:[-•*▪‣–—]|\d+[.)])\s+(.+)$/);
    if (bulletMatch?.[1]) {
      if (currentBullet) flushBullet();
      currentBullet = bulletMatch[1].trim();
      if (bullets.length >= maxBullets) break;
      continue;
    }

    // Stop continuation if line looks like a section header or metadata line
    const isLikelyHeader =
      /^[A-Z][A-Z\s&/]{3,}$/.test(trimmed) ||
      /^(?:tech stack|repositories|live|credly|education|skills|projects|certifications|references)\b/i.test(
        trimmed
      );
    if (isLikelyHeader) {
      if (currentBullet) flushBullet();
      continue;
    }

    if (currentBullet && currentBullet.length < 300) {
      currentBullet += ` ${trimmed}`;
    }
  }

  if (currentBullet && bullets.length < maxBullets) {
    flushBullet();
  }

  return bullets.slice(0, maxBullets);
}

/**
 * Deterministically extracts degree/certification lines so the local LLM spends zero tokens on them.
 */
export function extractEducationLines(text: string, maxItems = 6): string[] {
  const lines = text.split("\n").map((l) => l.trim()).filter(Boolean);
  const degreePattern =
    /\b(b\.?s\.?|b\.?a\.?|b\.?tech|b\.?eng|bict|m\.?s\.?|m\.?a\.?|m\.?tech|mba|ph\.?d\.?|bachelor|master|doctorate|diploma|certification|certified|advanced level)\b/i;
  const results: string[] = [];
  for (const line of lines) {
    if (line.length <= 160 && degreePattern.test(line)) {
      results.push(line);
      if (results.length >= maxItems) break;
    }
  }
  return results;
}

/**
 * Runs deterministic, fully auditable ATS format and content-structure checks (100 points total).
 */
export function auditAtsFormat(
  text: string,
  options?: { links?: string[]; pdfForensics?: PdfForensics }
): FormatAudit {
  const checks: FormatCheckItem[] = [];
  const issues: string[] = [];
  const passedChecks: string[] = [];
  const advisories: string[] = [];

  const words = text.trim().split(/\s+/).filter(Boolean);
  const wordCount = words.length;
  const embeddedLinks = options?.links ?? [];
  const textLinks = extractUrlsFromText(text);
  const allLinks = Array.from(new Set([...embeddedLinks, ...textLinks]));

  // 1. Selectable text & anti-scan check (25 pts)
  const isScanned = options?.pdfForensics?.isLikelyScanned ?? false;
  if (wordCount < 100 || isScanned) {
    const earned = wordCount >= 100 && isScanned ? 10 : 0;
    checks.push({
      id: "selectable_text",
      label: "Machine-Readable Text",
      passed: false,
      pointsEarned: earned,
      maxPoints: 25,
      detail: isScanned
        ? "PDF relies heavily on images or has very little selectable text (likely scanned)."
        : `Only ${wordCount} words extracted; ATS requires selectable text (100+ words).`,
    });
    issues.push(
      isScanned
        ? "PDF appears scanned or image-heavy; selectable text is too sparse for reliable ATS parsing."
        : `Very little selectable text found (${wordCount} words).`
    );
  } else {
    checks.push({
      id: "selectable_text",
      label: "Machine-Readable Text",
      passed: true,
      pointsEarned: 25,
      maxPoints: 25,
      detail: `Extracted ${wordCount} clean, machine-readable words.`,
    });
    passedChecks.push("Selectable, machine-readable text detected.");
  }

  // 2. Optimal word count range (10 pts)
  if (wordCount >= 250 && wordCount <= 1250) {
    checks.push({
      id: "word_count",
      label: "Optimal Resume Length",
      passed: true,
      pointsEarned: 10,
      maxPoints: 10,
      detail: `${wordCount} words sits inside the optimal 250–1,250 word ATS window.`,
    });
    passedChecks.push(`Optimal word count (${wordCount} words).`);
  } else {
    const partial = wordCount >= 150 && wordCount <= 1600 ? 5 : 0;
    const reason =
      wordCount < 250
        ? `Resume is brief (${wordCount} words); aim for 300–900 words with concrete details.`
        : `Resume is lengthy (${wordCount} words); consider tightening to <= 1,250 words.`;
    checks.push({
      id: "word_count",
      label: "Optimal Resume Length",
      passed: false,
      pointsEarned: partial,
      maxPoints: 10,
      detail: reason,
    });
    issues.push(reason);
  }

  // 3. Contact email (10 pts)
  const emailRegex = /[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-z]{2,}/i;
  const hasEmail =
    emailRegex.test(text) ||
    allLinks.some((link) => link.toLowerCase().startsWith("mailto:"));
  checks.push({
    id: "contact_email",
    label: "Contact Email",
    passed: hasEmail,
    pointsEarned: hasEmail ? 10 : 0,
    maxPoints: 10,
    detail: hasEmail
      ? "Valid contact email found in text or embedded PDF link."
      : "No email address detected.",
  });
  if (hasEmail) {
    passedChecks.push("Valid contact email found.");
  } else {
    issues.push("No email address detected.");
  }

  // 4. Phone number (5 pts)
  const hasPhone =
    /(?:\+?\d{1,3}[\s.-]?)?(?:\(?\d{3}\)?[\s.-]?\d{3}[\s.-]?\d{4}|\d{3}[\s.-]\d{4,})/.test(
      text
    );
  checks.push({
    id: "contact_phone",
    label: "Phone Number",
    passed: hasPhone,
    pointsEarned: hasPhone ? 5 : 0,
    maxPoints: 5,
    detail: hasPhone ? "Phone number detected." : "No phone number detected.",
  });
  if (hasPhone) {
    passedChecks.push("Phone number detected.");
  } else {
    issues.push("No phone number detected.");
  }

  // 5. Professional profile links (5 pts)
  const hasProfileLink =
    allLinks.some((link) =>
      /(linkedin\.com|github\.com|gitlab\.com|kaggle\.com|huggingface\.co|scholar\.google)/i.test(
        link
      )
    ) ||
    /(?:linkedin\.com\/in\/|github\.com\/[a-z0-9_-]+)/i.test(text);
  checks.push({
    id: "profile_links",
    label: "Portfolio / GitHub / LinkedIn",
    passed: hasProfileLink,
    pointsEarned: hasProfileLink ? 5 : 0,
    maxPoints: 5,
    detail: hasProfileLink
      ? "Professional profile link (LinkedIn/GitHub/Portfolio) detected."
      : "No LinkedIn, GitHub, or portfolio URL detected.",
  });
  if (hasProfileLink) {
    passedChecks.push("Professional profile link (LinkedIn/GitHub) detected.");
  } else {
    issues.push("No LinkedIn, GitHub, or portfolio link detected.");
  }

  // 6. Standard ATS section headers (20 pts: 5 pts x 4 sections)
  const sectionGroups: Array<{ name: string; pattern: RegExp }> = [
    {
      name: "Experience",
      pattern: /\b(experience|work history|employment|professional background)\b/i,
    },
    {
      name: "Education",
      pattern: /\b(education|academic|qualifications|university|degree)\b/i,
    },
    {
      name: "Skills",
      pattern: /\b(skills|technical skills|core competencies|tech stack|technologies)\b/i,
    },
    {
      name: "Summary or Projects",
      pattern: /\b(summary|profile|objective|projects|publications)\b/i,
    },
  ];

  const detectedSections: string[] = [];
  const missingSections: string[] = [];
  for (const section of sectionGroups) {
    if (section.pattern.test(text)) {
      detectedSections.push(section.name);
      passedChecks.push(`Standard "${section.name}" section header found.`);
    } else {
      missingSections.push(section.name);
      issues.push(`Missing standard "${section.name}" heading.`);
    }
  }
  const sectionScore = detectedSections.length * 5;
  checks.push({
    id: "standard_sections",
    label: "Standard ATS Headings",
    passed: missingSections.length === 0,
    pointsEarned: sectionScore,
    maxPoints: 20,
    detail:
      missingSections.length === 0
        ? "All 4 standard ATS sections detected."
        : `Found ${detectedSections.length}/4 standard sections (missing: ${missingSections.join(", ")}).`,
  });

  // 7. Quantified impact metrics (15 pts)
  const metricMatches =
    text.match(
      /(?:\$\s?\d+(?:[.,]\d+)?[kKmMbB]?|\b\d+(?:\.\d+)?%|\b\d+(?:\.\d+)?x\b|\b\d{1,3}(?:,\d{3})+\+?|\b\d+[kKmMbB]\+)/g
    ) ?? [];
  const metricCount = metricMatches.length;
  const metricScore = metricCount >= 3 ? 15 : metricCount >= 1 ? 8 : 0;
  checks.push({
    id: "quantified_metrics",
    label: "Quantified Impact Metrics",
    passed: metricCount >= 3,
    pointsEarned: metricScore,
    maxPoints: 15,
    detail:
      metricCount >= 3
        ? `Found ${metricCount} quantified impact metrics (%, $, x, scale).`
        : metricCount > 0
          ? `Found only ${metricCount} quantified metric(s); aim for 3+ measurable outcomes.`
          : 'No quantified metrics found (e.g., "reduced latency by 35%", "$1.2M ARR").',
  });
  if (metricCount >= 3) {
    passedChecks.push(`Strong quantification (${metricCount} measurable metrics).`);
  } else {
    issues.push(
      metricCount === 0
        ? 'No quantified metrics found (e.g., "improved accuracy by 18%").'
        : `Low metric density (${metricCount} found; target 3+ quantified outcomes).`
    );
  }

  // 8. Action verb density & bullet structure (10 pts)
  const lowerText = text.toLowerCase();
  const matchedVerbs = ACTION_VERBS.filter((verb) =>
    new RegExp(`\\b${verb}\\b`, "i").test(lowerText)
  );
  const actionVerbCount = matchedVerbs.length;
  const verbScore = actionVerbCount >= 5 ? 10 : actionVerbCount >= 2 ? 5 : 0;
  checks.push({
    id: "action_verbs",
    label: "Action Verb Density",
    passed: actionVerbCount >= 5,
    pointsEarned: verbScore,
    maxPoints: 10,
    detail:
      actionVerbCount >= 5
        ? `Detected ${actionVerbCount} distinct high-impact action verbs.`
        : `Only ${actionVerbCount} distinct action verbs detected; strengthen bullet openings.`,
  });
  if (actionVerbCount >= 5) {
    passedChecks.push(`Strong action verbs (${actionVerbCount} distinct verbs).`);
  } else {
    issues.push(`Low action-verb variety (${actionVerbCount} found; aim for 5+).`);
  }

  // Non-blocking layout advisories from PDF geometry
  if (options?.pdfForensics?.multiColumnRisk) {
    advisories.push(
      "Multi-column PDF layout detected. Legacy enterprise ATS parsers may interleave left and right column text; single-column layouts parse safest."
    );
  }
  if ((options?.pdfForensics?.invisibleTextRatio ?? 0) > 0.2) {
    advisories.push(
      "High invisible/OCR text layer ratio detected in PDF; verify text copy-pastes cleanly in reading order."
    );
  }

  const totalScore = Math.min(
    100,
    Math.max(
      0,
      checks.reduce((sum, item) => sum + item.pointsEarned, 0)
    )
  );

  return {
    score: totalScore,
    checks,
    issues,
    passedChecks,
    advisories,
    wordCount,
    metricCount,
    actionVerbCount,
    detectedSections,
    detectedLinks: allLinks,
  };
}
