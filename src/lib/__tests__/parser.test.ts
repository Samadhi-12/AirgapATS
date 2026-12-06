import { describe, expect, it } from "vitest";
import {
  auditAtsFormat,
  extractBulletPoints,
  extractEducationLines,
  normalizeExtractedText,
  parseResumeFile,
} from "../parser";
import {
  assembleJobDescription,
  splitRawJobDescription,
} from "../sampleData";

describe("normalizeExtractedText", () => {
  it("normalizes ligatures, CRLF, and redundant whitespace", () => {
    const raw = "Pro\uFB01le\r\n\r\n\r\nWork\uFB02ow   engineered   pipelines";
    expect(normalizeExtractedText(raw)).toBe(
      "Profile\n\nWorkflow engineered pipelines"
    );
  });
});

describe("parseResumeFile", () => {
  it("parses plain text and markdown resumes and extracts URLs", async () => {
    const content =
      "Jane Doe\nhttps://github.com/janedoe\nExperience\nBuilt ML pipelines.";
    const res = await parseResumeFile(
      Buffer.from(content, "utf-8"),
      "text/plain",
      "resume.txt"
    );
    expect(res.sourceType).toBe("text");
    expect(res.text).toContain("Jane Doe");
    expect(res.links).toContain("https://github.com/janedoe");
  });

  it("rejects empty files and unsupported extensions", async () => {
    await expect(
      parseResumeFile(Buffer.alloc(0), "text/plain", "empty.txt")
    ).rejects.toThrow("empty");
    await expect(
      parseResumeFile(Buffer.from("abc"), "image/png", "scan.png")
    ).rejects.toThrow("Unsupported");
  });
});

describe("auditAtsFormat", () => {
  it("awards 100/100 for a well-structured quantified resume", () => {
    const filler = Array.from({ length: 240 }, () => "engineering").join(" ");
    const strongResume = `
      Alex Rivera
      alex.rivera@example.com | (415) 555-0192 | https://github.com/arivera

      Summary
      Senior Data Scientist specializing in NLP and distributed ML pipelines.

      Experience
      - Architected, trained, and deployed PyTorch ranking models that increased conversion by 24% and generated $1.4M ARR.
      - Automated ETL workflows and reduced query latency by 45% across 10k+ daily jobs.
      - Led, mentored, and scaled a 5-person ML platform squad achieving 3x faster experimentation.

      Skills
      Python, PyTorch, SQL, Spark, Docker, Kubernetes, FastAPI, TypeScript

      Education
      M.S. Computer Science, University of Washington
      ${filler}
    `;

    const audit = auditAtsFormat(strongResume);
    expect(audit.score).toBe(100);
    expect(audit.issues).toHaveLength(0);
    expect(audit.metricCount).toBeGreaterThanOrEqual(3);
    expect(audit.actionVerbCount).toBeGreaterThanOrEqual(5);
  });

  it("penalizes scanned or sparse resumes without contact info or metrics", () => {
    const sparse = "John Doe\nDeveloper working on websites.";
    const audit = auditAtsFormat(sparse, {
      pdfForensics: {
        totalPages: 1,
        imageCount: 1,
        maxImageCoverage: 0.95,
        invisibleTextRatio: 0,
        isLikelyScanned: true,
        multiColumnRisk: false,
      },
    });
    expect(audit.score).toBeLessThan(20);
    expect(audit.issues.length).toBeGreaterThan(3);
  });
});

describe("extractBulletPoints", () => {
  it("extracts wrapped multi-line bullet points while ignoring short headers", () => {
    const text = `
      Experience
      - Short
      - Built distributed PyTorch inference service reducing p95 latency by 38%
      across 120 daily production microservices.
      • Automated Airflow + dbt feature pipelines across 12M daily events.
      1. Mentored 4 junior data scientists on experiment design and causal inference.
      CERTIFICATIONS
      MongoDB Python Developer Path
    `;
    const bullets = extractBulletPoints(text);
    expect(bullets).toHaveLength(3);
    expect(bullets[0]).toContain("across 120 daily production microservices.");
    expect(bullets[2]).toContain("Mentored 4 junior");
  });

  it("extracts degree and certification lines deterministically", () => {
    const text = `
      EDUCATION
      Bachelor of Information and Communication Technology (BICT) Honours
      MongoDB Python Developer Path – MongoDB 2026
    `;
    const edu = extractEducationLines(text);
    expect(edu).toHaveLength(1);
    expect(edu[0]).toContain("BICT");
  });
});

function buildMinimalPdf(text: string): Buffer {
  const escaped = text
    .replace(/\\/g, "\\\\")
    .replace(/\(/g, "\\(")
    .replace(/\)/g, "\\)");
  const stream = `BT /F1 12 Tf 72 720 Td (${escaped}) Tj ET`;
  const objs = [
    "1 0 obj << /Type /Catalog /Pages 2 0 R >> endobj\n",
    "2 0 obj << /Type /Pages /Kids [3 0 R] /Count 1 >> endobj\n",
    "3 0 obj << /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R /Resources << /Font << /F1 5 0 R >> >> >> endobj\n",
    `4 0 obj << /Length ${Buffer.byteLength(stream)} >> stream\n${stream}\nendstream endobj\n`,
    "5 0 obj << /Type /Font /Subtype /Type1 /BaseFont /Helvetica >> endobj\n",
  ];
  let pdf = "%PDF-1.4\n";
  const offsets: number[] = [0];
  for (const obj of objs) {
    offsets.push(Buffer.byteLength(pdf));
    pdf += obj;
  }
  const xrefOffset = Buffer.byteLength(pdf);
  pdf += `xref\n0 ${objs.length + 1}\n0000000000 65535 f \n`;
  for (let i = 1; i < offsets.length; i++) {
    pdf += `${String(offsets[i]).padStart(10, "0")} 00000 n \n`;
  }
  pdf += `trailer << /Size ${objs.length + 1} /Root 1 0 R >>\nstartxref\n${xrefOffset}\n%%EOF\n`;
  return Buffer.from(pdf, "ascii");
}

describe("PDF parsing and forensics", () => {
  it("extracts text and page forensics from a real binary PDF", async () => {
    const pdfBuffer = buildMinimalPdf(
      "Alex Rivera alex@example.com Experience Skills Education Built ML pipelines improving accuracy by 25%"
    );
    const parsed = await parseResumeFile(
      pdfBuffer,
      "application/pdf",
      "resume.pdf"
    );
    expect(parsed.sourceType).toBe("pdf");
    expect(parsed.text).toContain("Alex Rivera");
    expect(parsed.pdfForensics?.totalPages).toBe(1);
    expect(parsed.pdfForensics?.imageCount).toBe(0);
    expect(parsed.pdfForensics?.multiColumnRisk).toBe(false);
  });
});

describe("structured job description helpers", () => {
  it("splits and re-assembles raw job descriptions into Role, Description, Responsibilities, and Requirements", () => {
    const raw = `Senior Software Engineer
Build scalable developer tooling.

Responsibilities
- Design TypeScript APIs
- Mentor engineers

Requirements & Qualifications
- 4+ years TypeScript & Node.js
- PostgreSQL & Docker`;

    const split = splitRawJobDescription(raw);
    expect(split.jobRole).toBe("Senior Software Engineer");
    expect(split.jobOverview).toContain("Build scalable");
    expect(split.jobResponsibilities).toContain("Design TypeScript APIs");
    expect(split.jobRequirements).toContain("4+ years TypeScript");

    const assembled = assembleJobDescription(split);
    expect(assembled).toContain("Job Role: Senior Software Engineer");
    expect(assembled).toContain("Requirements & Qualifications:");
  });
});

