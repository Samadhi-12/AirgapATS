import { describe, expect, it } from "vitest";
import {
  auditAtsFormat,
  extractBulletPoints,
  normalizeExtractedText,
  parseResumeFile,
} from "../parser";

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
  it("extracts verbatim bullet points while ignoring short headers", () => {
    const text = `
      Experience
      - Short
      - Built distributed PyTorch inference service reducing p95 latency by 38%.
      • Automated Airflow + dbt feature pipelines across 12M daily events.
      1. Mentored 4 junior data scientists on experiment design and causal inference.
    `;
    const bullets = extractBulletPoints(text);
    expect(bullets).toHaveLength(3);
    expect(bullets[0]).toContain("PyTorch");
    expect(bullets[2]).toContain("Mentored 4 junior");
  });
});

