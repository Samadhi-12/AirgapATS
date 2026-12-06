import { describe, expect, it } from "vitest";
import { auditAtsFormat } from "../parser";
import {
  calculateAtsScore,
  canonicalizeSkill,
  cosineSimilarity,
} from "../scorer";
import type { ExtractedData } from "../schemas";

describe("canonicalizeSkill", () => {
  it("normalizes common framework and infrastructure aliases", () => {
    expect(canonicalizeSkill("React.js")).toBe("react");
    expect(canonicalizeSkill("Node.js")).toBe("nodejs");
    expect(canonicalizeSkill("Postgres")).toBe("postgresql");
    expect(canonicalizeSkill("k8s")).toBe("kubernetes");
    expect(canonicalizeSkill("Scikit-learn")).toBe("scikit-learn");
  });
});

describe("cosineSimilarity", () => {
  it("computes exact cosine similarity for aligned, orthogonal, and zero vectors", () => {
    expect(cosineSimilarity([1, 0, 0], [1, 0, 0])).toBeCloseTo(1, 5);
    expect(cosineSimilarity([1, 0], [0, 1])).toBeCloseTo(0, 5);
    expect(cosineSimilarity([0, 0], [1, 1])).toBe(0);
  });
});

describe("calculateAtsScore", () => {
  const baseJd: ExtractedData = {
    hard_skills: ["Python", "PyTorch", "PostgreSQL", "Kubernetes"],
    soft_skills: ["Communication"],
    years_of_experience: 4,
    job_titles: ["Senior ML Engineer"],
    education: ["B.S. Computer Science"],
    domain_keywords: ["MLOps", "A/B Testing"],
    seniority_level: "senior",
    bullet_points: ["Deploy scalable ML inference services."],
  };

  const strongResumeText = `
    Samira Patel | samira@example.com | (555) 123-4567 | https://github.com/spatel
    Summary
    Senior ML Engineer building MLOps and A/B Testing pipelines.
    Experience
    - Built PyTorch and Python pipelines increasing CTR by 22% and saving $400k.
    - Automated Kubernetes deployments reducing latency by 40% across 3x traffic.
    - Led, mentored, and scaled distributed Postgres databases.
    Skills
    Python, PyTorch, Postgres, Kubernetes, Docker, MLOps
    Education
    M.S. Data Science
    ${Array.from({ length: 240 }, () => "engineering").join(" ")}
  `;

  it("rewards exact + canonical skill matches, strong semantics, experience fit, and format", () => {
    const resume: ExtractedData = {
      hard_skills: ["Python", "Torch", "Postgres", "k8s"],
      soft_skills: ["Mentoring"],
      years_of_experience: 5,
      job_titles: ["Senior ML Engineer"],
      education: ["M.S. Data Science"],
      domain_keywords: ["MLOps", "A/B Testing"],
      seniority_level: "senior",
      bullet_points: ["Built PyTorch pipelines increasing CTR by 22%."],
    };

    const formatAudit = auditAtsFormat(strongResumeText);
    const result = calculateAtsScore({
      resume,
      jd: baseJd,
      resumeText: strongResumeText,
      jdText: "Looking for Senior ML Engineer with Python, PyTorch, PostgreSQL, Kubernetes, MLOps, A/B Testing.",
      resumeVec: [0.9, 0.4, 0.2],
      jdVec: [0.88, 0.42, 0.22],
      formatAudit,
    });

    expect(result.totalScore).toBeGreaterThanOrEqual(95);
    expect(result.grade).toBe("Strong Match");
    expect(result.explainability.missingSkills).toHaveLength(0);
    expect(result.explainability.matchedSkills).toHaveLength(4);
  });

  it("credits conceptual vector matches at 0.65 weight while reporting exact gaps", () => {
    const resume: ExtractedData = {
      hard_skills: ["Python", "Container Orchestration"],
      soft_skills: [],
      years_of_experience: 2,
      job_titles: ["Data Analyst"],
      education: ["B.S. Statistics"],
      domain_keywords: [],
      seniority_level: "mid",
      bullet_points: [],
    };

    const jdSkillVectors = new Map<string, number[]>([
      ["Kubernetes", [1, 0, 0]],
      ["PyTorch", [0, 1, 0]],
      ["PostgreSQL", [0, 0, 1]],
    ]);
    const resumeSkillVectors = new Map<string, number[]>([
      ["Container Orchestration", [0.96, 0.28, 0]], // cosine ~ 0.96 with Kubernetes
      ["Python", [0.1, 0.1, 0.1]],
    ]);

    const formatAudit = auditAtsFormat(strongResumeText);
    const result = calculateAtsScore({
      resume,
      jd: baseJd,
      resumeText: "Python Container Orchestration",
      jdText: "Python PyTorch PostgreSQL Kubernetes",
      resumeVec: [0.5, 0.5, 0],
      jdVec: [0.9, 0.2, 0.1],
      formatAudit,
      resumeSkillVectors,
      jdSkillVectors,
      preset: "data_science",
    });

    expect(result.explainability.matchedSkills).toEqual(["Python"]);
    expect(result.explainability.conceptualMatches).toHaveLength(1);
    expect(result.explainability.conceptualMatches[0]?.jdSkill).toBe("Kubernetes");
    expect(result.explainability.missingSkills).toEqual([
      "PyTorch",
      "PostgreSQL",
    ]);
    // 1 exact + 0.65 conceptual = 1.65 / 4 = 41.25 -> 41
    expect(result.breakdown.skillScore).toBe(41);
    expect(result.explainability.experienceGapYears).toBe(2);
  });
});

