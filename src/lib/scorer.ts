import type { FormatAudit } from "./parser";
import {
  SCORING_PRESETS,
  type ExtractedData,
  type ScoringPreset,
  type ScoringWeights,
  type SeniorityLevel,
} from "./schemas";

export interface ConceptualSkillMatch {
  jdSkill: string;
  matchedResumeSkill: string;
  similarity: number; // 0-1
}

export interface KeywordFrequencyRow {
  term: string;
  jdCount: number;
  resumeCount: number;
  status: "exact" | "conceptual" | "missing";
}

export interface ScorePillar {
  id: "hardSkills" | "semantic" | "experience" | "format";
  label: string;
  weight: number; // 0-1
  rawScore: number; // 0-100
  weightedPoints: number;
  formula: string;
}

export interface AtsScoreResult {
  totalScore: number; // 0-100
  grade: "Strong Match" | "Competitive" | "Needs Tailoring" | "Low Alignment";
  preset: ScoringPreset;
  weights: ScoringWeights;
  pillars: ScorePillar[];
  breakdown: {
    skillScore: number;
    semanticScore: number;
    experienceScore: number;
    formatScore: number;
    rawCosineSimilarity: number;
  };
  explainability: {
    matchedSkills: string[];
    conceptualMatches: ConceptualSkillMatch[];
    missingSkills: string[];
    matchedDomainKeywords: string[];
    missingDomainKeywords: string[];
    experienceGapYears: number;
    keywordMatrix: KeywordFrequencyRow[];
    formatIssues: string[];
    formatPassed: string[];
    formatAdvisories: string[];
  };
}

const SKILL_ALIASES: Record<string, string> = {
  js: "javascript",
  "javascript es6": "javascript",
  ts: "typescript",
  py: "python",
  "python 3": "python",
  "python3": "python",
  node: "nodejs",
  "node js": "nodejs",
  "nodejs": "nodejs",
  "react js": "react",
  reactjs: "react",
  "next js": "nextjs",
  nextjs: "nextjs",
  "vue js": "vue",
  vuejs: "vue",
  postgres: "postgresql",
  postgresql: "postgresql",
  mongo: "mongodb",
  k8s: "kubernetes",
  "amazon web services": "aws",
  "google cloud": "gcp",
  "google cloud platform": "gcp",
  "microsoft azure": "azure",
  sklearn: "scikit-learn",
  "scikit learn": "scikit-learn",
  tf: "tensorflow",
  torch: "pytorch",
  "tailwind css": "tailwindcss",
  "ci cd": "ci/cd",
  "machine learning": "ml",
  "deep learning": "dl",
  "natural language processing": "nlp",
  "large language models": "llms",
  llm: "llms",
  "power bi": "powerbi",
};

const SENIORITY_RANK: Record<SeniorityLevel, number> = {
  intern: 0,
  junior: 1,
  mid: 2,
  senior: 3,
  staff_plus: 4,
  lead_manager: 4,
  unspecified: 2,
};

/**
 * Normalizes skill strings into canonical keys so variants (e.g., "React.js" vs "React") match reliably.
 */
export function canonicalizeSkill(skill: string): string {
  const cleaned = skill
    .toLowerCase()
    .trim()
    .replace(/\.js\b/g, " js")
    .replace(/[._]/g, " ")
    .replace(/\s+/g, " ")
    .trim();

  return SKILL_ALIASES[cleaned] ?? cleaned;
}

/**
 * Computes cosine similarity between two equal-length embedding vectors.
 */
export function cosineSimilarity(vecA: number[], vecB: number[]): number {
  if (vecA.length === 0 || vecA.length !== vecB.length) {
    return 0;
  }
  let dot = 0;
  let normA = 0;
  let normB = 0;
  for (let i = 0; i < vecA.length; i++) {
    dot += vecA[i] * vecB[i];
    normA += vecA[i] * vecA[i];
    normB += vecB[i] * vecB[i];
  }
  const denom = Math.sqrt(normA) * Math.sqrt(normB);
  if (denom === 0) return 0;
  return dot / denom;
}

function countTermOccurrences(text: string, term: string): number {
  const clean = term.trim();
  if (!clean) return 0;
  const escaped = clean.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
  const pattern = new RegExp(`(?:^|[^a-z0-9])${escaped}(?:$|[^a-z0-9])`, "gi");
  return (text.match(pattern) ?? []).length;
}

function deduplicateSkills(skills: string[]): string[] {
  const seen = new Set<string>();
  const unique: string[] = [];
  for (const skill of skills) {
    const trimmed = skill.trim();
    if (!trimmed) continue;
    const key = canonicalizeSkill(trimmed);
    if (!seen.has(key)) {
      seen.add(key);
      unique.push(trimmed);
    }
  }
  return unique;
}

function computeExperienceFit(resume: ExtractedData, jd: ExtractedData): number {
  let yearsScore = 100;
  if (jd.years_of_experience > 0) {
    if (resume.years_of_experience >= jd.years_of_experience) {
      yearsScore = 100;
    } else {
      yearsScore = Math.round(
        (resume.years_of_experience / jd.years_of_experience) * 100
      );
    }
  }

  let titleAlignmentScore = 70;
  if (jd.job_titles.length > 0 && resume.job_titles.length > 0) {
    const jdTitleTokens = new Set(
      jd.job_titles
        .join(" ")
        .toLowerCase()
        .split(/\W+/)
        .filter((t) => t.length > 2)
    );
    const resumeTitleTokens = new Set(
      resume.job_titles
        .join(" ")
        .toLowerCase()
        .split(/\W+/)
        .filter((t) => t.length > 2)
    );
    let overlap = 0;
    for (const token of jdTitleTokens) {
      if (resumeTitleTokens.has(token)) overlap += 1;
    }
    const tokenRatio =
      jdTitleTokens.size > 0 ? overlap / jdTitleTokens.size : 0.5;
    const seniorityDiff = Math.abs(
      SENIORITY_RANK[resume.seniority_level] - SENIORITY_RANK[jd.seniority_level]
    );
    const seniorityFactor = Math.max(0, 1 - seniorityDiff * 0.25);
    titleAlignmentScore = Math.round(
      Math.min(100, tokenRatio * 70 + seniorityFactor * 30)
    );
  }

  return Math.round(yearsScore * 0.7 + titleAlignmentScore * 0.3);
}

/**
 * Calculates a deterministic, fully explainable 0-100 ATS score across 4 weighted pillars.
 */
export function calculateAtsScore(params: {
  resume: ExtractedData;
  jd: ExtractedData;
  resumeText: string;
  jdText: string;
  resumeVec: number[];
  jdVec: number[];
  formatAudit: FormatAudit;
  resumeSkillVectors?: Map<string, number[]>;
  jdSkillVectors?: Map<string, number[]>;
  preset?: ScoringPreset;
}): AtsScoreResult {
  const {
    resume,
    jd,
    resumeText,
    jdText,
    resumeVec,
    jdVec,
    formatAudit,
    resumeSkillVectors,
    jdSkillVectors,
    preset = "balanced",
  } = params;

  const weights = SCORING_PRESETS[preset];

  // 1. Hard Skills Match (exact canonical + semantic conceptual vector matching)
  const jdSkills = deduplicateSkills(jd.hard_skills);
  const resumeSkills = deduplicateSkills([
    ...resume.hard_skills,
    ...resume.domain_keywords,
  ]);
  const resumeCanonicalMap = new Map<string, string>();
  for (const skill of resumeSkills) {
    resumeCanonicalMap.set(canonicalizeSkill(skill), skill);
  }

  const matchedSkills: string[] = [];
  const conceptualMatches: ConceptualSkillMatch[] = [];
  const missingSkills: string[] = [];

  for (const jdSkill of jdSkills) {
    const canonJd = canonicalizeSkill(jdSkill);
    if (resumeCanonicalMap.has(canonJd)) {
      matchedSkills.push(jdSkill);
      continue;
    }

    // Fallback: direct substring presence in raw resume text for short/unextracted tokens
    if (countTermOccurrences(resumeText, jdSkill) > 0) {
      matchedSkills.push(jdSkill);
      continue;
    }

    // Semantic vector match against candidate skills if embeddings are provided
    let bestMatch: ConceptualSkillMatch | null = null;
    const jdSkillVec = jdSkillVectors?.get(jdSkill);
    if (jdSkillVec && resumeSkillVectors && resumeSkillVectors.size > 0) {
      for (const [resSkill, resVec] of resumeSkillVectors.entries()) {
        const sim = cosineSimilarity(jdSkillVec, resVec);
        if (sim >= 0.72 && (!bestMatch || sim > bestMatch.similarity)) {
          bestMatch = {
            jdSkill,
            matchedResumeSkill: resSkill,
            similarity: Number(sim.toFixed(3)),
          };
        }
      }
    }

    if (bestMatch) {
      conceptualMatches.push(bestMatch);
    } else {
      missingSkills.push(jdSkill);
    }
  }

  const effectiveSkillCredit =
    matchedSkills.length + conceptualMatches.length * 0.65;
  const skillScore =
    jdSkills.length > 0
      ? Math.min(100, Math.round((effectiveSkillCredit / jdSkills.length) * 100))
      : 100;

  // Domain keyword comparison
  const jdDomain = deduplicateSkills(jd.domain_keywords);
  const resumeDomainSet = new Set(
    [...resume.domain_keywords, ...resume.hard_skills].map(canonicalizeSkill)
  );
  const matchedDomainKeywords: string[] = [];
  const missingDomainKeywords: string[] = [];
  for (const kw of jdDomain) {
    if (
      resumeDomainSet.has(canonicalizeSkill(kw)) ||
      countTermOccurrences(resumeText, kw) > 0
    ) {
      matchedDomainKeywords.push(kw);
    } else {
      missingDomainKeywords.push(kw);
    }
  }

  // 2. Semantic Similarity (calibrated from realistic text embedding range [0.30, 0.88])
  const rawCosine = cosineSimilarity(resumeVec, jdVec);
  const semanticScore = Math.min(
    100,
    Math.max(0, Math.round(((rawCosine - 0.3) / 0.58) * 100))
  );

  // 3. Experience & Role Fit
  const experienceScore = computeExperienceFit(resume, jd);
  const experienceGapYears = Math.max(
    0,
    Number((jd.years_of_experience - resume.years_of_experience).toFixed(1))
  );

  // 4. ATS Formatting & Structure
  const formatScore = formatAudit.score;

  // Weighted aggregate
  const pillars: ScorePillar[] = [
    {
      id: "hardSkills",
      label: "Hard Skills & Technical Stack",
      weight: weights.hardSkills,
      rawScore: skillScore,
      weightedPoints: Number((skillScore * weights.hardSkills).toFixed(1)),
      formula: `${matchedSkills.length} exact + ${conceptualMatches.length} conceptual (×0.65) of ${jdSkills.length || 1} required`,
    },
    {
      id: "semantic",
      label: "Semantic Context Alignment",
      weight: weights.semantic,
      rawScore: semanticScore,
      weightedPoints: Number((semanticScore * weights.semantic).toFixed(1)),
      formula: `Cosine similarity ${rawCosine.toFixed(3)} calibrated over [0.30, 0.88]`,
    },
    {
      id: "experience",
      label: "Experience & Role Fit",
      weight: weights.experience,
      rawScore: experienceScore,
      weightedPoints: Number((experienceScore * weights.experience).toFixed(1)),
      formula: `${resume.years_of_experience} yrs vs ${jd.years_of_experience} yrs target + title alignment`,
    },
    {
      id: "format",
      label: "ATS Format & Quantification",
      weight: weights.format,
      rawScore: formatScore,
      weightedPoints: Number((formatScore * weights.format).toFixed(1)),
      formula: `Deterministic 8-check structural audit (${formatAudit.metricCount} metrics, ${formatAudit.wordCount} words)`,
    },
  ];

  const totalScore = Math.min(
    100,
    Math.max(
      0,
      Math.round(
        pillars.reduce((sum, pillar) => sum + pillar.rawScore * pillar.weight, 0)
      )
    )
  );

  const grade: AtsScoreResult["grade"] =
    totalScore >= 82
      ? "Strong Match"
      : totalScore >= 65
        ? "Competitive"
        : totalScore >= 45
          ? "Needs Tailoring"
          : "Low Alignment";

  // Keyword Frequency Matrix for Data Analysis
  const conceptualSet = new Set(conceptualMatches.map((m) => m.jdSkill));
  const matchedSet = new Set(matchedSkills);
  const matrixTerms = deduplicateSkills([...jdSkills, ...jdDomain]).slice(0, 18);
  const keywordMatrix: KeywordFrequencyRow[] = matrixTerms
    .map((term) => ({
      term,
      jdCount: Math.max(1, countTermOccurrences(jdText, term)),
      resumeCount: countTermOccurrences(resumeText, term),
      status: matchedSet.has(term)
        ? ("exact" as const)
        : conceptualSet.has(term)
          ? ("conceptual" as const)
          : ("missing" as const),
    }))
    .sort((a, b) => b.jdCount - a.jdCount || b.resumeCount - a.resumeCount);

  return {
    totalScore,
    grade,
    preset,
    weights,
    pillars,
    breakdown: {
      skillScore,
      semanticScore,
      experienceScore,
      formatScore,
      rawCosineSimilarity: Number(rawCosine.toFixed(4)),
    },
    explainability: {
      matchedSkills,
      conceptualMatches,
      missingSkills,
      matchedDomainKeywords,
      missingDomainKeywords,
      experienceGapYears,
      keywordMatrix,
      formatIssues: formatAudit.issues,
      formatPassed: formatAudit.passedChecks,
      formatAdvisories: formatAudit.advisories,
    },
  };
}

