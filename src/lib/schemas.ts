import { z } from "zod";

export const SeniorityLevelSchema = z.enum([
  "intern",
  "junior",
  "mid",
  "senior",
  "staff_plus",
  "lead_manager",
  "unspecified",
]);

export type SeniorityLevel = z.infer<typeof SeniorityLevelSchema>;

export const ExtractedLlmSchema = z.object({
  hard_skills: z
    .array(z.string())
    .describe(
      "Up to 30 normalized technical skills, languages, frameworks, ML libraries, cloud services, databases, and tools"
    ),
  soft_skills: z
    .array(z.string())
    .describe(
      "Up to 10 soft skills such as leadership, stakeholder communication, mentoring, cross-functional collaboration"
    ),
  years_of_experience: z
    .number()
    .min(0)
    .max(60)
    .describe(
      "Estimated total years of relevant professional experience (0 if unspecified)"
    ),
  job_titles: z
    .array(z.string())
    .describe(
      "Up to 10 job titles held in the resume or target role titles in the job description"
    ),
  education: z
    .array(z.string())
    .describe(
      "Up to 8 academic degrees, fields of study, and professional certifications"
    ),
  domain_keywords: z
    .array(z.string())
    .describe(
      "Up to 20 domain concepts, methodologies, and technical practices (e.g., MLOps, A/B testing, CI/CD, distributed systems)"
    ),
  seniority_level: SeniorityLevelSchema.describe("Inferred seniority level"),
});

export const ExtractedDataSchema = ExtractedLlmSchema.extend({
  bullet_points: z
    .array(z.string())
    .default([])
    .describe(
      "Up to 15 key achievement or responsibility bullet statements extracted deterministically"
    ),
});

export type ExtractedData = z.infer<typeof ExtractedDataSchema>;

export const RewriteSuggestionSchema = z.object({
  original_bullet: z
    .string()
    .describe("The original bullet point from the resume"),
  weakness_reason: z
    .string()
    .describe(
      "Why this bullet is weak for ATS or hiring managers (e.g., lacks metrics, passive verb)"
    ),
  rewritten_bullet: z
    .string()
    .describe(
      "Concrete, action-oriented rewrite with impact framing and relevant JD terminology"
    ),
  target_skill: z
    .string()
    .describe(
      "Primary skill or keyword from the job description reinforced by this rewrite"
    ),
});

export type RewriteSuggestion = z.infer<typeof RewriteSuggestionSchema>;

export const RewriteFeedbackSchema = z.object({
  overall_verdict: z
    .string()
    .describe(
      "Concise 2-3 sentence executive summary explaining the candidate's fit and score"
    ),
  strengths: z
    .array(z.string())
    .describe("Up to 5 top concrete strengths aligning with the target role"),
  priority_gaps: z
    .array(z.string())
    .describe("Up to 5 highest-impact gaps or improvements to prioritize"),
  rewrite_suggestions: z
    .array(RewriteSuggestionSchema)
    .describe(
      "Up to 4 concrete rewrite suggestions for weak or under-quantified resume bullets"
    ),
});

export type RewriteFeedback = z.infer<typeof RewriteFeedbackSchema>;

export const ScoringPresetSchema = z.enum([
  "balanced",
  "data_science",
  "engineering",
]);

export type ScoringPreset = z.infer<typeof ScoringPresetSchema>;

export interface ScoringWeights {
  hardSkills: number;
  semantic: number;
  experience: number;
  format: number;
}

export const SCORING_PRESETS: Record<ScoringPreset, ScoringWeights> = {
  balanced: {
    hardSkills: 0.4,
    semantic: 0.25,
    experience: 0.15,
    format: 0.2,
  },
  data_science: {
    hardSkills: 0.42,
    semantic: 0.28,
    experience: 0.15,
    format: 0.15,
  },
  engineering: {
    hardSkills: 0.45,
    semantic: 0.22,
    experience: 0.15,
    format: 0.18,
  },
};
