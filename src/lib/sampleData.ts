import type { ScoringPreset } from "./schemas";
import type { StructuredJobDescription } from "./types";

export interface SampleCase {
  id: "software_engineer" | "data_scientist";
  label: string;
  preset: ScoringPreset;
  resumeText: string;
  jd: StructuredJobDescription;
}

export const SAMPLE_CASES: Record<SampleCase["id"], SampleCase> = {
  software_engineer: {
    id: "software_engineer",
    label: "Sample: Software Engineer",
    preset: "engineering",
    resumeText: `JORDAN CHEN
jordan.chen@example.com | (415) 555-0194 | https://github.com/jchen-dev | https://linkedin.com/in/jchen-dev

SUMMARY
Full-Stack Software Engineer with 5 years of experience architecting high-throughput TypeScript/Node.js APIs, React/Next.js web applications, and cloud-native distributed services.

EXPERIENCE
Senior Software Engineer — Nimbus Cloud Systems (2023 – Present)
- Architected event-driven microservices in TypeScript, Node.js, and PostgreSQL handling 12,000+ req/sec while cutting p99 latency by 38%.
- Built an accessible Next.js and React analytics console used by 45k+ monthly active users, improving Core Web Vitals INP by 44%.
- Containerized services with Docker and automated zero-downtime Kubernetes deployments via GitHub Actions CI/CD.
- Mentored 4 engineers on API contract testing, observability, and SQL query optimization.

Software Engineer — HarborPay Financial (2021 – 2023)
- Developed REST and GraphQL billing services in TypeScript, Express, and Redis processing $18M+ monthly payment volume with 99.98% uptime.
- Reduced database deadlock incidents by 65% through indexed PostgreSQL migrations and idempotent retry queues.
- Implemented automated Vitest and Playwright integration suites raising release confidence across 14 deployments/week.

SKILLS
Languages: TypeScript, JavaScript, Python, SQL
Frontend: React, Next.js, Tailwind CSS, HTML5, Accessibility (WCAG)
Backend & Infra: Node.js, PostgreSQL, Redis, Docker, Kubernetes, AWS, GraphQL, CI/CD, GitHub Actions

EDUCATION
B.S. in Computer Science — UC Berkeley`,
    jd: {
      jobRole: "Senior Software Engineer — Core Platform",
      jobOverview:
        "We are building low-latency developer infrastructure and customer-facing analytics tools for enterprise teams.",
      jobResponsibilities: `- Architect and scale backend APIs and distributed services using TypeScript, Node.js, and PostgreSQL.
- Build fast, accessible web interfaces with React, Next.js, and modern CSS.
- Own containerized deployments with Docker, Kubernetes, and automated CI/CD pipelines on AWS.
- Mentor engineers through code reviews, design docs, and automated testing best practices.`,
      jobRequirements: `- 4+ years of production software engineering experience.
- Deep expertise in TypeScript, Node.js, React, Next.js, and PostgreSQL.
- Hands-on experience with Docker, Kubernetes, Redis, AWS, and CI/CD automation.
- Strong track record writing unit/integration tests and optimizing system latency.
- B.S. or M.S. in Computer Science or equivalent practical experience.`,
    },
  },
  data_scientist: {
    id: "data_scientist",
    label: "Sample: Data Scientist",
    preset: "data_science",
    resumeText: `MAYA LIN
maya.lin@example.com | (206) 555-0148 | https://github.com/mayalin-ds | https://linkedin.com/in/mayalin-ds

SUMMARY
Senior Data Scientist with 5 years of experience designing NLP pipelines, demand forecasting models, and production ML systems at scale.

EXPERIENCE
Senior Data Scientist — Northstar Retail Analytics (2023 – Present)
- Trained and deployed PyTorch and XGBoost demand forecasting models across 400+ SKUs, reducing stockouts by 27% and unlocking $2.3M in annual revenue.
- Architected automated feature pipelines using Python, SQL, Apache Spark, and Airflow, cutting ETL runtime by 42%.
- Designed and analyzed 18+ randomized A/B experiments with product teams to optimize search ranking and personalization.
- Containerized inference microservices with Docker and FastAPI on AWS EKS.

Data Scientist — CloudPulse FinTech (2021 – 2023)
- Built fraud anomaly detection models using Scikit-learn and LightGBM, improving precision by 19% while lowering false positives by 31%.
- Developed interactive cohort and retention dashboards in SQL and dbt for executive leadership.
- Collaborated with backend engineers to monitor model drift and latency SLAs.

SKILLS
Languages: Python, SQL, TypeScript
ML & Data Science: PyTorch, Scikit-learn, XGBoost, LightGBM, Pandas, NumPy, NLP, A/B Testing, Causal Inference
Data Engineering & MLOps: Apache Spark, dbt, Airflow, Docker, FastAPI, PostgreSQL, AWS

EDUCATION
M.S. in Data Science — University of Washington
B.S. in Applied Mathematics — UC San Diego`,
    jd: {
      jobRole: "Senior Data Scientist — Applied ML & Experimentation",
      jobOverview:
        "Lead end-to-end machine learning, experimentation, and MLOps initiatives for our core marketplace platform.",
      jobResponsibilities: `- Design, train, and deploy production ML models (ranking, forecasting, NLP, or LLM evaluation) using Python and PyTorch.
- Build scalable data transformation and feature engineering pipelines using SQL, Apache Spark, and dbt.
- Partner with engineering to deploy containerized inference APIs on Kubernetes and AWS with automated CI/CD and drift monitoring.
- Lead rigorous A/B testing, causal inference, and statistical modeling to drive measurable product growth.`,
      jobRequirements: `- 4+ years of experience as a Data Scientist or Machine Learning Engineer.
- Strong proficiency in Python, SQL, PyTorch, Scikit-learn, and PostgreSQL.
- Hands-on experience with Apache Spark, Docker, Kubernetes, FastAPI, and MLOps / CI/CD best practices.
- Deep grounding in A/B testing, statistical inference, and communicating insights to stakeholders.
- M.S. or Ph.D. in Data Science, Computer Science, Statistics, or related quantitative field.`,
    },
  },
};

export const SAMPLE_RESUME_TEXT = SAMPLE_CASES.data_scientist.resumeText;

export function assembleJobDescription(jd: StructuredJobDescription): string {
  const parts: string[] = [];
  if (jd.jobRole.trim()) {
    parts.push(`Job Role: ${jd.jobRole.trim()}`);
  }
  if (jd.jobOverview.trim()) {
    parts.push(`Description:\n${jd.jobOverview.trim()}`);
  }
  if (jd.jobResponsibilities.trim()) {
    parts.push(`Responsibilities:\n${jd.jobResponsibilities.trim()}`);
  }
  if (jd.jobRequirements.trim()) {
    parts.push(`Requirements & Qualifications:\n${jd.jobRequirements.trim()}`);
  }
  return parts.join("\n\n");
}

/**
 * Splits a raw pasted Job Description into Role, Description, Responsibilities, and Requirements.
 */
export function splitRawJobDescription(
  rawText: string
): StructuredJobDescription {
  const lines = rawText.replace(/\r\n?/g, "\n").split("\n");
  let jobRole = "";
  const overviewLines: string[] = [];
  const respLines: string[] = [];
  const reqLines: string[] = [];

  let bucket: "overview" | "resp" | "req" = "overview";

  for (let i = 0; i < lines.length; i++) {
    const trimmed = lines[i].trim();
    if (!trimmed) continue;

    if (!jobRole && i < 3 && trimmed.length <= 100 && !/^(about|summary|overview)/i.test(trimmed)) {
      jobRole = trimmed.replace(/^(?:role|title|position)\s*:\s*/i, "").trim();
      continue;
    }

    if (/^(?:responsibilities|what you(?:'ll| will) do|key duties|your impact)\b/i.test(trimmed)) {
      bucket = "resp";
      continue;
    }
    if (/^(?:requirements|qualifications|required|must have|what we(?:'re| are) looking for|skills)\b/i.test(trimmed)) {
      bucket = "req";
      continue;
    }
    if (/^(?:about the role|overview|description|summary)\b/i.test(trimmed)) {
      bucket = "overview";
      continue;
    }

    if (bucket === "resp") respLines.push(trimmed);
    else if (bucket === "req") reqLines.push(trimmed);
    else overviewLines.push(trimmed);
  }

  return {
    jobRole,
    jobOverview: overviewLines.join("\n"),
    jobResponsibilities: respLines.join("\n"),
    jobRequirements: reqLines.join("\n"),
  };
}
