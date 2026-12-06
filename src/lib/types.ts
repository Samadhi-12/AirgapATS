import type { FormatAudit, PdfForensics } from "./parser";
import type { ExtractedData, RewriteFeedback } from "./schemas";
import type { AtsScoreResult } from "./scorer";

export interface HealthResponse {
  ok: boolean;
  host: string;
  installedModels: string[];
  chatModels: string[];
  resolvedChatModel: string | null;
  preferredChatModel: string;
  embedModel: string;
  embedReady: boolean;
  jdCacheSize: number;
  cache: {
    entries: number;
    maxEntries: number;
  };
  error?: string;
}

export interface AnalyzeResponse {
  analysisId: string;
  timestamp: string;
  fileName: string;
  sourceType: "pdf" | "docx" | "text";
  modelsUsed: {
    chatModel: string;
    embedModel: string;
  };
  telemetry: {
    parseMs: number;
    extractEmbedMs: number;
    scoreMs: number;
    feedbackMs: number;
    totalMs: number;
    jdCacheHit: boolean;
  };
  pdfForensics: PdfForensics | null;
  formatAudit: FormatAudit;
  resumeData: ExtractedData;
  jdData: ExtractedData;
  score: AtsScoreResult;
  feedback: RewriteFeedback;
}

export type AnalyzeStreamEvent =
  | {
      type: "stage";
      stage: "parse" | "jd" | "resume" | "embed" | "score" | "rewrites";
      status: "running" | "done";
      label: string;
      elapsedMs?: number;
    }
  | {
      type: "partial";
      data: AnalyzeResponse;
    }
  | {
      type: "complete";
      data: AnalyzeResponse;
    }
  | {
      type: "error";
      error: string;
      status?: number;
    };

export interface HistoryEntry {
  analysisId: string;
  timestamp: string;
  fileName: string;
  targetRole: string;
  totalScore: number;
  grade: AtsScoreResult["grade"];
  chatModel: string;
}

export interface StructuredJobDescription {
  jobRole: string;
  jobOverview: string;
  jobResponsibilities: string;
  jobRequirements: string;
}
