"use client";

import { useEffect, useRef } from "react";

interface ScoreRingProps {
  score: number;
  grade: string;
}

export function ScoreRing({ score, grade }: ScoreRingProps) {
  const progressRef = useRef<HTMLProgressElement>(null);
  const clamped = Math.min(100, Math.max(0, Math.round(score)));

  const tier =
    clamped >= 82
      ? "strong"
      : clamped >= 65
        ? "competitive"
        : clamped >= 45
          ? "needs-tailoring"
          : "low";

  useEffect(() => {
    const el = progressRef.current;
    if (!el) return;
    el.style.setProperty("--value", String(clamped));
  }, [clamped]);

  return (
    <div className="progress-ring-wrapper">
      <progress
        ref={progressRef}
        value={clamped}
        max={100}
        data-tier={tier}
        aria-label={`Overall ATS Match Score: ${clamped} out of 100 (${grade})`}
        aria-valuetext={`${clamped} out of 100, ${grade}`}
        className="progress-ring"
      />
      <div className="progress-ring-content" aria-hidden="true">
        <span className="text-4xl font-extrabold tracking-tight tabular-nums">
          {clamped}
        </span>
        <span className="text-xs font-medium uppercase tracking-wider opacity-75">
          / 100
        </span>
      </div>
    </div>
  );
}

