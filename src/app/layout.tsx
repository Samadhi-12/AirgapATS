import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "AirgapATS — Local Explainable ATS Resume Analyzer",
  description:
    "100% local, privacy-first ATS Resume Analyzer powered by Ollama, Zod v4, and semantic vector embeddings.",
};

export default function RootLayout({
  children,
}: Readonly<{
  children: React.ReactNode;
}>) {
  return (
    <html lang="en">
      <head>
        <meta name="color-scheme" content="light dark" />
      </head>
      <body>{children}</body>
    </html>
  );
}

