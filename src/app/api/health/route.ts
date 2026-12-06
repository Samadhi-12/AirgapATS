import { NextRequest, NextResponse } from "next/server";
import { checkOllamaHealth, getJdCacheStats } from "@/lib/ollama";

export const runtime = "nodejs";
export const dynamic = "force-dynamic";

export async function GET(request: NextRequest) {
  const requestedModel = request.nextUrl.searchParams.get("model") ?? undefined;
  const health = await checkOllamaHealth(requestedModel);
  const cache = getJdCacheStats();

  return NextResponse.json(
    {
      ...health,
      cache,
    },
    { status: health.ok ? 200 : 503 }
  );
}

