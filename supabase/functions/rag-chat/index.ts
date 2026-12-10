// FridgeChef RAG AI Assistant — Supabase Edge Function
// Flow: question → embed (Gemini) → pgvector search → retrieved context → Gemini LLM → reply
import { createClient } from "https://esm.sh/@supabase/supabase-js@2.45.4";

const GEMINI_API_KEY = Deno.env.get("GEMINI_API_KEY") ?? "";
const SUPABASE_URL = Deno.env.get("SUPABASE_URL") ?? "";
const SERVICE_ROLE_KEY = Deno.env.get("SUPABASE_SERVICE_ROLE_KEY") ?? "";

const EMBED_MODEL = "gemini-embedding-001";
const EMBED_DIMS = 768;
const CHAT_MODEL = Deno.env.get("GEMINI_CHAT_MODEL") ?? "gemini-2.5-flash";
const GEMINI_BASE = "https://generativelanguage.googleapis.com/v1beta/models";

const MAX_DOCS = 300;
const MAX_DOC_CHARS = 4000;
const MAX_QUESTION_CHARS = 1000;
const TOP_K = 8;

const corsHeaders = {
  "Access-Control-Allow-Origin": "*",
  "Access-Control-Allow-Headers": "authorization, x-client-info, apikey, content-type",
  "Access-Control-Allow-Methods": "POST, OPTIONS",
};

type Doc = { key: string; type: string; content: string; metadata?: Record<string, unknown> };
type Turn = { role: "user" | "assistant"; text: string };

function json(body: unknown, status = 200) {
  return new Response(JSON.stringify(body), {
    status,
    headers: { ...corsHeaders, "Content-Type": "application/json" },
  });
}

async function sha256(text: string) {
  const buf = await crypto.subtle.digest("SHA-256", new TextEncoder().encode(text));
  return Array.from(new Uint8Array(buf)).map((b) => b.toString(16).padStart(2, "0")).join("");
}

async function gemini(path: string, body: unknown) {
  const res = await fetch(`${GEMINI_BASE}/${path}`, {
    method: "POST",
    headers: { "Content-Type": "application/json", "x-goog-api-key": GEMINI_API_KEY },
    body: JSON.stringify(body),
  });
  const data = await res.json();
  if (!res.ok) throw new Error(`Gemini ${path} failed (${res.status}): ${data?.error?.message ?? "unknown error"}`);
  return data;
}

async function embedMany(texts: string[], taskType: "RETRIEVAL_DOCUMENT" | "RETRIEVAL_QUERY") {
  const out: number[][] = [];
  for (let i = 0; i < texts.length; i += 100) {
    const batch = texts.slice(i, i + 100);
    const data = await gemini(`${EMBED_MODEL}:batchEmbedContents`, {
      requests: batch.map((text) => ({
        model: `models/${EMBED_MODEL}`,
        content: { parts: [{ text }] },
        taskType,
        outputDimensionality: EMBED_DIMS,
      })),
    });
    for (const e of data.embeddings) out.push(e.values);
  }
  return out;
}

const toVector = (v: number[]) => `[${v.join(",")}]`;

Deno.serve(async (req) => {
  if (req.method === "OPTIONS") return new Response("ok", { headers: corsHeaders });
  if (req.method !== "POST") return json({ error: "Method not allowed" }, 405);
  if (!GEMINI_API_KEY) return json({ error: "GEMINI_API_KEY secret is not set" }, 500);

  try {
    const body = await req.json();
    const clientId = String(body.clientId ?? "").slice(0, 100);
    const question = String(body.question ?? "").trim().slice(0, MAX_QUESTION_CHARS);
    const today = String(body.today ?? new Date().toISOString().slice(0, 10)).slice(0, 10);
    const history: Turn[] = Array.isArray(body.history) ? body.history.slice(-8) : [];
    const docs: Doc[] = (Array.isArray(body.documents) ? body.documents : [])
      .slice(0, MAX_DOCS)
      .filter((d: Doc) => d && typeof d.key === "string" && typeof d.content === "string")
      .map((d: Doc) => ({
        key: d.key.slice(0, 120),
        type: String(d.type ?? "other").slice(0, 40),
        content: d.content.slice(0, MAX_DOC_CHARS),
        metadata: d.metadata && typeof d.metadata === "object" ? d.metadata : {},
      }));

    if (!/^[A-Za-z0-9_-]{8,100}$/.test(clientId)) return json({ error: "Invalid clientId" }, 400);
    if (!question) return json({ error: "Question is required" }, 400);

    const db = createClient(SUPABASE_URL, SERVICE_ROLE_KEY, { auth: { persistSession: false } });

    // 1) Sync this visitor's FridgeChef data into the vector store (only re-embed what changed).
    if (docs.length) {
      const { data: existing, error: exErr } = await db
        .from("fc_documents")
        .select("id, content_hash")
        .eq("client_id", clientId);
      if (exErr) throw exErr;
      const known = new Map((existing ?? []).map((r) => [r.id, r.content_hash]));

      const rows = await Promise.all(
        docs.map(async (d) => ({ ...d, id: `${clientId}:${d.key}`, hash: await sha256(d.content) })),
      );
      const changed = rows.filter((r) => known.get(r.id) !== r.hash);
      if (changed.length) {
        const vectors = await embedMany(changed.map((r) => r.content), "RETRIEVAL_DOCUMENT");
        const { error: upErr } = await db.from("fc_documents").upsert(
          changed.map((r, i) => ({
            id: r.id,
            client_id: clientId,
            doc_key: r.key,
            doc_type: r.type,
            content: r.content,
            content_hash: r.hash,
            metadata: r.metadata,
            embedding: toVector(vectors[i]),
            updated_at: new Date().toISOString(),
          })),
        );
        if (upErr) throw upErr;
      }
      const current = new Set(rows.map((r) => r.id));
      const stale = [...known.keys()].filter((id) => !current.has(id));
      if (stale.length) await db.from("fc_documents").delete().in("id", stale);
    }

    // 2) Embed the question and retrieve the most relevant context.
    const [qVec] = await embedMany([question], "RETRIEVAL_QUERY");
    const { data: matches, error: mErr } = await db.rpc("match_fc_documents", {
      query_embedding: toVector(qVec),
      p_client_id: clientId,
      match_count: TOP_K,
    });
    if (mErr) throw mErr;

    const context = (matches ?? [])
      .map((m: { doc_type: string; content: string }, i: number) => `[${i + 1}] (${m.doc_type}) ${m.content}`)
      .join("\n\n");

    // 3) Ask Gemini, grounded in the retrieved context.
    const systemPrompt = `You are the FridgeChef AI Assistant, a friendly kitchen helper for an Indian home-cooking website.
Today is ${today}. Answer using the CONTEXT retrieved from the user's own FridgeChef data (My Fridge items with quantities and expiry dates, the site's recipes with ingredients and instructions, and the user's preferences).
- Prefer recipes from the context and say which fridge ingredients they use and which are missing.
- Prioritise ingredients that expire soonest when suggesting what to cook.
- Respect the user's diet and budget preferences.
- If the context doesn't contain the answer, say so briefly and give general cooking advice.
- Reply in plain text (no markdown symbols like ** or #), warm and concise, at most about 120 words. Simple numbered lines are fine.

CONTEXT:
${context || "(no matching data found)"}`;

    const contents = [
      ...history
        .filter((t) => t && typeof t.text === "string")
        .map((t) => ({ role: t.role === "assistant" ? "model" : "user", parts: [{ text: t.text.slice(0, 2000) }] })),
      { role: "user", parts: [{ text: question }] },
    ];

    const gen = await gemini(`${CHAT_MODEL}:generateContent`, {
      systemInstruction: { parts: [{ text: systemPrompt }] },
      contents,
      generationConfig: { temperature: 0.6, maxOutputTokens: 800 },
    });
    const reply = (gen?.candidates?.[0]?.content?.parts ?? [])
      .map((p: { text?: string }) => p.text ?? "")
      .join("")
      .trim();
    if (!reply) throw new Error("Gemini returned an empty response");

    return json({
      reply,
      sources: (matches ?? []).map((m: { doc_type: string; metadata: unknown; similarity: number }) => ({
        type: m.doc_type,
        metadata: m.metadata,
        similarity: Number(m.similarity?.toFixed?.(3) ?? m.similarity),
      })),
    });
  } catch (err) {
    console.error("rag-chat error", err);
    return json({ error: err instanceof Error ? err.message : "Unexpected error" }, 500);
  }
});
