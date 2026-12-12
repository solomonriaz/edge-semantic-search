// GET /?q=bot+detection  ->  the three closest documents.
// The query is embedded by Workers AI with the same model the index was
// built with (bge-small-en-v1.5), then ranked inside the Worker.
import { MODEL, rank } from './rank.ts';

// BGE models expect this prefix on queries; build_index.py uses it too.
const QUERY_PREFIX = 'Represent this sentence for searching relevant passages: ';

interface Env {
  AI: { run(model: string, input: { text: string[] }): Promise<{ data: number[][] }> };
}

export default {
  async fetch(request: Request, env: Env): Promise<Response> {
    const q = new URL(request.url).searchParams.get('q')?.trim();
    if (!q) return Response.json({ error: 'Pass a query: /?q=...' }, { status: 400 });
    const { data } = await env.AI.run(MODEL, { text: [QUERY_PREFIX + q.slice(0, 500)] });
    const vector = data[0];
    const norm = Math.hypot(...vector) || 1;
    return Response.json({ query: q, results: rank(vector.map((x) => x / norm)) });
  },
};
