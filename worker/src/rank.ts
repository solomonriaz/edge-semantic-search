// Brute-force cosine search over the int8 index. With a few hundred
// documents this is microseconds; past ~100k, a vector index such as
// Cloudflare Vectorize is the better fit.
import index from './index-data.json' with { type: 'json' };

const vectors = Int8Array.from(atob(index.vectors_int8_base64), (c) => c.charCodeAt(0));

export type Hit = { id: string; title: string; url: string; text: string; score: number };

export function rank(query: number[], k = 3): Hit[] {
  const dims = index.dims;
  return index.docs
    .map((doc, i) => {
      let dot = 0;
      for (let d = 0; d < dims; d++) dot += query[d] * vectors[i * dims + d];
      return { ...doc, score: dot * index.scale };
    })
    .sort((a, b) => b.score - a.score)
    .slice(0, k);
}

export const MODEL = index.model;
