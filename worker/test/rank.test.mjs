// The Worker's ranking must match Python's for the same query vectors.
// Run: node --test worker/test/rank.test.mjs
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { rank } from '../src/rank.ts';

const fixture = JSON.parse(readFileSync(new URL('./fixture.json', import.meta.url)));

for (const { query, vector, top3 } of fixture) {
  test(`same top 3 as Python for "${query}"`, () => {
    assert.deepEqual(rank(vector).map((h) => h.id), top3);
  });
}
