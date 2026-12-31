/**
 *  @file javascript/usearch-esm.test.mjs
 *  @author Kevin Zhong
 *  @date December 7, 2026
 *  @brief The Node.js binding's test over the package's ES module export.
 */
import assert from "node:assert";
import test from "node:test";
import usearch from "./dist/cjs/usearch.js";

test("The package exports a working ES module", async () => {
  const { Arena, DenseIndex, DenseMetric, integerFromKey, Library } = await import("usearch");
  assert.strictEqual(Library.version, usearch.Library.version);

  const index = DenseIndex.initRAM({ dimensions: 2, metric: DenseMetric.Euclidean });
  const vector = new Float32Array([1, 2]);
  index.reserve(1);
  index.insert(42n, vector);

  const found = index.search(vector, 1, new Arena()).get(0);
  assert.strictEqual(integerFromKey(found.keys), 42n);
});
