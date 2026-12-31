/**
 *  @file javascript/usearch.test.js
 *  @author Ash Vardanian
 *  @date September 28, 2023
 *  @brief The Node.js binding's tests over the CommonJS build, each test logged as it runs.
 */
const nodeTest = require("node:test");
const realTest = nodeTest.test; // the original function

const assert = require("node:assert");
const fs = require("node:fs");
const os = require("node:os");
const path = require("node:path");
const v8 = require("node:v8");
const vm = require("node:vm");
const { Worker } = require("node:worker_threads");
const usearch = require("usearch");

// A full collection on demand, so the tests can drop a handle and watch what survives it.
v8.setFlagsFromString("--expose-gc");
const collect = vm.runInNewContext("gc");

const { Arena, DenseIndex, DenseMetric, Executor, Matches, RowsView, DType, Status } = usearch;
const EXECUTOR = Executor.forRAM({ threads: 2 });

/** The verdicts the library spells. */
const VERDICTS = ["none", "improved", "converged", "stalled", "stopped"];

function loggedTest(name, options, fn) {
  // The API has two call signatures:
  //   test(name, fn)
  //   test(name, options, fn)
  if (typeof options === "function") {
    fn = options;
    options = undefined;
  }

  // Wrap the body so we can log before / after
  const wrapped = async (t) => {
    console.log("▶", name);
    try {
      await fn(t); // run the user’s test
      console.log("✓", name);
    } catch (err) {
      console.log("✖", name);
      throw err; // re-throw so the runner records the failure
    }
  };

  // Delegate back to the real test() with the same options
  return options ? realTest(name, options, wrapped) : realTest(name, wrapped);
}

// Replace both the export and the global the runner puts on each module
global.test = loggedTest;
module.exports = loggedTest; // for completeness if this file is `require`d

/** An index of `options`, or a skipped test when this build left its quantization out. */
function initRAMOrSkip(t, options) {
  try {
    return usearch.DenseIndex.initRAM(options);
  } catch (error) {
    if (error.code !== usearch.Status.Unsupported) throw error;
    t.skip(`this build leaves ${options.quantization} out`);
    return undefined;
  }
}

test("Every enumerator crosses the C name tables", async (t) => {
  await t.test("metrics", (t) => {
    for (const metric of Object.values(DenseMetric)) {
      const bits = metric === DenseMetric.Hamming || metric === DenseMetric.Jaccard;
      const index = initRAMOrSkip(t, { metric, dimensions: 8, quantization: bits ? DType.U1x8 : DType.BF16 });
      if (index) assert.equal(index.describe().metadata.metric, metric);
    }
  });

  await t.test("dtypes", () => {
    const index = DenseIndex.initRAM({ metric: DenseMetric.Euclidean, dimensions: 16 });
    index.reserve(1);
    index.insert(1n, new Float32Array(16).fill(1));
    for (const dtype of Object.values(DType)) assert.equal(index.get(1n, new Arena(), { dtype }).dtype, dtype);
  });

  await t.test("moods", () => {
    const executor = Executor.forRAM({ threads: 1 });
    for (const mood of Object.values(usearch.Mood)) executor.drain(mood);
    assert.throws(() => executor.drain("restless"), {
      code: Status.InvalidArgument,
    });
    executor.free();
  });

  await t.test("a misspelled metric is refused rather than read as a default", () => {
    assert.throws(() => DenseIndex.initRAM({ metric: "cosine", dimensions: 8 }), {
      code: Status.InvalidArgument,
    });
  });
});

test("A missing addon is reported at the root of a Windows drive", () => {
  const compiledLibrary = fs.readFileSync(path.join(path.dirname(require.resolve("usearch")), "library.js"), "utf8");
  const standIns = { path: path.win32, fs: { existsSync: () => false }, "node-gyp-build": () => ({}) };
  const load = vm.compileFunction(compiledLibrary, ["exports", "require", "__dirname"]);
  assert.throws(() => load({}, (name) => standIns[name] ?? require(name), "C:\\packages\\usearch\\javascript"), {
    message: "Could not find native build for usearch",
  });
});

test("Identities", async (t) => {
  await t.test("an integer parks in the trailing eight bytes, most significant first", () => {
    const key = usearch.keyFromInteger(42n);

    assert.equal(key.length, 16, "a key is sixteen bytes");
    assert.deepEqual(
      key,
      new Uint8Array([0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 42]),
      "42 lands in the last byte, and nowhere else",
    );
    assert.equal(key[15], 42, "the least significant byte is the last one");
    assert.equal(key[0], 0, "the leading bytes stay zero");
  });

  await t.test("a multi-byte integer keeps its byte order", () => {
    const key = usearch.keyFromInteger(0x0102030405060708n);

    assert.deepEqual(
      key.subarray(8),
      new Uint8Array([1, 2, 3, 4, 5, 6, 7, 8]),
      "the most significant byte sits at offset 8",
    );
    assert.equal(usearch.integerFromKey(key), 0x0102030405060708n);
  });

  await t.test("keys render and parse as lowercase dashed UUIDs", () => {
    assert.equal(usearch.formatKey(usearch.keyFromInteger(42n)), "00000000-0000-0000-0000-00000000002a");
    assert.deepEqual(usearch.parseKey("00000000-0000-0000-0000-00000000002a"), usearch.keyFromInteger(42n));
    assert.deepEqual(
      usearch.parseKey("0000000000000000000000000000002a"),
      usearch.keyFromInteger(42n),
      "dashes may sit nowhere",
    );
    assert.throws(() => usearch.parseKey("not-a-key"), {
      code: Status.Malformed,
    });
  });

  await t.test("a 128-bit identity round-trips through the index", () => {
    const index = DenseIndex.initRAM({ metric: DenseMetric.Euclidean, connectivity: 16, dimensions: 3 });
    const key = usearch.parseKey("f81d4fae-7dec-11d0-a765-00a0c91e6bf6");
    index.reserve(1);
    index.insert(key, new Float32Array([0.2, 0.6, 0.4]));

    const found = index.search(new Float32Array([0.2, 0.6, 0.4]), 1, new Arena()).get(0);

    assert.deepEqual(found.keys, key, "the high bytes survive the round trip");
    assert.equal(usearch.formatKey(usearch.keyAt(found.keys, 0)), "f81d4fae-7dec-11d0-a765-00a0c91e6bf6");
    assert.throws(() => usearch.integerFromKey(found.keys), {
      code: Status.Malformed,
    });
    assert.equal(index.contains(key), true, "sixteen bytes spell one key");
  });

  await t.test("an integer key crosses the addon in the ABI's own byte order", () => {
    const index = DenseIndex.initRAM({ metric: DenseMetric.Euclidean, connectivity: 16, dimensions: 2 });
    index.reserve(1);
    index.insert(new BigUint64Array([42n]), new Float32Array([10, 20]));

    const found = index.search(new Float32Array([10, 20]), 1, new Arena()).get(0);

    assert.deepEqual(
      found.keys,
      new Uint8Array([0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 42]),
      "the engine holds 42 in the trailing byte, not the leading one",
    );
    assert.equal(
      usearch.formatKey(found.keys),
      "00000000-0000-0000-0000-00000000002a",
      "which is the canonical rendering the ABI fixes",
    );
  });

  await t.test("a key given as a UUID string matches the same key given as bytes", () => {
    const index = DenseIndex.initRAM({ metric: DenseMetric.Euclidean, connectivity: 16, dimensions: 3 });
    index.reserve(1);
    index.insert("f81d4fae-7dec-11d0-a765-00a0c91e6bf6", new Float32Array([0.2, 0.6, 0.4]));

    assert.equal(index.count("f81d4fae-7dec-11d0-a765-00a0c91e6bf6"), 1);
    assert.equal(index.contains(usearch.parseKey("f81d4fae-7dec-11d0-a765-00a0c91e6bf6")), true);
  });
});

/** The byte run several integer identities spell, laid end to end. */
function keysFromIntegers(...integers) {
  const run = new Uint8Array(integers.length * usearch.keyBytes);
  for (let position = 0; position < integers.length; position++)
    run.set(usearch.keyFromInteger(integers[position]), position * usearch.keyBytes);
  return run;
}

/** A packed run of float rows, `columns` wide. */
function rows(columns, ...values) {
  return usearch.RowsView.of(new Float32Array(values), columns);
}

test("Single-entry operations", async (t) => {
  await t.test("index info", () => {
    const index = DenseIndex.initRAM({ dimensions: 2, metric: DenseMetric.Euclidean, connectivity: 16 });

    assert.deepEqual(index.describe().metadata, {
      metric: DenseMetric.Euclidean,
      quantization: DType.BF16,
      dimensions: 2,
      connectivity: 16,
    });
    assert.equal(index.describe().size, 0, "initial size should be 0");
    assert.equal(typeof index.describe().cpuClass, "string", "a host index names its CPU class");
    assert.equal(index.describe().gpuClass, "unknown", "a host index names no GPU class");
  });

  await t.test("insert", () => {
    const index = DenseIndex.initRAM({ dimensions: 2, metric: DenseMetric.Euclidean });

    index.reserve(2);
    index.insert(15n, new Float32Array([10, 20]));
    index.insert(16n, new Float32Array([10, 25]));

    assert.equal(index.describe().size, 2, "size after adding elements should be 2");
    assert.equal(index.contains(15), true, "entry must be present after insertion");

    const found = index.search(new Float32Array([13, 14]), 2, new Arena()).get(0);

    assert.deepEqual(found.keys, keysFromIntegers(15n, 16n), "keys should be 15 and 16");
    assert(found.scores[0] < found.scores[1], "matches are ranked nearest first");
  });

  await t.test("get shapes its rows from the width the call reports", () => {
    const index = DenseIndex.initRAM({ dimensions: 2, metric: DenseMetric.Euclidean });

    index.reserve(1);
    index.insert(15n, new Float32Array([10, 20]));
    const stored = index.get(15n, new Arena());

    assert.deepEqual(
      { data: stored.data, rows: stored.rows, columns: stored.columns, stride: stored.stride, dtype: stored.dtype },
      { data: new Float32Array([10, 20]), rows: 1, columns: 2, stride: 8, dtype: DType.F32 },
    );
    const absent = index.get(16n, new Arena());
    assert.deepEqual({ length: absent.data.length, rows: absent.rows }, { length: 0, rows: 0 });
  });
});

function assertAlmostEqual(actual, expected, tolerance = 1e-6) {
  const lowerBound = expected - tolerance;
  const upperBound = expected + tolerance;
  assert(actual >= lowerBound && actual <= upperBound, `Expected ${actual} to be almost equal to ${expected}`);
}

test("Batch operations", async (t) => {
  await t.test("a run of rows inserts under a run of keys", () => {
    const index = DenseIndex.initRAM({ dimensions: 2, metric: DenseMetric.Euclidean });

    index.reserve(2);
    assert.equal(index.insert([15n, 16n], rows(2, 10, 20, 10, 25)), undefined, "an insertion answers with nothing");
    assert.equal(index.describe().size, 2, "size after adding batch should be 2");

    const found = index.search(new Float32Array([13, 14]), 2, new Arena()).get(0);
    assert.deepEqual(found.keys, keysFromIntegers(15n, 16n), "keys should be 15 and 16");
  });

  await t.test("a single key broadcasts across every row", () => {
    const index = DenseIndex.initRAM({ dimensions: 2, metric: DenseMetric.Euclidean, valuesPerKey: 2 });
    index.reserve(2);
    index.insert(7n, rows(2, 1, 2, 3, 4));
    assert.equal(index.count(7n), 2);
  });

  await t.test("keys that name neither one key nor one per row are refused", () => {
    const index = DenseIndex.initRAM({ dimensions: 2, metric: DenseMetric.Euclidean });
    index.reserve(3);
    assert.throws(() => index.insert([1n, 2n, 3n], rows(2, 1, 2, 3, 4)), {
      code: Status.ShapeMismatch,
    });
  });

  await t.test("search over a batch fills one list per query", () => {
    const index = DenseIndex.initRAM({ dimensions: 3, metric: DenseMetric.Euclidean });
    index.reserve(2);
    index.insert([15n, 16n], rows(3, 10, 20, 30, 10, 25, 35));

    const matches = index.search(rows(3, 13, 14, 15, 10, 20, 30), 2, new Arena());

    assert.equal(matches.columns, 2, "the run was written two wide");
    assert.deepEqual(matches.counts, new BigUint64Array([2n, 2n]), "both queries found both keys");
    assert.deepEqual(matches.keys, keysFromIntegers(15n, 16n, 15n, 16n));
    const { scores } = matches.get(1);
    assertAlmostEqual(scores[0], 0, 1e-3);

    const none = index.search(rows(3, 13, 14, 15, 10, 20, 30), 0, new Arena());
    assert.deepEqual(none.counts, new BigUint64Array([0n, 0n]), "a zero wanted lands only zeroed counts");
    assert.equal(none.get(1).count, 0, "and no keys behind them");
  });
});

test("Ranked runs land in the arena they are handed", async (t) => {
  const index = DenseIndex.initRAM({ dimensions: 2, metric: DenseMetric.Euclidean });
  index.reserve(2);
  index.insert([1n, 2n], rows(2, 1, 1, 2, 2));

  await t.test("a verb handed no arena is refused rather than given one", () => {
    assert.throws(() => index.search(new Float32Array([1, 1]), 1), {
      code: Status.InvalidArgument,
    });
  });

  await t.test("the next call on the arena lands its own matches", () => {
    const arena = new Arena();
    index.search(new Float32Array([1, 1]), 2, arena);
    const second = index.search(new Float32Array([2, 2]), 2, arena);

    assert(second instanceof Matches);
    assert.equal(usearch.integerFromKey(usearch.keyAt(second.keys, 0)), 2n);
  });
});

test("Several entries under one key", async (t) => {
  const index = DenseIndex.initRAM({
    metric: DenseMetric.Euclidean,
    connectivity: 16,
    dimensions: 3,
    valuesPerKey: 3,
  });
  index.reserve(2);
  index.insert([42n, 42n], rows(3, 0.1, 0.6, 0.4, 0.2, 0.6, 0.4));

  await t.test("the count is the whole extent", () => {
    assert.equal(index.count(42n), 2);
    assert.equal(index.contains(42n), true);
  });

  await t.test("every entry exports, in insertion order", () => {
    const stored = index.get(42n, new Arena());
    assert.equal(stored.rows, 2, "two rows of three dimensions");
    assertAlmostEqual(stored.data[0], 0.1, 1e-3);
    assertAlmostEqual(stored.data[3], 0.2, 1e-3);
  });
});

test("Capacity and clearing", () => {
  const index = DenseIndex.initRAM({ metric: DenseMetric.Euclidean, connectivity: 16, dimensions: 3 });
  index.reserve(128);
  assert(index.describe().capacity >= 128, "the reservation must hold");

  index.insert(42n, new Float32Array([0.2, 0.6, 0.4]));
  assert.equal(index.describe().size, 1);
  assert(index.describe().memoryUsage > 0, "a populated index occupies memory");

  index.clear();
  assert.equal(index.describe().size, 0, "clearing erases every entry");
  assert.equal(index.contains(42n), false);
});

test("Refinement leaves the graph searchable", () => {
  const index = DenseIndex.initRAM({ metric: DenseMetric.Euclidean, connectivity: 16, dimensions: 4 });
  const keys = [];
  const values = [];
  for (let entry = 0; entry < 64; entry++) {
    keys.push(BigInt(entry));
    values.push(entry, entry + 1, entry + 2, entry + 3);
  }
  index.reserve(64);
  index.on(EXECUTOR).insert(keys, rows(4, ...values));

  const report = index.on(EXECUTOR).refine({ expansionFactor: 64, memoryLimit: 1 << 20 });
  assert(report.changed <= report.reselected, "refinement changes only the nodes it re-selected");
  assert.equal(typeof report.reachability.reachable, "number", "and closes on an audit");
  assert(VERDICTS.includes(report.verdict), "and concludes with a verdict");
  assert.equal(index.describe().size, 64, "refinement adds and removes nothing");
  assert.equal(usearch.integerFromKey(index.search(new Float32Array([7, 8, 9, 10]), 1, new Arena()).get(0).keys), 7n);
});

test("A reshard gathers its sources into the target, leaving the rest empty and live", (t) => {
  const index = DenseIndex.initRAM({ metric: DenseMetric.Euclidean, dimensions: 2 });
  const source = DenseIndex.initRAM({ metric: DenseMetric.Euclidean, dimensions: 2 });
  index.reserve(2);
  source.reserve(1);
  index.insert(1n, new Float32Array([1, 1]));
  source.insert(2n, new Float32Array([2, 2]));

  const report = index.on(EXECUTOR).reshard([index, source], [index]);

  assert(report.changed <= report.reselected, "the closing round changes only what it re-selected");
  assert.equal(index.count(2n), 1, "the other source's entries joined the index");
  assert.equal(source.describe().size, 0, "a source the targets do not name ends empty and live");
  assert.throws(() => index.on(EXECUTOR).reshard([index, EXECUTOR], [index]), {
    code: Status.InvalidArgument,
  });
  assert.throws(() => index.on(EXECUTOR).reshard([index, source, source], [index]), { code: Status.InvalidArgument });

  const other = initRAMOrSkip(t, { metric: DenseMetric.Euclidean, dimensions: 2, quantization: DType.I8 });
  if (!other) return;
  other.reserve(1);
  other.insert(3n, new Float32Array([3, 3]));
  assert.throws(() => index.on(EXECUTOR).reshard([index, other], [index]), { code: Status.ConfigMismatch });
  assert.equal(other.count(3n), 1, "a refusal moves nothing");
});

test("A deferred reshard holds its handles until it is final", () => {
  const executor = Executor.forRAM();
  const index = DenseIndex.initRAM({ metric: DenseMetric.Euclidean, dimensions: 2 });
  index.reserve(1);
  const call = (() => {
    const source = DenseIndex.initRAM({ metric: DenseMetric.Euclidean, dimensions: 2 });
    source.reserve(1);
    source.insert(2n, new Float32Array([2, 2]));
    return index.deferred(executor).reshard([index, source], [index]);
  })();
  collect();
  const report = call.wait();
  assert(report.changed <= report.reselected, "the closing round changes only what it re-selected");
  assert.equal(index.count(2n), 1, "the other source's entries joined the index");
  executor.free();
});

test("A reshard into several targets empties the source into them", () => {
  const index = DenseIndex.initRAM({ metric: DenseMetric.Euclidean, dimensions: 2 });
  index.reserve(4);
  index.insert([1n, 2n, 3n, 4n], rows(2, 1, 0, 0, 1, 1, 1, 2, 2));
  const targets = [0, 1].map(() => {
    const target = DenseIndex.initRAM({ metric: DenseMetric.Euclidean, dimensions: 2 });
    target.reserve(4);
    return target;
  });
  index.on(EXECUTOR).reshard([index], targets, { seed: 7 });
  assert.equal(index.describe().size, 0, "the source is left empty but live");
  assert.equal(targets[0].describe().size + targets[1].describe().size, 4, "every entry moved into a target");
});

test("A reshard in place keeps every entry, and loadNVME wants a manifest", () => {
  const index = DenseIndex.initRAM({ metric: DenseMetric.Euclidean, dimensions: 2 });
  index.reserve(4);
  index.insert([1n, 2n, 3n, 4n], rows(2, 1, 0, 0, 1, 1, 1, 2, 2));
  index.on(EXECUTOR).reshard([index], [index], { shardCapacity: 8 });
  assert.equal(index.describe().size, 4, "every entry stays");

  const monolithPath = path.join(os.tmpdir(), "usearch.test.reshard.safegraphs");
  index.on(EXECUTOR).save(monolithPath);
  const drives = Executor.forNVME({ threads: 1 });
  try {
    assert.throws(() => DenseIndex.loadNVME(monolithPath, { executor: drives }), { code: Status.Unsupported });
  } finally {
    fs.unlinkSync(monolithPath);
  }
});

test("Plans hold refines and reshards across calls until finished", () => {
  const index = DenseIndex.initRAM({ metric: DenseMetric.Euclidean, connectivity: 16, dimensions: 2 });
  index.reserve(8);
  index.insert([1n, 2n, 3n, 4n], rows(2, 1, 0, 0, 1, 1, 1, 2, 2));
  const pool = index.on(EXECUTOR);

  const refining = new usearch.DenseRefinePlan();
  assert.equal(refining.phase, "none", "a plan that never ran stands nowhere");
  pool.refine({ plan: refining });
  pool.refine({ plan: refining });
  assert.equal(refining.phase, "done", "each call ends its round");
  assert.throws(() => index.refinePlanFinish(refining), { code: Status.InvalidArgument }, "it names no executor");
  assert.throws(() => index.insert(5n, new Float32Array([3, 3])), { code: Status.Contended });
  assert(VERDICTS.includes(pool.refinePlanFinish(refining).verdict));
  index.insert(5n, new Float32Array([3, 3]));

  const source = DenseIndex.initRAM({ metric: DenseMetric.Euclidean, connectivity: 16, dimensions: 2 });
  source.reserve(1);
  source.insert(6n, new Float32Array([4, 4]));
  const resharding = new usearch.DenseReshardPlan();
  pool.reshard([index, source], [index], { plan: resharding });
  assert.equal(resharding.phase, "done");
  const closing = index.deferred(EXECUTOR).reshardPlanFinish(resharding);
  assert(VERDICTS.includes(closing.wait().verdict), "a deferred receiver closes it too");
  assert.equal(index.count(6n), 1, "the other source's entries joined the index");
  assert.throws(() => pool.reshardPlanFinish(resharding), { code: Status.InvalidArgument });

  const outliving = new usearch.DenseReshardPlan();
  pool.reshard([index, source], [index], { plan: outliving });
  source.free();
  assert.throws(() => pool.reshardPlanFinish(outliving), { code: Status.Uninitialized }, "a source was freed");
});

test("A closed or dropped plan reopens its index", async () => {
  const index = DenseIndex.initRAM({ metric: DenseMetric.Euclidean, connectivity: 16, dimensions: 2 });
  index.reserve(4);
  index.insert([1n, 2n], rows(2, 1, 0, 0, 1));
  (() => index.on(EXECUTOR).refine({ plan: new usearch.DenseRefinePlan() }))();
  assert.throws(() => index.insert(3n, new Float32Array([2, 2])), { code: Status.Contended });
  collect();
  await new Promise(setImmediate);
  index.insert(3n, new Float32Array([2, 2]));

  const resharding = new usearch.DenseReshardPlan();
  index.on(EXECUTOR).reshard([index], [index], { plan: resharding });
  assert.throws(() => index.on(EXECUTOR).refine({ plan: resharding }), /must be a plan of this verb and modality/);
  resharding.close();
  resharding.close(); // closing twice is a no-op
  index.insert(4n, new Float32Array([3, 3]));
  assert.throws(() => index.on(EXECUTOR).reshardPlanFinish(resharding), { code: Status.Uninitialized });
});

test("Closing a plan waits for the deferred call naming it", () => {
  const index = DenseIndex.initRAM({ metric: DenseMetric.Euclidean, dimensions: 64 });
  const keys = Array.from({ length: 1000 }, (_, key) => BigInt(key));
  index.reserve(keys.length + 1);
  index.on(EXECUTOR).insert(keys, RowsView.of(Float32Array.from({ length: 64 * keys.length }, Math.random), 64));
  const [pool, calls] = [index.on(EXECUTOR), index.deferred(EXECUTOR)];
  const naming = {
    "the call opening it": (plan) => calls.refine({ plan }),
    "a later round": (plan) => pool.refine({ plan }) && calls.refine({ plan }),
    "its finish": (plan) => pool.refine({ plan }) && calls.refinePlanFinish(plan),
  };
  for (const [name, submit] of Object.entries(naming)) {
    const plan = new usearch.DenseRefinePlan();
    const call = submit(plan);
    plan[Symbol.dispose]();
    assert.notEqual(call.status, Status.Deferred, `a close waits for ${name}`);
    assert(VERDICTS.includes(call.wait().verdict));
  }
  index.insert(1000n, new Float32Array(64));
});

test("A worker may exit while a deferred call opens its plan", async () => {
  const leave = (usearch) => {
    const index = usearch.DenseIndex.initRAM({ metric: usearch.DenseMetric.Euclidean, dimensions: 64 });
    const places = Float32Array.from({ length: 64 * 1000 }, Math.random);
    index.reserve(1000);
    index.insert(
      Array.from({ length: 1000 }, (_, key) => BigInt(key)),
      usearch.RowsView.of(places, 64),
    );
    index.deferred(usearch.Executor.forRAM({ threads: 2 })).refine({ plan: new usearch.DenseRefinePlan() });
    process.exit();
  };
  const code = `(${leave})(require(${JSON.stringify(require.resolve("./dist/cjs/usearch.js"))}))`;
  for (let worker = 0; worker < 4; worker++)
    assert.equal(await new Promise((left) => new Worker(code, { eval: true }).on("exit", left)), 0);
});

test("A sample draws held keys, each placed in three dimensions", () => {
  const index = DenseIndex.initRAM({ metric: DenseMetric.Euclidean, dimensions: 2 });
  index.reserve(4);
  index.insert([1n, 2n, 3n, 4n], rows(2, 1, 0, 0, 1, 1, 1, 2, 2));
  const arena = new Arena();
  const drawn = index.sample(2, arena, { seed: 42 });
  assert(drawn.draws <= 2, "no more draws than wanted");
  for (let draw = 0; draw < drawn.draws; draw++)
    assert(
      [1n, 2n, 3n, 4n].includes(usearch.integerFromKey(usearch.keyAt(drawn.keys, draw))),
      "every draw is a held key",
    );
  if (drawn.draws) assert.equal(drawn.coordinates.columns, 3, "each draw is placed in three dimensions");
  assert.throws(() => index.sample(2, arena, { shown: [1n] }), { code: Status.ShapeMismatch });

  // A deferred sample reads the caller's arrays in place, so it holds them until final.
  const shown = keysFromIntegers(1n);
  const places = new Float32Array([0, 0, 0]);
  const call = index.deferred(EXECUTOR).sample(3, arena, { shown, shownCoordinates: places, focus: [4n] });
  const around = call.wait();
  for (let draw = 0; draw < around.draws; draw++)
    assert.notEqual(usearch.integerFromKey(usearch.keyAt(around.keys, draw)), 1n, "a shown key is never drawn again");
});

test("Late interaction over multi-vector keys", () => {
  const index = DenseIndex.initRAM({ metric: DenseMetric.Inner, dimensions: 4, valuesPerKey: 4 });
  index.reserve(4);
  index.insert([7n, 7n, 8n, 8n], rows(4, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1));

  const documents = index.maxsim(rows(4, 1, 0, 0, 0, 0, 1, 0, 0), 2, 2, new Arena());

  assert.equal(documents.queries, 1, "two token rows make one query");
  assert.deepEqual(documents.offsets, new BigUint64Array([0n, 2n]), "both keys scored");
  assert.equal(documents.required, 2, "both keys were scored");
  assert.equal(usearch.integerFromKey(usearch.keyAt(documents.keys, 0)), 7n);
  const every = index.maxsim(rows(4, 1, 0, 0, 0, 0, 1, 0, 0), 2, 0, new Arena());
  const bounded = index.maxsim(rows(4, 1, 0, 0, 0, 0, 1, 0, 0), 2, 1, new Arena());
  assert(every.get(0).count >= bounded.get(0).count, "a zero wanted lands every key the query scored");
  assert.throws(() => index.maxsim(rows(4, 1, 0, 0, 0, 0, 1, 0, 0), 0, 2, new Arena()), {
    code: Status.ShapeMismatch,
  });
});

test("Sparse products against the indexed vectors", async (t) => {
  const populated = () => {
    const index = DenseIndex.initRAM({ metric: DenseMetric.Inner, dimensions: 4 });
    index.reserve(3);
    index.insert([1n, 2n, 3n], rows(4, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0));
    return index;
  };

  await t.test("every left row emits the pairs the walk scored", () => {
    const products = populated().multiply(rows(4, 1, 0, 0, 0, 0, 1, 0, 0), new Arena());

    assert.equal(products.queries, 2, "one emitted run per left row");
    assert.equal(products.offsets.length, 3, "Arrow offsets close the last row");
    assert.equal(products.offsets[2], BigInt(products.scores.length), "the last offset closes every pair");
    assert(products.scores instanceof Float64Array, "products are doubles");
    assert(products.required >= Number(products.offsets[2]), "the walk scored at least what it kept");

    // Pairs arrive in traversal order, so the first row is searched rather than indexed.
    const first = products.get(0);
    assert(first.count > 0, "the first row emitted at least one pair");
    const columns = [];
    for (let pair = 0; pair < first.count; pair++)
      columns.push(usearch.integerFromKey(usearch.keyAt(first.keys, pair)));
    assert(columns.includes(1n), "the column the first row overlaps is among them");
  });

  await t.test("a pair bound keeps the first pairs each walk scored", () => {
    const products = populated()
      .on(EXECUTOR)
      .multiply(new Float32Array([1, 0, 0, 0]), new Arena(), { wanted: 1 });
    assert.equal(products.get(0).count, 1, "one pair kept");
    assert(products.required >= 1, "however many the walk scored");
  });

  await t.test("a graph frozen under a distance kind is refused", () => {
    const index = DenseIndex.initRAM({ metric: DenseMetric.Euclidean, dimensions: 4 });
    index.reserve(1);
    index.insert(1n, new Float32Array([1, 0, 0, 0]));
    assert.throws(() => index.multiply(new Float32Array([1, 0, 0, 0]), new Arena()), { code: Status.ConfigMismatch });
  });
});

test("Cursors walk every entry once, and keep their index alive", () => {
  const opened = () => {
    const index = DenseIndex.initRAM({ metric: DenseMetric.Euclidean, connectivity: 16, dimensions: 2 });
    index.reserve(3);
    index.insert([1n, 2n, 3n], rows(2, 1, 1, 2, 2, 3, 3));
    return index.cursor();
  };
  const cursor = opened();
  collect(); // nothing but the cursor refers to the index now

  const arena = new Arena();
  const pull = () => cursor.on(EXECUTOR).next(2, arena); // each pull names its executor
  const seen = [];
  for (let batch = pull(); batch.entries; batch = pull()) {
    assert.equal(batch.links, undefined);
    for (let position = 0; position < batch.entries; position++)
      seen.push(usearch.integerFromKey(usearch.keyAt(batch.keys, position)));
  }
  cursor.close();
  cursor.free(); // releasing twice is a no-op
  assert.throws(() => cursor.next(2, arena), { code: Status.Uninitialized });

  const keysAlone = opened().next(3, arena);
  assert.deepEqual([keysAlone.entries, keysAlone.keys.length, keysAlone.links], [3, 3 * usearch.keyBytes, undefined]);

  seen.sort((first, second) => Number(first - second));
  assert.deepEqual(seen, [1n, 2n, 3n]);
});

/** Whether `verb` ran, rather than answering unsupported as the engine does for the verbs it
 *  declares before serving. */
function served(verb) {
  try {
    verb();
    return true;
  } catch (error) {
    if (error.code !== usearch.Status.Unsupported) throw error;
    return false;
  }
}

test("Search streams pull matches lazily", () => {
  const index = DenseIndex.initRAM({ metric: DenseMetric.Euclidean, connectivity: 16, dimensions: 2 });
  index.reserve(3);
  index.insert([1n, 2n, 3n], rows(2, 1, 1, 2, 2, 3, 3));

  let stream;
  if (!served(() => (stream = index.on(EXECUTOR).searchStream(new Float32Array([1, 1]))))) return;
  const arena = new Arena();

  const nearest = stream.next(1, arena);
  assert.deepEqual(nearest.counts, new BigUint64Array([1n]), "one match per pull");
  assert.equal(usearch.integerFromKey(nearest.get(0).keys), 1n, "the nearest comes first");
  assert.deepEqual(
    stream.next(8, arena).counts,
    new BigUint64Array([2n]),
    "the next pull resumes where the first stopped",
  );
  assert.deepEqual(stream.next(8, arena).counts, new BigUint64Array([0n]), "a drained walk writes nothing");
  stream[Symbol.dispose]();
  assert.throws(() => stream.next(8, arena), {
    code: Status.Uninitialized,
  });
});

test("Serialization", async (t) => {
  const indexPath = path.join(os.tmpdir(), "usearch.test.safegraphs");

  t.beforeEach(() => {
    const index = DenseIndex.initRAM({ metric: DenseMetric.Euclidean, connectivity: 16, dimensions: 3 });
    index.reserve(1);
    index.insert(42n, new Float32Array([0.2, 0.6, 0.4]));
    index.on(EXECUTOR).save(indexPath);
  });

  t.afterEach(() => {
    fs.unlinkSync(indexPath);
  });

  await t.test("loadRAM", () => {
    const index = DenseIndex.loadRAM(indexPath, { executor: EXECUTOR });
    const found = index.search(new Float32Array([0.2, 0.6, 0.4]), 10, new Arena()).get(0);

    assert.equal(index.describe().size, 1);
    assert.deepEqual(found.keys, usearch.keyFromInteger(42n));
    assertAlmostEqual(found.scores[0], 0);
  });

  await t.test("viewRAM serves the checkpoint read-only", () => {
    let index;
    if (!served(() => (index = DenseIndex.viewRAM(indexPath)))) return;

    assert.deepEqual(
      index.search(new Float32Array([0.2, 0.6, 0.4]), 1, new Arena()).get(0).keys,
      usearch.keyFromInteger(42n),
    );
    assert.throws(() => index.insert(43n, new Float32Array([0.2, 0.6, 0.4])), { code: Status.ReadOnly });
  });

  await t.test("viewNVME resolves keys only through its key table", () => {
    const drives = Executor.forNVME({ threads: 1 });
    const keyed = DenseIndex.viewNVME(indexPath, { executor: drives, keyTableLimit: Number.MAX_SAFE_INTEGER });
    assert.equal(keyed.on(drives).count(42n), 1);
    const keyless = DenseIndex.viewNVME(indexPath, { executor: drives });
    assert.throws(() => keyless.on(drives).count(42n), { code: Status.Unsupported });
  });

  await t.test("metadataRead", () => {
    assert.deepEqual(DenseIndex.metadataRead(indexPath), {
      metric: DenseMetric.Euclidean,
      quantization: DType.BF16,
      dimensions: 3,
      connectivity: 16,
    });
  });
});

test("Serialization through memory", async (t) => {
  const index = DenseIndex.initRAM({ metric: DenseMetric.Euclidean, connectivity: 16, dimensions: 3 });
  index.reserve(1);
  index.insert(42n, new Float32Array([0.2, 0.6, 0.4]));

  const monolith = index.on(EXECUTOR).saveBuffer(new Arena());
  assert(monolith instanceof usearch.Monolith && monolith.bytes.length > 0, "the monolith uses its arena");

  await t.test("loadRAMBuffer", () => {
    const restored = DenseIndex.loadRAMBuffer(monolith, { executor: EXECUTOR });

    assert.equal(restored.describe().size, 1);
    assert.deepEqual(
      restored.search(new Float32Array([0.2, 0.6, 0.4]), 1, new Arena()).get(0).keys,
      usearch.keyFromInteger(42n),
    );
  });

  await t.test("metadataReadBuffer", () => {
    assert.deepEqual(DenseIndex.metadataReadBuffer(monolith.bytes), {
      metric: DenseMetric.Euclidean,
      quantization: DType.BF16,
      dimensions: 3,
      connectivity: 16,
    });
  });
});

test("Mini-float quantization types", async (t) => {
  for (const quantization of [DType.E5M2, DType.E4M3, DType.E3M2, DType.E2M3]) {
    await t.test(`insert and search with ${quantization}`, (t) => {
      const index = initRAMOrSkip(t, { metric: DenseMetric.Angular, dimensions: 64, quantization });
      if (!index) return;
      const vector = new Float32Array(64);
      for (let position = 0; position < 64; position++) vector[position] = position * 0.1;
      index.reserve(1);
      index.insert(1n, vector);

      assert.equal(usearch.integerFromKey(index.search(vector, 1, new Arena()).get(0).keys), 1n);
    });
  }
});

test("A scan scores every entry exactly, so each query finds itself first", () => {
  const index = DenseIndex.initRAM({ dimensions: 4 });
  const stored = rows(4, 1, 0, 0, 0, 0, 1, 0, 0, 1, 1, 0, 0);
  index.reserve(3);
  index.insert([1n, 2n, 3n], stored);
  const matches = index.search(stored, 3, new Arena(), { traversal: usearch.Traversal.Scan });
  for (let query = 0; query < 3; query++)
    assert.equal(usearch.integerFromKey(usearch.keyAt(matches.get(query).keys, 0)), BigInt(query + 1));
  assert.throws(() => index.search(stored, 3, new Arena(), { traversal: "sweep" }), {
    code: Status.InvalidArgument,
  });
});

test("Input dtypes beyond the four a TypedArray spells", async (t) => {
  await t.test("packed bits reach a Hamming index as u1x8", (t) => {
    const index = initRAMOrSkip(t, { metric: DenseMetric.Hamming, dimensions: 64, quantization: DType.U1x8 });
    if (!index) return;
    const packed = new Uint8Array([0b10101010, 0, 0, 0, 0, 0, 0, 0, 0b10101011, 0, 0, 0, 0, 0, 0, 0]);
    index.reserve(2);
    index.insert([1n, 2n], RowsView.of(packed, 64, DType.U1x8));

    const found = index.search(RowsView.of(packed.subarray(0, 8), 64, DType.U1x8), 2, new Arena()).get(0);
    assert.equal(usearch.integerFromKey(usearch.keyAt(found.keys, 0)), 1n);
    assertAlmostEqual(found.scores[0], 0, 1e-3);
    assertAlmostEqual(found.scores[1], 1, 1e-3);
  });

  await t.test("bf16 rows travel as a Uint16Array with their kind named", () => {
    const index = DenseIndex.initRAM({ metric: DenseMetric.Angular, dimensions: 4, quantization: DType.BF16 });
    // The bf16 encoding of 1.0 is 0x3f80.
    const row = RowsView.of(new Uint16Array([0x3f80, 0x3f80, 0x3f80, 0x3f80]), 4, DType.BF16);
    index.reserve(1);
    index.insert(1n, row);

    assert.equal(usearch.integerFromKey(index.search(row, 1, new Arena()).get(0).keys), 1n);
    assert.deepEqual(
      index.get(1n, new Arena(), { dtype: DType.BF16 }).data,
      new Uint16Array([0x3f80, 0x3f80, 0x3f80, 0x3f80]),
    );
  });

  await t.test("a Uint16Array without a named kind is refused", () => {
    const index = DenseIndex.initRAM({ metric: DenseMetric.Euclidean, dimensions: 4 });
    index.reserve(1);
    assert.throws(() => index.insert(1n, new Uint16Array([1, 2, 3, 4])), {
      code: Status.UnknownKind,
    });
  });

  await t.test("f64 rows keep their width on the way in, though no index stores them so", () => {
    for (const quantization of [DType.F64, DType.F32])
      assert.throws(() => DenseIndex.initRAM({ metric: DenseMetric.Euclidean, dimensions: 2, quantization }), {
        code: Status.UnknownKind,
      });
    const index = DenseIndex.initRAM({ metric: DenseMetric.Euclidean, dimensions: 2 });
    index.reserve(1);
    index.insert(1n, new Float64Array([10, 20]));

    const { scores } = index.search(new Float64Array([10, 20]), 1, new Arena()).get(0);
    assertAlmostEqual(scores[0], 0, 1e-9);
  });

  await t.test(
    "f16 rows travel as a Float16Array where the runtime has one",
    { skip: typeof Float16Array !== "function" },
    (t) => {
      const index = initRAMOrSkip(t, { metric: DenseMetric.Euclidean, dimensions: 2, quantization: DType.F16 });
      if (!index) return;
      index.reserve(1);
      index.insert(2n, new Float16Array([30, 40]));

      assert.deepEqual(index.get(2n, new Arena(), { dtype: DType.F16 }).data, new Float16Array([30, 40]));
    },
  );
});

test("Rows are checked against the array that holds them", async (t) => {
  const index = DenseIndex.initRAM({ metric: DenseMetric.Euclidean, dimensions: 8 });
  index.reserve(8);

  await t.test("a row narrower than the index is refused, not read past", () => {
    assert.throws(() => index.insert(42n, new Float32Array([0.2, 0.6, 0.4])), { code: Status.ShapeMismatch });
    assert.throws(() => index.search(new Float32Array([0.2, 0.6, 0.4]), 1, new Arena()), {
      code: Status.ShapeMismatch,
    });
  });

  await t.test("a run claiming more rows than its array holds is refused before it crosses", () => {
    const overreaching = new RowsView(new Float32Array(8), 2, 8, 32, DType.F32);
    assert.throws(() => index.insert([1n, 2n], overreaching), {
      code: Status.ShapeMismatch,
    });
  });

  await t.test("an array that splits into no whole rows is refused", () => {
    assert.throws(() => RowsView.of(new Float32Array(5), 2), {
      code: Status.ShapeMismatch,
    });
  });
});

test("GPUs answer to their names", () => {
  assert.throws(() => usearch.deviceFromName("cuda:0\0"), { code: Status.InvalidArgument });
  assert.throws(() => usearch.deviceFromName("cuda"), { code: Status.InvalidArgument });
  assert.throws(() => usearch.deviceFromName("cuda:4096"), { code: Status.Device });
  const { GPUVendor, Library } = usearch;
  const runtimes = { [GPUVendor.NVIDIA]: "cuda", [GPUVendor.AMD]: "rocm", [GPUVendor.Apple]: "metal" };
  Library.gpuDevices.forEach((device, position) => {
    assert(device.memoryBytes > 0 && device.name.length > 0);
    assert.equal(usearch.deviceFromName(`${runtimes[device.vendor]}:${device.vendorOrdinal}`), position);
  });
});

test("Residency factories", async (t) => {
  await t.test("a direct construction is refused", () => {
    assert.throws(() => new Executor(), {
      code: Status.InvalidArgument,
    });
    assert.throws(() => new DenseIndex(), {
      code: Status.InvalidArgument,
    });
  });

  await t.test("a count that is not a whole number at or above zero is refused, never cast", () => {
    const refusal = { code: Status.InvalidArgument };
    assert.throws(() => Executor.forRAM({ threads: -1 }), refusal);
    assert.throws(() => Executor.forRAM({ threads: 2.5 }), refusal);
    assert.throws(() => Executor.forRAM({ threads: Infinity }), refusal);
    assert.throws(() => Executor.forRAM({ threads: NaN }), refusal);
    assert.throws(() => Executor.forRAM({ threads: "2" }), {
      code: Status.InvalidArgument,
    });
  });

  await t.test("an NVMe executor opens the engine it names", () => {
    Executor.forNVME({ threads: 1, nvmeClass: "posix" }).free();
    assert.throws(() => Executor.forNVME({ nvmeClass: "unrecognized" }), { code: Status.InvalidArgument });
  });

  await t.test("every executor and index is an instance of its class", () => {
    assert(EXECUTOR instanceof Executor);
    assert(DenseIndex.initRAM({ dimensions: 2 }) instanceof DenseIndex);
  });
});

test("Arenas hold every output whose length scales with the call", async (t) => {
  const index = DenseIndex.initRAM({ metric: DenseMetric.Inner, dimensions: 4 });
  index.reserve(2);
  index.insert([1n, 2n], rows(4, 1, 0, 0, 0, 0, 1, 0, 0));

  await t.test("each arena keeps its own call's outputs, past the collector", () => {
    const first = index.get(1n, new Arena());
    const second = index.on(EXECUTOR).get(2n, new Arena(EXECUTOR, usearch.Residency.RAM));
    collect();
    assert.deepEqual(first.data, new Float32Array([1, 0, 0, 0]));
    assert.deepEqual(second.data, new Float32Array([0, 1, 0, 0]));
  });

  await t.test("a reused arena serves each call in turn", () => {
    const arena = new Arena();
    let latest;
    for (const key of [1n, 2n, 1n]) {
      latest = index.get(key, arena);
      assert.equal(latest.rows, 1);
    }
    assert.deepEqual(latest.data, new Float32Array([1, 0, 0, 0]));
  });

  await t.test("the next call on an arena detaches the views of the one before", () => {
    const arena = new Arena();
    const earlier = index.get(1n, arena).data;
    assert.equal(earlier.buffer.detached, false);
    const later = index.get(2n, arena).data;
    assert.equal(earlier.buffer.detached, true, "a rewound view throws rather than reads new rows");
    assert.equal(earlier.length, 0);
    assert.throws(() => index.search(new Float32Array(3), 1, arena), { code: Status.ShapeMismatch });
    assert.deepEqual(later, new Float32Array([0, 1, 0, 0]), "a refused call leaves the outputs readable");
    arena.free();
    assert.equal(later.buffer.detached, true, "a freed arena detaches every view still held");
    const closing = new Arena();
    const last = index.get(1n, closing).data;
    closing.close();
    assert.equal(last.buffer.detached, true, "a closed arena detaches every view still held");
  });

  await t.test("a freed arena is refused by every later call", () => {
    const arena = new Arena();
    index.get(1n, arena);
    arena.free();
    arena.free(); // freeing twice is a no-op
    assert.throws(() => index.get(1n, arena), { code: Status.Uninitialized });
  });

  await t.test("an arena outlives the free of its executor", () => {
    const executor = Executor.forRAM({ threads: 1 });
    const arena = new Arena(executor, usearch.Residency.RAM);
    executor.free();
    arena.free();
    assert.throws(() => index.get(1n, arena), { code: Status.Uninitialized });
  });

  await t.test("a closed or freed arena views no output of an earlier deferred call", () => {
    for (const release of ["close", "free"]) {
      const arena = new Arena();
      const call = index.deferred(EXECUTOR).get(1n, arena);
      EXECUTOR.drain();
      arena[release]();
      assert.throws(() => call.wait(), { code: Status.Uninitialized });
    }
  });

  await t.test("a deferred call views no output of an arena a later call took", () => {
    const arena = new Arena();
    const earlier = index.deferred(EXECUTOR).get(1n, arena);
    EXECUTOR.drain();
    const later = index.deferred(EXECUTOR).get(2n, arena);
    assert.throws(() => earlier.wait(), { code: Status.Contended });
    assert.deepEqual(later.wait().data, new Float32Array([0, 1, 0, 0]));
  });

  await t.test("an arena answers the residency it was made with", () => {
    assert.equal(new Arena().residency, usearch.Residency.RAM);
    assert.equal(new Arena(EXECUTOR, usearch.Residency.RAM).residency, usearch.Residency.RAM);
    assert.throws(() => new Arena(EXECUTOR), { code: Status.InvalidArgument });
    assert.throws(() => new Arena({}), {
      code: Status.InvalidArgument,
    });
    assert.throws(() => new Arena(EXECUTOR, usearch.Residency.VRAM), { code: Status.Device });
    assert.throws(() => new Arena(EXECUTOR, "disk"), { code: Status.InvalidArgument });
  });

  await t.test("outputs the host may not read are refused rather than viewed", (t) => {
    let gpu, device;
    try {
      gpu = Executor.forVRAM({ devices: [0] });
      device = DenseIndex.initVRAM({ metric: DenseMetric.Inner, dimensions: 4 }, [0]);
    } catch {
      return t.skip("no GPU device");
    }
    device.on(gpu).reserve(1);
    device.on(gpu).insert(1n, rows(4, 1, 0, 0, 0));
    const pinned = new Arena(gpu, usearch.Residency.RAM);
    assert.equal(gpu.residency, usearch.Residency.VRAM);
    assert.equal(pinned.residency, usearch.Residency.RAM);
    const landed = device.on(gpu).search(rows(4, 1, 0, 0, 0), 1, pinned);
    assert.deepEqual(landed.get(0).keys, keysFromIntegers(1n));
    const stranger = device.on(Executor.forVRAM({ devices: [0] }));
    assert.throws(() => stranger.search(rows(4, 1, 0, 0, 0), 1, pinned), { code: Status.Device });
    assert.deepEqual(landed.get(0).keys, keysFromIntegers(1n), "a refusal leaves the last call's views");
    pinned.free();
    assert.throws(() => stranger.search(rows(4, 1, 0, 0, 0), 1, pinned), { code: Status.Uninitialized });
    const arena = new Arena(gpu, usearch.Residency.VRAM);
    assert.equal(arena.residency, usearch.Residency.VRAM);
    if (process.platform === "darwin") return t.skip("Apple's memory is host-readable");
    assert.throws(() => device.on(gpu).search(rows(4, 1, 0, 0, 0), 1, arena), {
      code: Status.Device,
      message: "the outputs are memory the host may not read",
    });
    arena.free();
  });

  await t.test("the exported kind decides the element type and the byte count", () => {
    assert(index.get(1n, new Arena(), { dtype: DType.F64 }).data instanceof Float64Array);
    assert.throws(
      () => index.get(1n, new Arena(), { dtype: DType.U1x8 }),
      { code: Status.ShapeMismatch },
      "four dimensions fill half a byte, which a packed export refuses",
    );
    assert.equal(index.get(3n, new Arena()).data.length, 0, "an absent key exports nothing");
  });
});

/** What a ranked run holds, read out of its arena so two runs compare by content. */
function contents(matches) {
  return { keys: matches.keys, scores: matches.scores, counts: matches.counts, columns: matches.columns };
}

test("Receivers choose where a verb runs, and the verb stays the same", async (t) => {
  const index = DenseIndex.initRAM({ metric: DenseMetric.Euclidean, connectivity: 16, dimensions: 3 });
  index.reserve(2);
  index.insert([42n, 43n], rows(3, 0.2, 0.6, 0.4, 0.9, 0.1, 0.1));
  const query = new Float32Array([0.2, 0.6, 0.4]);

  await t.test("the calling thread and two executors return the same matches", () => {
    const solo = Executor.forRAM({ threads: 1 });
    const here = contents(index.search(query, 2, new Arena()));
    assert.deepEqual(contents(index.on(solo).search(query, 2, new Arena())), here);
    assert.deepEqual(contents(index.on(EXECUTOR).search(query, 2, new Arena())), here);
    solo.free();
  });

  await t.test("a receiver refuses an executor that is not one", () => {
    assert.throws(() => index.on({}).count(42n), {
      code: Status.InvalidArgument,
    });
  });

  await t.test("an executor answers where it computes, once closed too", () => {
    const executor = Executor.forRAM({ threads: 1 });
    assert.equal(executor.residency, usearch.Residency.RAM);
    executor.close();
    assert.equal(executor.residency, usearch.Residency.RAM);
  });

  await t.test("a freed executor is refused rather than read as the calling thread", () => {
    const executor = Executor.forRAM({ threads: 1 });
    assert.equal(index.on(executor).count(42n), 1, "lookups run on the executor they are handed");
    executor.free();
    executor.free(); // freeing twice is a no-op
    assert.throws(() => index.on(executor).get(42n, new Arena()), {
      code: Status.Uninitialized,
    });
    assert.throws(() => new Arena(executor, usearch.Residency.RAM), { code: Status.Uninitialized });
  });
});

test("Deferred calls", async (t) => {
  const index = DenseIndex.initRAM({ metric: DenseMetric.Euclidean, connectivity: 16, dimensions: 3 });
  index.reserve(2);
  index.insert([42n, 43n], rows(3, 0.2, 0.6, 0.4, 0.9, 0.1, 0.1));
  const query = new Float32Array([0.2, 0.6, 0.4]);

  await t.test("a submission is deferred or already final, and awaiting it answers its result", async () => {
    const executor = Executor.forRAM();
    const call = index.deferred(executor).search(query, 2, new Arena());
    assert(call instanceof usearch.Deferred);
    assert([Status.Deferred, Status.Success].includes(call.status), "pool thread 0 may finish it first");

    const matches = await call;
    assert.equal(call.status, Status.Success);
    assert.deepEqual(
      contents(matches),
      contents(index.search(query, 2, new Arena())),
      "the same matches the calling thread finds",
    );
    assert.equal(call.wait(), matches, "waiting again answers the cached result");
    assert.equal(await call, matches, "and so does awaiting again");
    executor.free();
  });

  await t.test("every verb a deferred receiver offers answers what its blocking twin does", async () => {
    // An executor runs one call at a time, so each deferred call takes its own.
    const executors = Array.from({ length: 5 }, () => Executor.forRAM());
    const [counting, describing, auditing, getting, refining] = executors.map((own) => index.deferred(own));
    const calls = {
      count: counting.count(42n),
      describe: describing.describe(),
      health: auditing.health(),
      get: getting.get(43n, new Arena()),
      refine: refining.refine(),
    };
    assert.equal(await calls.count, 1);
    assert.deepEqual(await calls.describe, index.describe());
    const health = await calls.health;
    assert.deepEqual([health.audited, health.reachable], [2, 2]);
    assert(health.depthFromRoot >= 1, "a health check reaches at least one depth");
    const stored = (await calls.get).data;
    [0.9, 0.1, 0.1].forEach((expected, column) => assertAlmostEqual(stored[column], expected, 2 ** -7));
    assert.equal((await calls.refine).changed, 0);
    executors.forEach((own) => own.free());
  });

  await t.test("a failure arrives through wait and await alike, as the same error", async () => {
    const executor = Executor.forRAM();
    const call = index.deferred(executor).insert(44n, new Float32Array([0.2, 0.6]));
    let thrown;
    try {
      call.wait();
    } catch (error) {
      thrown = error;
    }
    assert.equal(thrown.code, Status.ShapeMismatch);
    assert.equal(call.status, Status.ShapeMismatch);
    await assert.rejects(
      async () => await call,
      (error) => error === thrown,
    );
    executor.free();
  });

  await t.test("a deferred call uses its arena until final, and the next call reuses it", () => {
    const executor = Executor.forRAM();
    const arena = new Arena();
    const call = index.deferred(executor).search(query, 2, arena);
    // Whether a call meets the held arena depends on timing here; the C suite checks contention.
    const matches = call.wait();
    assert.deepEqual(matches.counts, new BigUint64Array([2n]), "the held call lands its matches in the arena");
    assert.equal(index.search(query, 1, arena).columns, 1, "the arena serves the next call once the first is final");
    executor.free();
  });

  await t.test("freeing an arena waits for the deferred call writing it", () => {
    const executor = Executor.forRAM();
    const arena = new Arena();
    const call = index.deferred(executor).search(query, 2, arena);
    arena.free();
    assert.equal(call.status, Status.Success, "the free waited for the call");
    executor.free();
  });

  await t.test("a dropped call keeps its inputs alive until it runs", () => {
    const executor = Executor.forRAM();
    const target = DenseIndex.initRAM({ metric: DenseMetric.Euclidean, dimensions: 3 });
    target.reserve(1);
    (() => target.deferred(executor).insert(7n, new Float32Array([1, 2, 3])))();
    collect();
    executor.drain();
    assert.deepEqual(target.get(7n, new Arena()).data, new Float32Array([1, 2, 3]));
    executor.free();
  });

  await t.test("disposing a call waits for it, as `using` does at the end of its block", () => {
    const executor = Executor.forRAM();
    const call = index.deferred(executor).count(43n);
    call[Symbol.dispose]();
    assert.equal(call.status, Status.Success);
    assert.equal(call.wait(), 1);
    executor.free();
  });
});

test("Traversal telemetry", async (t) => {
  const populated = () => {
    const index = DenseIndex.initRAM({ metric: DenseMetric.Euclidean, connectivity: 16, dimensions: 4 });
    const keys = [];
    const values = [];
    for (let entry = 0; entry < 64; entry++) {
      keys.push(BigInt(entry));
      values.push(entry, entry + 1, entry + 2, entry + 3);
    }
    index.reserve(64);
    index.insert(keys, rows(4, ...values));
    return index;
  };

  const assertCounters = (stats, note) => {
    for (const counter of ["visitedMembers", "computedDistances", "restarts", "missingHints", "seedingDistances"]) {
      assert(Number.isInteger(stats[counter]) && stats[counter] >= 0, `${note}: ${counter} is a whole count`);
    }
  };

  await t.test("every walking verb reports into the reading it is given", () => {
    const index = populated();
    for (const [verb, run] of [
      ["insert", (stats) => index.insert(99n, new Float32Array([1, 2, 3, 4]), { stats })],
      ["refine", (stats) => index.on(EXECUTOR).refine({ expansionFactor: 64, stats })],
      ["search", (stats) => index.search(new Float32Array([7, 8, 9, 10]), 4, new Arena(), { stats })],
    ]) {
      const stats = new usearch.DenseTraversalStats();
      run(stats);
      assertCounters(stats, verb);
    }
  });

  await t.test("a deferred call reports into its reading once it settles", async () => {
    const executor = Executor.forRAM();
    const stats = new usearch.DenseTraversalStats();
    const call = populated()
      .deferred(executor)
      .search(new Float32Array([7, 8, 9, 10]), 4, new Arena(), { stats });
    assert.deepEqual(
      { ...stats },
      { visitedMembers: 0, computedDistances: 0, restarts: 0, missingHints: 0, seedingDistances: 0 },
    );
    await call;
    assert(stats.computedDistances > 0, "the walk it paid for lands with its result");
    executor.free();
  });

  await t.test("one reading holds the last call, not the sum of them", () => {
    const index = populated();
    const query = new Float32Array([7, 8, 9, 10]);
    const once = new usearch.DenseTraversalStats();
    index.search(query, 4, new Arena(), { stats: once });

    const reused = new usearch.DenseTraversalStats();
    index.search(query, 4, new Arena(), { stats: reused });
    index.search(query, 4, new Arena(), { stats: reused });
    assert.deepEqual({ ...reused }, { ...once });
  });

  await t.test("accumulate folds one reading into another", () => {
    const total = new usearch.DenseTraversalStats();
    const reading = new usearch.DenseTraversalStats();
    reading.visitedMembers = 5;
    reading.computedDistances = 11;
    reading.restarts = 1;
    reading.missingHints = 3;
    reading.seedingDistances = 2;
    total.accumulate(reading);
    total.accumulate(reading);
    assert.deepEqual(
      { ...total },
      { visitedMembers: 10, computedDistances: 22, restarts: 2, missingHints: 6, seedingDistances: 4 },
    );
  });
});

test("Reachability audits", () => {
  const index = DenseIndex.initRAM({ metric: DenseMetric.Euclidean, dimensions: 2 });
  index.reserve(2);
  index.insert([1n, 2n], rows(2, 1, 1, 2, 2));
  const health = index.on(EXECUTOR).health();
  assert.deepEqual([health.audited, health.reachable], [2, 2]);
  assert(health.depthFromRoot >= 1, "a health check reaches at least one depth");
  assert.deepEqual([health.unreachedIslands, health.components], [0, 1], "two linked entries form one component");
});

// region Modalities

/** The mask each modality's members are compiled by, beside the CMake list that selects them. */
const MEMBER_LISTS = new Map([
  [usearch.ShapesMetric, [usearch.Library.shapesMetricsCompiled, "USEARCH_SHAPES_METRICS"]],
  [usearch.SequenceMetric, [usearch.Library.sequenceMetricsCompiled, "USEARCH_SEQUENCE_METRICS"]],
  [usearch.GeospatialRelation, [usearch.Library.geospatialRelationsCompiled, "USEARCH_GEOSPATIAL_RELATIONS"]],
]);

/** Why this build cannot serve `member` of `members`, or any of them when `member` is absent;
 *  null when it can. */
function builtWithout(members, member) {
  const [mask, list] = MEMBER_LISTS.get(members);
  if (member === undefined) return mask ? null : `built without ${list}`;
  // A numeric enum holds the library's value; a spelled one lists members in value order from one.
  const value = typeof member === "number" ? member : Object.values(members).indexOf(member) + 1;
  if ((mask >> BigInt(value)) & 1n) return null;
  return `built without ${typeof member === "number" ? members[member].toLowerCase() : member} in ${list}`;
}

/** Skips `t` when this build cannot serve `member` of `members`, answering whether it did. */
function skippedWithout(t, members, member) {
  const reason = builtWithout(members, member);
  if (reason) t.skip(reason);
  return reason !== null;
}

/** A seeded generator, so every modality's random batch repeats run to run. */
function seeded(seed) {
  let state = seed >>> 0 || 1;
  return () => (state = (Math.imul(state, 1664525) + 1013904223) >>> 0) / 2 ** 32;
}

/** The three basic modalities, each with why this build cannot serve its bare `initRAM()`, its
 *  plans, and a way to fill a batch of random entries. */
const MODALITIES = {
  SequenceIndex: {
    type: usearch.SequenceIndex,
    missing: builtWithout(usearch.SequenceMetric, usearch.SequenceMetric.UTF8Containment),
    plans: [usearch.SequenceRefinePlan, usearch.SequenceReshardPlan],
    entries(count, seed) {
      const random = seeded(seed);
      return Array.from({ length: count }, () =>
        Uint8Array.from({ length: 8 + Math.floor(random() * 9) }, () => 97 + Math.floor(random() * 26)),
      );
    },
  },
  ShapesIndex: {
    type: usearch.ShapesIndex,
    missing: builtWithout(usearch.ShapesMetric, usearch.ShapesMetric.Chamfer),
    plans: [usearch.ShapesRefinePlan, usearch.ShapesReshardPlan],
    entries(count, seed) {
      const random = seeded(seed);
      return Array.from({ length: count }, () =>
        Float32Array.from({ length: 3 * (4 + Math.floor(random() * 9)) }, () => random()),
      );
    },
  },
  GeospatialIndex: {
    type: usearch.GeospatialIndex,
    missing: builtWithout(usearch.GeospatialRelation),
    plans: [usearch.GeospatialRefinePlan, usearch.GeospatialReshardPlan],
    entries(count, seed) {
      const random = seeded(seed);
      return usearch.observationsOf(
        Array.from({ length: count }, () => ({
          latitudeDegrees: random() * 120 - 60,
          longitudeDegrees: random() * 360 - 180,
        })),
      );
    },
  },
};

/** A host index of `modality` with `count` random entries under consecutive keys from `first`. */
function built(modality, count, first = 0, seed = 0) {
  const index = modality.type.initRAM();
  if (count) {
    const keys = BigUint64Array.from({ length: count }, (_, position) => BigInt(first + position));
    index.on(EXECUTOR).insert(keys, modality.entries(count, seed + 1));
  }
  return index;
}

for (const [name, modality] of Object.entries(MODALITIES)) {
  const skip = modality.missing ?? false;

  test(`${name}: direct construction is refused`, () => {
    assert.throws(() => new modality.type(), { code: Status.InvalidArgument });
  });

  test(`${name}: initRAM without the default member is unsupported`, (t) => {
    if (!modality.missing) return t.skip("built with the default member");
    assert.throws(() => modality.type.initRAM(), { code: Status.Unsupported });
  });

  test(`${name}: a fresh host index starts empty on a CPU class`, { skip }, () => {
    const described = modality.type.initRAM().describe();
    assert.equal(described.size, 0);
    assert.notEqual(described.cpuClass, "unknown");
    assert.equal(described.gpuClass, "unknown");
  });

  test(`${name}: a VRAM index opens or surfaces the library's status`, () => {
    try {
      assert.notEqual(modality.type.initVRAM({}, [0]).describe().gpuClass, "unknown");
    } catch (error) {
      assert(Object.values(Status).includes(error.code), "the refusal holds a library status");
      assert.notEqual(error.code, Status.Success);
    }
  });

  test(`${name}: counts, contains and gets what it holds`, { skip }, () => {
    const index = built(modality, 8);
    assert.equal(index.count(3n).entries, 1);
    assert.equal(index.contains(3n), true);
    assert.equal(index.contains(99n), false);
    assert.equal(index.deferred(EXECUTOR).count(3n).wait().entries, 1, "a deferred count lands the same");
  });

  test(`${name}: a checkpoint round-trips through a path and through memory`, { skip }, () => {
    const index = built(modality, 16);
    const file = path.join(os.tmpdir(), `usearch.test.${name}.safegraphs`);
    try {
      index.on(EXECUTOR).save(file);
      const loaded = modality.type.loadRAM(file);
      assert.equal(loaded.describe().size, 16);
      assert.equal(loaded.count(5n).entries, 1);
      assert.equal(modality.type.metadataRead(file).connectivity, index.describe().metadata.connectivity);
      // The engine maps no basic checkpoint in place yet, and says so.
      if (served(() => modality.type.viewRAM(file).free())) {
        const viewed = modality.type.viewRAM(file);
        assert.equal(viewed.describe().size, 16, "a view serves the same entries");
        assert.throws(() => viewed.clear(), { code: Status.ReadOnly });
      }
    } finally {
      fs.unlinkSync(file);
    }
    const monolith = index.on(EXECUTOR).saveBuffer(new Arena());
    assert.equal(modality.type.loadRAMBuffer(monolith).describe().size, 16);
    assert.equal(modality.type.metadataReadBuffer(monolith).connectivity, index.describe().metadata.connectivity);
  });

  test(`${name}: a refine reports a round over every entry`, { skip }, () => {
    const index = built(modality, 64);
    const report = index.on(EXECUTOR).refine();
    assert(VERDICTS.includes(report.verdict));
    assert(report.changed <= report.reselected);
    assert.equal(report.reachability.audited, 64);
    assert(index.contains(17n));
    assert.equal(index.on(EXECUTOR).health().audited, 64);
  });

  test(`${name}: a refine plan runs to its end and finishes once`, { skip }, () => {
    const index = built(modality, 64);
    const plan = new modality.plans[0]();
    assert.equal(plan.phase, "none");
    index.on(EXECUTOR).refine({ plan });
    assert.equal(plan.phase, "done");
    assert.equal(index.on(EXECUTOR).refinePlanFinish(plan).reachability.audited, 64);
    assert.throws(() => index.on(EXECUTOR).refinePlanFinish(plan), { code: Status.InvalidArgument });
  });

  test(`${name}: a refine plan needs an executor`, { skip }, () => {
    const index = built(modality, 0);
    assert.throws(() => index.refine({ plan: new modality.plans[0]() }), { code: Status.InvalidArgument });
  });

  test(`${name}: a reshard gathers every source into the target`, { skip }, () => {
    const first = built(modality, 32);
    const donors = [1, 2].map((seed) => built(modality, 32, 32 * seed, seed));
    const report = first.on(EXECUTOR).reshard([first, ...donors], [first]);
    assert(VERDICTS.includes(report.verdict));
    assert.equal(first.describe().size, 96);
    assert.deepEqual([first.contains(40n), first.contains(80n)], [true, true]);
    assert.deepEqual(
      donors.map((donor) => donor.describe().size),
      [0, 0],
    );
  });

  test(`${name}: a reshard cuts one source into several targets`, { skip }, () => {
    const source = built(modality, 64);
    const targets = [0, 1].map(() => modality.type.initRAM());
    source.on(EXECUTOR).reshard([source], targets, { seed: 7 });
    const sizes = targets.map((target) => target.describe().size);
    assert.equal(sizes[0] + sizes[1], 64);
    assert(
      sizes.every((size) => size > 0),
      "every target takes a part",
    );
    assert.equal(source.describe().size, 0);
  });

  test(`${name}: a cut runs through a plan and a deferred finish`, { skip }, () => {
    const source = built(modality, 64);
    const targets = [0, 1].map(() => modality.type.initRAM());
    const plan = new modality.plans[1]();
    source.on(EXECUTOR).reshard([source], targets, { plan });
    assert.equal(plan.phase, "done");
    assert.equal(targets[0].describe().size + targets[1].describe().size, 64);
    assert(VERDICTS.includes(source.deferred(EXECUTOR).reshardPlanFinish(plan).wait().verdict));
  });

  test(`${name}: a recut of one handle is unsupported`, { skip }, () => {
    const index = built(modality, 16);
    assert.throws(() => index.on(EXECUTOR).reshard([index], [index]), { code: Status.Unsupported });
    assert.equal(index.describe().size, 16);
  });

  test(`${name}: malformed lists are refused and move nothing`, { skip }, () => {
    const first = built(modality, 8);
    const second = built(modality, 8, 8, 1);
    assert.throws(() => first.on(EXECUTOR).reshard([], [first]), { code: Status.InvalidArgument });
    assert.throws(() => first.on(EXECUTOR).reshard([first, first], [first]), { code: Status.InvalidArgument });
    assert.throws(() => first.on(EXECUTOR).reshard([first], [second]), { code: Status.ConfigMismatch });
    assert.throws(() => first.on(EXECUTOR).reshard([first, EXECUTOR], [first]), { code: Status.InvalidArgument });
    assert.deepEqual([first.describe().size, second.describe().size], [8, 8]);
  });
}

test("SequenceIndex: each sequence finds itself, and comes back folded", (t) => {
  if (skippedWithout(t, usearch.SequenceMetric, usearch.SequenceMetric.UTF8Containment)) return;
  const { SequenceIndex, SequenceMetric } = usearch;
  const index = SequenceIndex.initRAM({ metric: SequenceMetric.UTF8Containment });
  assert.equal(index.describe().metadata.metric, SequenceMetric.UTF8Containment);
  assert.equal(index.describe().metadata.classes, 0);
  assert.deepEqual(Object.values(SequenceMetric), ["protein-alignment", "dna-overlap", "utf8-containment"]);
  index.insert([1n, 2n, 3n], ["kitten", new TextEncoder().encode("sitting"), "mitten"]);
  assert.equal(index.describe().size, 3);
  const matches = index.search(["SITTING"], 1, new Arena());
  const { keys, scores } = matches.get(0);
  assert.equal(usearch.integerFromKey(keys), 2n);
  assert.equal(scores[0], 0);
  const stored = index.get(2n, new Arena());
  assert.equal(stored.entries, 1);
  assert.equal(new TextDecoder().decode(stored.get(0)), "sitting");
  assert.deepEqual(index.count(2n), { entries: 1, totalBytes: 7, largestBytes: 7 });
});

/** Row-major 256 × 256 similarities, `self` on the diagonal of A, C, G and T, and `similar` between
 *  A and G. */
function nucleotideSimilarities(self, similar) {
  const similarities = new Int8Array(256 * 256);
  for (const letter of "ACGT") similarities[letter.charCodeAt(0) * 257] = self;
  similarities["A".charCodeAt(0) * 256 + "G".charCodeAt(0)] = similar;
  similarities["G".charCodeAt(0) * 256 + "A".charCodeAt(0)] = similar;
  return similarities;
}

test("SequenceIndex: a DNA overlap finds the read a query reverse-complements", (t) => {
  if (skippedWithout(t, usearch.SequenceMetric, usearch.SequenceMetric.DNAOverlap)) return;
  const { SequenceIndex, SequenceMetric } = usearch;
  const index = SequenceIndex.initRAM({ metric: SequenceMetric.DNAOverlap });
  index.insert(
    [1n, 2n, 3n],
    ["ACGTTGCAAGGCTTAACCGGTTACGATCGA", "GGCTTAACCGGTTACGATCGATTTGCAGCA", "TTTTTTTTTTTTTTTTTTTTTTTTTTTTTT"],
  );
  const matches = index.search(["TGCTGCAAATCGATCGTAACCGGTTAAGCC"], 2, new Arena());
  const { keys, scores } = matches.get(0);
  assert.equal(usearch.integerFromKey(usearch.keyAt(keys, 0)), 2n);
  assert.equal(scores[0], 0);
});

test("SequenceIndex: an alignment under similarities ranks a near substitution above a far one", (t) => {
  if (skippedWithout(t, usearch.SequenceMetric, usearch.SequenceMetric.ProteinAlignment)) return;
  const { SequenceIndex, SequenceMetric } = usearch;
  const index = SequenceIndex.initRAM({
    metric: SequenceMetric.ProteinAlignment,
    costs: { similarities: nucleotideSimilarities(4, 3), gap: 4 },
  });
  index.insert([1n, 2n], ["GCGTTGCAACGT", "CCGTTGCAACGT"]);
  const nearest = index.search(["ACGTTGCAACGT"], 2, new Arena()).get(0);
  assert.equal(usearch.integerFromKey(usearch.keyAt(nearest.keys, 0)), 1n);
  assert.equal(usearch.integerFromKey(usearch.keyAt(nearest.keys, 1)), 2n);
  assert(nearest.scores[0] < nearest.scores[1]);
});

test("SequenceIndex: a containment finds the text holding a query, whatever its case, and takes no costs", (t) => {
  if (skippedWithout(t, usearch.SequenceMetric, usearch.SequenceMetric.UTF8Containment)) return;
  const { SequenceIndex, SequenceMetric } = usearch;
  const index = SequenceIndex.initRAM({ metric: SequenceMetric.UTF8Containment });
  index.insert(
    [1n, 2n],
    ["The Quick Brown Fox jumps over the lazy dog", "a journey of a thousand miles begins with a single step"],
  );
  const matches = index.search(["BROWN FOX JUMPS"], 2, new Arena());
  assert.equal(usearch.integerFromKey(usearch.keyAt(matches.get(0).keys, 0)), 1n);
  assert.throws(
    () =>
      SequenceIndex.initRAM({
        metric: SequenceMetric.UTF8Containment,
        costs: { similarities: nucleotideSimilarities(2, 0), gap: 2 },
      }),
    { code: Status.ConfigMismatch },
  );
});

test("ShapesIndex: shapes of different point counts share a batch, and each finds itself", (t) => {
  if (skippedWithout(t, usearch.ShapesMetric, usearch.ShapesMetric.Hausdorff)) return;
  const random = seeded(42);
  const shapes = [5, 9, 13].map((points) => Float32Array.from({ length: 3 * points }, () => random()));
  const index = usearch.ShapesIndex.initRAM({ metric: usearch.ShapesMetric.Hausdorff });
  assert.equal(index.describe().metadata.metric, usearch.ShapesMetric.Hausdorff);
  assert.deepEqual(Object.values(usearch.ShapesMetric), [
    "chamfer",
    "hausdorff",
    "gromov-wasserstein",
    "wasserstein-procrustes",
    "warping-procrustes",
    "protein-superposition",
    "rna-superposition",
  ]);
  index.insert([1n, 2n, 3n], shapes);
  assert.equal(index.describe().totalPoints, 27);
  const matches = index.search([shapes[2]], 1, new Arena());
  assert.equal(usearch.integerFromKey(matches.get(0).keys), 3n);
  const stored = index.get(3n, new Arena());
  const points = stored.get(0);
  assert.equal(points.length, 39, "a shape comes back with every point");
  assertAlmostEqual(points[4], shapes[2][4], 1e-6);
});

test("GeospatialIndex: an observation finds itself, and the radius holds only the near ones", (t) => {
  if (skippedWithout(t, usearch.GeospatialRelation, usearch.GeospatialRelation.Near)) return;
  const { GeospatialIndex, GeospatialRelation, observationsOf } = usearch;
  const places = observationsOf([
    { latitudeDegrees: 48.8566, longitudeDegrees: 2.3522 },
    { latitudeDegrees: 48.8656, longitudeDegrees: 2.3522 },
    { latitudeDegrees: 52.52, longitudeDegrees: 13.405 },
  ]);
  const index = GeospatialIndex.initRAM();
  index.insert([1n, 2n, 3n], places);
  const matches = index.search(places.subarray(22, 33), GeospatialRelation.Near, 1, new Arena());
  const { keys, scores } = matches.get(0);
  assert.equal(usearch.integerFromKey(keys), 3n);
  assert.equal(scores[0], 0);
  const within = index.within(places.subarray(0, 11), GeospatialRelation.Near, 2000, new Arena());
  const near = within.get(0);
  const found = [];
  for (let match = 0; match < near.scores.length; match++)
    found.push(usearch.integerFromKey(near.keys.subarray(match * 16, match * 16 + 16)));
  assert.deepEqual(found.sort(), [1n, 2n]);
  const stored = index.get(3n, new Arena());
  assert.equal(stored.length, 11);
  assertAlmostEqual(stored[0], 52.52, 1e-4);
  assert.throws(() => index.search(places, 0, 1, new Arena()), { code: Status.UnknownKind });
});

// endregion Modalities

test("Library introspection", () => {
  const { Library } = usearch;
  assert.equal("default" in usearch, false, "every name is exported by name");
  assert.equal(typeof Library.capabilitiesCompiled, "string");
  assert.equal(typeof Library.capabilitiesAvailable, "string");
  for (const compiled of [
    Library.denseDTypesCompiled,
    Library.shapesMetricsCompiled,
    Library.shapesDTypesCompiled,
    Library.sequenceMetricsCompiled,
    Library.geospatialRelationsCompiled,
  ])
    assert.equal(typeof compiled, "bigint");
});
