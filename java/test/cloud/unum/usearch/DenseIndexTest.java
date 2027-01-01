package cloud.unum.usearch;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertNotEquals;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertNull;
import static org.junit.jupiter.api.Assertions.assertSame;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

import java.io.File;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.util.Arrays;
import java.util.UUID;
import java.util.concurrent.CountDownLatch;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.atomic.AtomicLong;

import org.junit.jupiter.api.AfterAll;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.function.Executable;

import cloud.unum.usearch.DenseIndex.DenseBatch;
import cloud.unum.usearch.DenseIndex.DenseCursor;
import cloud.unum.usearch.DenseIndex.DenseIndexDescription;
import cloud.unum.usearch.DenseIndex.DenseMetadata;
import cloud.unum.usearch.DenseIndex.DenseMetric;
import cloud.unum.usearch.DenseIndex.DenseOptions;
import cloud.unum.usearch.DenseIndex.DenseProducts;
import cloud.unum.usearch.DenseIndex.DenseReachability;
import cloud.unum.usearch.DenseIndex.DenseRefineConfig;
import cloud.unum.usearch.DenseIndex.DenseRefinePlan;
import cloud.unum.usearch.DenseIndex.DenseReshardConfig;
import cloud.unum.usearch.DenseIndex.DenseReshardPlan;
import cloud.unum.usearch.DenseIndex.DenseSampleConfig;
import cloud.unum.usearch.DenseIndex.DenseSearchConfig;
import cloud.unum.usearch.DenseIndex.DenseSearchStream;
import cloud.unum.usearch.DenseIndex.DenseTraversalStats;
import cloud.unum.usearch.DenseIndex.DenseVectors;
import cloud.unum.usearch.DenseIndex.RefineReport;
import cloud.unum.usearch.DenseIndex.Sample;
import cloud.unum.usearch.Types.Arena;
import cloud.unum.usearch.Types.BatchPredicate;
import cloud.unum.usearch.Types.DType;
import cloud.unum.usearch.Types.Deferred;
import cloud.unum.usearch.Types.Executor;
import cloud.unum.usearch.Types.Extents;
import cloud.unum.usearch.Types.GPUDevice;
import cloud.unum.usearch.Types.Key;
import cloud.unum.usearch.Types.LoadPath;
import cloud.unum.usearch.Types.Matches;
import cloud.unum.usearch.Types.Monolith;
import cloud.unum.usearch.Types.Mood;
import cloud.unum.usearch.Types.NVMEClass;
import cloud.unum.usearch.Types.Phase;
import cloud.unum.usearch.Types.PredicateCost;
import cloud.unum.usearch.Types.Residency;
import cloud.unum.usearch.Types.RowsView;
import cloud.unum.usearch.Types.Status;
import cloud.unum.usearch.Types.StatusException;
import cloud.unum.usearch.Types.Traversal;

/**
 * The boundary this SDK owns: how a value is marshalled, how an extent is checked, how a call
 * completes, and how a handle dies. That vector search returns near neighbors is the engine's
 * contract and is tested where the engine lives, so nothing here asserts recall.
 *
 * <p>
 * The tests live in the binding's own package so they can reach the extent arithmetic, which no
 * caller ever sees and which nothing else can exercise.
 */
public class DenseIndexTest {

    /** One pool most verbs here run on; the ones called on the index itself run on the calling thread. */
    private static final Executor POOL = Executor.forRAM(new int[0], null, 0);

    @AfterAll
    public static void releasePool() {
        POOL.close();
    }

    /** Asserts {@code action} refuses with {@code status}. */
    private static void refuses(Status status, Executable action) {
        assertEquals(status, assertThrows(StatusException.class, action).status());
    }

    private static DenseOptions twoDimensional() {
        return new DenseOptions().dimensions(2).metric(DenseMetric.EUCLIDEAN).quantization(DType.BF16);
    }

    private static DenseIndex empty(DenseOptions options) {
        return DenseIndex.initRAM(options, new int[0]);
    }

    /** An empty index, or an aborted test when this build's USEARCH_DENSE_DTYPES left its quantization out. */
    private static DenseIndex emptyOrSkip(DenseOptions options) {
        try {
            return empty(options);
        } catch (StatusException refused) {
            assumeTrue(refused.status() != Status.UNSUPPORTED, "this build leaves the quantization out");
            throw refused;
        }
    }

    private static float[] floatsOf(DenseVectors vectors) {
        return vectors.segment().toArray(ValueLayout.JAVA_FLOAT);
    }

    private static DenseIndex populated() {
        DenseIndex index = empty(twoDimensional());
        index.on(POOL).reserve(4);
        index.on(POOL).insert(new Key[] {Key.of(10), Key.of(20)}, RowsView.of(new float[] {0, 1, 1, 0}, 2));
        return index;
    }

    @Test
    public void statusesMirrorTheCEnumerators() {
        assertEquals(Status.DEFERRED, Status.of(1));
        assertEquals(Status.CONTENDED, Status.of(14));
        assertEquals(Status.INVALID_ARGUMENT, Status.of(17));
        // C spells a status it cannot name as invalid-argument, and so does this side.
        assertEquals(Status.INVALID_ARGUMENT, Status.of(99));
        // Every spelling comes from the C name tables.
        assertEquals("invalid-argument", Status.INVALID_ARGUMENT.toString());
        assertEquals("deferred", Status.DEFERRED.toString());
        assertEquals("u1x8", DType.U1X8.toString());
        assertEquals("i32", DType.I32.toString());
        assertEquals("spinning", Mood.SPINNING.toString());
        assertEquals("jaccard", DenseMetric.JACCARD.toString());
        assertEquals("vram", Residency.VRAM.toString());
        assertEquals("scan", Traversal.SCAN.toString());
    }

    @Test
    public void keyRendersAsDashedUUID() {
        assertEquals("00000000-0000-0000-0000-00000000002a", Key.of(42).toString());
        assertEquals(Key.NIL, Key.of(0));
        assertEquals(Key.of(42), Key.parse("00000000-0000-0000-0000-00000000002a"));
        assertEquals(Key.of(42), Key.parse("0000000000000000000000000000002A"));
        assertEquals(Key.of(42), Key.fromUUID(new UUID(0, 42)));
        assertEquals(new UUID(0, 42), Key.of(42).toUUID());
        assertNotEquals(Key.of(42), Key.of(43));

        // Keys order by their bytes unsigned, where UUID reads the same two longs as signed.
        assertTrue(Key.of(42).compareTo(Key.of(43)) < 0);
        assertTrue(Key.parse("ffffffff-0000-0000-0000-000000000000").compareTo(Key.of(43)) > 0);
    }

    @Test
    public void keyBytesAreMostSignificantFirst() {
        byte[] bytes = Key.of(0x0102030405060708L).toBytes();
        assertArrayEquals(new byte[] {0, 0, 0, 0, 0, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8}, bytes);
        assertEquals(0x0102030405060708L, Key.ofBytes(bytes).toLong());

        Key wide = Key.parse("ffffffff-0000-0000-0000-000000000001");
        assertFalse(wide.isIntegral());
        assertEquals(
                Status.MALFORMED,
                assertThrows(StatusException.class, wide::toLong).status());
    }

    @Test
    public void keyRejectsMalformedText() {
        for (String malformed :
                new String[] {"", "00000000-0000-0000-0000-0000000000zz", "00000000-0000-0000-0000-0000000000000"}) {
            assertEquals(
                    Status.MALFORMED,
                    assertThrows(StatusException.class, () -> Key.parse(malformed))
                            .status());
        }
    }

    @Test
    public void nvmeIsServedInPlaceNeverInitialized() {
        // A build without the NVMe tier refuses the view; one with it fails to open the absent checkpoint.
        Status refused = assertThrows(StatusException.class, () -> DenseIndex.viewNVME("index.safegraphs"))
                .status();
        assertTrue(refused == Status.UNSUPPORTED || refused == Status.IO, refused.toString());
    }

    @Test
    public void extentsRefuseToWrap() {
        assertEquals(
                Status.OVERFLOW,
                assertThrows(StatusException.class, () -> Extents.product(Long.MAX_VALUE / 3, 4, "the extent"))
                        .status());
        assertEquals(
                Status.OVERFLOW,
                assertThrows(StatusException.class, () -> Extents.toArrayLength(1L << 40, "the extent"))
                        .status());
        assertEquals(
                Status.SHAPE_MISMATCH,
                assertThrows(StatusException.class, () -> Extents.product(-1, 4, "the extent"))
                        .status());
    }

    @Test
    public void countsJavaCannotSpellUnsignedAreRefused() {
        assertEquals(
                Status.SHAPE_MISMATCH,
                assertThrows(StatusException.class, () -> Executor.forRAM(new int[0], null, -1))
                        .status());
        assertEquals(
                Status.SHAPE_MISMATCH,
                assertThrows(
                                StatusException.class,
                                () -> Executor.forVRAM(new int[] {0, 1}, null, new MemorySegment[1], 0))
                        .status());
    }

    @Test
    public void rowsViewsRefuseOnlySlabsTheyCannotSpan() {
        assertEquals(
                Status.SHAPE_MISMATCH,
                assertThrows(StatusException.class, () -> RowsView.of(new float[] {1, 2, 3}, 2))
                        .status());
        assertEquals(
                Status.SHAPE_MISMATCH,
                assertThrows(
                                StatusException.class,
                                () -> RowsView.strided(MemorySegment.ofArray(new float[] {1, 2}), 4, 2, 8, DType.F32))
                        .status());
        // A zero stride repeats the first row, which only the engine judges.
        assertEquals(
                2,
                RowsView.strided(MemorySegment.ofArray(new float[] {1, 2}), 2, 2, 0, DType.F32)
                        .rows());

        // Sub-byte kinds count logical dimensions, so sixteen bits fill two bytes of one row.
        RowsView packed = RowsView.of(new byte[] {1, 2, 3, 4}, 16, DType.U1X8);
        assertEquals(2, packed.rows());
        assertEquals(2, packed.strideBytes());
        assertEquals(16, packed.columns());
    }

    @Test
    public void strideArithmeticSkipsThePadding() {
        try (DenseIndex index = empty(twoDimensional());
                Arena arena = new Arena()) {
            index.reserve(2);
            // Four floats per row, of which the trailing two are padding no dimension names.
            float[] padded = {0, 1, 9, 9, 1, 0, 9, 9};
            index.insert(
                    new Key[] {Key.of(1), Key.of(2)},
                    RowsView.strided(MemorySegment.ofArray(padded), 2, 2, 16, DType.F32));

            DenseVectors retrieved = index.get(Key.of(2), DType.F32, arena);
            assertArrayEquals(new float[] {1, 0}, floatsOf(retrieved), 0f);
            // The width comes from what C reported, never from a describe call.
            assertEquals(2, retrieved.columns());
        }
    }

    @Test
    public void searchWritesOnlyWhatTheCountsClaim() {
        try (DenseIndex index = populated();
                Arena arena = new Arena(POOL, Residency.RAM)) {
            Matches matches = index.on(POOL).search(RowsView.of(new float[] {0, 1}, 2), 4, arena);
            assertEquals(1, matches.queries());
            assertEquals(4, matches.columns());
            assertEquals(2, matches.count(0));
            assertEquals(Key.of(10), matches.key(0, 0));

            // Slots past the count hold memory the engine never wrote, so reading one is refused.
            assertEquals(
                    Status.SHAPE_MISMATCH,
                    assertThrows(StatusException.class, () -> matches.key(0, 2)).status());
            assertEquals(
                    Status.SHAPE_MISMATCH,
                    assertThrows(StatusException.class, () -> matches.score(0, 3))
                            .status());
            assertEquals(
                    Status.SHAPE_MISMATCH,
                    assertThrows(StatusException.class, () -> matches.count(1)).status());

            // A zero wanted count lands only the counts, which C accepts, so neither side refuses it.
            try (Arena other = new Arena()) {
                assertEquals(
                        0,
                        index.search(RowsView.of(new float[] {0, 1}, 2), 0, other)
                                .count(0));
            }
        }
    }

    @Test
    public void everyWalkReportsTraversalTelemetry() {
        try (DenseIndex index = populated();
                Arena arena = new Arena()) {
            DenseTraversalStats searched = new DenseTraversalStats();
            index.on(POOL)
                    .search(
                            RowsView.of(new float[] {0, 1}, 2),
                            new DenseSearchConfig(2).expansionFactor(64).stats(searched),
                            arena);
            assertTrue(searched.visitedMembers() > 0);
            assertTrue(searched.computedDistances() > 0);

            DenseTraversalStats refined = new DenseTraversalStats();
            index.on(POOL).refine(new DenseRefineConfig().expansionFactor(32).stats(refined));
            assertTrue(refined.computedDistances() > 0);
            assertEquals(0, refined.visitedMembers());
        }
    }

    @Test
    public void scansScoreEveryRowSoEveryQueryFindsItself() {
        try (DenseIndex index = empty(new DenseOptions().dimensions(2));
                Arena arena = new Arena()) {
            index.reserve(3);
            RowsView rows = RowsView.of(new float[] {1, 0, 0, 1, 1, 1}, 2);
            index.insert(new Key[] {Key.of(1), Key.of(2), Key.of(3)}, rows);
            Matches matches = index.search(rows, new DenseSearchConfig(1).traversal(Traversal.SCAN), arena);
            assertEquals(3, matches.queries());
            for (int query = 0; query != 3; ++query) {
                assertEquals(Key.of(query + 1), matches.key(query, 0));
            }
        }
    }

    @Test
    public void healthAuditsTheGraph() {
        try (DenseIndex index = populated()) {
            DenseReachability audit = index.on(POOL).health();
            assertEquals(2, audit.audited());
            assertTrue(audit.reachable() <= audit.audited());
        }
    }

    @Test
    public void refineReportsWhatItChanged() {
        try (DenseIndex index = populated()) {
            RefineReport report = index.on(POOL).refine();
            assertTrue(report.changed() <= report.reselected());
            assertEquals(2, report.reachability().audited());
        }
    }

    @Test
    public void reshardCutsOneSourceAcrossItsTargets() {
        try (DenseIndex index = populated();
                DenseIndex left = empty(twoDimensional());
                DenseIndex right = empty(twoDimensional())) {
            left.on(POOL).reserve(2);
            right.on(POOL).reserve(2);
            DenseReshardPlan plan = new DenseReshardPlan();
            // A seed is 64 raw bits, so one with its top bit set draws like any other.
            index.on(POOL)
                    .reshard(
                            new DenseIndex[] {index},
                            new DenseIndex[] {left, right},
                            new DenseReshardConfig().seed(Long.MIN_VALUE | 7).plan(plan));
            assertEquals(Phase.DONE, plan.phase().phase());
            try (Deferred<RefineReport> finished = index.deferred(POOL).reshardPlanFinish(plan)) {
                finished.join();
            }
            assertEquals(2, left.describe().size() + right.describe().size());
            assertEquals(0, index.describe().size());
        }
    }

    @Test
    public void reshardKeepsEveryEntryAndLoadNVMEWantsAManifest() throws Exception {
        File monolith = File.createTempFile("usearch", ".safegraphs");
        monolith.deleteOnExit();
        try (DenseIndex index = populated()) {
            index.on(POOL)
                    .reshard(
                            new DenseIndex[] {index},
                            new DenseIndex[] {index},
                            new DenseReshardConfig().memoryDomains(new int[0]).shardCapacity(4));
            assertEquals(2, index.describe().size());
            index.on(POOL).save(monolith.getAbsolutePath());
        }
        try (Executor drives = Executor.forNVME(new String[0], null, 1, null)) {
            Status refused = assertThrows(
                            StatusException.class,
                            () -> DenseIndex.loadNVME(monolith.getAbsolutePath(), drives, new String[0], null, 0))
                    .status();
            assertEquals(Status.UNSUPPORTED, refused);
        }
    }

    @Test
    public void sampleDrawsEveryEntryOfASmallIndex() {
        try (DenseIndex index = populated();
                Arena arena = new Arena(POOL, Residency.RAM)) {
            Sample sample = index.on(POOL).sample(8, arena, new DenseSampleConfig().seed(42));
            assertEquals(2, sample.written());
            assertEquals(2, sample.parents().queries());
            assertNotEquals(sample.key(0), sample.key(1));
        }
    }

    @Test
    public void lateInteractionDividesTokenRowsIntoQueries() {
        try (DenseIndex index = empty(new DenseOptions()
                        .dimensions(2)
                        .metric(DenseMetric.INNER)
                        .valuesPerKey(2));
                Arena arena = new Arena()) {
            index.on(POOL).reserve(4);
            // Two documents of two token rows apiece, so a key names a document and not a row.
            index.on(POOL)
                    .insert(
                            new Key[] {Key.of(10), Key.of(10), Key.of(20), Key.of(20)},
                            RowsView.of(new float[] {1, 0, 0, 1, 2, 0, 0, 2}, 2));

            RowsView tokens = RowsView.of(new float[] {1, 0, 0, 1}, 2);
            DenseProducts matches = index.on(POOL).maxsim(tokens, 2, 2, arena);
            assertEquals(1, matches.queries());
            assertEquals(2, matches.count(0));
            long bounded = matches.count(0);
            assertTrue(index.on(POOL).maxsim(tokens, 2, 0, arena).count(0) >= bounded);

            // The rows of a batch must divide into whole queries, and the check runs before the call.
            assertEquals(
                    Status.SHAPE_MISMATCH,
                    assertThrows(
                                    StatusException.class,
                                    () -> index.on(POOL).maxsim(RowsView.of(new float[] {1, 0, 0, 1}, 2), 3, 1, arena))
                            .status());
        }
    }

    @Test
    public void lateInteractionRefusesADistanceKind() {
        // No Java-side check produces CONFIG_MISMATCH, so this is the one failure that can only have
        // come from the boundary's exception factory.
        try (DenseIndex index = populated();
                Arena arena = new Arena()) {
            StatusException refused = assertThrows(
                    StatusException.class,
                    () -> index.on(POOL).maxsim(RowsView.of(new float[] {0, 1}, 2), 1, 1, arena));
            assertEquals(Status.CONFIG_MISMATCH, refused.status());
        }
    }

    @Test
    public void zeroDimensionsAreRefusedAtInit() {
        assertEquals(
                Status.CONFIG_MISMATCH,
                assertThrows(StatusException.class, () -> empty(new DenseOptions()))
                        .status());
    }

    @Test
    public void aColumnsMismatchSurfacesFromTheEngine() {
        try (DenseIndex index = empty(twoDimensional())) {
            index.reserve(1);
            // The view holds its own width, so C refuses it.
            StatusException refused = assertThrows(
                    StatusException.class,
                    () -> index.insert(new Key[] {Key.of(1)}, RowsView.of(new float[] {0, 1, 2}, 3)));
            assertEquals(Status.SHAPE_MISMATCH, refused.status());
            // C counts one axis, so only this side sees two keys over one row.
            assertEquals(
                    Status.SHAPE_MISMATCH,
                    assertThrows(
                                    StatusException.class,
                                    () -> index.insert(
                                            new Key[] {Key.of(1), Key.of(2)}, RowsView.of(new float[] {0, 1}, 2)))
                            .status());
        }
    }

    @Test
    public void getLandsEveryEntryUnderAKey() {
        try (DenseIndex index = empty(twoDimensional())) {
            index.on(POOL).reserve(3);
            // Keys need not be unique, so three entries share one and the call alone sizes the export.
            index.on(POOL)
                    .insert(
                            new Key[] {Key.of(5), Key.of(5), Key.of(5)},
                            RowsView.of(new float[] {0, 1, 1, 0, 1, 1}, 2));
            assertEquals(3, index.on(POOL).count(Key.of(5)));
            assertFalse(index.contains(Key.of(6)));

            Arena arena = new Arena(POOL, Residency.RAM);
            assertEquals(Residency.RAM, arena.residency());
            DenseVectors every = index.get(Key.of(5), DType.F64, arena);
            assertEquals(3, every.rows());
            assertEquals(2 * Double.BYTES, every.strideBytes());
            // A sharded index deals one batch's entries across its shards, so only the multiset is promised.
            double[] values = every.segment().toArray(ValueLayout.JAVA_DOUBLE);
            double[][] read = new double[3][];
            for (int row = 0; row != read.length; ++row) {
                read[row] = Arrays.copyOfRange(values, row * 2, row * 2 + 2);
            }
            Arrays.sort(read, Arrays::compare);
            assertArrayEquals(new double[][] {{0, 1}, {1, 0}, {1, 1}}, read);
            assertEquals(0, index.on(POOL).get(Key.of(6), DType.F32, arena).rows());

            // A closed arena cannot be named again.
            arena.close();
            assertThrows(IllegalStateException.class, () -> index.get(Key.of(5), DType.F32, arena));
            assertEquals(Residency.RAM, arena.residency());
        }
    }

    @Test
    public void multiplyLandsRaggedProducts() {
        try (DenseIndex index = empty(new DenseOptions().dimensions(2).metric(DenseMetric.INNER));
                Arena arena = new Arena()) {
            index.on(POOL).reserve(2);
            index.on(POOL).insert(new Key[] {Key.of(10), Key.of(20)}, RowsView.of(new float[] {1, 0, 0, 2}, 2));
            DenseProducts products = index.on(POOL).multiply(RowsView.of(new float[] {1, 1, 0, 1}, 2), arena);
            assertEquals(2, products.queries());
            assertEquals(2, products.count(0));
            assertEquals(2, products.count(1));
            assertTrue(products.required() >= products.count(0) + products.count(1));
            double total = 0;
            for (int rank = 0; rank != products.count(0); ++rank) {
                total += products.score(0, rank);
            }
            assertEquals(3, total, 1e-6);
            assertEquals(
                    Status.SHAPE_MISMATCH,
                    assertThrows(StatusException.class, () -> products.key(0, 2))
                            .status());
        }
    }

    @Test
    public void aPredicateNarrowsWhatASearchReports() {
        try (DenseIndex index = populated();
                Arena arena = new Arena()) {
            DenseSearchConfig onlyTwenty = new DenseSearchConfig(2).predicate(key -> key.equals(Key.of(20)));
            Matches matches = index.on(POOL).search(RowsView.of(new float[] {0, 1}, 2), onlyTwenty, arena);
            assertEquals(1, matches.count(0));
            assertEquals(Key.of(20), matches.key(0, 0));
        }
    }

    @Test
    public void aBatchPredicateNarrowsWhatASearchReportsAtEitherCost() {
        try (DenseIndex index = populated();
                Arena arena = new Arena()) {
            BatchPredicate onlyTwenty = (keys, admissions) -> {
                for (int entry = 0; entry != keys.length; ++entry) {
                    admissions[entry] = keys[entry].equals(Key.of(20));
                }
            };
            for (DenseSearchConfig config : new DenseSearchConfig[] {
                new DenseSearchConfig(2).predicate(onlyTwenty),
                new DenseSearchConfig(2).predicate(onlyTwenty, PredicateCost.CHEAP)
            }) {
                Matches matches = index.on(POOL).search(RowsView.of(new float[] {0, 1}, 2), config, arena);
                assertEquals(1, matches.count(0));
                assertEquals(Key.of(20), matches.key(0, 0));
            }
        }
    }

    @Test
    public void aProgressHandlerCancelsASearch() {
        try (DenseIndex index = populated();
                Arena arena = new Arena()) {
            float[] rows = new float[40];
            AtomicLong heard = new AtomicLong();
            DenseSearchConfig cancelled = new DenseSearchConfig(1).progress((completed, total) -> {
                heard.incrementAndGet();
                return false;
            });
            assertEquals(
                    Status.CANCELLED,
                    assertThrows(
                                    StatusException.class,
                                    () -> index.on(POOL).search(RowsView.of(rows, 2), cancelled, arena))
                            .status());
            assertEquals(1, heard.get());
        }
    }

    @Test
    public void gpuNamesReadAsPositions() {
        assertEquals(
                Status.INVALID_ARGUMENT,
                assertThrows(StatusException.class, () -> Types.deviceFromName("cuda"))
                        .status());
        assertEquals(
                Status.DEVICE,
                assertThrows(StatusException.class, () -> Types.deviceFromName("cuda:4096"))
                        .status());
        for (GPUDevice device : Types.gpuDevices()) {
            assertTrue(device.memoryBytes() > 0 && !device.name().isEmpty());
        }
    }

    @Test
    public void initVRAMSurfacesTheLibraryStatus() {
        try (DenseIndex index = DenseIndex.initVRAM(twoDimensional(), new int[] {0})) {
            assertNotNull(index.describe().gpuClass());
        } catch (StatusException refused) {
            assertNotEquals(Status.SUCCESS, refused.status());
            assertNotEquals(Status.DEFERRED, refused.status());
        }
    }

    @Test
    public void aCallPastItsScratchLimitIsRefused() {
        try (Executor pool = Executor.forRAM(new int[0], null, 1, 1);
                DenseIndex index = populated();
                Arena arena = new Arena()) {
            assertEquals(
                    Status.OUT_OF_MEMORY,
                    assertThrows(
                                    StatusException.class,
                                    () -> index.on(pool).search(RowsView.of(new float[] {1, 0}, 2), 1, arena))
                            .status());
        }
    }

    @Test
    public void executorsAnswerWhereTheyCompute() {
        assertEquals(Residency.RAM, POOL.residency());
        Executor closed = Executor.forRAM(new int[0], null, 1);
        closed.close();
        assertEquals(Residency.RAM, closed.residency());
    }

    @Test
    public void nvmeExecutorsOpenTheNamedEngine() {
        try (Executor drives = Executor.forNVME(new String[0], null, 1, NVMEClass.POSIX);
                Arena arena = new Arena(drives, Residency.RAM)) {
            assertEquals(Residency.RAM, arena.residency());
        }
    }

    @Test
    public void theCallingThreadNeedsNoExecutor() {
        try (DenseIndex index = empty(twoDimensional());
                Arena arena = new Arena()) {
            index.reserve(2);
            index.insert(new Key[] {Key.of(10), Key.of(20)}, RowsView.of(new float[] {0, 1, 1, 0}, 2));
            assertEquals(
                    Key.of(20),
                    index.search(RowsView.of(new float[] {1, 0}, 2), 1, arena).key(0, 0));
        }
    }

    @Test
    public void aClosedExecutorRefusesEveryVerb() {
        Executor pool = Executor.forRAM(new int[0], null, 0);
        pool.close();
        pool.close();
        assertThrows(IllegalStateException.class, () -> pool.drain(Mood.PARKED));
        try (DenseIndex index = populated()) {
            assertThrows(IllegalStateException.class, () -> index.on(pool).describe());
        }
    }

    @Test
    public void hostReadsOfDeviceArenasAreRefused() {
        Executor gpu;
        try {
            gpu = Executor.forVRAM(new int[] {0}, null, new MemorySegment[0], 0);
        } catch (StatusException missing) {
            assumeTrue(false, "no GPU device");
            return;
        }
        try (gpu;
                Executor stranger = Executor.forVRAM(new int[] {0}, null, new MemorySegment[0], 0);
                Arena pinned = new Arena(gpu, Residency.RAM);
                DenseIndex index = DenseIndex.initVRAM(twoDimensional(), new int[] {0})) {
            assertEquals(Residency.VRAM, gpu.residency());
            assertEquals(Residency.RAM, pinned.residency());
            Key[] keys = {Key.of(7), Key.of(8)};
            RowsView rows = RowsView.of(new float[] {1, 0, 0, 1}, 2);
            index.on(gpu).insert(keys, rows);
            refuses(Status.DEVICE, () -> index.on(stranger).search(rows, 1, pinned));
            assertEquals(keys[1], index.on(gpu).search(rows, 1, pinned).key(1, 0));
            pinned.close();
            assertThrows(IllegalStateException.class, () -> index.on(stranger).search(rows, 1, pinned));
            if (System.getProperty("os.name").startsWith("Mac")) {
                try (Arena shared = new Arena(gpu, Residency.VRAM)) {
                    assertEquals(Residency.VRAM, shared.residency());
                }
            } else {
                refuses(Status.DEVICE, () -> new Arena(gpu, Residency.VRAM));
            }
        }
    }

    @Test
    public void aLaterCallEndsEarlierViews() {
        try (DenseIndex index = populated();
                Arena arena = new Arena()) {
            DenseVectors first = index.on(POOL).get(Key.of(10), DType.F32, arena);
            index.on(POOL).search(RowsView.of(new float[] {1, 0}, 2), 1, arena);
            assertEquals(
                    Status.CONTENDED,
                    assertThrows(StatusException.class, () -> floatsOf(first)).status());
        }
    }

    @Test
    public void closingAnArenaVoidsItsViews() {
        DenseVectors first;
        Matches second;
        try (DenseIndex index = populated();
                Arena arena = new Arena()) {
            first = index.on(POOL).get(Key.of(10), DType.F32, arena);
            assertArrayEquals(new float[] {0, 1}, floatsOf(first), 0f);
            // Any verb may reuse any arena.
            second = index.on(POOL).search(RowsView.of(new float[] {1, 0}, 2), 1, arena);
            assertEquals(Key.of(20), second.key(0, 0));
        }
        assertThrows(IllegalStateException.class, () -> floatsOf(first));
        assertThrows(IllegalStateException.class, () -> second.key(0, 0));
    }

    @Test
    public void aCloseRefusedUnderAReadLeavesTheArenaServing() {
        try (DenseIndex index = populated();
                Arena arena = new Arena()) {
            DenseVectors first = index.get(Key.of(10), DType.F32, arena);
            Status refused = arena.read(
                    arena.generation(),
                    () -> assertThrows(StatusException.class, arena::close).status());
            assertEquals(Status.CONTENDED, refused);
            assertArrayEquals(new float[] {0, 1}, floatsOf(first), 0f);
            assertArrayEquals(new float[] {1, 0}, floatsOf(index.get(Key.of(20), DType.F32, arena)), 0f);
        }
    }

    @Test
    public void aRefinePlanResumesUntilFinished() {
        try (DenseIndex index = populated()) {
            DenseRefinePlan plan = new DenseRefinePlan();
            DenseRefineConfig config = new DenseRefineConfig().plan(plan).progress((completed, total) -> false);
            assertEquals(
                    Status.CANCELLED,
                    assertThrows(StatusException.class, () -> index.on(POOL).refine(config))
                            .status());
            assertNotEquals(Phase.DONE, plan.phase().phase());
            index.on(POOL).refine(new DenseRefineConfig().plan(plan));
            assertEquals(Phase.DONE, plan.phase().phase());
            assertEquals(2, index.on(POOL).refinePlanFinish(plan).reachability().audited());
            assertEquals(
                    Status.INVALID_ARGUMENT,
                    assertThrows(StatusException.class, () -> index.on(POOL).refinePlanFinish(plan))
                            .status());
        }
    }

    /** Stops a plan nothing references once this frame returns. */
    private static void stopDropped(DenseIndex index) {
        DenseRefineConfig config =
                new DenseRefineConfig().plan(new DenseRefinePlan()).progress((completed, total) -> false);
        assertEquals(
                Status.CANCELLED,
                assertThrows(StatusException.class, () -> index.on(POOL).refine(config))
                        .status());
    }

    @Test
    public void refusedAndDroppedPlansReopenTheirIndex() throws InterruptedException {
        try (DenseIndex index = populated()) {
            index.on(POOL).reserve(8);
            DenseRefinePlan plan = new DenseRefinePlan();
            index.on(POOL).refine(new DenseRefineConfig().plan(plan));
            CountDownLatch entered = new CountDownLatch(1);
            CountDownLatch released = new CountDownLatch(1);
            Thread holding = new Thread(() -> index.on(POOL)
                    .refine(new DenseRefineConfig().plan(plan).progress((completed, total) -> {
                        entered.countDown();
                        try {
                            return released.await(10, TimeUnit.SECONDS);
                        } catch (InterruptedException stopped) {
                            return false;
                        }
                    })));
            holding.start();
            entered.await();
            assertEquals(
                    Status.CONTENDED,
                    assertThrows(StatusException.class, () -> index.on(POOL).refinePlanFinish(plan))
                            .status());
            released.countDown();
            holding.join();
            index.on(POOL).refinePlanFinish(plan);
            Key[] keys = {Key.of(30)};
            RowsView vectors = RowsView.of(new float[] {1, 1}, 2);
            index.on(POOL).insert(keys, vectors);

            stopDropped(index);
            Status reopened = Status.CONTENDED;
            for (int attempt = 0; attempt != 100 && reopened == Status.CONTENDED; ++attempt) {
                System.gc();
                Thread.sleep(10);
                try {
                    index.on(POOL).insert(keys, vectors);
                    reopened = Status.SUCCESS;
                } catch (StatusException refused) {
                    reopened = refused.status();
                }
            }
            assertEquals(Status.SUCCESS, reopened);
        }
    }

    @Test
    public void aClosedIndexRefusesEveryVerbAndItsCursors() {
        DenseIndex index = populated();
        try (DenseCursor cursor = index.cursor();
                Arena arena = new Arena()) {
            index.close();
            index.close();
            assertEquals(
                    Status.UNINITIALIZED,
                    assertThrows(StatusException.class, index::describe).status());
            assertEquals(
                    Status.UNINITIALIZED,
                    assertThrows(StatusException.class, () -> index.on(POOL).reserve(1))
                            .status());
            assertEquals(
                    Status.UNINITIALIZED,
                    assertThrows(StatusException.class, () -> cursor.next(1, arena))
                            .status());
        }
    }

    @Test
    public void checkpointsRoundTripThroughAPathAndABuffer() throws Exception {
        File checkpoint = File.createTempFile("usearch", ".safegraphs");
        checkpoint.deleteOnExit();
        Arena arena = new Arena(POOL, Residency.RAM);
        Monolith monolith;
        try (DenseIndex index = populated()) {
            index.on(POOL).save(checkpoint.getAbsolutePath());
            monolith = index.on(POOL).saveBuffer(arena);
        }

        DenseMetadata described = DenseIndex.metadataRead(checkpoint.getAbsolutePath(), POOL);
        assertEquals(2, described.dimensions());
        assertEquals(DenseMetric.EUCLIDEAN, described.metric());
        assertEquals(DType.BF16, described.quantization());
        byte[] slab = monolith.segment().toArray(ValueLayout.JAVA_BYTE);
        assertEquals(
                2, DenseIndex.metadataReadBuffer(MemorySegment.ofArray(slab)).dimensions());

        try (DenseIndex reopened =
                DenseIndex.loadRAM(checkpoint.getAbsolutePath(), POOL, new int[0], null, 0, 0, 0, null)) {
            assertEquals(2, reopened.describe().size());
            assertEquals(2, reopened.describe().metadata().dimensions());
        }

        // The monolith lives in the arena, so it outlives the index that wrote it.
        try (arena;
                DenseIndex reopened =
                        DenseIndex.loadRAMBuffer(monolith.segment(), POOL, new int[0], null, 0, 0, 0, null)) {
            assertEquals(2, reopened.describe().size());
        }

        // An NVMe view resolves keys only through the key table it was opened with.
        String path = checkpoint.getAbsolutePath();
        try (Executor drives = Executor.forNVME(new String[0], null, 1, null);
                DenseIndex keyed = DenseIndex.viewNVME(path, drives, new String[0], null, Long.MAX_VALUE);
                DenseIndex keyless = DenseIndex.viewNVME(path, drives, new String[0], null, 0)) {
            assertEquals(1, keyed.on(drives).count(Key.of(10)));
            assertEquals(
                    Status.UNSUPPORTED,
                    assertThrows(StatusException.class, () -> keyless.on(drives).count(Key.of(10)))
                            .status());
        }

        DenseIndex viewed;
        try {
            viewed = DenseIndex.viewRAM(checkpoint.getAbsolutePath());
        } catch (StatusException refused) {
            // RAM serves no mapping in place yet.
            assertEquals(Status.UNSUPPORTED, refused.status());
            return;
        }
        try (viewed) {
            assertEquals(2, viewed.count(Key.of(10)) + viewed.count(Key.of(20)));
            assertEquals(
                    Status.READ_ONLY,
                    assertThrows(
                                    StatusException.class,
                                    () -> viewed.insert(new Key[] {Key.of(1)}, RowsView.of(new float[] {0, 1}, 2)))
                            .status());
        }
    }

    /**
     * A heap array is staged into native memory for the duration of one call, so the engine reads
     * the values the array held when the call began. Mutating the array afterwards cannot reach
     * what was stored - which is what distinguishes it from the native segment below, where the
     * engine addresses the caller's own memory in place.
     */
    @Test
    public void heapArraysAreCopiedRatherThanAliased() {
        try (DenseIndex index = empty(twoDimensional());
                Arena arena = new Arena()) {
            index.reserve(1);
            float[] row = new float[] {0, 1};
            index.insert(new Key[] {Key.of(1)}, RowsView.of(row, 2));

            // Overwriting the source after the batch must leave the stored vector untouched.
            row[0] = 9;
            row[1] = 9;

            assertArrayEquals(new float[] {0, 1}, floatsOf(index.get(Key.of(1), DType.F32, arena)), 0);
        }
    }

    @Test
    public void directBuffersCrossWithoutACopy() {
        try (DenseIndex index = empty(twoDimensional());
                Arena arena = new Arena()) {
            index.reserve(2);
            ByteBuffer rows = ByteBuffer.allocateDirect(4 * Float.BYTES).order(ByteOrder.nativeOrder());
            rows.asFloatBuffer().put(new float[] {0, 1, 1, 0});
            index.on(POOL)
                    .insert(new Key[] {Key.of(1), Key.of(2)}, RowsView.of(MemorySegment.ofBuffer(rows), 2, DType.F32));
            assertEquals(2, index.describe().size());

            // A positioned buffer is captured from its position, where the first query starts.
            ByteBuffer queries = ByteBuffer.allocateDirect(4 * Float.BYTES).order(ByteOrder.nativeOrder());
            queries.asFloatBuffer().put(new float[] {0, 1, 1, 0});
            queries.position(2 * Float.BYTES);
            RowsView query = RowsView.strided(MemorySegment.ofBuffer(queries), 1, 2, 2L * Float.BYTES, DType.F32);
            // Moving the buffer afterwards cannot widen what the matrix captured.
            queries.position(0);
            assertEquals(Key.of(2), index.on(POOL).search(query, 1, arena).key(0, 0));
        }
    }

    /** One call holds the executor at a time, so each deferred call is joined before the next one. */
    @Test
    public void deferredCallsCompleteOnTheirExecutor() {
        try (Executor pool = Executor.forRAM(new int[0], null, 2);
                Arena arena = new Arena(pool, Residency.RAM);
                DenseIndex index = empty(twoDimensional())) {
            index.reserve(2);
            DenseIndex.DeferredOn deferred = index.deferred(pool);
            try (Deferred<Void> inserted =
                    deferred.insert(new Key[] {Key.of(10), Key.of(20)}, RowsView.of(new float[] {0, 1, 1, 0}, 2))) {
                inserted.join();
                Deferred<Matches> searched = deferred.search(RowsView.of(new float[] {1, 0}, 2), 1, arena);
                Status submitted = searched.status();
                assertTrue(submitted == Status.DEFERRED || submitted == Status.SUCCESS);
                Matches joined = searched.join();
                assertEquals(Key.of(20), joined.key(0, 0));
                // The first join freed the outcome, so later ones repeat what it kept, until closed.
                assertSame(joined, searched.join());
                assertEquals(Status.SUCCESS, searched.status());
                searched.close();
                assertThrows(IllegalStateException.class, searched::join);
                assertThrows(IllegalStateException.class, searched::status);
            }

            // A failure travels to every join, and a call closed unjoined waits rather than leaking.
            Deferred<Long> counted = deferred.count(Key.of(20));
            counted.close();
            Deferred<DenseProducts> refused = deferred.maxsim(RowsView.of(new float[] {1, 0}, 2), 1, 1, arena);
            StatusException reported = assertThrows(StatusException.class, refused::join);
            assertEquals(Status.CONFIG_MISMATCH, reported.status());
            assertSame(reported, assertThrows(StatusException.class, refused::join));
            assertEquals(Status.CONFIG_MISMATCH, refused.status());
            // The failed call released its arena, so the next one may claim it.
            assertEquals(
                    Key.of(20),
                    index.on(pool)
                            .search(RowsView.of(new float[] {1, 0}, 2), 1, arena)
                            .key(0, 0));
            assertEquals(2, index.on(pool).describe().size());
        }
    }

    /** A deferred call uses its arena, so closing the arena first waits for the call and voids its view. */
    @Test
    public void closingAnArenaWaitsForTheDeferredCallsNamingIt() {
        try (DenseIndex index = populated()) {
            Arena arena = new Arena(POOL, Residency.RAM);
            try (Deferred<DenseVectors> fetched = index.deferred(POOL).get(Key.of(20), DType.F32, arena)) {
                arena.close();
                // The status turns final just after the call lets go of its arena.
                assertThrows(IllegalStateException.class, fetched::join);
            }
        }
    }

    /** A deferred call keeps its rows readable in its arena until the next call naming it. */
    @Test
    public void aContendedArenaKeepsTheHeldResult() {
        try (DenseIndex index = populated();
                Arena arena = new Arena();
                Deferred<DenseVectors> held = index.deferred(POOL).get(Key.of(10), DType.F32, arena)) {
            // Whether a call meets the held arena depends on timing here; the C suite checks contention.
            DenseVectors early = held.join();
            assertArrayEquals(new float[] {0, 1}, floatsOf(early), 0f);

            // Once joined, the arena serves the next call.
            DenseVectors later = index.on(POOL).get(Key.of(20), DType.F32, arena);
            assertArrayEquals(new float[] {1, 0}, floatsOf(later), 0f);
        }
    }

    @Test
    public void cursorsWriteBatchesIntoTheirArena() {
        try (DenseIndex index = populated();
                Arena arena = new Arena(POOL, Residency.RAM);
                DenseCursor cursor = index.cursor()) {
            DenseBatch batch = cursor.on(POOL).nextLinks(4, arena);
            assertEquals(2, batch.written());
            assertEquals(Key.of(10), batch.key(0));
            batch.linkCount(0);
            DenseBatch drained = cursor.next(4, arena);
            assertEquals(0, drained.written());
            assertEquals(
                    Status.INVALID_ARGUMENT,
                    assertThrows(StatusException.class, () -> drained.linkCount(0))
                            .status());
        }
    }

    @Test
    public void searchStreamsPullUntilDrained() {
        try (DenseIndex index = populated();
                Arena arena = new Arena()) {
            DenseSearchStream opened;
            try {
                opened = index.on(POOL).searchStream(RowsView.of(new float[] {0, 1}, 2));
            } catch (StatusException refused) {
                // A residency that streams no matches yet refuses the stream itself.
                assertEquals(Status.UNSUPPORTED, refused.status());
                return;
            }
            try (DenseSearchStream stream = opened) {
                assertEquals(Key.of(10), stream.next(1, arena).key(0, 0));
                assertEquals(Key.of(20), stream.next(1, arena).key(0, 0));
                assertEquals(0, stream.next(1, arena).count(0));
            }
        }
    }

    @Test
    public void reshardGathersSourcesAndLeavesThemLive() {
        try (DenseIndex index = populated();
                DenseIndex source = populated()) {
            DenseIndex[] target = {index};
            DenseReshardConfig config = new DenseReshardConfig();
            assertEquals(
                    Status.INVALID_ARGUMENT,
                    assertThrows(
                                    StatusException.class,
                                    () -> index.on(POOL)
                                            .reshard(new DenseIndex[] {index, source, source}, target, config))
                            .status());
            index.on(POOL).reshard(new DenseIndex[] {index, source}, target, config);
            assertEquals(4, index.describe().size());
            assertEquals(0, source.describe().size());

            try (DenseIndex other = emptyOrSkip(twoDimensional().quantization(DType.I8))) {
                other.reserve(1);
                other.insert(new Key[] {Key.of(30)}, RowsView.of(new byte[] {1, 1}, 2, DType.I8));
                try {
                    index.on(POOL).reshard(new DenseIndex[] {index, other}, target, config);
                } catch (StatusException refused) {
                    // The engine refuses another dtype, which the stand-in gathers, and moves nothing.
                    assertEquals(Status.CONFIG_MISMATCH, refused.status());
                    assertEquals(1, other.describe().size());
                }
            }
        }
    }

    @Test
    public void theLinkedLibraryNamesItself() {
        assertFalse(Types.capabilitiesCompiled().isEmpty());
        assertFalse(Types.capabilitiesAvailable().isEmpty());
        try (DenseIndex index = populated()) {
            DenseIndexDescription description = index.on(POOL).describe();
            assertNotNull(description.cpuClass());
            assertNull(description.gpuClass());
            assertEquals(LoadPath.NONE, description.loadPath());
            assertEquals("host-copy", LoadPath.HOST_COPY.toString());
            assertEquals(2, description.size());
            assertTrue(description.capacity() >= description.size());
            assertTrue(description.memoryUsage() > 0);
            assertTrue(description.metadata().connectivity() > 0);
            index.on(POOL).clear();
            assertEquals(0, index.describe().size());
        }
    }
}
