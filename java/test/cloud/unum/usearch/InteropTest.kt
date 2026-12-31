package cloud.unum.usearch

import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertNull

import cloud.unum.usearch.DenseIndex.DenseMetric
import cloud.unum.usearch.DenseIndex.DenseOptions
import cloud.unum.usearch.Types.Arena
import cloud.unum.usearch.Types.DType
import cloud.unum.usearch.Types.Deferred
import cloud.unum.usearch.Types.Executor
import cloud.unum.usearch.Types.GPUClass
import cloud.unum.usearch.Types.Key
import cloud.unum.usearch.Types.LoadPath
import cloud.unum.usearch.Types.Matches
import cloud.unum.usearch.Types.Mood
import cloud.unum.usearch.Types.Residency
import cloud.unum.usearch.Types.RowsView

/**
 * The Java surface as a Kotlin caller meets it.
 *
 * Not a second copy of the Java suite: this covers what only another JVM language can observe - that `@NullMarked`
 * reaches Kotlin, so references arrive as real non-null types rather than platform types, and that the vocabulary reads
 * under Kotlin's own idioms.
 */
class InteropTest {
    /**
     * The declarations are the test, not the assertions. `val index: DenseIndex` type-checks against a non-null type
     * only because Kotlin read the package's nullness contract; without `@NullMarked` these would be platform types and
     * the annotations below would say nothing.
     */
    @Test
    fun nullnessReachesKotlin() {
        val options: DenseOptions = DenseOptions().dimensions(2).quantization(DType.BF16)
        val index: DenseIndex = DenseIndex.initRAM(options, intArrayOf())
        index.use {
            val loadPath: LoadPath = it.describe().loadPath()
            val gpuClass: GPUClass? = it.describe().gpuClass()
            assertEquals(LoadPath.NONE, loadPath)
            assertNull(gpuClass)
        }
    }

    /** `AutoCloseable` is Kotlin's `use`, so a handle's lifetime needs no `try`/`finally`. */
    @Test
    fun handlesCloseThroughUse() {
        Executor.forRAM(intArrayOf(), null, 2).use { pool ->
            val options = DenseOptions().dimensions(2).metric(DenseMetric.EUCLIDEAN).quantization(DType.BF16)
            DenseIndex.initRAM(options, intArrayOf()).use { index ->
                val receiver = index.on(pool)
                receiver.reserve(2)
                val keys = arrayOf(Key.of(1), Key.of(2))
                receiver.insert(keys, RowsView.of(floatArrayOf(1f, 0f, 0f, 1f), 2))
                assertEquals(2L, receiver.describe().size())
                // The arena is `AutoCloseable` too, and the view it answers reads in place until its next call.
                Arena(pool, Residency.RAM).use { arena -> assertEquals(1L, receiver.get(keys[0], DType.F32, arena).rows()) }
                pool.drain(Mood.PARKED)
            }
        }
    }

    /** A deferred call is `AutoCloseable` too; a coroutine waits with `withContext(Dispatchers.IO) { call.join() }`. */
    @Test
    fun deferredCallsJoinWhereKotlinWaits() {
        Executor.forRAM(intArrayOf(), null, 0).use { pool ->
            val options = DenseOptions().dimensions(2).quantization(DType.BF16)
            DenseIndex.initRAM(options, intArrayOf()).use { index ->
                index.reserve(2)
                index.insert(arrayOf(Key.of(1), Key.of(2)), RowsView.of(floatArrayOf(1f, 0f, 0f, 1f), 2))
                val query = RowsView.of(floatArrayOf(1f, 0f), 2)
                val held =
                    Arena(pool, Residency.RAM).use { arena ->
                        val call: Deferred<Matches> = index.deferred(pool).search(query, 1, arena)
                        val joined = call.use { it.join() }
                        assertEquals(Key.of(1), joined.key(0, 0))
                        joined
                    }
                // Closing the arena voids every view over it.
                assertFailsWith<IllegalStateException> { held.key(0, 0) }
            }
        }
    }

    /** A 128-bit key renders and parses the same on every SDK, so Kotlin reads what Java wrote. */
    @Test
    fun keysRoundTripThroughTheirRendering() {
        val key: Key = Key.of(42)
        assertEquals("00000000-0000-0000-0000-00000000002a", key.toString())
        assertEquals(key, Key.parse(key.toString()))
    }
}
