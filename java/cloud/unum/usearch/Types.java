/**
 *  @file java/cloud/unum/usearch/Types.java
 *  @author Ash Vardanian
 *  @date September 8, 2026
 *  @brief The vocabulary every modality shares: identities, failures, dtypes, executors and deferred calls.
 */
package cloud.unum.usearch;

import java.io.Serial;
import java.lang.foreign.FunctionDescriptor;
import java.lang.foreign.Linker;
import java.lang.foreign.MemoryLayout;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.StructLayout;
import java.lang.foreign.ValueLayout;
import java.lang.invoke.MethodHandle;
import java.lang.invoke.MethodHandles;
import java.lang.invoke.VarHandle;
import java.lang.ref.Cleaner;
import java.lang.ref.Reference;
import java.nio.ByteOrder;
import java.nio.charset.StandardCharsets;
import java.util.ArrayList;
import java.util.List;
import java.util.Objects;
import java.util.UUID;
import java.util.function.Function;
import java.util.function.Predicate;
import java.util.function.Supplier;

import org.jspecify.annotations.Nullable;

/**
 * The vocabulary every modality shares: entry identities, failure reporting, dtypes, the
 * executor every fanned-out verb runs on, deferred calls, and the strided descriptors batches
 * travel in.
 *
 * <p>
 * The class itself is the library's introspection: its version, and the hardware it can and does
 * use. Everything else it holds is a nested type.
 */
public final class Types {

    private Types() {}

    // region: Errors

    /**
     * What went wrong, in a vocabulary shared by the engine and by this binding - one enumerator per
     * {@code usearch_status_*_k}, the deferred one included, which only a deferred call reports
     * before it is final. Validation performed here before a call crosses reports the status the
     * engine would have reported for the same fault.
     */
    public enum Status {

        /** The call succeeded and holds no message. */
        SUCCESS(0),
        /** The call was submitted deferred and is not final yet; the one non-final status. */
        DEFERRED(1),
        /** An allocation or reservation could not be satisfied. */
        OUT_OF_MEMORY(2),
        /** Dimensionality or row counts disagree. */
        SHAPE_MISMATCH(3),
        /** A stride or packing the engine cannot traverse. */
        UNSUPPORTED_LAYOUT(4),
        /** A dtype, metric, or residency tag this build does not know. */
        UNKNOWN_KIND(5),
        /** A mutating verb reached a handle that serves its checkpoint in place. */
        READ_ONLY(6),
        /** A file could not be opened, read, written, or parsed. */
        IO(7),
        /** A device could not be selected, or its memory could not be claimed. */
        DEVICE(8),
        /** A caller-supplied representation could not be decoded. */
        MALFORMED(9),
        /** The library reported neither success nor a failure. */
        INTERNAL(10),
        /** A hard design ceiling was reached, like the 32-bit identity space. */
        OVERFLOW(11),
        /** The verb needs a prior successful reservation that never happened. */
        UNINITIALIZED(12),
        /** The request contradicts an already-frozen configuration. */
        CONFIG_MISMATCH(13),
        /** A synchronization contract was violated - a held executor, or a busy arena. */
        CONTENDED(14),
        /**
         * A progress handler asked the operation to stop; it unwound and published nothing, so the
         * handle holds whatever it did before the call.
         */
        CANCELLED(15),
        /** The verb is declared for every residency but this one does not implement it. */
        UNSUPPORTED(16),
        /** An argument breaks the verb's contract, like a required one left null, or a status no build names. */
        INVALID_ARGUMENT(17);

        private final int code;

        Status(int code) {
            this.code = code;
        }

        /** The C enumerator's numeric value. */
        public int code() {
            return code;
        }

        /** Names the status a code holds; one this build cannot name reads as INVALID_ARGUMENT, as in C. */
        public static Status of(int code) {
            for (Status candidate : values()) {
                if (candidate.code == code) {
                    return candidate;
                }
            }
            return INVALID_ARGUMENT;
        }

        /** Renders the status as its C enumerator's stem. Calls {@code usearch_status_name}. */
        @Override
        public String toString() {
            return Library.text(STATUS_NAME, code);
        }
    }

    /**
     * One failed call: a status every caller can branch on, and the detail the status cannot hold.
     * Nearly every verb can report one, so it is unchecked.
     */
    public static final class StatusException extends RuntimeException {

        @Serial
        private static final long serialVersionUID = 1L;

        private final Status status;

        /** Builds the failure a status and its detail describe. */
        public StatusException(Status status, String message) {
            super("usearch: " + status + ": " + message);
            this.status = status;
        }

        /** The status this failure holds. */
        public Status status() {
            return status;
        }
    }

    // endregion: Errors

    // region: Keys

    /**
     * A 128-bit entry identity, most significant byte first, rendered as a lowercase dashed UUID.
     *
     * <p>
     * The sixteen bytes are a {@link UUID}'s two big-endian longs, so {@link #toUUID()} and
     * {@link #fromUUID(UUID)} convert without reordering anything.
     *
     * <p>
     * Keys need not be unique: several entries may share one, and {@link DenseIndex#count(Key)}
     * reports how many. Integer identities park in the low eight bytes, so {@code Key.of(42)} prints
     * as {@code 00000000-0000-0000-0000-00000000002a}.
     */
    public static final class Key implements Comparable<Key> {

        /** The width of a key in bytes, and the row pitch of every key matrix crossing the boundary. */
        public static final int BYTES = 16;

        /** The all-zero key. */
        public static final Key NIL = new Key(new UUID(0, 0));

        /** One half of a key as the boundary lays it out, most significant byte first. */
        private static final ValueLayout.OfLong HALF = ValueLayout.JAVA_LONG_UNALIGNED.withOrder(ByteOrder.BIG_ENDIAN);

        private final UUID identity;

        private Key(UUID identity) {
            this.identity = identity;
        }

        /** Parks an integer identity in the low eight bytes, zeroing the rest. */
        public static Key of(long value) {
            return new Key(new UUID(0, value));
        }

        /** Adopts the identity a {@link UUID} spells, byte for byte. */
        public static Key fromUUID(UUID identity) {
            return new Key(identity);
        }

        /**
         * Copies sixteen bytes, most significant first.
         *
         * @throws StatusException INVALID_ARGUMENT when the slab is shorter than a key.
         */
        public static Key ofBytes(byte[] source) {
            return ofBytes(source, 0);
        }

        /**
         * Copies sixteen bytes starting at an offset, most significant first.
         *
         * @throws StatusException INVALID_ARGUMENT when no key fits at that offset.
         */
        public static Key ofBytes(byte[] source, int offset) {
            if (offset < 0 || source.length - BYTES < offset) {
                throw new StatusException(Status.INVALID_ARGUMENT, "the key does not fit at that offset");
            }
            return read(MemorySegment.ofArray(source), offset);
        }

        private static byte hexadecimalDigit(char character) {
            if (character >= '0' && character <= '9') {
                return (byte) (character - '0');
            }
            if (character >= 'a' && character <= 'f') {
                return (byte) (character - 'a' + 10);
            }
            if (character >= 'A' && character <= 'F') {
                return (byte) (character - 'A' + 10);
            }
            throw new StatusException(Status.MALFORMED, "the key is not thirty-two hexadecimal digits");
        }

        /**
         * Reads the rendering {@link #toString()} produces. Dashes may sit anywhere, or nowhere,
         * which is neither narrower nor wider than {@link UUID#fromString(String)} but different:
         * that one demands the five dashed groups and lets each be short.
         *
         * @throws StatusException MALFORMED when the text is not thirty-two hexadecimal digits.
         */
        public static Key parse(String text) {
            byte[] digits = new byte[BYTES * 2];
            int written = 0;
            for (int position = 0; position < text.length(); ++position) {
                char character = text.charAt(position);
                if (character == '-') {
                    continue;
                }
                if (written == digits.length) {
                    throw new StatusException(Status.MALFORMED, "the key is not thirty-two hexadecimal digits");
                }
                digits[written++] = hexadecimalDigit(character);
            }
            if (written != digits.length) {
                throw new StatusException(Status.MALFORMED, "the key is not thirty-two hexadecimal digits");
            }
            long high = 0;
            long low = 0;
            for (int position = 0; position < BYTES; ++position) {
                high = (high << 4) | digits[position];
                low = (low << 4) | digits[position + BYTES];
            }
            return new Key(new UUID(high, low));
        }

        /** The identity as a {@link UUID}, which is the same sixteen bytes. */
        public UUID toUUID() {
            return identity;
        }

        /** Copies the sixteen bytes out, most significant first. */
        public byte[] toBytes() {
            byte[] bytes = new byte[BYTES];
            writeInto(bytes, 0);
            return bytes;
        }

        /** Writes the sixteen bytes into a slab at an offset, most significant first. */
        public void writeInto(byte[] destination, int offset) {
            write(MemorySegment.ofArray(destination), offset);
        }

        /** Reports whether the high eight bytes are all zero, so the key names an integer identity. */
        public boolean isIntegral() {
            return identity.getMostSignificantBits() == 0;
        }

        /**
         * Reports the integer identity parked in the low eight bytes.
         *
         * @throws StatusException MALFORMED when the high eight bytes hold anything, so no
         *     integer describes the key; {@link #isIntegral()} asks first.
         */
        public long toLong() {
            if (!isIntegral()) {
                throw new StatusException(Status.MALFORMED, "the key holds more than an integer identity");
            }
            return identity.getLeastSignificantBits();
        }

        /** Renders the key as a lowercase dashed UUID. */
        @Override
        public String toString() {
            return identity.toString();
        }

        /** Two keys are equal when their sixteen bytes are. */
        @Override
        public boolean equals(Object other) {
            return other instanceof Key sibling && identity.equals(sibling.identity);
        }

        /** Hashes the same sixteen bytes {@link #equals(Object)} compares, so the two agree. */
        @Override
        public int hashCode() {
            return identity.hashCode();
        }

        /**
         * Orders keys by their bytes, most significant first - the order their rendering sorts in.
         * {@link UUID#compareTo(UUID)} reads those bytes as signed longs and is not that order.
         */
        @Override
        public int compareTo(Key other) {
            int high = Long.compareUnsigned(identity.getMostSignificantBits(), other.identity.getMostSignificantBits());
            return high != 0
                    ? high
                    : Long.compareUnsigned(
                            identity.getLeastSignificantBits(), other.identity.getLeastSignificantBits());
        }

        /** Reads the sixteen bytes at an offset of any segment, most significant first. */
        static Key read(MemorySegment source, long offset) {
            return new Key(new UUID(source.get(HALF, offset), source.get(HALF, offset + 8)));
        }

        /** Writes the sixteen bytes at an offset of any segment, most significant first. */
        void write(MemorySegment target, long offset) {
            target.set(HALF, offset, identity.getMostSignificantBits());
            target.set(HALF, offset + 8, identity.getLeastSignificantBits());
        }
    }

    // endregion: Keys

    // region: DTypes

    /**
     * A stored or exchanged dtype, named by width and encoding. Sub-byte kinds pack several
     * dimensions per byte, as their {@code xN} suffixes spell.
     *
     * <p>
     * The enumerators are ordered by shrinking dynamic range, and their codes hold the numbering gaps
     * the C enum reserves for kinds not yet implemented.
     */
    public enum DType {

        /** A type the library could not name. */
        UNKNOWN(0, 0, 1),
        /** 64-bit double precision. */
        F64(1, 8, 1),
        /** 32-bit single precision. */
        F32(2, 4, 1),
        /** The brain floating-point format. */
        BF16(3, 2, 1),
        /** IEEE half precision. */
        F16(4, 2, 1),
        /** 8-bit floating point with five exponent bits. */
        E5M2(5, 1, 1),
        /** 8-bit floating point with four exponent bits. */
        E4M3(6, 1, 1),
        /** 6-bit floating point with three exponent bits, one per byte. */
        E3M2(7, 1, 1),
        /** 6-bit floating point with two exponent bits, one per byte. */
        E2M3(8, 1, 1),
        /** An 8-bit signed integer. */
        I8(10, 1, 1),
        /** Two 4-bit signed integers per byte. */
        I4X2(11, 1, 2),
        /** A 32-bit signed integer, the coordinates of geospatial points. */
        I32(12, 4, 1),
        /** An 8-bit unsigned integer. */
        U8(20, 1, 1),
        /** Two 4-bit unsigned integers per byte. */
        U4X2(21, 1, 2),
        /** Eight single-bit dimensions per byte. */
        U1X8(22, 1, 8),
        /** Block-scaled 4-bit floating point, 16 dimensions sharing a UE4M3 scale in nine bytes. */
        NVFP4(30, 9, 16);

        private final int code;
        private final int valueBytes;
        private final int dimensionsPerValue;

        DType(int code, int valueBytes, int dimensionsPerValue) {
            this.code = code;
            this.valueBytes = valueBytes;
            this.dimensionsPerValue = dimensionsPerValue;
        }

        /** The C enumerator's numeric value. */
        public int code() {
            return code;
        }

        /** The byte width of one stored value. */
        public int valueBytes() {
            return valueBytes;
        }

        /** How many logical dimensions one stored value holds. */
        public int dimensionsPerValue() {
            return dimensionsPerValue;
        }

        /** Names the kind a code holds; a code this build cannot name becomes UNKNOWN. */
        public static DType of(int code) {
            for (DType candidate : values()) {
                if (candidate.code == code) {
                    return candidate;
                }
            }
            return UNKNOWN;
        }

        /**
         * The bytes one row of the given width occupies, a partly filled trailing value included.
         *
         * @throws StatusException OVERFLOW when the product does not fit in sixty-four bits.
         */
        public long rowBytes(long dimensions) {
            long values = dimensions / dimensionsPerValue + (dimensions % dimensionsPerValue != 0 ? 1 : 0);
            return Extents.product(values, valueBytes, "the row width");
        }

        /** Renders the dtype as its C enumerator's stem. Calls {@code usearch_dtype_name}. */
        @Override
        public String toString() {
            return Library.text(DTYPE_NAME, code);
        }
    }

    // endregion: DTypes

    // region: Views

    /**
     * The monolith a {@code saveBuffer} of any modality wrote into an arena, as
     * {@link DenseIndex#saveBuffer} does. Valid until the arena's next call or its close.
     */
    public static final class Monolith {

        private final MemorySegment bytes;
        private final Stamp stamp;

        private Monolith(MemorySegment bytes, Stamp stamp) {
            this.bytes = bytes;
            this.stamp = stamp;
        }

        /** Lifts the {@code usearch_bytes_view_t} a call wrote into its arena. */
        static Monolith lift(Call call, MemorySegment view) {
            return new Monolith(
                    call.reach((MemorySegment) Library.BYTES_DATA.get(view, 0L), (long)
                            Library.BYTES_LENGTH.get(view, 0L)),
                    call.stamp());
        }

        /**
         * The bytes in place, which {@link DenseIndex#loadRAMBuffer} reads back with no copy; valid until
         * the arena's next call.
         *
         * @throws StatusException CONTENDED once a later call took the arena.
         */
        public MemorySegment segment() {
            return stamp.read(() -> bytes);
        }
    }

    /**
     * A slab viewed as rows of equal width: a base, a row count, a logical column count, and a byte
     * pitch between consecutive row starts. It is the shape every batch argument takes, from
     * {@link DenseIndex#insert} to {@link DenseIndex#multiply}.
     *
     * <p>
     * The slab is a {@link MemorySegment}: a heap one, as the array factories wrap, is copied into
     * native memory for the duration of one call and never retained, and a native one - a mapped
     * file, a direct buffer through {@link MemorySegment#ofBuffer}, an arena allocation - is
     * addressed in place with no copy. A view only points at memory it never owns, so a native slab must stay
     * open until every call it crosses is final.
     */
    public static final class RowsView {

        private final MemorySegment slab;
        private final long rows;
        private final long columns;
        private final long strideBytes;
        private final DType dtype;

        private RowsView(MemorySegment slab, long rows, long columns, long strideBytes, DType dtype) {
            this.slab = slab;
            this.rows = rows;
            this.columns = columns;
            this.strideBytes = strideBytes;
            this.dtype = dtype;
        }

        /**
         * Views a packed F64 slab as rows of the given width.
         *
         * @throws StatusException SHAPE_MISMATCH when the slab does not divide into whole rows.
         */
        public static RowsView of(double[] data, long columns) {
            return of(MemorySegment.ofArray(data), columns, DType.F64);
        }

        /**
         * Views a packed F32 slab as rows of the given width.
         *
         * @throws StatusException SHAPE_MISMATCH when the slab does not divide into whole rows.
         */
        public static RowsView of(float[] data, long columns) {
            return of(MemorySegment.ofArray(data), columns, DType.F32);
        }

        /**
         * Views a packed slab of sixteen-bit values as rows of the given width.
         *
         * @throws StatusException SHAPE_MISMATCH when the slab does not divide into whole rows.
         */
        public static RowsView of(short[] data, long columns, DType dtype) {
            return of(MemorySegment.ofArray(data), columns, dtype);
        }

        /**
         * Views a packed slab of single-byte values as rows of the given width.
         *
         * @throws StatusException SHAPE_MISMATCH when the slab does not divide into whole rows.
         */
        public static RowsView of(byte[] data, long columns, DType dtype) {
            return of(MemorySegment.ofArray(data), columns, dtype);
        }

        /**
         * Views a packed segment as rows of the given width.
         *
         * @throws StatusException SHAPE_MISMATCH when the slab does not divide into whole rows.
         */
        public static RowsView of(MemorySegment data, long columns, DType dtype) {
            long rowBytes = dtype.rowBytes(columns);
            if (rowBytes == 0 || data.byteSize() % rowBytes != 0) {
                throw new StatusException(
                        Status.SHAPE_MISMATCH, data.byteSize() + " bytes do not divide into rows of " + rowBytes);
            }
            return new RowsView(data, data.byteSize() / rowBytes, columns, rowBytes, dtype);
        }

        /**
         * Views a slab whose pitch exceeds its row width - the padded layout a memory-mapped dataset
         * arrives in.
         *
         * @throws StatusException SHAPE_MISMATCH when the rows overrun the slab.
         */
        public static RowsView strided(MemorySegment slab, long rows, long columns, long strideBytes, DType dtype) {
            long rowBytes = dtype.rowBytes(columns);
            long span = rows == 0
                    ? 0
                    : Extents.sum(
                            Extents.product(rows - 1, strideBytes, "the matrix span"), rowBytes, "the matrix span");
            if (span > slab.byteSize()) {
                throw new StatusException(
                        Status.SHAPE_MISMATCH, rows + " rows of stride " + strideBytes + " overrun the slab");
            }
            return new RowsView(slab, rows, columns, strideBytes, dtype);
        }

        /** How many rows the view spans. */
        public long rows() {
            return rows;
        }

        /** The logical width of one row, which the engine checks the frozen geometry against. */
        public long columns() {
            return columns;
        }

        /** The byte pitch between consecutive row starts. */
        public long strideBytes() {
            return strideBytes;
        }

        /** The dtype the rows hold. */
        public DType dtype() {
            return dtype;
        }

        /** The slab the view points into. */
        public MemorySegment segment() {
            return slab;
        }

        /** The bytes from the first row's start to the last row's end, which is all the slab must hold. */
        long spanBytes() {
            return rows == 0 ? 0 : (rows - 1) * strideBytes + dtype.rowBytes(columns);
        }

        /** Renders the view as the geometry it describes. */
        @Override
        public String toString() {
            return "RowsView(rows=" + rows + ", columns=" + columns + ", strideBytes=" + strideBytes + ", " + dtype
                    + ")";
        }
    }

    /**
     * A ranked run a call wrote into its arena - a queries-by-columns matrix of keys, the scores
     * positionally paired with them, and one match count per query, all read in place.
     *
     * <p>
     * {@link #key(int, int)} materializes a {@link Key} only for the slots a caller reads. Slots past
     * a query's count hold memory the engine never wrote, so every accessor here refuses them. Valid
     * until the arena's next call; once the arena is closed, every accessor raises
     * {@link IllegalStateException}.
     */
    public static final class Matches {

        private final MemorySegment keys;
        private final MemorySegment scores;
        private final MemorySegment counts;
        private final int queries;
        private final int columns;
        private final Stamp stamp;

        private Matches(
                MemorySegment keys, MemorySegment scores, MemorySegment counts, int queries, int columns, Stamp stamp) {
            this.keys = keys;
            this.scores = scores;
            this.counts = counts;
            this.queries = queries;
            this.columns = columns;
            this.stamp = stamp;
        }

        /** Lifts the {@code usearch_matches_view_t} a call over {@code queries} wrote into its arena. */
        static Matches lift(Call call, MemorySegment view, long queries) {
            long columns = (long) Library.MATCHES_COLUMNS.get(view, 0L);
            long slots = Extents.product(queries, columns, "the match matrix");
            return new Matches(
                    call.reach((MemorySegment) Library.MATCHES_KEYS.get(view, 0L), slots * Key.BYTES),
                    call.reach((MemorySegment) Library.MATCHES_SCORES.get(view, 0L), slots * Double.BYTES),
                    call.reach((MemorySegment) Library.MATCHES_COUNTS.get(view, 0L), queries * Long.BYTES),
                    Extents.toIndex(queries, "the query count"),
                    Extents.toIndex(columns, "the column count"),
                    call.stamp());
        }

        /** Columns per query the call wrote, at most its wanted count, and the row width of both matrices. */
        public int columns() {
            return columns;
        }

        /** How many queries the call resolved. */
        public int queries() {
            return queries;
        }

        /**
         * How many matches of a query the engine wrote.
         *
         * @throws StatusException SHAPE_MISMATCH when the query is outside the batch.
         */
        public int count(int query) {
            if (query < 0 || query >= queries) {
                throw new StatusException(Status.SHAPE_MISMATCH, "the query is outside the batch");
            }
            return stamp.read(() -> (int) Math.min(counts.getAtIndex(ValueLayout.JAVA_LONG, query), columns));
        }

        private long slotOf(int query, int rank) {
            int readable = count(query);
            if (rank < 0 || rank >= readable) {
                throw new StatusException(
                        Status.SHAPE_MISMATCH, "the query reported " + readable + " readable matches");
            }
            return (long) query * columns + rank;
        }

        /**
         * The key of one match, in nearest-first order.
         *
         * @throws StatusException SHAPE_MISMATCH when the query is outside the batch, or the rank
         *     past the matches that query reported.
         */
        public Key key(int query, int rank) {
            return stamp.read(() -> Key.read(keys, slotOf(query, rank) * Key.BYTES));
        }

        /**
         * The score of one match, in the metric of the index that produced it.
         *
         * @throws StatusException SHAPE_MISMATCH when the query is outside the batch, or the rank
         *     past the matches that query reported.
         */
        public double score(int query, int rank) {
            return stamp.read(() -> scores.getAtIndex(ValueLayout.JAVA_DOUBLE, slotOf(query, rank)));
        }

        /** Renders the batch shape, not its contents. */
        @Override
        public String toString() {
            return "Matches(queries=" + queries + ", columns=" + columns + ")";
        }
    }

    // endregion: Views

    // region: Callbacks

    /**
     * Admits or rejects a batch of candidate keys at once, writing {@code true} into
     * {@code admissions} for every key it admits; every admission starts as {@code false}. Asked from
     * the executor's threads together, and it must not throw, as an exception escaping it terminates
     * the process.
     */
    @FunctionalInterface
    public interface BatchPredicate {

        /** Answers one admission per key, at the same index. */
        void admit(Key[] keys, boolean[] admissions);
    }

    /** How costly one predicate call is, which decides how many keys each call carries. */
    public enum PredicateCost {

        /** Asked as candidates arrive, a few keys a call, with nothing buffered. */
        CHEAP(0),
        /**
         * Asked once per traversal round or scan run about every candidate it gathered, for handlers
         * that pay per call, such as a lookup in an external database.
         */
        EXPENSIVE(1);

        private final int code;

        PredicateCost(int code) {
            this.code = code;
        }

        /** The C enumerator's numeric value. */
        public int code() {
            return code;
        }
    }

    /** A predicate as a filtering verb passes it: a per-key or a batch handler, and its cost. */
    record Admitter(@Nullable Predicate<Key> each, @Nullable BatchPredicate batch, PredicateCost cost) {

        static Admitter of(Predicate<Key> each) {
            return new Admitter(Objects.requireNonNull(each), null, PredicateCost.CHEAP);
        }

        static Admitter of(BatchPredicate batch, PredicateCost cost) {
            return new Admitter(null, Objects.requireNonNull(batch), Objects.requireNonNull(cost));
        }
    }

    /**
     * Hears how far a long call has advanced, in whatever units it consumes, and decides whether it
     * goes on. Never called concurrently, and never after the call it was passed to is final.
     *
     * <p>
     * It must not throw; an exception escaping it terminates the process.
     */
    @FunctionalInterface
    public interface Progress {

        /**
         * Hears that {@code completed} of {@code total} units are done.
         *
         * @return true to go on, false to cancel, which the call answers with CANCELLED.
         */
        boolean proceed(long completed, long total);
    }

    /** The kind of work a refine or reshard plan is doing, a reshard's moves first, then a round's phases in order. */
    public enum Phase {

        /** No plan, or one that has not started. */
        NONE,
        /** A reshard copying source entries into their target with their links shifted. */
        COPY,
        /** A reshard building graphs over entries that arrived with no links. */
        BUILD,
        /** A reshard cutting a source into one part per target. */
        PARTITION,
        /** A reshard moving each part into its target. */
        SCATTER,
        /** A round's health check, opening or closing it. */
        HEALTH,
        /** A round linking each island with the root's component. */
        HEAL,
        /** A round drawing the hubs its gather streams entries past. */
        HUBS,
        /** A round gathering every entry into a neighborhood. */
        GATHER,
        /** A round re-stitching each neighborhood. */
        RESTITCH,
        /** A round linking island entries by walks from the root. */
        REACH,
        /** A plan filing what its moves or rounds produced where it lands. */
        WRITE,
        /** The plan ended its round, and nothing is pending. */
        DONE;

        /** Names the phase a code holds. */
        static Phase of(int code) {
            Phase[] phases = values();
            return phases[code];
        }

        /** Renders the phase as the library spells it. Calls {@code usearch_phase_name}. */
        @Override
        public String toString() {
            return Library.text(PHASE_NAME, ordinal());
        }
    }

    /**
     * Where a plan stands once a call naming it returned.
     *
     * @param phase the kind of work in hand.
     * @param ordinal this phase's position among the ones the plan runs.
     * @param completed units of this phase done, entries or islands.
     * @param total units of this phase in all.
     */
    public record PhaseProgress(Phase phase, long ordinal, long completed, long total) {

        /** Lifts a {@code usearch_phase_progress_t}. */
        static PhaseProgress lift(MemorySegment progress) {
            return new PhaseProgress(
                    Phase.of((int) Library.PHASE_PHASE.get(progress, 0L)),
                    (long) Library.PHASE_ORDINAL.get(progress, 0L),
                    (long) Library.PHASE_COMPLETED.get(progress, 0L),
                    (long) Library.PHASE_TOTAL.get(progress, 0L));
        }
    }

    /** Admits each of {@code count} keys {@code predicate} accepts, as an upcall from a walk. */
    @SuppressWarnings("restricted")
    private static void admission(
            Predicate<Key> predicate, MemorySegment keys, MemorySegment admissions, long count, MemorySegment state) {
        MemorySegment named = keys.reinterpret(count * Key.BYTES);
        MemorySegment admitted = admissions.reinterpret(count * Library.ENUM.byteSize());
        for (long entry = 0; entry != count; ++entry) {
            admitted.setAtIndex(Library.ENUM, entry, predicate.test(Key.read(named, entry * Key.BYTES)) ? 1 : 0);
        }
    }

    /** Asks {@code predicate} about all {@code count} keys at once, as an upcall from a walk. */
    @SuppressWarnings("restricted")
    private static void batchAdmission(
            BatchPredicate predicate, MemorySegment keys, MemorySegment admissions, long count, MemorySegment state) {
        MemorySegment named = keys.reinterpret(count * Key.BYTES);
        MemorySegment admitted = admissions.reinterpret(count * Library.ENUM.byteSize());
        Key[] asked = new Key[(int) count];
        for (int entry = 0; entry != asked.length; ++entry) {
            asked[entry] = Key.read(named, (long) entry * Key.BYTES);
        }
        boolean[] verdicts = new boolean[asked.length];
        predicate.admit(asked, verdicts);
        for (int entry = 0; entry != verdicts.length; ++entry) {
            admitted.setAtIndex(Library.ENUM, entry, verdicts[entry] ? 1 : 0);
        }
    }

    /** Answers whether a long call goes on, as an upcall from its engine. */
    private static int continuation(Progress progress, long completed, long total, MemorySegment state) {
        return progress.proceed(completed, total) ? 0 : 1;
    }

    // endregion: Callbacks

    // region: Classes and Devices

    /** A CPU family USearch ships tuned variants for, which a RAM or NVMe placement or executor may pin. */
    public enum CPUClass {

        /** The portable floor, with no SIMD assumptions. */
        SERIAL(1),
        /** The one class of a monoversioned build. */
        MONOVERSIONED(2),
        /** Haswell-class x86: AVX2 and FMA. */
        INTEL_HASWELL(3),
        /** Sierra Forest-class x86: AVX-VNNI without AVX-512. */
        INTEL_SIERRA(4),
        /** Skylake-class x86: the AVX-512 foundation. */
        INTEL_SKYLAKE(5),
        /** Icelake-class x86: AVX-512 VNNI and VPOPCNT. */
        INTEL_ICELAKE(6),
        /** Genoa-class x86: native bf16 dot products over AVX-512. */
        AMD_GENOA(7),
        /** Sapphire Rapids-class x86: AVX-512 FP16 and the AMX tiles. */
        INTEL_SAPPHIRE(8),
        /** Granite Rapids-class x86: the AMX-FP16 tiles. */
        INTEL_GRANITE(9),
        /** Diamond Rapids-class x86: AVX10.2's FP8 conversions. */
        INTEL_DIAMOND(10),
        /** Graviton2-class Arm: the bare NEON floor. */
        AWS_G2(12),
        /** Armv8.6 NEON with dot products and bf16. */
        APPLE_M2(13),
        /** Apple M4-class Arm: the SME outer-product tiles. */
        APPLE_M4(14),
        /** Graviton5-class Arm: Armv9.2. */
        AWS_G5(15),
        /** Vera-class Arm: FP8 dot products. */
        NVIDIA_VERA(16),
        /** Alibaba C930-class RISC-V: RVA23 vectors. */
        ALIBABA_C930(17),
        /** IBM POWER10-class Power: VSX vectors and MMA accumulators. */
        IBM_POWER10(18),
        /** WebAssembly with fixed-width simd128. */
        WASM32_V128(19),
        /** WebAssembly with relaxed SIMD, threads and 64-bit addressing. */
        WASM64_EXTENDED(20),
        /** Loongson 3A6000-class LoongArch: LSX and LASX vectors. */
        LOONGSON_3A6000(21);

        private final int code;

        CPUClass(int code) {
            this.code = code;
        }

        /** The C enumerator's numeric value. */
        public int code() {
            return code;
        }

        /** Names the class a code holds, null for none. */
        static @Nullable CPUClass of(int code) {
            for (CPUClass candidate : values()) {
                if (candidate.code == code) {
                    return candidate;
                }
            }
            return null;
        }

        /** Renders the class as the library spells it. Calls {@code usearch_cpu_class_name}. */
        @Override
        public String toString() {
            return Library.text(CPU_CLASS_NAME, code);
        }
    }

    /** A GPU family USearch ships tuned variants for, which a VRAM placement or executor may pin. */
    public enum GPUClass {

        /** Ampere-class NVIDIA, and every NVIDIA GPU without a class of its own. */
        NVIDIA_AMPERE(1),
        /** Ada-class NVIDIA: the fp8 conversions. */
        NVIDIA_ADA(2),
        /** Hopper-class NVIDIA. */
        NVIDIA_HOPPER(3),
        /** Blackwell-class NVIDIA. */
        NVIDIA_BLACKWELL(4),
        /** Consumer Blackwell NVIDIA. */
        NVIDIA_BLACKWELLRTX(5),
        /** Rubin-class NVIDIA. */
        NVIDIA_RUBIN(6),
        /** CDNA3 AMD: gfx942. */
        AMD_CDNA3(7),
        /** CDNA4 AMD: gfx950. */
        AMD_CDNA4(8),
        /** CDNA5 AMD: gfx1250. */
        AMD_CDNA5(9),
        /** Apple7-family GPUs, and every Apple GPU without a class of its own. */
        APPLE_METAL7(10),
        /** Apple9-family GPUs. */
        APPLE_METAL9(11),
        /** Apple10-family GPUs. */
        APPLE_METAL10(12);

        private final int code;

        GPUClass(int code) {
            this.code = code;
        }

        /** The C enumerator's numeric value. */
        public int code() {
            return code;
        }

        /** Names the class a code holds, null for none. */
        static @Nullable GPUClass of(int code) {
            for (GPUClass candidate : values()) {
                if (candidate.code == code) {
                    return candidate;
                }
            }
            return null;
        }

        /** Renders the class as the library spells it. Calls {@code usearch_gpu_class_name}. */
        @Override
        public String toString() {
            return Library.text(GPU_CLASS_NAME, code);
        }
    }

    /**
     * How a load from a path read the parts onto the devices, as a description reports it. Mirrors
     * {@code usearch_load_path_t}.
     */
    public enum LoadPath {

        /** Never loaded from a path, or an index on RAM or NVMe. */
        NONE,
        /** Through host memory, since some part's file took no cuFile registration. */
        HOST_COPY,
        /** Every part straight onto the device through cuFile. */
        CUFILE;

        /** Names the load path a code holds. */
        static LoadPath of(int code) {
            return values()[code];
        }

        /** Renders the load path as the library spells it. Calls {@code usearch_load_path_name}. */
        @Override
        public String toString() {
            return Library.text(LOAD_PATH_NAME, ordinal());
        }
    }

    /**
     * An I/O engine an NVMe executor submits through, newest first; one pinned there tries it and
     * degrades down the ladder the media admit.
     */
    public enum NVMEClass {

        /** {@code pread} or {@code ReadFile} on the calling thread. */
        POSIX(1),
        /** Linux AIO over {@code io_submit} and {@code io_getevents}, with {@code O_DIRECT}. */
        LINUX_AIO(2),
        /** io_uring reads on files and block devices. */
        LINUX_URING(3),
        /** io_uring NVMe passthrough on namespace character devices, such as {@code /dev/ng0n1}. */
        LINUX_URING_PASSTHROUGH(4),
        /** The SPDK user-space driver, over namespaces named by transport identifiers. */
        LINUX_SPDK(5),
        /** I/O Rings, on Windows 11 22H2 and newer. */
        WINDOWS_IORING(6);

        private final int code;

        NVMEClass(int code) {
            this.code = code;
        }

        /** The C enumerator's numeric value. */
        public int code() {
            return code;
        }

        /** Renders the class as the library spells it. Calls {@code usearch_nvme_class_name}. */
        @Override
        public String toString() {
            return Library.text(NVME_CLASS_NAME, code);
        }
    }

    /** The GPU vendor whose runtime drives a device, as {@code usearch_gpu_vendor_t} numbers it. */
    public enum GPUVendor {

        /** No vendor. */
        UNKNOWN(0),
        /** NVIDIA, through the CUDA driver. */
        NVIDIA(1),
        /** AMD, through the HIP runtime. */
        AMD(2),
        /** Apple, through Metal. */
        APPLE(3);

        private final int code;

        GPUVendor(int code) {
            this.code = code;
        }

        /** The C enumerator's numeric value. */
        public int code() {
            return code;
        }

        /** Names the vendor a code holds, UNKNOWN for host pages or a code this build cannot name. */
        static GPUVendor of(int code) {
            for (GPUVendor candidate : values()) {
                if (candidate.code == code) {
                    return candidate;
                }
            }
            return UNKNOWN;
        }
    }

    /**
     * One GPU this process can drive, which every VRAM placement names by its position in
     * {@link Types#gpuDevices}. Mirrors {@code usearch_gpu_device_t}.
     *
     * @param vendor the vendor whose runtime drives the device.
     * @param vendorOrdinal the device's ordinal in its vendor's runtime.
     * @param gpuClass the class whose kernels run on it, null for one this build has no kernels for.
     * @param computeUnits streaming multiprocessors, compute units or GPU cores.
     * @param memoryBytes device memory in bytes, or the working set Metal recommends.
     * @param name the vendor's own name for the device.
     */
    public record GPUDevice(
            GPUVendor vendor,
            int vendorOrdinal,
            @Nullable GPUClass gpuClass,
            int computeUnits,
            long memoryBytes,
            String name) {

        /** Lifts a {@code usearch_gpu_device_t}. */
        static GPUDevice lift(MemorySegment device) {
            return new GPUDevice(
                    GPUVendor.of((int) DEVICE_VENDOR.get(device, 0L)),
                    (int) DEVICE_VENDOR_ORDINAL.get(device, 0L),
                    GPUClass.of((int) DEVICE_GPU_CLASS.get(device, 0L)),
                    (int) DEVICE_COMPUTE_UNITS.get(device, 0L),
                    (long) DEVICE_MEMORY_BYTES.get(device, 0L),
                    device.asSlice(DEVICE_NAME).getString(0));
        }
    }

    /**
     * Every GPU this process can drive, NVIDIA devices first, then AMD, then Apple, each at the
     * position a VRAM placement names it by; empty on a machine without GPUs. Each call opens every
     * GPU it lists. Calls {@code usearch_gpu_devices}.
     *
     * @throws StatusException when a vendor's runtime is present but refuses the listing.
     */
    public static List<GPUDevice> gpuDevices() {
        int capacity = Call.block(GPU_DEVICES, null, null, call -> {
            MemorySegment count = call.output(GPU_DEVICES_COUNT, Library.SIZE);
            return () -> Math.toIntExact((long) count.get(ValueLayout.JAVA_LONG, 0));
        });
        return Call.block(GPU_DEVICES, null, null, call -> {
            MemorySegment listed =
                    call.output(GPU_DEVICES_DEVICES, MemoryLayout.sequenceLayout(Math.max(capacity, 1), GPU_DEVICE));
            call.size(GPU_DEVICES_CAPACITY, capacity);
            return () -> {
                List<GPUDevice> devices = new ArrayList<>(capacity);
                for (int position = 0; position != capacity; ++position) {
                    devices.add(
                            GPUDevice.lift(listed.asSlice(position * GPU_DEVICE.byteSize(), GPU_DEVICE.byteSize())));
                }
                return List.copyOf(devices);
            };
        });
    }

    /**
     * Reads a GPU's position in {@link #gpuDevices}, which {@link Executor#forVRAM} takes, from its
     * vendor's name for it: {@code cuda:N}, {@code rocm:N} or {@code metal:N}, where
     * {@code N} is its ordinal in that vendor's runtime. Calls {@code usearch_device_from_name}.
     *
     * @throws StatusException INVALID_ARGUMENT on any other spelling, and DEVICE on a device this
     *     process cannot drive.
     */
    public static int deviceFromName(String name) {
        return BasicCalls.fromName(DEVICE_FROM_NAME, name);
    }

    // endregion: Classes and Devices

    // region: Executors

    /** What an executor does with its threads or streams once it goes idle. */
    public enum Mood {

        /** Idle threads sleep; the next call pays a wake-up. The default. */
        PARKED(0),
        /** Idle threads stay hot, trading power for the next call's latency. */
        SPINNING(1);

        private final int code;

        Mood(int code) {
            this.code = code;
        }

        /** The C enumerator's numeric value. */
        public int code() {
            return code;
        }

        /** Renders the mood as its C enumerator's stem. Calls {@code usearch_mood_name}. */
        @Override
        public String toString() {
            return Library.text(MOOD_NAME, code);
        }
    }

    /** How a search reaches the indexed entries it scores. */
    public enum Traversal {

        /** Walks the graph, scoring the entries the expansion reaches - approximate, the default. */
        WALK(1),
        /** Scores every entry published when the query's scan starts - exact, on RAM and NVMe handles. */
        SCAN(2);

        private final int code;

        Traversal(int code) {
            this.code = code;
        }

        /** The C enumerator's numeric value. */
        public int code() {
            return code;
        }

        /** Renders the traversal as its C enumerator's stem. Calls {@code usearch_traversal_name}. */
        @Override
        public String toString() {
            return Library.text(TRAVERSAL_NAME, code);
        }
    }

    /**
     * The workers every fanned-out verb runs on, shared across indexes: an executor owns host threads
     * or device streams and their scratch, an index owns entries.
     *
     * <p>
     * One factory per C constructor, each taking every argument its own kind takes: memory domains
     * and a thread count for RAM, device positions and optional streams for VRAM, where a single host
     * thread drives one stream per device, and device paths and a thread count for NVMe. Naming no
     * hardware derives it, and the kind must match the residency of every handle it drives.
     *
     * <p>
     * A receiver names the executor its verbs run on, and the index alone runs them on the caller's
     * thread. One call holds an executor at a time, and a second finding it held finishes
     * CONTENDED, as nothing queues; handles stay freely concurrent. A deferred call on a RAM
     * executor is handed to its pool, whose first worker runs the sequential steps and forks and
     * joins each parallel step, so polling alone finishes it; a call without an executor, or any
     * call in a build without OS threads, runs inline, and a VRAM verb returns final unless its
     * documentation says its stream finishes it.
     *
     * <pre>{@code
     * try (Executor pool = Executor.forRAM(new int[] {0, 1}, null, 16);
     *         DenseIndex index = DenseIndex.initRAM(new DenseOptions().dimensions(256), new int[0])) {
     *     index.on(pool).insert(keys, vectors);
     *     pool.drain(Mood.PARKED);
     * }
     * }</pre>
     */
    public static final class Executor implements AutoCloseable {

        private final Handle handle;

        private Executor(MemorySegment spawned) {
            this.handle = new Handle(spawned, EXECUTOR_FREE);
        }

        /** Runs one executor factory and adopts what it spawned. */
        private static Executor spawn(Verb verb, java.util.function.Consumer<Call> fill) {
            return Call.block(verb, null, null, call -> {
                MemorySegment spawned = call.output(verb.executor(), Library.POINTER);
                fill.accept(call);
                return () -> new Executor(spawned.get(Library.POINTER, 0));
            });
        }

        /**
         * Host workers for RAM-resident indexes, interleaved across the compute domains local to the
         * named NUMA nodes, so a dual-socket box names two and gets workers local to the shards they
         * walk.
         *
         * <p>
         * Calls {@code usearch_executor_for_ram}.
         *
         * @param memoryDomains NUMA node ids to place shards on; an empty list derives every node.
         * @param cpuClassCeiling the newest class whose instructions the threads wait with, never a
         *     limit on an index, whose constructor names its own; a class the machine lacks narrows
         *     rather than refuses, and {@code null} means no ceiling.
         * @param threads Workers to spawn; zero takes 7/8 of the cores those domains hold, since full
         *     occupancy starves the ordered publication path.
         * @throws StatusException OUT_OF_MEMORY when the scratch cannot be claimed.
         */
        public static Executor forRAM(int[] memoryDomains, @Nullable CPUClass cpuClassCeiling, long threads) {
            return forRAM(memoryDomains, cpuClassCeiling, threads, 0);
        }

        /**
         * Creates a RAM executor as {@link #forRAM(int[], CPUClass, long)} does, its scratch bounded.
         *
         * @param scratchLimit The ceiling on each thread's scratch bytes, past which a call throws
         *     OUT_OF_MEMORY; zero takes 1 GiB.
         */
        public static Executor forRAM(
                int[] memoryDomains, @Nullable CPUClass cpuClassCeiling, long threads, long scratchLimit) {
            return spawn(FOR_RAM, call -> {
                call.ram(call.arguments, FOR_RAM_RAM, memoryDomains);
                if (cpuClassCeiling != null) {
                    call.enumeration(FOR_RAM_CPU_CLASS_CEILING, cpuClassCeiling.code());
                }
                call.size(FOR_RAM_THREADS, threads);
                call.size(FOR_RAM_SCRATCH_LIMIT, scratchLimit);
            });
        }

        /**
         * One submission stream on every named device, all of them driven by the one thread that calls
         * the verbs, which is why this takes no thread count: the work has already left for the
         * accelerator by the time a second host thread would return.
         *
         * <p>
         * Calls {@code usearch_executor_for_vram}.
         *
         * @param devices GPU positions to place shards on, NVIDIA first, then AMD, then Apple, as
         *     {@code gpuDevices} lists them; an empty list drives every listed device of the first
         *     vendor with a known class.
         * @param gpuClassCeiling limits which devices it accepts, all of which must load one class at
         *     or under it, or it is refused as UNSUPPORTED; it never limits an index, whose
         *     constructor names its own, and {@code null} means no ceiling.
         * @param streams No streams, which has the executor open one non-blocking stream per device
         *     and destroy it with itself, or the caller's streams to adopt, one per device in
         *     {@code devices} order, an {@code id<MTLCommandQueue>} on Apple. The stream stays
         *     yours: the executor waits for it when it closes, and you destroy it after.
         * @param scratchLimit The ceiling on scratch bytes per device; zero lets scratch grow.
         * @throws StatusException DEVICE when a named device does not answer, and OUT_OF_MEMORY when
         *     the scratch cannot be claimed.
         */
        public static Executor forVRAM(
                int[] devices, @Nullable GPUClass gpuClassCeiling, MemorySegment[] streams, long scratchLimit) {
            return spawn(FOR_VRAM, call -> {
                call.vram(call.arguments, FOR_VRAM_VRAM, devices);
                if (gpuClassCeiling != null) {
                    call.enumeration(FOR_VRAM_GPU_CLASS_CEILING, gpuClassCeiling.code());
                }
                if (streams.length != 0 && streams.length != devices.length)
                    throw new StatusException(Status.SHAPE_MISMATCH, "pass no streams or one per device");
                if (streams.length != 0) {
                    call.pointer(FOR_VRAM_STREAMS, call.addresses(streams));
                }
                call.size(FOR_VRAM_SCRATCH_LIMIT, scratchLimit);
            });
        }

        /**
         * Host workers for NVMe-resident indexes, one submission ring apiece, across the compute
         * domains local to the devices the paths name - so striping across four drives names four.
         *
         * <p>
         * A path is whatever identifies a device to the engine that can reach it: a filesystem path
         * names a kernel device, and a transport identifier like {@code trtype:PCIe traddr:0000:5e:00.0}
         * names a namespace the kernel no longer owns.
         *
         * <p>
         * Calls {@code usearch_executor_for_nvme}.
         *
         * @param paths Devices or directories to place shards on; an empty list leaves every shard
         *     where its manifest points.
         * @param cpuClassCeiling the newest class whose instructions the threads wait with, never a
         *     limit on an index, whose constructor names its own; a class the machine lacks narrows
         *     rather than refuses, and {@code null} means no ceiling.
         * @param threads Workers to spawn; zero derives from those devices' queue capabilities.
         * @param nvmeClass the engine every ring submits through, opened exactly or refused;
         *     {@code null} tries io_uring, then AIO, then blocking reads.
         * @throws StatusException OUT_OF_MEMORY when the scratch cannot be claimed.
         */
        public static Executor forNVME(
                String[] paths, @Nullable CPUClass cpuClassCeiling, long threads, @Nullable NVMEClass nvmeClass) {
            return forNVME(paths, new int[0], cpuClassCeiling, threads, nvmeClass, 0);
        }

        /**
         * Opens an NVMe executor as {@link #forNVME(String[], CPUClass, long, NVMEClass)} does, its
         * threads and their scratch on the NUMA nodes named, and that scratch bounded.
         *
         * @param memoryDomains NUMA node ids the threads and their scratch sit on, the first winning
         *     over the devices' own; an empty list takes the devices' node.
         * @param scratchLimit The ceiling on each thread's scratch bytes, past which a call throws
         *     OUT_OF_MEMORY; zero takes 1 GiB.
         */
        public static Executor forNVME(
                String[] paths,
                int[] memoryDomains,
                @Nullable CPUClass cpuClassCeiling,
                long threads,
                @Nullable NVMEClass nvmeClass,
                long scratchLimit) {
            return spawn(FOR_NVME, call -> {
                call.nvme(call.arguments, FOR_NVME_NVME, paths);
                call.ram(call.arguments, FOR_NVME_RAM, memoryDomains);
                if (cpuClassCeiling != null) {
                    call.enumeration(FOR_NVME_CPU_CLASS_CEILING, cpuClassCeiling.code());
                }
                call.size(FOR_NVME_THREADS, threads);
                if (nvmeClass != null) {
                    call.enumeration(FOR_NVME_NVME_CLASS, nvmeClass.code());
                }
                call.size(FOR_NVME_SCRATCH_LIMIT, scratchLimit);
            });
        }

        /**
         * Waits until no call holds the executor, then sets what its threads do until the next call;
         * the last drain wins. Every call reports its own failure, so this reports only what befell the
         * executor itself.
         *
         * <p>
         * Calls {@code usearch_executor_drain}.
         *
         * @throws StatusException DEVICE on a lost device.
         * @throws IllegalStateException on a closed executor.
         */
        public void drain(Mood mood) {
            Call.block(DRAIN, null, this, call -> {
                call.enumeration(DRAIN_MOOD, mood.code());
                return () -> null;
            });
        }

        /**
         * Closes the executor, so every later call naming it raises {@link IllegalStateException}, waits
         * out the call holding it, and releases its threads, devices and queues at once, open
         * arenas or not. Closing again does nothing; never call it from a callback of the call it
         * holds, which waits forever on any thread but the one serving that call. Calls
         * {@code usearch_executor_close}, and the cleaner calls {@code usearch_executor_free} once
         * nothing reaches the executor.
         *
         * @throws StatusException CONTENDED, the executor left open, from a callback on the thread
         *     serving the call it holds; DEVICE, the executor closed all the same, when a device could
         *     not finish its work, as the memory that device may still write stays allocated.
         */
        @Override
        public void close() {
            handle.close(EXECUTOR_CLOSE);
        }

        /**
         * Where the executor's calls compute: VRAM when it drives GPUs, else RAM, for an NVMe one too,
         * once closed as well. Calls {@code usearch_executor_residency}.
         */
        public Residency residency() {
            try {
                return Residency.of(Library.residency(EXECUTOR_RESIDENCY, handle.shell()));
            } finally {
                Reference.reachabilityFence(this);
            }
        }

        /**
         * The handle a verb hands across.
         *
         * @throws IllegalStateException on a closed executor.
         */
        MemorySegment address() {
            return handle.address();
        }

        /** Renders the executor as the handle it wraps. */
        @Override
        public String toString() {
            return "Executor(" + handle + ")";
        }
    }

    // endregion: Executors

    // region: Arenas

    /**
     * Where an executor computes, and so where the arenas it makes keep their memory: host pages for
     * RAM and NVMe, device memory for VRAM.
     */
    public enum Residency {

        /** Host memory, walked by host threads. */
        RAM(1),
        /** Device memory, walked by device streams. */
        VRAM(2),
        /** NVMe drives, read through host submission rings into host memory. */
        NVME(3);

        private final int code;

        Residency(int code) {
            this.code = code;
        }

        /** The C enumerator's numeric value. */
        public int code() {
            return code;
        }

        /**
         * Names the residency a code holds.
         *
         * @throws StatusException UNKNOWN_KIND on a code this build cannot name.
         */
        static Residency of(int code) {
            for (Residency candidate : values()) {
                if (candidate.code == code) {
                    return candidate;
                }
            }
            throw new StatusException(Status.UNKNOWN_KIND, "the residency is unknown to this build");
        }

        /** Renders the residency as its C enumerator's stem. Calls {@code usearch_residency_name}. */
        @Override
        public String toString() {
            return Library.text(RESIDENCY_NAME, code);
        }
    }

    /**
     * Memory the library writes every output whose length scales with a call into - the matches of
     * {@link DenseIndex#search}, the rows of {@link DenseIndex#get}, the products of
     * {@link DenseIndex#multiply}, the monolith of {@link DenseIndex#saveBuffer} - reused across calls.
     *
     * <p>
     * It is host pages, or an executor's memory in the {@link Residency} it names, decided once, and
     * nothing is allocated until a call writes into it. Every output verb requires one and
     * answers a view over it; each call rewinds it, so a steady loop allocates once. A view ends at
     * the arena's next call: reading it afterwards throws CONTENDED, and a segment already read from
     * it holds whatever that call left; to keep one call's views past the next, pass the next call
     * another arena.
     *
     * <p>
     * An arena serves one call at a time and takes no lock: a second call naming it while the first
     * holds it fails with CONTENDED. A GPU arena serves only calls on the executor that made it,
     * which it keeps reachable and which must be closed after it. One the program drops without
     * closing is freed once neither it nor any view over it is reachable.
     *
     * <pre>{@code
     * try (Arena arena = new Arena(pool, Residency.RAM)) {
     *     for (Key key : keys) {
     *         DenseVectors vectors = index.on(pool).get(key, DType.F32, arena); // valid until the next call given `arena`
     *     }
     * }
     * }</pre>
     */
    public static final class Arena implements AutoCloseable {

        private final Handle handle;

        /** The GPU executor that made it, whose calls alone it serves, or {@code null} for a host one's. */
        private final @Nullable Executor vramExecutor;

        @SuppressWarnings("restricted")
        private java.lang.foreign.Arena viewing() {
            java.lang.foreign.Arena scope = java.lang.foreign.Arena.ofShared();
            MemorySegment.NULL.reinterpret(0, scope, ignored -> Reference.reachabilityFence(this));
            return scope;
        }

        /** The scope every view reads through, closed with the arena, keeping it reachable while a view is. */
        private final java.lang.foreign.Arena views = viewing();

        private static Handle init(@Nullable Executor executor, Residency residency) {
            return Call.block(ARENA_INIT, null, executor, call -> {
                call.enumeration(ARENA_INIT_RESIDENCY, residency.code());
                MemorySegment made = call.output(ARENA_INIT_ARENA, Library.POINTER);
                // The library reads the executor while it frees the arena, so its release keeps it alive.
                return () ->
                        new Handle(made.get(Library.POINTER, 0), ARENA_FREE, executor == null ? null : executor.handle);
            });
        }

        /** Host pages for calls on the calling thread. Calls {@code usearch_arena_init}. */
        public Arena() {
            this.handle = init(null, Residency.RAM);
            this.vramExecutor = null;
        }

        /**
         * Memory in the {@code residency} of {@code executor}. RAM of a GPU executor is page-locked
         * host memory, which every call copies its outputs to before it is final, so the host reads
         * results of a device it cannot read directly. A GPU arena is filled on that executor's
         * first stream, so it serves only calls on that executor. Every result is a host view, so
         * memory the host may not read is refused here, before any call runs, while Apple's shared
         * memory passes. Calls {@code usearch_arena_init}.
         *
         * @throws StatusException DEVICE for memory the host may not read, and for VRAM of an
         *     executor that drives no GPU.
         */
        public Arena(Executor executor, Residency residency) {
            this.handle = init(Objects.requireNonNull(executor), residency);
            this.vramExecutor = executor.residency() == Residency.VRAM ? executor : null;
            int deviceType = Library.deviceType(ARENA_DEVICE, handle.address());
            Reference.reachabilityFence(this);
            if (deviceType == ARROW_DEVICE_CUDA || deviceType == ARROW_DEVICE_ROCM) {
                close();
                throw new StatusException(Status.DEVICE, "the outputs are memory the host may not read");
            }
        }

        /**
         * The residency the arena was made with, RAM or VRAM, once closed as well. Calls
         * {@code usearch_arena_residency}.
         */
        public Residency residency() {
            try {
                return Residency.of(Library.residency(ARENA_RESIDENCY, handle.shell()));
            } finally {
                Reference.reachabilityFence(this);
            }
        }

        /**
         * The {@code usearch_arena_t} calls name.
         *
         * @throws IllegalStateException on a closed arena.
         */
        MemorySegment address() {
            return handle.address();
        }

        /**
         * The {@code usearch_arena_t} for a call on {@code executor}.
         *
         * @throws StatusException DEVICE when another executor's GPU stream grows and frees it.
         * @throws IllegalStateException on a closed arena.
         */
        MemorySegment serving(@Nullable Executor executor) {
            MemorySegment open = address();
            if (vramExecutor != null && vramExecutor != executor) {
                throw new StatusException(Status.DEVICE, "the arena serves another executor's calls");
            }
            return open;
        }

        /**
         * Widens a pointer a call wrote to the {@code length} bytes it addresses, readable until the
         * arena closes, and keeping the arena reachable meanwhile; the constructor already refused
         * memory the host may not read.
         *
         * @throws IllegalStateException once the arena was closed.
         */
        @SuppressWarnings("restricted")
        MemorySegment reach(MemorySegment pointer, long length) {
            return length == 0 ? MemorySegment.NULL : pointer.reinterpret(length, views, null);
        }

        /** The engine's generation of the arena, which every call that rewinds it advances once. */
        long generation() {
            try {
                return Library.generation(ARENA_GENERATION, handle.address());
            } finally {
                Reference.reachabilityFence(this);
            }
        }

        /**
         * Runs {@code copy} under a hold on the arena's outputs, so no call takes it meanwhile.
         *
         * @throws StatusException CONTENDED when a later call took the arena since {@code generation}
         *     wrote the result, or a call holds it now; UNINITIALIZED when a close got there first.
         */
        <T> T read(long generation, java.util.function.Supplier<T> copy) {
            MemorySegment address = handle.address();
            Library.settle(ARENA_HOLD_OUTPUTS, address);
            try {
                if (Library.generation(ARENA_GENERATION, address) != generation) {
                    throw new StatusException(
                            Status.CONTENDED, "a later call took the arena since this result was written");
                }
                return copy.get();
            } finally {
                Library.invoke(ARENA_RELEASE_OUTPUTS, address);
                Reference.reachabilityFence(this);
            }
        }

        /** Ends the scope every view reads through, unless another closer did first. */
        private void endViews() {
            try {
                views.close();
            } catch (IllegalStateException refused) {
                if (views.scope().isAlive()) {
                    throw refused;
                }
            }
        }

        /**
         * Invalidates every view over the arena and closes it, so every later call naming it raises
         * {@link IllegalStateException}, waits out the calls naming it, and frees its memory. Closing
         * again does nothing; never call it from a callback of a call naming it. A segment already read
         * from a view holds nothing, so the caller must not read it on another thread during the
         * close. Calls {@code usearch_arena_close}, and the cleaner calls {@code usearch_arena_free}
         * once nothing reaches the arena.
         *
         * @throws StatusException CONTENDED while a view is being read, the arena and its views left as
         *     they were; DEVICE, the arena closed all the same, when some memory could not be freed and
         *     stays allocated.
         */
        @Override
        public void close() {
            try {
                handle.close(ARENA_CLOSE);
            } finally {
                if (handle.retired()) {
                    endViews();
                }
            }
        }

        /** Renders the arena as the handle it wraps. */
        @Override
        public String toString() {
            return "Arena(" + handle + ")";
        }
    }

    /** The arena a result reads, and the generation the call that wrote it brought the arena to. */
    record Stamp(Arena arena, long generation) {

        /** Runs {@code copy}, which reads the result, under a hold on it; see {@link Arena#read}. */
        <T> T read(java.util.function.Supplier<T> copy) {
            return arena.read(generation, copy);
        }
    }

    // endregion: Arenas

    // region: Deferred Calls

    /** Blocks until an outcome is final. Calls {@code usearch_outcome_wait}. */
    private static void await(MemorySegment outcome) {
        try {
            int ignored = (int) OUTCOME_WAIT.invokeExact(outcome);
        } catch (Throwable failure) {
            throw Library.rethrow(failure);
        }
    }

    /**
     * A submitted call, which owns its outcome, argument structure and inputs, and uses its handles
     * and arena, until the call is final.
     *
     * <p>
     * {@link #status()} polls without blocking and {@link #join()} blocks until the call is final,
     * then answers what it produced or raises what it reported; the first join frees the outcome and
     * every later one repeats its answer. Closing an unfinished one waits for the call before freeing
     * what it passed, and a dropped one keeps what it passed until the call is final, when the collector
     * frees it without ever waiting. It starts no thread: waiting off the caller's thread is the
     * caller's own, as {@code withContext(Dispatchers.IO) { call.join() }} in a Kotlin coroutine or a
     * virtual thread in Java.
     *
     * <p>
     * One thread owns a deferred call at a time: it takes no lock, so polling, joining and closing it
     * from two threads at once is a race. Handing it to another thread is safe across any
     * happens-before edge, such as a queue or a future.
     *
     * <p>
     * Binding-only; joining and closing call {@code usearch_outcome_wait}.
     *
     * @param <Result> what the call answers once final.
     */
    public static final class Deferred<Result> implements AutoCloseable {

        private final Call call;
        private final Supplier<Result> finish;
        private final Cleaner.Cleanable release;

        /** The final status, kept by the first join before it frees the outcome. */
        private @Nullable Status settled;

        private boolean closed;

        /** What the first join answered or raised, which every later join repeats. */
        private @Nullable Result result;

        private @Nullable Throwable failure;

        Deferred(Call call, Supplier<Result> finish) {
            this.call = call;
            this.finish = finish;
            this.release = CLEANER.register(this, call);
        }

        /**
         * DEFERRED until the call is final, then its final status, read without blocking. Calls
         * {@code usearch_outcome_status}.
         *
         * @throws IllegalStateException once closed.
         */
        public Status status() {
            if (closed) {
                throw new IllegalStateException("usearch: the deferred call is closed");
            }
            return settled != null ? settled : call.status();
        }

        /**
         * Blocks until the call is final, then answers what it produced; a later join answers or
         * raises the same without waiting again.
         *
         * @throws StatusException the failure the call reported.
         * @throws IllegalStateException once closed.
         */
        public Result join() {
            if (closed) {
                throw new IllegalStateException("usearch: the deferred call is closed");
            }
            if (settled == null) {
                await(call.outcome);
                try {
                    Library.check(call.outcome);
                    result = finish.get();
                } catch (RuntimeException | Error raised) {
                    failure = raised;
                } finally {
                    settled = call.status();
                    release.clean();
                }
            }
            if (failure instanceof RuntimeException raised) {
                throw raised;
            }
            if (failure instanceof Error raised) {
                throw raised;
            }
            return result;
        }

        /** Waits for the call if it is not final yet, then frees what it passed. It is idempotent. */
        @Override
        public void close() {
            if (settled == null && !closed) {
                await(call.outcome);
            }
            closed = true;
            release.clean();
        }

        /** Renders the call as its status, without blocking. */
        @Override
        public String toString() {
            return "Deferred(" + (closed ? "closed" : status()) + ")";
        }
    }

    // endregion: Deferred Calls

    // region: Calls

    /**
     * Overflow-checked extent arithmetic, standing between every caller-supplied count and the
     * allocation or narrowing it drives. The C interface bounds neither the wanted count nor the row
     * count, so every product feeding an array length, a stride, or a boundary-crossing size passes
     * through here and a wrap becomes an OVERFLOW failure rather than a short slab.
     */
    static final class Extents {

        private Extents() {}

        /** Refuses a negative extent, which no count the C interface takes may be. */
        private static void nonNegative(long extent, String what) {
            if (extent < 0) {
                throw new StatusException(Status.SHAPE_MISMATCH, what + " is negative");
            }
        }

        /** Multiplies two non-negative extents, reporting OVERFLOW instead of wrapping. */
        static long product(long left, long right, String what) {
            nonNegative(left, what);
            nonNegative(right, what);
            if (left != 0 && right > Long.MAX_VALUE / left) {
                throw new StatusException(Status.OVERFLOW, what + " overflows sixty-four bits");
            }
            return left * right;
        }

        /** Adds two non-negative extents, reporting OVERFLOW instead of wrapping. */
        static long sum(long left, long right, String what) {
            nonNegative(left, what);
            nonNegative(right, what);
            if (left > Long.MAX_VALUE - right) {
                throw new StatusException(Status.OVERFLOW, what + " overflows sixty-four bits");
            }
            return left + right;
        }

        /**
         * Narrows an extent to the length of a Java array, reporting OVERFLOW when it does not fit.
         * The ceiling is a few slots below {@code Integer.MAX_VALUE}, which is where every JVM's array
         * header pushes it.
         */
        static int toArrayLength(long extent, String what) {
            nonNegative(extent, what);
            if (extent > Integer.MAX_VALUE - 8) {
                throw new StatusException(Status.OVERFLOW, what + " does not fit in a Java array");
            }
            return (int) extent;
        }

        /** Narrows an extent to an index, reporting OVERFLOW when it does not fit. */
        static int toIndex(long extent, String what) {
            nonNegative(extent, what);
            if (extent > Integer.MAX_VALUE) {
                throw new StatusException(Status.OVERFLOW, what + " does not fit in a Java index");
            }
            return (int) extent;
        }
    }

    /**
     * One verb taking an argument structure: the structure's layout, the downcall that takes it, and
     * the handles of the fields every call fills, each {@code null} where the structure has none.
     */
    record Verb(
            StructLayout arguments,
            MethodHandle handle,
            @Nullable VarHandle index,
            @Nullable VarHandle executor,
            VarHandle outcome,
            @Nullable VarHandle completion) {

        private static @Nullable VarHandle optional(StructLayout layout, String name) {
            for (MemoryLayout member : layout.memberLayouts()) {
                if (member.name().filter(name::equals).isPresent()) {
                    return Library.field(layout, name);
                }
            }
            return null;
        }

        Verb(String name, StructLayout arguments) {
            this(
                    arguments,
                    Library.verb(name),
                    optional(arguments, "index"),
                    optional(arguments, "executor"),
                    Library.field(arguments, "outcome"),
                    optional(arguments, "completion"));
        }

        /** The handle of one possibly nested field. */
        VarHandle field(String... path) {
            return Library.field(arguments, path);
        }

        /** The offset of one embedded structure, which its own layout's handles address from. */
        long at(String name) {
            return Library.offset(arguments, name);
        }
    }

    /**
     * A native handle freed once neither its owner nor a call naming it reaches it. Calls reference
     * its lifetime, so the free never runs under a call; a close only retires it.
     */
    static final class Handle {

        private final Release release;

        Handle(MemorySegment address, MethodHandle free) {
            this(address, free, null, null);
        }

        /** A child's handle, whose release keeps {@code parent} reachable until it freed the address. */
        Handle(MemorySegment address, MethodHandle free, @Nullable Handle parent) {
            this(address, free, parent, null);
        }

        /** A handle whose release keeps {@code parent} and the memory {@code viewed} it reads in place
         *  reachable until it has freed the address. */
        Handle(MemorySegment address, MethodHandle free, @Nullable Handle parent, @Nullable MemorySegment viewed) {
            release = new Release(address, free, parent, viewed);
            CLEANER.register(this, release);
        }

        /**
         * Frees a handle no call references, and leaves one a call still references to a later collection.
         * It owns the state the cleaner reads, so an explicit close can retire it first.
         */
        private static final class Release implements Runnable {

            /** The scope calls reference; closing it is what retires the handle. */
            volatile java.lang.foreign.Arena lifetime = java.lang.foreign.Arena.ofShared();

            private final MemorySegment address;
            private final MethodHandle free;
            private final @Nullable Handle parent;
            private final @Nullable MemorySegment viewed;
            private volatile boolean freed;

            /** Set by a close that leaves the free to the cleaner, refusing every later use. */
            volatile boolean retired;

            Release(MemorySegment address, MethodHandle free, @Nullable Handle parent, @Nullable MemorySegment viewed) {
                this.address = address;
                this.free = free;
                this.parent = parent;
                this.viewed = viewed;
            }

            @Override
            public void run() {
                if (freed) {
                    return;
                }
                try {
                    if (lifetime.scope().isAlive()) {
                        lifetime.close();
                    }
                } catch (IllegalStateException referenced) {
                    CLEANER.register(new Object(), this);
                    return;
                }
                freed = true;
                Library.invoke(free, address);
                Reference.reachabilityFence(parent);
                Reference.reachabilityFence(viewed);
            }
        }

        /** The scope calls reference. */
        java.lang.foreign.Arena lifetime() {
            return release.lifetime;
        }

        /**
         * The address calls name.
         *
         * @throws IllegalStateException on a closed handle.
         */
        MemorySegment address() {
            if (release.retired || !release.lifetime.scope().isAlive()) {
                throw new IllegalStateException("usearch: the handle is closed");
            }
            return release.address;
        }

        /** The address even once closed, for a query a closed handle still answers; the free waits for
         *  the cleaner, so the caller keeps the handle reachable. */
        MemorySegment shell() {
            return release.address;
        }

        /** Refuses every later use of the handle, leaving its free to the cleaner, which runs once
         *  nothing reaches it, children included, as each holds the handle it was made from. */
        void retire() {
            release.retired = true;
        }

        /** Whether a close retired the handle. */
        boolean retired() {
            return release.retired;
        }

        /**
         * Calls the C close {@code close}, then retires the handle unless the close was refused as
         * CONTENDED; a repeat does nothing.
         *
         * @throws StatusException when the close failed.
         */
        void close(MethodHandle close) {
            if (release.retired) {
                return;
            }
            try {
                Library.settle(close, address());
                retire();
            } catch (StatusException failure) {
                if (failure.status() != Status.CONTENDED) {
                    retire();
                }
                throw failure;
            } finally {
                Reference.reachabilityFence(this);
            }
        }

        @Override
        public String toString() {
            return release.lifetime.scope().isAlive() ? "at=" + Long.toHexString(release.address.address()) : "closed";
        }
    }

    /**
     * One call: its argument structure, its outcome, and everything it passes the library,
     * in memory that lives until the call is final - confined to the caller when blocking, shared
     * when deferred. As the cleaner of a dropped {@link Deferred}, it frees nothing the library may
     * still write and never waits: an unfinished call is left to a later collection.
     */
    static final class Call implements Runnable {

        final java.lang.foreign.Arena memory;
        final MemorySegment arguments;
        final MemorySegment outcome;
        private final Verb verb;

        /** Caller slabs the call reads or writes in place, kept until final. */
        private final List<MemorySegment> inputs = new ArrayList<>();

        /** Copies of fixed-size reports into the caller's objects, run once the call succeeded. */
        private final List<Runnable> reportCopies = new ArrayList<>();

        /** The handle the downcall references, so closing it from another thread raises instead of freeing it. */
        @Nullable
        Handle referenced;

        /** The index a cursor or stream call names beside the walk it references. */
        @Nullable
        Handle index;

        /** A reshard's sources and targets. */
        Handle @Nullable [] sources;

        Handle @Nullable [] targets;

        /** The plan the call names, and whether no other call may open it until this one is final. */
        BasicCalls.@Nullable PlanCell plan;

        boolean opensPlan;

        /** The terrain a geospatial index is made over, whose heights the call reads. */
        GeospatialIndex.@Nullable GeospatialTerrain terrain;

        /** The executor named in the structure, or {@code null} for the calling thread. */
        @Nullable
        Executor executor;

        private @Nullable Arena arena;

        /** The generation the call brings its arena to, which its results read current at. */
        private long generation;

        private Call(Verb verb, java.lang.foreign.Arena memory) {
            this.verb = verb;
            this.memory = memory;
            this.arguments = memory.allocate(verb.arguments());
            this.outcome = memory.allocate(Library.OUTCOME);
            verb.outcome().set(arguments, 0L, outcome);
        }

        private <Result> Supplier<Result> open(
                @Nullable Handle index, @Nullable Executor executor, Function<Call, Supplier<Result>> request) {
            VarHandle indexField = verb.index();
            if (index != null && indexField != null) {
                reference(indexField, index);
            }
            VarHandle executorField = verb.executor();
            if (executor != null && executorField != null) {
                pointer(executorField, executor.address());
                this.executor = executor;
            }
            return request.apply(this);
        }

        /** Calls the verb, passing the structure in the referenced handle's lifetime. */
        @SuppressWarnings("restricted")
        private void invoke() {
            Handle handle = referenced;
            MemorySegment passed =
                    handle == null ? arguments : arguments.reinterpret(arguments.byteSize(), handle.lifetime(), null);
            Library.invoke(verb.handle(), passed);
        }

        /** Lets go of everything the call named and frees its memory, once it is final or never reached the library. */
        private void release() {
            inputs.clear();
            index = null;
            sources = null;
            targets = null;
            terrain = null;
            if (opensPlan) {
                plan.letOpen();
            }
            opensPlan = false;
            plan = null;
            memory.close();
        }

        /**
         * Runs one verb blocking: fills its structure, calls, and answers what {@code request}'s
         * finisher reads once the call is final.
         *
         * @param index the handle the call references, or {@code null} for a verb that names none.
         * @param executor the executor named in the structure, or {@code null} for the calling thread.
         */
        static <Result> Result block(
                Verb verb,
                @Nullable Handle index,
                @Nullable Executor executor,
                Function<Call, Supplier<Result>> request) {
            Call call = new Call(verb, java.lang.foreign.Arena.ofConfined());
            try {
                Supplier<Result> finish = call.open(index, executor, request);
                call.invoke();
                Library.check(call.outcome);
                call.reportCopies.forEach(Runnable::run);
                return finish.get();
            } finally {
                call.release();
            }
        }

        /** Submits one verb deferred, answering a {@link Deferred} that owns the call until final. */
        static <Result> Deferred<Result> submit(
                Verb verb, @Nullable Handle index, Executor executor, Function<Call, Supplier<Result>> request) {
            Call call = new Call(verb, java.lang.foreign.Arena.ofShared());
            Supplier<Result> finish;
            try {
                call.enumeration(Objects.requireNonNull(verb.completion()), 1);
                finish = call.open(index, executor, request);
                call.invoke();
            } catch (RuntimeException | Error refused) {
                call.release();
                throw refused;
            }
            return new Deferred<>(call, () -> {
                call.reportCopies.forEach(Runnable::run);
                return finish.get();
            });
        }

        /** The outcome's status, read without waiting. Calls {@code usearch_outcome_status}. */
        Status status() {
            try {
                return Status.of((int) OUTCOME_STATUS.invokeExact(outcome));
            } catch (Throwable failure) {
                throw Library.rethrow(failure);
            }
        }

        /**
         * What a dropped {@link Deferred} runs: frees a final call, and leaves an unfinished one to a
         * later collection.
         */
        @Override
        public void run() {
            if (status() == Status.DEFERRED) {
                CLEANER.register(new Object(), this);
                return;
            }
            release();
        }

        /** Keeps a native slab the call reads or writes in place reachable until it is final. */
        MemorySegment keep(MemorySegment slab) {
            inputs.add(slab);
            return slab;
        }

        /** Points {@code field} at a handle and references it for the downcall. */
        void reference(VarHandle field, Handle handle) {
            pointer(field, handle.address());
            index = referenced;
            referenced = handle;
        }

        void size(VarHandle field, long value) {
            field.set(arguments, 0L, count(value));
        }

        /** Refuses a negative count, which no unsigned Java type stops and C would read as a huge size. */
        static long count(long value) {
            if (value < 0) throw new StatusException(Status.SHAPE_MISMATCH, "a count is negative");
            return value;
        }

        /** Writes a seed's 64 bits as they stand, since a seed is no count and its top bit no sign. */
        void seed(VarHandle field, long value) {
            field.set(arguments, 0L, value);
        }

        void enumeration(VarHandle field, int value) {
            field.set(arguments, 0L, value);
        }

        void pointer(VarHandle field, MemorySegment value) {
            field.set(arguments, 0L, value);
        }

        void key(long at, Key key) {
            key.write(arguments, at);
        }

        /** Allocates a zeroed output of {@code layout} in the call's memory and points {@code field} at it. */
        MemorySegment output(VarHandle field, MemoryLayout layout) {
            MemorySegment allocated = memory.allocate(layout);
            pointer(field, allocated);
            return allocated;
        }

        /** Passes native bytes in place, or copies heap ones into the call's memory. */
        MemorySegment input(MemorySegment bytes) {
            if (bytes.isNative()) {
                return keep(bytes);
            }
            return memory.allocate(bytes.byteSize(), 8).copyFrom(bytes);
        }

        /** Copies addresses into the call's memory as the array C reads. */
        MemorySegment addresses(MemorySegment[] addresses) {
            MemorySegment array = memory.allocate(Library.POINTER, Math.max(addresses.length, 1));
            for (int order = 0; order != addresses.length; ++order) {
                array.setAtIndex(Library.POINTER, order, addresses[order]);
            }
            return array;
        }

        /** Fills the {@code usearch_bytes_view_t} embedded at {@code at}. */
        void bytes(long at, MemorySegment bytes) {
            Library.BYTES_DATA.set(arguments, at, input(bytes));
            Library.BYTES_LENGTH.set(arguments, at, bytes.byteSize());
        }

        /** Fills the {@code usearch_bytes_view_t} embedded at {@code at} with a path, never terminated. */
        void path(long at, String path) {
            bytes(at, MemorySegment.ofArray(path.getBytes(StandardCharsets.UTF_8)));
        }

        /** Fills a RAM placement at {@code at} of {@code struct}, leaving an empty run as the null C derives from. */
        void ram(MemorySegment struct, long at, int[] domains) {
            if (domains.length != 0) {
                Library.RAM_DATA.set(struct, at, memory.allocateFrom(ValueLayout.JAVA_INT, domains));
                Library.RAM_COUNT.set(struct, at, (long) domains.length);
            }
        }

        /** Fills a VRAM placement at {@code at} of {@code struct}, leaving an empty run as the null C derives from. */
        void vram(MemorySegment struct, long at, int[] devices) {
            if (devices.length != 0) {
                Library.VRAM_DATA.set(struct, at, memory.allocateFrom(ValueLayout.JAVA_INT, devices));
                Library.VRAM_COUNT.set(struct, at, (long) devices.length);
            }
        }

        /** Fills an NVMe placement at {@code at} of {@code struct}, leaving an empty run as the null C derives from. */
        void nvme(MemorySegment struct, long at, String[] paths) {
            if (paths.length != 0) {
                MemorySegment views = memory.allocate(Library.BYTES_VIEW, paths.length);
                for (int order = 0; order != paths.length; ++order) {
                    byte[] encoded = paths[order].getBytes(StandardCharsets.UTF_8);
                    long view = order * Library.BYTES_VIEW.byteSize();
                    Library.BYTES_DATA.set(views, view, memory.allocateFrom(ValueLayout.JAVA_BYTE, encoded));
                    Library.BYTES_LENGTH.set(views, view, (long) encoded.length);
                }
                Library.NVME_PATHS.set(struct, at, views);
                Library.NVME_COUNT.set(struct, at, (long) paths.length);
            }
        }

        /** Copies keys into the call's memory as the packed run C reads. */
        MemorySegment staged(Key[] keys) {
            MemorySegment staged = memory.allocate((long) Key.BYTES * Math.max(keys.length, 1), 8);
            for (int row = 0; row != keys.length; ++row) {
                keys[row].write(staged, (long) row * Key.BYTES);
            }
            return staged;
        }

        /** Fills the {@code usearch_keys_view_t} embedded at {@code at} with one key per row. */
        void keys(long at, Key[] keys) {
            Library.KEYS_DATA.set(arguments, at, staged(keys));
            Library.KEYS_STRIDE.set(arguments, at, (long) Key.BYTES);
        }

        /** Fills the {@code usearch_rows_view_t} embedded at {@code at} over a matrix the call reads. */
        void rows(long at, RowsView view) {
            Library.ROWS_DATA.set(arguments, at, input(view.segment().asSlice(0, view.spanBytes())));
            Library.ROWS_STRIDE.set(arguments, at, view.strideBytes());
            Library.ROWS_COLUMNS.set(arguments, at, view.columns());
            Library.ROWS_DTYPE.set(arguments, at, view.dtype().code());
        }

        /**
         * Points {@code field} at the arena the call writes its outputs into.
         *
         * @throws StatusException DEVICE when the arena serves only another GPU executor.
         * @throws IllegalStateException on a closed arena.
         */
        void arena(VarHandle field, Arena held) {
            pointer(field, held.serving(executor));
            arena = held;
            generation = held.generation() + 1;
        }

        /** The arena this call writes into, and the generation it brings it to. */
        Stamp stamp() {
            return new Stamp(Objects.requireNonNull(arena), generation);
        }

        /** Widens a pointer this call wrote into its arena to the {@code length} bytes it addresses. */
        MemorySegment reach(MemorySegment pointer, long length) {
            return Objects.requireNonNull(arena).reach(pointer, length);
        }

        /** Points {@code field} at a fresh traversal-stats struct, copied out once the call succeeded. */
        void stats(VarHandle field, DenseIndex.@Nullable DenseTraversalStats stats) {
            if (stats != null) {
                MemorySegment reported = output(field, Library.TRAVERSAL_STATS);
                reportCopies.add(() -> stats.read(reported));
            }
        }

        /** Fills the {@code usearch_predicate_t} embedded at {@code at} with an upcall reaching {@code admitter}. */
        @SuppressWarnings("restricted")
        void predicate(long at, @Nullable Admitter admitter) {
            if (admitter != null) {
                MethodHandle upcall = admitter.each() != null
                        ? ADMISSION.bindTo(admitter.each())
                        : BATCH_ADMISSION.bindTo(admitter.batch());
                MemorySegment stub = Linker.nativeLinker().upcallStub(upcall, ADMITTING, memory);
                Library.PREDICATE_CALLBACK.set(arguments, at, stub);
                Library.PREDICATE_COST.set(arguments, at, admitter.cost().code());
            }
        }

        /** Fills the {@code usearch_progress_t} embedded at {@code at} with an upcall reaching {@code progress}. */
        @SuppressWarnings("restricted")
        void progress(long at, @Nullable Progress progress) {
            if (progress != null) {
                MemorySegment stub =
                        Linker.nativeLinker().upcallStub(CONTINUATION.bindTo(progress), CONTINUING, memory);
                Library.PROGRESS_CALLBACK.set(arguments, at, stub);
            }
        }
    }

    // endregion: Calls

    // region: Introspection

    /** The version of the linked library. Calls {@code usearch_version_name}. */
    public static String version() {
        return Library.text(VERSION);
    }

    /**
     * The hardware capabilities the linked binary was compiled with, comma separated. Calls
     * {@code usearch_capabilities_compiled}.
     */
    public static String capabilitiesCompiled() {
        return Library.names(CAPABILITIES_COMPILED);
    }

    /**
     * A mask of the dense storage dtypes the linked binary was compiled with, bit {@code n} set for
     * the {@link DType} whose {@link DType#code() code} is {@code n}; every other dtype is refused
     * as {@link Status#UNSUPPORTED}.
     */
    public static long denseDTypesCompiled() {
        return Library.mask(DENSE_DTYPES_COMPILED);
    }

    /**
     * A mask of the shapes metrics the linked binary was compiled with, bit {@code n} set for the
     * {@link ShapesIndex.ShapesMetric} whose code is {@code n}; zero when it leaves shapes out.
     */
    public static long shapesMetricsCompiled() {
        return Library.mask(SHAPES_METRICS_COMPILED);
    }

    /**
     * A mask of the shapes storage widths the linked binary was compiled with, bit {@code n} set for
     * the {@link DType} whose {@link DType#code() code} is {@code n}; zero when it leaves shapes out.
     */
    public static long shapesDTypesCompiled() {
        return Library.mask(SHAPES_DTYPES_COMPILED);
    }

    /**
     * A mask of the sequence metrics the linked binary was compiled with, bit {@code n} set for the
     * {@link SequenceIndex.SequenceMetric} whose code is {@code n}; zero when it leaves sequences out.
     */
    public static long sequenceMetricsCompiled() {
        return Library.mask(SEQUENCE_METRICS_COMPILED);
    }

    /**
     * A mask of the geospatial relations the linked binary was compiled with, bit {@code n} set for
     * the {@link GeospatialIndex.GeospatialRelation} of ordinal {@code n}; zero when it leaves
     * geospatial indexes out.
     */
    public static long geospatialRelationsCompiled() {
        return Library.mask(GEOSPATIAL_RELATIONS_COMPILED);
    }

    /**
     * The hardware capabilities the current machine offers at runtime, comma separated. Calls
     * {@code usearch_capabilities_available}.
     */
    public static String capabilitiesAvailable() {
        return Library.names(CAPABILITIES_AVAILABLE);
    }

    // endregion: Introspection

    // region: Entry Points

    /** Releases every handle, arena and deferred call the program dropped without closing. */
    static final Cleaner CLEANER = Cleaner.create();

    /** {@code usearch_predicate_callback_t}. */
    private static final FunctionDescriptor ADMITTING =
            FunctionDescriptor.ofVoid(Library.POINTER, Library.POINTER, Library.SIZE, Library.POINTER);

    /** {@code usearch_progress_callback_t}. */
    private static final FunctionDescriptor CONTINUING =
            FunctionDescriptor.of(Library.ENUM, Library.SIZE, Library.SIZE, Library.POINTER);

    private static final MethodHandle ADMISSION;
    private static final MethodHandle BATCH_ADMISSION;
    private static final MethodHandle CONTINUATION;

    static {
        MethodHandles.Lookup lookup = MethodHandles.lookup();
        try {
            ADMISSION = lookup.findStatic(
                    Types.class, "admission", ADMITTING.toMethodType().insertParameterTypes(0, Predicate.class));
            BATCH_ADMISSION = lookup.findStatic(
                    Types.class,
                    "batchAdmission",
                    ADMITTING.toMethodType().insertParameterTypes(0, BatchPredicate.class));
            CONTINUATION = lookup.findStatic(
                    Types.class, "continuation", CONTINUING.toMethodType().insertParameterTypes(0, Progress.class));
        } catch (ReflectiveOperationException missing) {
            throw new ExceptionInInitializerError(missing);
        }
    }

    private static final MethodHandle VERSION =
            Library.downcall("usearch_version_name", FunctionDescriptor.of(Library.POINTER));

    private static final MethodHandle DEVICE_FROM_NAME = BasicCalls.nameReader("usearch_device_from_name");

    private static final MethodHandle CAPABILITIES_COMPILED = Library.downcall(
            "usearch_capabilities_compiled", FunctionDescriptor.of(Library.SIZE, Library.POINTER, Library.SIZE));

    private static final MethodHandle DENSE_DTYPES_COMPILED =
            Library.downcall("usearch_dense_dtypes_compiled", FunctionDescriptor.of(ValueLayout.JAVA_LONG));

    private static final MethodHandle SHAPES_METRICS_COMPILED =
            Library.downcall("usearch_shapes_metrics_compiled", FunctionDescriptor.of(ValueLayout.JAVA_LONG));

    private static final MethodHandle SHAPES_DTYPES_COMPILED =
            Library.downcall("usearch_shapes_dtypes_compiled", FunctionDescriptor.of(ValueLayout.JAVA_LONG));

    private static final MethodHandle SEQUENCE_METRICS_COMPILED =
            Library.downcall("usearch_sequence_metrics_compiled", FunctionDescriptor.of(ValueLayout.JAVA_LONG));

    private static final MethodHandle GEOSPATIAL_RELATIONS_COMPILED =
            Library.downcall("usearch_geospatial_relations_compiled", FunctionDescriptor.of(ValueLayout.JAVA_LONG));

    private static final MethodHandle CAPABILITIES_AVAILABLE = Library.downcall(
            "usearch_capabilities_available", FunctionDescriptor.of(Library.SIZE, Library.POINTER, Library.SIZE));

    private static final MethodHandle STATUS_NAME = Library.namer("usearch_status_name");
    private static final MethodHandle DTYPE_NAME = Library.namer("usearch_dtype_name");
    private static final MethodHandle MOOD_NAME = Library.namer("usearch_mood_name");
    private static final MethodHandle CPU_CLASS_NAME = Library.namer("usearch_cpu_class_name");
    private static final MethodHandle GPU_CLASS_NAME = Library.namer("usearch_gpu_class_name");
    private static final MethodHandle LOAD_PATH_NAME = Library.namer("usearch_load_path_name");
    private static final MethodHandle NVME_CLASS_NAME = Library.namer("usearch_nvme_class_name");
    private static final MethodHandle RESIDENCY_NAME = Library.namer("usearch_residency_name");
    private static final MethodHandle TRAVERSAL_NAME = Library.namer("usearch_traversal_name");
    private static final MethodHandle PHASE_NAME = Library.namer("usearch_phase_name");

    private static final MethodHandle OUTCOME_WAIT =
            Library.downcall("usearch_outcome_wait", FunctionDescriptor.of(Library.ENUM, Library.POINTER));
    private static final MethodHandle OUTCOME_STATUS =
            Library.downcall("usearch_outcome_status", FunctionDescriptor.of(Library.ENUM, Library.POINTER));

    /** {@code usearch_executor_for_ram_t}. */
    private static final Verb FOR_RAM = new Verb(
            "usearch_executor_for_ram",
            MemoryLayout.structLayout(
                    Library.POINTER.withName("executor"),
                    Library.POINTER.withName("outcome"),
                    Library.placement("ram"),
                    Library.ENUM.withName("cpu_class_ceiling"),
                    Library.padding(),
                    Library.SIZE.withName("threads"),
                    Library.SIZE.withName("scratch_limit")));

    private static final long FOR_RAM_RAM = FOR_RAM.at("ram");
    private static final VarHandle FOR_RAM_CPU_CLASS_CEILING = FOR_RAM.field("cpu_class_ceiling");
    private static final VarHandle FOR_RAM_THREADS = FOR_RAM.field("threads");
    private static final VarHandle FOR_RAM_SCRATCH_LIMIT = FOR_RAM.field("scratch_limit");

    /** {@code usearch_executor_for_vram_t}. */
    private static final Verb FOR_VRAM = new Verb(
            "usearch_executor_for_vram",
            MemoryLayout.structLayout(
                    Library.POINTER.withName("executor"),
                    Library.POINTER.withName("outcome"),
                    Library.placement("vram"),
                    Library.ENUM.withName("gpu_class_ceiling"),
                    Library.padding(),
                    Library.POINTER.withName("streams"),
                    Library.SIZE.withName("scratch_limit")));

    private static final long FOR_VRAM_VRAM = FOR_VRAM.at("vram");
    private static final VarHandle FOR_VRAM_GPU_CLASS_CEILING = FOR_VRAM.field("gpu_class_ceiling");
    private static final VarHandle FOR_VRAM_STREAMS = FOR_VRAM.field("streams");
    private static final VarHandle FOR_VRAM_SCRATCH_LIMIT = FOR_VRAM.field("scratch_limit");

    /** {@code usearch_executor_for_nvme_t}. */
    private static final Verb FOR_NVME = new Verb(
            "usearch_executor_for_nvme",
            MemoryLayout.structLayout(
                    Library.POINTER.withName("executor"),
                    Library.POINTER.withName("outcome"),
                    Library.placement("nvme"),
                    Library.placement("ram"),
                    Library.ENUM.withName("cpu_class_ceiling"),
                    Library.padding(),
                    Library.SIZE.withName("threads"),
                    Library.ENUM.withName("nvme_class"),
                    Library.padding(),
                    Library.SIZE.withName("scratch_limit")));

    private static final long FOR_NVME_NVME = FOR_NVME.at("nvme");
    private static final long FOR_NVME_RAM = FOR_NVME.at("ram");
    private static final VarHandle FOR_NVME_CPU_CLASS_CEILING = FOR_NVME.field("cpu_class_ceiling");
    private static final VarHandle FOR_NVME_THREADS = FOR_NVME.field("threads");
    private static final VarHandle FOR_NVME_NVME_CLASS = FOR_NVME.field("nvme_class");
    private static final VarHandle FOR_NVME_SCRATCH_LIMIT = FOR_NVME.field("scratch_limit");

    /** {@code usearch_executor_drain_t}. */
    private static final Verb DRAIN = new Verb(
            "usearch_executor_drain",
            MemoryLayout.structLayout(
                    Library.POINTER.withName("executor"),
                    Library.POINTER.withName("outcome"),
                    Library.ENUM.withName("mood"),
                    Library.padding()));

    private static final VarHandle DRAIN_MOOD = DRAIN.field("mood");

    private static final MethodHandle EXECUTOR_RESIDENCY =
            Library.downcall("usearch_executor_residency", FunctionDescriptor.of(Library.ENUM, Library.POINTER));

    private static final MethodHandle EXECUTOR_CLOSE =
            Library.downcall("usearch_executor_close", FunctionDescriptor.ofVoid(Library.POINTER));

    private static final MethodHandle EXECUTOR_FREE =
            Library.downcall("usearch_executor_free", FunctionDescriptor.ofVoid(Library.POINTER));

    /** {@code usearch_arena_init_t}. */
    private static final Verb ARENA_INIT = new Verb(
            "usearch_arena_init",
            MemoryLayout.structLayout(
                    Library.POINTER.withName("arena"),
                    Library.POINTER.withName("executor"),
                    Library.ENUM.withName("residency"),
                    Library.padding(),
                    Library.POINTER.withName("outcome")));

    private static final VarHandle ARENA_INIT_ARENA = ARENA_INIT.field("arena");
    private static final VarHandle ARENA_INIT_RESIDENCY = ARENA_INIT.field("residency");

    private static final MethodHandle ARENA_RESIDENCY =
            Library.downcall("usearch_arena_residency", FunctionDescriptor.of(Library.ENUM, Library.POINTER));

    private static final MethodHandle ARENA_DEVICE = Library.downcall(
            "usearch_arena_device", FunctionDescriptor.ofVoid(Library.POINTER, Library.POINTER, Library.POINTER));

    /** The Arrow device types of memory the host may not read. */
    private static final int ARROW_DEVICE_CUDA = 2;

    private static final int ARROW_DEVICE_ROCM = 10;

    private static final MethodHandle ARENA_HOLD_OUTPUTS =
            Library.downcall("usearch_arena_hold_outputs", FunctionDescriptor.ofVoid(Library.POINTER));

    private static final MethodHandle ARENA_RELEASE_OUTPUTS =
            Library.downcall("usearch_arena_release_outputs", FunctionDescriptor.ofVoid(Library.POINTER));

    private static final MethodHandle ARENA_GENERATION =
            Library.downcall("usearch_arena_generation", FunctionDescriptor.of(ValueLayout.JAVA_LONG, Library.POINTER));

    private static final MethodHandle ARENA_CLOSE =
            Library.downcall("usearch_arena_close", FunctionDescriptor.ofVoid(Library.POINTER));

    /** {@code usearch_arena_free}, which comes after every hold on the outputs is released. */
    private static final MethodHandle ARENA_FREE =
            Library.downcall("usearch_arena_free", FunctionDescriptor.ofVoid(Library.POINTER));

    /** {@code usearch_gpu_device_t}. */
    private static final StructLayout GPU_DEVICE = MemoryLayout.structLayout(
            Library.ENUM.withName("vendor"),
            ValueLayout.JAVA_INT.withName("vendor_ordinal"),
            Library.ENUM.withName("gpu_class"),
            ValueLayout.JAVA_INT.withName("compute_units"),
            ValueLayout.JAVA_LONG.withName("memory_bytes"),
            MemoryLayout.sequenceLayout(64, ValueLayout.JAVA_BYTE).withName("name"));

    private static final VarHandle DEVICE_VENDOR = Library.field(GPU_DEVICE, "vendor");
    private static final VarHandle DEVICE_VENDOR_ORDINAL = Library.field(GPU_DEVICE, "vendor_ordinal");
    private static final VarHandle DEVICE_GPU_CLASS = Library.field(GPU_DEVICE, "gpu_class");
    private static final VarHandle DEVICE_COMPUTE_UNITS = Library.field(GPU_DEVICE, "compute_units");
    private static final VarHandle DEVICE_MEMORY_BYTES = Library.field(GPU_DEVICE, "memory_bytes");
    private static final long DEVICE_NAME = GPU_DEVICE.byteOffset(MemoryLayout.PathElement.groupElement("name"));

    /** {@code usearch_gpu_devices_t}. */
    private static final Verb GPU_DEVICES = new Verb(
            "usearch_gpu_devices",
            MemoryLayout.structLayout(
                    Library.POINTER.withName("outcome"),
                    Library.POINTER.withName("devices"),
                    Library.SIZE.withName("devices_capacity"),
                    Library.POINTER.withName("devices_count")));

    private static final VarHandle GPU_DEVICES_DEVICES = GPU_DEVICES.field("devices");
    private static final VarHandle GPU_DEVICES_CAPACITY = GPU_DEVICES.field("devices_capacity");
    private static final VarHandle GPU_DEVICES_COUNT = GPU_DEVICES.field("devices_count");

    // endregion: Entry Points
}
