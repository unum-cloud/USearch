/**
 *  @file csharp/src/Cloud.Unum.USearch/Types.cs
 *  @author Ash Vardanian
 *  @date September 8, 2026
 *  @brief The vocabulary every modality shares: status codes, keys, executors, arenas and the exception they raise.
 */
using System;
using System.Buffers;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Text;
using System.Threading;
using System.Threading.Tasks;

using static Cloud.Unum.USearch.NativeMethods;

namespace Cloud.Unum.USearch;

#region Errors

/// <summary>
/// What went wrong, in the vocabulary the C interface defines - one enumerator per
/// <c>usearch_status_*_k</c>, numbered alike. A <see cref="USearchException"/> never holds
/// <see cref="Success"/> or <see cref="Deferred"/>, which only <see cref="Deferred.Status"/> reads.
/// </summary>
public enum Status : int
{
    /// <summary>The call completed and holds no message.</summary>
    Success = 0,
    /// <summary>The call was submitted deferred and is not final yet; the one non-final status.</summary>
    Deferred = 1,
    /// <summary>An allocation or reservation could not be satisfied.</summary>
    OutOfMemory = 2,
    /// <summary>Dimensionality or row counts disagree.</summary>
    ShapeMismatch = 3,
    /// <summary>A stride or packing the engine cannot traverse.</summary>
    UnsupportedLayout = 4,
    /// <summary>A scalar, metric, or residency tag this build does not know.</summary>
    UnknownKind = 5,
    /// <summary>A mutating verb reached a handle that serves its checkpoint in place.</summary>
    ReadOnly = 6,
    /// <summary>A file could not be opened, read, written, or parsed.</summary>
    Io = 7,
    /// <summary>A device could not be selected, or its memory could not be claimed.</summary>
    Device = 8,
    /// <summary>A caller-supplied representation could not be decoded.</summary>
    Malformed = 9,
    /// <summary>The library reported neither success nor a failure.</summary>
    Internal = 10,
    /// <summary>A hard design ceiling was reached, like the 32-bit identity space.</summary>
    Overflow = 11,
    /// <summary>The verb needs a prior successful reservation that never happened.</summary>
    Uninitialized = 12,
    /// <summary>The request contradicts an already-frozen configuration.</summary>
    ConfigMismatch = 13,
    /// <summary>A synchronization contract was violated - an executor or an arena serving another
    /// call, or a blocking call from inside a callback of the executor it would wait on.</summary>
    Contended = 14,
    /// <summary>A progress handler asked the operation to stop; what the finished increments leave
    /// behind is each verb's own contract.</summary>
    Cancelled = 15,
    /// <summary>The verb is declared for every residency but this one does not implement it.</summary>
    Unsupported = 16,
    /// <summary>An argument breaks the verb's contract - a required value left out, or a name no
    /// table spells.</summary>
    InvalidArgument = 17,
}

/// <summary>
/// One failed call: a <see cref="USearch.Status"/> every caller can branch on, and the detail
/// the status cannot hold. Faults this binding catches before the boundary report the status
/// the engine would have reported for the same fault.
/// </summary>
public class USearchException : Exception
{
    /// <summary>Initializes a failure holding a status and its detail.</summary>
    /// <param name="status">What went wrong.</param>
    /// <param name="message">The detail the status cannot hold.</param>
    public USearchException(Status status, string message) : base($"usearch: {status.Name()}: {message}")
    {
        this.Status = status;
    }

    /// <summary>Initializes a failure holding a status, its detail, and the exception behind it.</summary>
    /// <param name="status">What went wrong.</param>
    /// <param name="message">The detail the status cannot hold.</param>
    /// <param name="cause">The exception this failure wraps.</param>
    public USearchException(Status status, string message, Exception cause)
        : base($"usearch: {status.Name()}: {message}", cause)
    {
        this.Status = status;
    }

    /// <summary>What went wrong.</summary>
    public Status Status { get; }
}

/// <summary>
/// The <c>usearch_outcome_t</c> one call writes: a status every caller can branch on, and a static
/// message holding the detail the status cannot. Messages are static library storage, so nothing
/// here is deallocated.
/// </summary>
[StructLayout(LayoutKind.Sequential)]
internal struct NativeOutcome
{
    /// <summary>What went wrong, <see cref="Status.Success"/>, or <see cref="Status.Deferred"/> until final.</summary>
    public Status Status;
    /// <summary>The static message, null exactly when the status is success.</summary>
    public IntPtr Message;

    /// <summary>Turns the outcome of a final call into a thrown failure.</summary>
    internal readonly void ThrowIfFailed()
    {
        if (this.Status == Status.Success)
        {
            return;
        }

        throw new USearchException(
            this.Status, Marshal.PtrToStringUTF8(this.Message) ?? "the library reported no detail");
    }
}

#endregion Errors

#region Names

/// <summary>
/// The canonical lowercase, dash-separated spelling of every closed set, read from the C name tables
/// rather than restated here, and the inverse that reads one back.
/// </summary>
public static partial class Names
{
    /// <summary>Spells a status, as <see cref="Status.ShapeMismatch"/> spells "shape-mismatch". Calls
    /// <c>usearch_status_name</c>.</summary>
    /// <param name="status">The status to spell.</param>
    /// <returns>The canonical spelling, or "unrecognized" for a value no status holds.</returns>
    public static string Name(this Status status) => Spelled(usearch_status_name(status));

    /// <summary>Spells a scalar kind, as <see cref="Scalar.F32"/> spells "f32". Calls
    /// <c>usearch_scalar_name</c>.</summary>
    /// <param name="scalar">The scalar kind to spell.</param>
    /// <returns>The canonical spelling.</returns>
    public static string Name(this Scalar scalar) => Spelled(usearch_scalar_name(scalar));

    /// <summary>Spells a mood, as <see cref="Mood.Parked"/> spells "parked". Calls
    /// <c>usearch_mood_name</c>.</summary>
    /// <param name="mood">The mood to spell.</param>
    /// <returns>The canonical spelling.</returns>
    public static string Name(this Mood mood) => Spelled(usearch_mood_name(mood));

    /// <summary>Spells a residency, as <see cref="Residency.Vram"/> spells "vram". Calls
    /// <c>usearch_residency_name</c>.</summary>
    /// <param name="residency">The residency to spell.</param>
    /// <returns>The canonical spelling.</returns>
    public static string Name(this Residency residency) => Spelled(usearch_residency_name(residency));

    /// <summary>Spells a traversal, as <see cref="Traversal.Scan"/> spells "scan". Calls
    /// <c>usearch_traversal_name</c>.</summary>
    /// <param name="traversal">The traversal to spell.</param>
    /// <returns>The canonical spelling.</returns>
    public static string Name(this Traversal traversal) => Spelled(usearch_traversal_name(traversal));

    /// <summary>Reads a status back from its spelling. Calls <c>usearch_status_from_name</c>.</summary>
    /// <param name="name">The canonical spelling.</param>
    /// <param name="status">The status it spells.</param>
    /// <returns>True when the spelling names a status, false otherwise.</returns>
    public static bool TryParse(string name, out Status status)
    {
        Status parsed = default;
        bool read = Read(name, view => usearch_status_from_name(view, out parsed)) == Status.Success;
        status = parsed;
        return read;
    }

    /// <summary>Reads a scalar kind back from its spelling. Calls <c>usearch_scalar_from_name</c>.</summary>
    /// <param name="name">The canonical spelling.</param>
    /// <param name="scalar">The scalar kind it spells.</param>
    /// <returns>True when the spelling names a scalar kind, false otherwise.</returns>
    public static bool TryParse(string name, out Scalar scalar)
    {
        Scalar parsed = default;
        bool read = Read(name, view => usearch_scalar_from_name(view, out parsed)) == Status.Success;
        scalar = parsed;
        return read;
    }

    /// <summary>Reads a mood back from its spelling. Calls <c>usearch_mood_from_name</c>.</summary>
    /// <param name="name">The canonical spelling.</param>
    /// <param name="mood">The mood it spells.</param>
    /// <returns>True when the spelling names a mood, false otherwise.</returns>
    public static bool TryParse(string name, out Mood mood)
    {
        Mood parsed = default;
        bool read = Read(name, view => usearch_mood_from_name(view, out parsed)) == Status.Success;
        mood = parsed;
        return read;
    }

    /// <summary>Reads a traversal back from its spelling. Calls <c>usearch_traversal_from_name</c>.</summary>
    /// <param name="name">The canonical spelling.</param>
    /// <param name="traversal">The traversal it spells.</param>
    /// <returns>True when the spelling names a traversal, false otherwise.</returns>
    public static bool TryParse(string name, out Traversal traversal)
    {
        Traversal parsed = default;
        bool read = Read(name, view => usearch_traversal_from_name(view, out parsed)) == Status.Success;
        traversal = parsed;
        return read;
    }

    /// <summary>Reads a GPU's position in <see cref="USearchCapabilities.GpuDevices"/>, which
    /// <see cref="Executor.ForVram"/> takes, from its vendor's name for it. Calls
    /// <c>usearch_device_from_name</c>.</summary>
    /// <param name="name"><c>cuda:N</c>, <c>rocm:N</c> or <c>metal:N</c>, where <c>N</c> is the
    /// device's ordinal in that vendor's runtime.</param>
    /// <returns>The device's position.</returns>
    /// <exception cref="USearchException"><see cref="Status.InvalidArgument"/> on any other spelling,
    /// and <see cref="Status.Device"/> on a device this process cannot drive.</exception>
    public static int DeviceFromName(string name)
    {
        int device = default;
        Status status = Read(name, view => usearch_device_from_name(view, out device));
        return status == Status.Success
            ? device
            : throw new USearchException(status, $"\"{name}\" spells no GPU this process drives");
    }

    /// <summary>Copies a static spelling out of the library.</summary>
    private static string Spelled(IntPtr spelling) => Marshal.PtrToStringUTF8(spelling) ?? string.Empty;

    /// <summary>Passes a spelling to a C parser, whose fallbacks the round trip above tells apart from
    /// a genuine match, since the tables answer a default rather than a failure.</summary>
    private static unsafe TValue Read<TValue>(string name, Func<NativeBytesView, TValue> parse)
    {
        byte[] encoded = Encoding.UTF8.GetBytes(name);
        fixed (byte* data = encoded)
        {
            return parse(new NativeBytesView { Data = (IntPtr)data, Length = (nuint)encoded.Length });
        }
    }
}

#endregion Names

#region Keys

/// <summary>
/// A 128-bit entry identity, most significant byte first, rendered as a lowercase dashed UUID.
/// Mirrors <c>usearch_key_t</c>.
/// </summary>
/// <remarks>
/// Keys need not be unique: several entries may share one, and <see cref="DenseIndex.Count"/>
/// reports how many. Integer identities park in the low eight bytes, so the key 42 prints as
/// <c>00000000-0000-0000-0000-00000000002a</c>.
/// <para>
/// The sixteen bytes are held in the order the ABI fixes rather than in a <see cref="Guid"/> field,
/// whose first three groups sit little-endian in memory and would cross the boundary byte-swapped.
/// The UUID vocabulary is reached through <see cref="ToGuid"/> and <see cref="FromGuid"/> instead,
/// and it is what renders and parses a key.
/// </para>
/// </remarks>
[StructLayout(LayoutKind.Sequential)]
public struct Key : IEquatable<Key>
{
    /// <summary>The number of identity bytes a key holds.</summary>
    public const int ByteCount = 16;

    /// <summary>The sixteen identity bytes, most significant first.</summary>
    private KeyBytes _bytes;

    /// <summary>The sixteen identity bytes of one key, laid out as the C struct spells them.</summary>
    [InlineArray(ByteCount)]
    private struct KeyBytes
    {
        /// <summary>The first byte; the inline array supplies the fifteen that follow.</summary>
        private byte _first;
    }

    /// <summary>The all-zero key.</summary>
    public static Key Nil => default;

    /// <summary>Parks an integer identity in the low eight bytes, zeroing the rest.</summary>
    /// <param name="value">The integer identity.</param>
    /// <returns>The key holding that identity.</returns>
    public static Key FromUInt64(ulong value)
    {
        Key key = default;
        for (int position = 0; position < 8; position++)
        {
            key._bytes[15 - position] = (byte)(value >> (8 * position));
        }

        return key;
    }

    /// <summary>Reads the integer identity in the low eight bytes.</summary>
    /// <param name="value">The identity, when the high eight bytes hold nothing.</param>
    /// <returns>True when the high eight bytes are zero, false otherwise.</returns>
    public bool TryGetUInt64(out ulong value)
    {
        value = 0;
        for (int position = 0; position < 8; position++)
        {
            if (this._bytes[position] != 0)
            {
                return false;
            }
        }

        for (int position = 8; position < ByteCount; position++)
        {
            value = (value << 8) | this._bytes[position];
        }

        return true;
    }

    /// <summary>Parks an integer identity in the low eight bytes, zeroing the rest.</summary>
    /// <param name="value">The integer identity.</param>
    public static implicit operator Key(ulong value) => FromUInt64(value);

    /// <summary>Reads a UUID's canonical byte order as an identity.</summary>
    /// <param name="identity">The UUID.</param>
    /// <returns>The key its bytes spell.</returns>
    public static Key FromGuid(Guid identity)
    {
        Key key = default;
        Span<byte> bytes = key._bytes;
        identity.TryWriteBytes(bytes, bigEndian: true, out _);
        return key;
    }

    /// <summary>Reads the identity as a UUID, whose canonical byte order is the ABI's.</summary>
    /// <returns>The UUID the sixteen bytes spell.</returns>
    public Guid ToGuid()
    {
        ReadOnlySpan<byte> bytes = this._bytes;
        return new Guid(bytes, bigEndian: true);
    }

    /// <summary>Reads one identity byte, most significant first.</summary>
    /// <param name="position">The byte offset, from zero to fifteen.</param>
    /// <returns>The byte at that offset.</returns>
    public byte this[int position]
    {
        get
        {
            if ((uint)position >= ByteCount)
            {
                throw new ArgumentOutOfRangeException(nameof(position));
            }

            return this._bytes[position];
        }
    }

    /// <summary>Renders the key as a lowercase dashed UUID.</summary>
    /// <returns>The thirty-six character rendering.</returns>
    public override string ToString() => this.ToGuid().ToString("D");

    /// <summary>Reads the rendering <see cref="ToString"/> produces; dashes may sit anywhere.</summary>
    /// <param name="text">The thirty-two hexadecimal digits, dashed or not.</param>
    /// <returns>The key those digits spell.</returns>
    public static Key Parse(string text)
    {
        if (!TryParse(text, out Key key))
        {
            throw new USearchException(Status.Malformed, "the key is not thirty-two hexadecimal digits");
        }

        return key;
    }

    /// <summary>Reads the rendering <see cref="ToString"/> produces, without throwing.</summary>
    /// <remarks>
    /// The dashes are separators rather than positions, so they may sit anywhere or nowhere. What
    /// they leave behind must be thirty-two hexadecimal digits, of either case.
    /// </remarks>
    /// <param name="text">The thirty-two hexadecimal digits, dashed or not.</param>
    /// <param name="key">The key those digits spell, or the nil key when they do not.</param>
    /// <returns>True when the text parsed, false otherwise.</returns>
    public static bool TryParse(string? text, out Key key)
    {
        key = default;
        if (text is null)
        {
            return false;
        }

        Span<char> digits = stackalloc char[ByteCount * 2];
        int written = 0;
        foreach (char character in text)
        {
            if (character == '-')
            {
                continue;
            }

            if (written == digits.Length)
            {
                return false;
            }

            digits[written] = character;
            written++;
        }

        if (written != digits.Length || !Guid.TryParseExact(digits, "N", out Guid identity))
        {
            return false;
        }

        key = FromGuid(identity);
        return true;
    }

    /// <summary>Compares two keys byte by byte.</summary>
    /// <param name="other">The key to compare against.</param>
    /// <returns>True when every byte agrees.</returns>
    public bool Equals(Key other)
    {
        for (int position = 0; position < ByteCount; position++)
        {
            if (this._bytes[position] != other._bytes[position])
            {
                return false;
            }
        }

        return true;
    }

    /// <summary>Compares this key against any object.</summary>
    /// <param name="other">The object to compare against.</param>
    /// <returns>True when it is a key and every byte agrees.</returns>
    public override bool Equals(object? other) => other is Key key && this.Equals(key);

    /// <summary>Hashes the sixteen identity bytes.</summary>
    /// <returns>A hash agreeing with <see cref="Equals(Key)"/>.</returns>
    public override int GetHashCode()
    {
        HashCode hash = default;
        for (int position = 0; position < ByteCount; position++)
        {
            hash.Add(this._bytes[position]);
        }

        return hash.ToHashCode();
    }

    /// <summary>Compares two keys byte by byte.</summary>
    /// <param name="left">The first key.</param>
    /// <param name="right">The second key.</param>
    /// <returns>True when every byte agrees.</returns>
    public static bool operator ==(Key left, Key right) => left.Equals(right);

    /// <summary>Compares two keys byte by byte.</summary>
    /// <param name="left">The first key.</param>
    /// <param name="right">The second key.</param>
    /// <returns>True when any byte differs.</returns>
    public static bool operator !=(Key left, Key right) => !left.Equals(right);
}

#endregion Keys

#region Scalars

/// <summary>
/// A stored or exchanged scalar type, named by width and encoding. Sub-byte kinds pack several
/// dimensions per byte, as their <c>xN</c> suffixes spell. Mirrors <c>usearch_scalar_t</c>.
/// </summary>
/// <remarks>
/// The enumerators are ordered by shrinking dynamic range, and their values hold the numbering
/// gaps the C enum reserves for kinds not yet implemented.
/// </remarks>
public enum Scalar : int
{
    /// <summary>A type the library could not name.</summary>
    Unknown = 0,
    /// <summary>64-bit double precision.</summary>
    F64 = 1,
    /// <summary>32-bit single precision.</summary>
    F32 = 2,
    /// <summary>The brain floating-point format.</summary>
    BF16 = 3,
    /// <summary>IEEE half precision.</summary>
    F16 = 4,
    /// <summary>8-bit floating point with five exponent bits.</summary>
    E5M2 = 5,
    /// <summary>8-bit floating point with four exponent bits.</summary>
    E4M3 = 6,
    /// <summary>6-bit floating point with three exponent bits, one per byte.</summary>
    E3M2 = 7,
    /// <summary>6-bit floating point with two exponent bits, one per byte.</summary>
    E2M3 = 8,
    /// <summary>An 8-bit signed integer.</summary>
    I8 = 10,
    /// <summary>Two 4-bit signed integers per byte.</summary>
    I4x2 = 11,
    /// <summary>A 32-bit signed integer, the coordinates of geospatial points.</summary>
    I32 = 12,
    /// <summary>An 8-bit unsigned integer.</summary>
    U8 = 20,
    /// <summary>Two 4-bit unsigned integers per byte.</summary>
    U4x2 = 21,
    /// <summary>Eight single-bit dimensions per byte.</summary>
    U1x8 = 22,
}

/// <summary>
/// The width arithmetic every scalar kind implies, and the mapping from a managed element type
/// onto the kind the library knows it by.
/// </summary>
internal static class ScalarKinds
{
    /// <summary>Reports the byte width of one stored value; zero for an unnameable kind.</summary>
    /// <param name="kind">The scalar kind.</param>
    /// <returns>The bytes one value occupies.</returns>
    internal static int ValueBytes(this Scalar kind) => kind switch
    {
        Scalar.F64 => 8,
        Scalar.F32 => 4,
        Scalar.BF16 => 2,
        Scalar.F16 => 2,
        Scalar.E5M2 => 1,
        Scalar.E4M3 => 1,
        Scalar.E3M2 => 1,
        Scalar.E2M3 => 1,
        Scalar.I8 => 1,
        Scalar.I4x2 => 1,
        Scalar.I32 => 4,
        Scalar.U8 => 1,
        Scalar.U4x2 => 1,
        Scalar.U1x8 => 1,
        _ => 0,
    };

    /// <summary>Reports how many logical dimensions one stored value holds.</summary>
    /// <param name="kind">The scalar kind.</param>
    /// <returns>One for the byte-and-wider kinds, more for the packed ones.</returns>
    internal static int DimensionsPerValue(this Scalar kind) => kind switch
    {
        Scalar.I4x2 => 2,
        Scalar.U4x2 => 2,
        Scalar.U1x8 => 8,
        _ => 1,
    };

    /// <summary>Reports the bytes one row of the given width occupies, a half-filled trailing value
    /// counting whole.</summary>
    /// <param name="kind">The scalar kind the row holds.</param>
    /// <param name="dimensions">The row's logical width.</param>
    /// <returns>The bytes between consecutive row starts in a packed matrix.</returns>
    internal static ulong RowBytes(this Scalar kind, ulong dimensions)
    {
        ulong perValue = (ulong)kind.DimensionsPerValue();
        return checked((dimensions + perValue - 1) / perValue * (ulong)kind.ValueBytes());
    }

    /// <summary>Names the scalar kind of a managed element type.</summary>
    /// <remarks>Only the kinds .NET has an element type for are nameable this way; the packed and
    /// minifloat kinds are named explicitly when a view is built.</remarks>
    /// <typeparam name="TScalar">The element type of a vector row.</typeparam>
    /// <returns>The kind the library knows it by.</returns>
    internal static Scalar KindOf<TScalar>() where TScalar : unmanaged
    {
        if (typeof(TScalar) == typeof(double))
        {
            return Scalar.F64;
        }

        if (typeof(TScalar) == typeof(float))
        {
            return Scalar.F32;
        }

        if (typeof(TScalar) == typeof(Half))
        {
            return Scalar.F16;
        }

        if (typeof(TScalar) == typeof(sbyte))
        {
            return Scalar.I8;
        }

        if (typeof(TScalar) == typeof(byte))
        {
            return Scalar.U8;
        }

        throw new USearchException(
            Status.UnknownKind, $"no scalar kind names the element type {typeof(TScalar).Name}");
    }
}

/// <summary>A scalar kind named as a type, so a call picks the kind it writes by type parameter, as
/// <c>index.Get&lt;F32&gt;(key, arena)</c> does.</summary>
public interface IScalar
{
    /// <summary>The kind the type names.</summary>
    static abstract Scalar Kind { get; }
}

/// <summary>Names <see cref="Scalar.F64"/>.</summary>
public readonly struct F64 : IScalar
{
    /// <inheritdoc/>
    public static Scalar Kind => Scalar.F64;
}

/// <summary>Names <see cref="Scalar.F32"/>.</summary>
public readonly struct F32 : IScalar
{
    /// <inheritdoc/>
    public static Scalar Kind => Scalar.F32;
}

/// <summary>Names <see cref="Scalar.BF16"/>.</summary>
public readonly struct BF16 : IScalar
{
    /// <inheritdoc/>
    public static Scalar Kind => Scalar.BF16;
}

/// <summary>Names <see cref="Scalar.F16"/>.</summary>
public readonly struct F16 : IScalar
{
    /// <inheritdoc/>
    public static Scalar Kind => Scalar.F16;
}

/// <summary>Names <see cref="Scalar.E5M2"/>.</summary>
public readonly struct E5M2 : IScalar
{
    /// <inheritdoc/>
    public static Scalar Kind => Scalar.E5M2;
}

/// <summary>Names <see cref="Scalar.E4M3"/>.</summary>
public readonly struct E4M3 : IScalar
{
    /// <inheritdoc/>
    public static Scalar Kind => Scalar.E4M3;
}

/// <summary>Names <see cref="Scalar.E3M2"/>.</summary>
public readonly struct E3M2 : IScalar
{
    /// <inheritdoc/>
    public static Scalar Kind => Scalar.E3M2;
}

/// <summary>Names <see cref="Scalar.E2M3"/>.</summary>
public readonly struct E2M3 : IScalar
{
    /// <inheritdoc/>
    public static Scalar Kind => Scalar.E2M3;
}

/// <summary>Names <see cref="Scalar.I8"/>.</summary>
public readonly struct I8 : IScalar
{
    /// <inheritdoc/>
    public static Scalar Kind => Scalar.I8;
}

/// <summary>Names <see cref="Scalar.I4x2"/>.</summary>
public readonly struct I4x2 : IScalar
{
    /// <inheritdoc/>
    public static Scalar Kind => Scalar.I4x2;
}

/// <summary>Names <see cref="Scalar.I32"/>.</summary>
public readonly struct I32 : IScalar
{
    /// <inheritdoc/>
    public static Scalar Kind => Scalar.I32;
}

/// <summary>Names <see cref="Scalar.U8"/>.</summary>
public readonly struct U8 : IScalar
{
    /// <inheritdoc/>
    public static Scalar Kind => Scalar.U8;
}

/// <summary>Names <see cref="Scalar.U4x2"/>.</summary>
public readonly struct U4x2 : IScalar
{
    /// <inheritdoc/>
    public static Scalar Kind => Scalar.U4x2;
}

/// <summary>Names <see cref="Scalar.U1x8"/>.</summary>
public readonly struct U1x8 : IScalar
{
    /// <inheritdoc/>
    public static Scalar Kind => Scalar.U1x8;
}

#endregion Scalars

#region Rows

/// <summary>
/// A caller-owned slab viewed as rows of equal width: a base, a row count, a logical width, and a
/// byte pitch between consecutive row starts. It is the shape every batch argument takes, as
/// <see cref="DenseIndex.Insert"/> and <see cref="DenseIndex.Search"/> read it. Mirrors
/// <c>usearch_rows_view_t</c>.
/// </summary>
/// <remarks>
/// A view only points at memory it never owns: it holds the <see cref="Memory{T}"/> it was built from, so the
/// slab stays reachable for as long as the view is, and a deferred call pins it until final.
/// <para>
/// The scalar kind is held rather than derived, so a slab of bytes reaches the index as packed
/// <see cref="Scalar.U1x8"/> bit sets or as plain <see cref="Scalar.U8"/> integers, the
/// caller having said which.
/// </para>
/// </remarks>
public readonly struct RowsView
{
    /// <summary>The slab the rows are read from, pinned for the length of a call.</summary>
    private readonly ISlab? _slab;

    private RowsView(ISlab slab, int rows, int dimensions, int strideBytes, Scalar scalar)
    {
        this._slab = slab;
        this.Rows = rows;
        this.Dimensions = dimensions;
        this.StrideBytes = strideBytes;
        this.Scalar = scalar;
    }

    /// <summary>How many rows the view spans.</summary>
    public int Rows { get; }

    /// <summary>The logical width of one row.</summary>
    public int Dimensions { get; }

    /// <summary>The byte pitch between consecutive row starts.</summary>
    public int StrideBytes { get; }

    /// <summary>The scalar type the rows hold.</summary>
    public Scalar Scalar { get; }

    /// <summary>Views a packed slab as rows of the given width, naming the kind its element type implies.</summary>
    /// <typeparam name="TScalar">The element type of the slab.</typeparam>
    /// <param name="data">The slab, which divides evenly into rows.</param>
    /// <param name="dimensions">The logical width of one row.</param>
    /// <returns>The view over that slab.</returns>
    public static RowsView RowsOf<TScalar>(Memory<TScalar> data, int dimensions) where TScalar : unmanaged =>
        RowsOf(data, dimensions, ScalarKinds.KindOf<TScalar>());

    /// <summary>Views a packed slab as rows of the given width, under a kind the caller names.</summary>
    /// <typeparam name="TScalar">The element type of the slab.</typeparam>
    /// <param name="data">The slab, which divides evenly into rows.</param>
    /// <param name="dimensions">The logical width of one row.</param>
    /// <param name="scalar">The scalar type the values hold.</param>
    /// <returns>The view over that slab.</returns>
    public static unsafe RowsView RowsOf<TScalar>(Memory<TScalar> data, int dimensions, Scalar scalar)
        where TScalar : unmanaged
    {
        int rowBytes = CheckedRowBytes<TScalar>(dimensions, scalar);
        long bytes = (long)data.Length * sizeof(TScalar);
        if (rowBytes != 0 && bytes % rowBytes != 0)
        {
            throw new USearchException(
                Status.ShapeMismatch, $"{bytes} bytes do not divide into rows of {rowBytes}");
        }

        int rows = rowBytes == 0 ? 0 : (int)(bytes / rowBytes);
        return new RowsView(new Slab<TScalar>(data), rows, dimensions, rowBytes, scalar);
    }

    /// <summary>
    /// Views a slab whose pitch exceeds its row width - the padded layout a memory-mapped dataset
    /// arrives in.
    /// </summary>
    /// <typeparam name="TScalar">The element type of the slab.</typeparam>
    /// <param name="data">The slab the rows are cut from.</param>
    /// <param name="rows">How many rows the view spans.</param>
    /// <param name="dimensions">The logical width of one row.</param>
    /// <param name="strideBytes">The byte pitch between consecutive row starts.</param>
    /// <param name="scalar">The scalar type the values hold.</param>
    /// <returns>The view over that slab.</returns>
    public static unsafe RowsView StridedRowsOf<TScalar>(
        Memory<TScalar> data, int rows, int dimensions, int strideBytes, Scalar scalar)
        where TScalar : unmanaged
    {
        int rowBytes = CheckedRowBytes<TScalar>(dimensions, scalar);
        if (strideBytes < rowBytes)
        {
            throw new USearchException(
                Status.UnsupportedLayout, $"a stride of {strideBytes} bytes cannot hold a row of {rowBytes}");
        }

        if (rows < 0)
        {
            throw new USearchException(Status.ShapeMismatch, "a view cannot span a negative row count");
        }

        long bytes = (long)data.Length * sizeof(TScalar);
        long span = rows == 0 ? 0 : ((long)(rows - 1) * strideBytes) + rowBytes;
        if (span > bytes)
        {
            throw new USearchException(
                Status.ShapeMismatch, $"{rows} rows of stride {strideBytes} overrun a slab of {bytes} bytes");
        }

        return new RowsView(new Slab<TScalar>(data), rows, dimensions, strideBytes, scalar);
    }

    /// <summary>The slab's bytes, for a call to fix in place; a default view has none.</summary>
    internal Span<byte> Bytes => this._slab is null ? default : this._slab.Bytes;

    /// <summary>Pins the slab until the handle is disposed; a default view pins nothing.</summary>
    /// <returns>The pin, whose pointer is the first row.</returns>
    internal MemoryHandle Pin() => this._slab?.Pin() ?? default;

    /// <summary>Passes the slab as the input descriptor every batch verb reads, whose row count
    /// travels as the call's own count.</summary>
    /// <param name="data">The first row, fixed or pinned for the call.</param>
    /// <returns>The C struct the library reads.</returns>
    internal unsafe NativeRowsView AsView(byte* data) => new()
    {
        Data = (IntPtr)data,
        Stride = (nuint)this.StrideBytes,
        Columns = (nuint)this.Dimensions,
        Scalar = this.Scalar,
    };

    private static unsafe int CheckedRowBytes<TScalar>(int dimensions, Scalar scalar) where TScalar : unmanaged
    {
        int valueBytes = scalar.ValueBytes();
        if (valueBytes != sizeof(TScalar))
        {
            throw new USearchException(
                Status.UnsupportedLayout, $"a {scalar.Name()} value is {valueBytes} bytes, not {sizeof(TScalar)}");
        }

        ulong rowBytes = scalar.RowBytes((ulong)dimensions);
        if (rowBytes > int.MaxValue)
        {
            throw new USearchException(Status.Overflow, "one row exceeds what a span can address");
        }

        return (int)rowBytes;
    }

    /// <summary>A slab of any element type, pinned without knowing which.</summary>
    private interface ISlab
    {
        Span<byte> Bytes { get; }

        MemoryHandle Pin();
    }

    private sealed class Slab<TScalar>(Memory<TScalar> memory) : ISlab where TScalar : unmanaged
    {
        public Span<byte> Bytes => MemoryMarshal.AsBytes(memory.Span);

        public MemoryHandle Pin() => memory.Pin();
    }
}

#endregion Rows

#region Results

/// <summary>
/// A ranked run a call wrote into its <see cref="Arena"/> - one list per query of up to
/// <see cref="Columns"/> keys, each paired with its distance. Mirrors <c>usearch_matches_view_t</c>.
/// </summary>
/// <remarks>
/// A view by value over the arena, readable until that arena's next call, past which every read
/// refuses with <see cref="Status.Contended"/>, or its disposal, past which it refuses with
/// <see cref="Status.Uninitialized"/>; over CUDA or ROCm device memory, every host read refuses with
/// <see cref="Status.Device"/>. A span already read is not checked again.
/// </remarks>
public readonly unsafe struct Matches
{
    private readonly NativeMatchesView _view;
    private readonly Stamp _stamp;

    internal Matches(NativeMatchesView view, int queries, Stamp stamp)
    {
        this._view = view;
        this.Queries = queries;
        this._stamp = stamp;
    }

    /// <summary>How many queries the call resolved.</summary>
    public int Queries { get; }

    /// <summary>The columns per query the call wrote, at most its wanted - the "k" in kANN.</summary>
    public int Columns => (int)this._view.Columns;

    /// <summary>Reads one query's matches from the run.</summary>
    /// <param name="query">The query's offset in the batch.</param>
    /// <returns>That query's matches, as many as the call wrote.</returns>
    public QueryMatches this[int query]
    {
        get
        {
            if ((uint)query >= (uint)this.Queries)
            {
                throw new ArgumentOutOfRangeException(nameof(query));
            }

            nuint first = (nuint)query * this._view.Columns;
            return new QueryMatches(
                this._view.Keys + first, this._view.Scores + first, this._view.Counts + query, this._stamp);
        }
    }
}

/// <summary>One query's matches from a <see cref="Matches"/> run, or one pull of a
/// <see cref="DenseSearchStream"/>, read in place from the arena.</summary>
public readonly unsafe struct QueryMatches
{
    private readonly Key* _keys;
    private readonly double* _distances;
    private readonly nuint* _count;
    private readonly Stamp _stamp;

    internal QueryMatches(Key* keys, double* distances, nuint* count, Stamp stamp)
    {
        this._keys = keys;
        this._distances = distances;
        this._count = count;
        this._stamp = stamp;
    }

    /// <summary>How many matches the call wrote for the query; refused with <see cref="Status.Device"/>
    /// over device memory, as every read is.</summary>
    public int Count
    {
        get
        {
            using ArenaExport read = this._stamp.Open();
            return this._count is null ? 0 : (int)*this._count;
        }
    }

    /// <summary>The keys the query matched, nearest first.</summary>
    public ReadOnlySpan<Key> Keys => new(this._keys, this.Count);

    /// <summary>The distances positionally paired with <see cref="Keys"/>.</summary>
    public ReadOnlySpan<double> Distances => new(this._distances, this.Count);
}

#endregion Results

#region Callbacks

/// <summary>Whether a filtered search admits one candidate key or passes over it.</summary>
public enum Admission : int
{
    /// <summary>Skip the key; the walk still routes through it.</summary>
    Reject = 0,
    /// <summary>Report the key among the matches.</summary>
    Admit = 1,
}

/// <summary>How costly one predicate call is, which decides how many keys each call holds.</summary>
public enum PredicateCost : int
{
    /// <summary>Asked as candidates arrive, at most four keys a call, with nothing buffered.</summary>
    Cheap = 0,
    /// <summary>Asked once per traversal round or scan run about every candidate it gathered.</summary>
    Expensive = 1,
}

/// <summary>
/// Writes an <see cref="Admission"/> for every key into <paramref name="admissions"/>, which start as
/// <see cref="Admission.Reject"/>; both spans live only until it returns.
/// </summary>
/// <remarks>
/// It runs on the executor's threads together, so it must be safe for concurrent use, and it must
/// not throw: an exception escaping it terminates the process.
/// </remarks>
/// <param name="keys">The candidate keys of this call.</param>
/// <param name="admissions">One admission per key, written by the handler.</param>
public delegate void BatchPredicate(ReadOnlySpan<Key> keys, Span<Admission> admissions);

/// <summary>
/// Which candidate keys a filtered verb may report: a per-key handler, asked as candidates are
/// scored, or a <see cref="BatchPredicate"/>, asked once per round about every candidate a thread
/// gathered unless told it is cheap.
/// </summary>
public sealed class KeyPredicate
{
    /// <summary>The handler: a per-key <see cref="Func{T, TResult}"/> or a <see cref="BatchPredicate"/>.</summary>
    internal Delegate Handler { get; }

    /// <summary>What one handler call costs, which decides when the library asks it.</summary>
    public PredicateCost Cost { get; }

    private KeyPredicate(Delegate handler, PredicateCost cost)
    {
        this.Handler = handler;
        this.Cost = cost;
    }

    /// <summary>Answers one key at a time, asked as candidates are scored.</summary>
    /// <param name="admits">True for every key to report.</param>
    /// <returns>The predicate a filtered verb takes.</returns>
    public static KeyPredicate Each(Func<Key, bool> admits) => new(admits, PredicateCost.Cheap);

    /// <summary>Answers a batch of keys at a time, at the cost the handler pays per call.</summary>
    /// <param name="admits">Writes one admission per key.</param>
    /// <param name="cost">Expensive asks once per round; cheap asks as candidates are scored.</param>
    /// <returns>The predicate a filtered verb takes.</returns>
    public static KeyPredicate Batch(BatchPredicate admits, PredicateCost cost = PredicateCost.Expensive) =>
        new(admits, cost);
}

/// <summary>Whether a watched call continues or unwinds, as a progress handler answers.</summary>
internal enum Continuation : int
{
    /// <summary>Carry on to the next unit of work.</summary>
    Continue = 0,
    /// <summary>Stop and report <see cref="Status.Cancelled"/>.</summary>
    Cancel = 1,
}

/// <summary>
/// Hears a long call's advance in whatever units it consumes, and may stop it: answering false
/// cancels the call with <see cref="Status.Cancelled"/>.
/// </summary>
/// <remarks>
/// It is never called concurrently and never after the call is final, so it needs no synchronization
/// of its own. It runs on the engine's threads and must not throw: an exception escaping it
/// terminates the process.
/// </remarks>
/// <param name="completed">Units finished so far, never decreasing across one call's reports.</param>
/// <param name="total">Units the call finishes unless cancelled.</param>
/// <returns>True to continue, false to cancel.</returns>
public delegate bool Progress(ulong completed, ulong total);

/// <summary>
/// The handle a native callback's state names, so its trampoline reaches the handler itself; one
/// call holds it until final.
/// </summary>
internal unsafe struct Registration
{
    private GCHandle _handle;

    /// <summary>Holds the handler for the call, answering the state its trampoline reads.</summary>
    /// <param name="handler">The managed handler.</param>
    /// <returns>The opaque state pointer.</returns>
    internal IntPtr Reference(object handler)
    {
        this._handle = GCHandle.Alloc(handler);
        return GCHandle.ToIntPtr(this._handle);
    }

    /// <summary>Lowers a progress handler; null skips every report.</summary>
    /// <param name="progress">The handler, if any.</param>
    /// <returns>The C struct the call names.</returns>
    internal NativeProgress Progress(Progress? progress) => progress is null
        ? default
        : new NativeProgress { Callback = &Proceed, State = this.Reference(progress) };

    /// <summary>Lowers an admission predicate; null admits every key.</summary>
    /// <param name="predicate">The handler, if any.</param>
    /// <returns>The C struct the call names.</returns>
    internal NativePredicate Predicate(KeyPredicate? predicate) => predicate is null
        ? default
        : new NativePredicate
        {
            Callback = predicate.Handler is BatchPredicate ? &AdmitBatch : &Admit,
            State = this.Reference(predicate.Handler),
            Cost = predicate.Cost,
        };

    /// <summary>Lets the handler go once the call is final; a second free does nothing.</summary>
    internal void Free()
    {
        if (this._handle.IsAllocated)
        {
            this._handle.Free();
        }
    }

    [UnmanagedCallersOnly(CallConvs = [typeof(CallConvCdecl)])]
    private static Continuation Proceed(nuint completed, nuint total, IntPtr state) =>
        ((Progress)GCHandle.FromIntPtr(state).Target!)(completed, total) ? Continuation.Continue : Continuation.Cancel;

    [UnmanagedCallersOnly(CallConvs = [typeof(CallConvCdecl)])]
    private static void Admit(Key* keys, Admission* admissions, nuint count, IntPtr state)
    {
        Func<Key, bool> admits = (Func<Key, bool>)GCHandle.FromIntPtr(state).Target!;
        for (nuint position = 0; position != count; ++position)
        {
            admissions[position] = admits(keys[position]) ? Admission.Admit : Admission.Reject;
        }
    }

    [UnmanagedCallersOnly(CallConvs = [typeof(CallConvCdecl)])]
    private static void AdmitBatch(Key* keys, Admission* admissions, nuint count, IntPtr state) =>
        ((BatchPredicate)GCHandle.FromIntPtr(state).Target!)(
            new ReadOnlySpan<Key>(keys, (int)count), new Span<Admission>(admissions, (int)count));
}

#endregion Callbacks

#region Executors

/// <summary>Where an executor computes, and so where an <see cref="Arena"/> it makes keeps its memory.
/// Mirrors <c>usearch_residency_t</c>.</summary>
public enum Residency : int
{
    /// <summary>Host memory, traversed by CPU threads.</summary>
    Ram = 1,
    /// <summary>Accelerator memory, traversed by GPU warps on a chosen device.</summary>
    Vram = 2,
    /// <summary>Persisted storage, traversed through pluggable I/O engines and sized past RAM.</summary>
    Nvme = 3,
}

/// <summary>The GPU vendor whose runtime drives a device. Mirrors <c>usearch_gpu_vendor_t</c>.</summary>
public enum GpuVendor : int
{
    /// <summary>No vendor, as host pages report.</summary>
    Unknown = 0,
    /// <summary>NVIDIA, through the CUDA driver.</summary>
    Nvidia = 1,
    /// <summary>AMD, through the HIP runtime.</summary>
    Amd = 2,
    /// <summary>Apple, through Metal.</summary>
    Apple = 3,
}

/// <summary>One GPU this process can drive, which every VRAM placement names by its position in
/// <see cref="USearchCapabilities.GpuDevices"/>. Mirrors <c>usearch_gpu_device_t</c>.</summary>
/// <param name="Vendor">The vendor whose runtime drives the device.</param>
/// <param name="VendorOrdinal">The device's ordinal in its vendor's runtime.</param>
/// <param name="GpuClass">The class whose kernels run on it; null for one this build has no kernels for.</param>
/// <param name="ComputeUnits">Streaming multiprocessors, compute units or GPU cores.</param>
/// <param name="MemoryBytes">Device memory in bytes, or the working set Metal recommends.</param>
/// <param name="Name">The vendor's own name for the device.</param>
public readonly record struct GpuDevice(
    GpuVendor Vendor, int VendorOrdinal, GPUClass? GpuClass, int ComputeUnits, long MemoryBytes, string Name);

/// <summary>How a search reaches the indexed entries it scores. Mirrors <c>usearch_traversal_t</c>.</summary>
public enum Traversal : int
{
    /// <summary>Walk the graph, scoring the entries the expansion reaches - approximate, the default.</summary>
    Walk = 1,
    /// <summary>Score every entry published when the query's scan starts - exact, on RAM and NVMe
    /// handles.</summary>
    Scan = 2,
}

/// <summary>What an executor does with its threads or streams once it goes idle. Mirrors
/// <c>usearch_mood_t</c>.</summary>
public enum Mood : int
{
    /// <summary>Idle threads sleep; the next call pays a wake-up. The default.</summary>
    Parked = 0,
    /// <summary>Idle threads stay hot, trading power for the next call's latency.</summary>
    Spinning = 1,
}

/// <summary>A CPU family USearch ships tuned variants for, which a RAM or NVMe placement or executor may pin.</summary>
public enum CPUClass : int
{
    /// <summary>The portable floor, with no SIMD assumptions.</summary>
    Serial = 1,
    /// <summary>The one class of a monoversioned build.</summary>
    Monoversioned = 2,
    /// <summary>Haswell-class x86: AVX2 and FMA.</summary>
    IntelHaswell = 3,
    /// <summary>Sierra Forest-class x86: AVX-VNNI without AVX-512.</summary>
    IntelSierra = 4,
    /// <summary>Skylake-class x86: the AVX-512 foundation.</summary>
    IntelSkylake = 5,
    /// <summary>Icelake-class x86: AVX-512 VNNI and VPOPCNT.</summary>
    IntelIcelake = 6,
    /// <summary>Genoa-class x86: native bf16 dot products over AVX-512.</summary>
    AMDGenoa = 7,
    /// <summary>Sapphire Rapids-class x86: AVX-512 FP16 and the AMX tiles.</summary>
    IntelSapphire = 8,
    /// <summary>Granite Rapids-class x86: the AMX-FP16 tiles.</summary>
    IntelGranite = 9,
    /// <summary>Diamond Rapids-class x86: AVX10.2's FP8 conversions.</summary>
    IntelDiamond = 10,
    /// <summary>Graviton2-class Arm: the bare NEON floor.</summary>
    AWSG2 = 12,
    /// <summary>Armv8.6 NEON with dot products and bf16.</summary>
    AppleM2 = 13,
    /// <summary>Apple M4-class Arm: the SME outer-product tiles.</summary>
    AppleM4 = 14,
    /// <summary>Graviton5-class Arm: Armv9.2.</summary>
    AWSG5 = 15,
    /// <summary>Vera-class Arm: FP8 dot products.</summary>
    NVIDIAVera = 16,
    /// <summary>Alibaba C930-class RISC-V: RVA23 vectors.</summary>
    AlibabaC930 = 17,
    /// <summary>IBM POWER10-class Power: VSX vectors and MMA accumulators.</summary>
    IBMPower10 = 18,
    /// <summary>WebAssembly with fixed-width simd128.</summary>
    Wasm32V128 = 19,
    /// <summary>WebAssembly with relaxed SIMD, threads and 64-bit addressing.</summary>
    Wasm64Extended = 20,
    /// <summary>Loongson 3A6000-class LoongArch: LSX and LASX vectors.</summary>
    Loongson3A6000 = 21,
}

/// <summary>A GPU family USearch ships tuned variants for, which a VRAM placement or executor may pin.</summary>
public enum GPUClass : int
{
    /// <summary>Ampere-class NVIDIA, and every NVIDIA GPU without a class of its own.</summary>
    NVIDIAAmpere = 1,
    /// <summary>Ada-class NVIDIA: the fp8 conversions.</summary>
    NVIDIAAda = 2,
    /// <summary>Hopper-class NVIDIA.</summary>
    NVIDIAHopper = 3,
    /// <summary>Blackwell-class NVIDIA.</summary>
    NVIDIABlackwell = 4,
    /// <summary>Consumer Blackwell NVIDIA.</summary>
    NVIDIABlackwellRTX = 5,
    /// <summary>Rubin-class NVIDIA.</summary>
    NVIDIARubin = 6,
    /// <summary>CDNA3 AMD: gfx942.</summary>
    AMDCDNA3 = 7,
    /// <summary>CDNA4 AMD: gfx950.</summary>
    AMDCDNA4 = 8,
    /// <summary>CDNA5 AMD: gfx1250.</summary>
    AMDCDNA5 = 9,
    /// <summary>Apple7-family GPUs, and every Apple GPU without a class of its own.</summary>
    AppleMetal7 = 10,
    /// <summary>Apple9-family GPUs.</summary>
    AppleMetal9 = 11,
    /// <summary>Apple10-family GPUs.</summary>
    AppleMetal10 = 12,
}

/// <summary>An I/O engine an NVMe executor submits through, newest first; one pinned there tries it
/// and degrades down the ladder the media admit.</summary>
public enum NVMeClass : int
{
    /// <summary><c>pread</c> or <c>ReadFile</c> on the calling thread.</summary>
    Posix = 1,
    /// <summary>Linux AIO over <c>io_submit</c> and <c>io_getevents</c>, with <c>O_DIRECT</c>.</summary>
    LinuxAIO = 2,
    /// <summary>io_uring reads on files and block devices.</summary>
    LinuxUring = 3,
    /// <summary>io_uring NVMe passthrough on namespace character devices.</summary>
    LinuxUringPassthrough = 4,
    /// <summary>The SPDK user-space driver, over namespaces named by transport identifiers.</summary>
    LinuxSPDK = 5,
    /// <summary>I/O Rings, on Windows 11 22H2 and newer.</summary>
    WindowsIORing = 6,
}

/// <summary>
/// The workers every fanned-out verb runs on, shared across indexes.
/// </summary>
/// <remarks>
/// An executor owns host threads or device streams; an index owns entries. Keeping them apart is what
/// lets one pool serve several indexes, and what makes the cost of spawning visible at the line
/// that spawns rather than hidden in a constructor.
/// <para>
/// One factory per C constructor, each taking only what its own hardware has: host workers and
/// memory domains for RAM, one submission ring apiece per device path for NVMe, and GPU
/// positions with optional caller's streams for VRAM, where a single host thread drives one stream
/// per device and there is no thread count to name.
/// The kind must match the residency of every handle the executor drives, and a mismatch fails
/// the call with <see cref="Status.Device"/>.
/// </para>
/// <para>
/// A verb runs on an executor when its receiver names one, as <c>index.On(pool)</c> and
/// <c>index.Deferred(pool)</c> do, and on the caller's own thread when called on the index itself:
/// single-threaded on RAM, on the handle's device and default stream on VRAM.
/// One call holds an executor at a time, and a second finding it held finishes
/// <see cref="Status.Contended"/>, as nothing queues, while handles stay freely concurrent - it is
/// the executor that serializes, never the index. A deferred call on a RAM or NVMe executor is
/// handed to its pool, whose first worker runs the sequential steps and forks and joins each parallel step,
/// so polling alone finishes it; a call without an executor, or any call in a build without OS
/// threads, runs inline, and a VRAM verb returns final unless its documentation says its stream
/// finishes it.
/// </para>
/// <example>
/// <code>
/// using Executor pool = Executor.ForRam(threads: 8);
/// using DenseIndex index = DenseIndex.InitRam(DenseOptions.Default with { Dimensions = 3 });
/// index.On(pool).Insert(keys, RowsView.RowsOf&lt;float&gt;(vector, 3));
/// </code>
/// </example>
/// </remarks>
public sealed unsafe class Executor : IDisposable
{
    private readonly NativeExecutorHandle _handle;

    /// <summary>Adopts a handle one of the factories below spawned.</summary>
    /// <param name="handle">The engine handle the factory claimed.</param>
    private Executor(NativeExecutorHandle handle)
    {
        this._handle = handle;
        this.Residency = usearch_executor_residency(handle.DangerousGetHandle());
    }

    /// <summary>
    /// Spawns host workers for RAM-resident indexes, interleaved across the compute domains local to
    /// the named memory domains - the very IDs the indexes were initialized with. Calls
    /// <c>usearch_executor_for_ram</c>.
    /// </summary>
    /// <param name="threads">The worker count; zero takes 7/8 of the cores those domains hold,
    /// since full occupancy starves the ordered publication path.</param>
    /// <param name="memoryDomains">NUMA node IDs to place shards on; empty derives every node the
    /// process may allocate on.</param>
    /// <param name="cpuClassCeiling">The newest class dispatch may pick, intersected with what the
    /// machine runs, so a class the machine lacks narrows rather than refuses; null means no
    /// ceiling.</param>
    /// <param name="scratchLimit">The ceiling on each thread's scratch bytes, past which a call reports
    /// out of memory; zero takes 1 GiB.</param>
    /// <returns>The spawned executor.</returns>
    public static Executor ForRam(
        ulong threads = 0, ReadOnlySpan<int> memoryDomains = default, CPUClass? cpuClassCeiling = null,
        ulong scratchLimit = 0)
    {
        IntPtr spawned = IntPtr.Zero;
        NativeOutcome outcome = default;
        fixed (int* domains = memoryDomains)
        {
            NativeExecutorForRam arguments = new()
            {
                Executor = &spawned,
                Outcome = &outcome,
                Ram = new NativeRamOptions
                {
                    MemoryDomains = (IntPtr)domains, MemoryDomainsCount = (nuint)memoryDomains.Length,
                },
                CpuClassCeiling = (int)(cpuClassCeiling ?? 0),
                Threads = (nuint)threads,
                ScratchLimit = (nuint)scratchLimit,
            };
            usearch_executor_for_ram(&arguments);
        }

        return new Executor(EngineHandle.Created<NativeExecutorHandle>(spawned, outcome));
    }

    /// <summary>
    /// Spawns host workers for NVMe-resident indexes, one submission ring apiece, across the compute
    /// domains local to the devices the paths name. Calls <c>usearch_executor_for_nvme</c>.
    /// </summary>
    /// <param name="threads">The ring count; zero derives from those devices' queue
    /// capabilities.</param>
    /// <param name="paths">Devices or directories to place shards on; empty leaves each shard where
    /// its manifest points.</param>
    /// <param name="cpuClassCeiling">The newest class dispatch may pick, intersected with what the
    /// machine runs, so a class the machine lacks narrows rather than refuses; null means no
    /// ceiling.</param>
    /// <param name="scratchLimit">The ceiling on each thread's scratch bytes, past which a call reports
    /// out of memory; zero takes 1 GiB.</param>
    /// <param name="nvmeClass">The engine every ring submits through, opened exactly or refused; null
    /// tries io_uring, then AIO, then blocking reads.</param>
    /// <param name="memoryDomains">NUMA node IDs the threads and their scratch sit on, the first
    /// winning over the devices' own; empty takes the devices' node.</param>
    /// <returns>The spawned executor.</returns>
    public static Executor ForNvme(
        ulong threads = 0, ReadOnlySpan<string> paths = default, CPUClass? cpuClassCeiling = null,
        ulong scratchLimit = 0, NVMeClass? nvmeClass = null, ReadOnlySpan<int> memoryDomains = default)
    {
        IntPtr spawned = IntPtr.Zero;
        NativeOutcome outcome = default;
        NativeBytesView* views = Paths.Encode(paths);
        try
        {
            fixed (int* domains = memoryDomains)
            {
                NativeExecutorForNvme arguments = new()
                {
                    Executor = &spawned,
                    Outcome = &outcome,
                    Nvme = new NativeNvmeOptions { Paths = (IntPtr)views, PathsCount = (nuint)paths.Length },
                    Ram = new NativeRamOptions
                    {
                        MemoryDomains = (IntPtr)domains, MemoryDomainsCount = (nuint)memoryDomains.Length,
                    },
                    CpuClassCeiling = (int)(cpuClassCeiling ?? 0),
                    Threads = (nuint)threads,
                    NvmeClass = (int)(nvmeClass ?? 0),
                    ScratchLimit = (nuint)scratchLimit,
                };
                usearch_executor_for_nvme(&arguments);
            }
        }
        finally
        {
            NativeMemory.Free(views);
        }

        return new Executor(EngineHandle.Created<NativeExecutorHandle>(spawned, outcome));
    }

    /// <summary>
    /// Opens one non-blocking stream on every named device, created and destroyed with the
    /// executor, all of them driven by the one host thread that calls the verbs - which is why
    /// this factory takes no thread count. Calls <c>usearch_executor_for_vram</c>.
    /// </summary>
    /// <param name="devices">Positions in <see cref="USearchCapabilities.GpuDevices"/>, as
    /// <see cref="Names.DeviceFromName"/> reads them; empty drives every listed device of the first
    /// vendor with a known class.</param>
    /// <param name="streams">The caller's streams to adopt, one per device in that order, an
    /// <c>id&lt;MTLCommandQueue&gt;</c> on Apple: a CUDA or HIP stream becomes the executor's, which
    /// destroys it when disposed, and a Metal queue is retained, the executor releasing its own
    /// reference while the caller keeps theirs. A refused call leaves every stream the caller's;
    /// empty opens one non-blocking stream per device, destroyed with the executor.</param>
    /// <param name="scratchLimit">The ceiling on scratch bytes per device; zero lets scratch grow as
    /// geometry asks.</param>
    /// <param name="gpuClassCeiling">The newest class dispatch may pick, capped below the best
    /// class every named device loads; a ceiling no named device loads is refused as <see
    /// cref="Status.Unsupported"/>; null means no ceiling.</param>
    /// <returns>The opened executor.</returns>
    public static Executor ForVram(
        ReadOnlySpan<int> devices = default,
        ReadOnlySpan<IntPtr> streams = default,
        ulong scratchLimit = 0,
        GPUClass? gpuClassCeiling = null)
    {
        IntPtr spawned = IntPtr.Zero;
        NativeOutcome outcome = default;
        fixed (int* ordinals = devices)
        fixed (IntPtr* streamHandles = streams)
        {
            NativeExecutorForVram arguments = new()
            {
                Executor = &spawned,
                Outcome = &outcome,
                Vram = new NativeVramOptions { Devices = (IntPtr)ordinals, DevicesCount = (nuint)devices.Length },
                GpuClassCeiling = (int)(gpuClassCeiling ?? 0),
                Streams = (IntPtr)streamHandles,
                ScratchLimit = (nuint)scratchLimit,
            };
            usearch_executor_for_vram(&arguments);
        }

        return new Executor(EngineHandle.Created<NativeExecutorHandle>(spawned, outcome));
    }

    /// <summary>Waits until no call holds this executor, then sets the mood its workers take until
    /// the next call. Calls <c>usearch_executor_drain</c>.</summary>
    /// <param name="mood">What the executor does with its workers once idle; the last drain wins.</param>
    public void Drain(Mood mood = Mood.Parked)
    {
        using HandleReference executor = HandleReference.Of(this._handle, "executor");
        NativeOutcome outcome = default;
        NativeExecutorDrain arguments = new() { Executor = executor.Pointer, Outcome = &outcome, Mood = mood };
        usearch_executor_drain(&arguments);
        outcome.ThrowIfFailed();
    }

    /// <summary>
    /// Closes the executor, so every later call naming it fails with <see cref="Status.Uninitialized"/>,
    /// waits out the call holding it, and releases its threads, devices and queues, or once the last
    /// arena made with it is freed. Never call it from a callback of a call it holds. Calls
    /// <c>usearch_executor_close</c>; the handle's release calls <c>usearch_executor_free</c>.
    /// </summary>
    public void Dispose()
    {
        this._handle.CloseReferenced(NativeMethods.usearch_executor_close);
        this._handle.Dispose();
    }

    /// <summary>The engine handle the verbs reference.</summary>
    internal NativeExecutorHandle Handle => this._handle;

    /// <summary>Where the executor's calls compute: <see cref="Residency.Vram"/> when it drives GPUs, else
    /// <see cref="Residency.Ram"/>, for an NVMe one too, once disposed as well. Calls
    /// <c>usearch_executor_residency</c> as the executor is made.</summary>
    public Residency Residency { get; }
}

#endregion Executors

#region Arenas

/// <summary>
/// Memory the library writes every output whose length scales with a call into - the matches of
/// <see cref="DenseIndex.Search"/>, the rows of <see cref="DenseIndex.Get"/>, the pairs of
/// <see cref="DenseIndex.Multiply"/>, the bytes of <see cref="DenseIndex.SaveBuffer"/>, cursor and
/// stream batches - reused across calls so a steady loop allocates once. Mirrors <c>usearch_arena_t</c>.
/// </summary>
/// <remarks>
/// It is host pages, or an executor's memory in the <see cref="Residency"/> it names, decided once,
/// and nothing is allocated until a call writes into it. Every call given it rewinds it, so
/// the views the previous call answered end there, as they do once it is disposed: reading one after
/// that is refused, but a span already read from one then points at reused memory. An arena serves
/// one call at a time: a blocking call views it until it returns, a deferred one until final, and
/// a second call naming it meanwhile finishes with <see cref="Status.Contended"/>. A
/// <see cref="Residency.Vram"/> arena of a CUDA or ROCm executor holds device memory, whose views
/// refuse every host read with <see cref="Status.Device"/>.
/// It grows, fills and frees on its executor's first stream, so it serves only calls on that executor
/// and holds it open until disposed, which defers freeing an executor disposed first; dispose every
/// arena before its executor.
/// </remarks>
public sealed unsafe class Arena : IDisposable
{
    private readonly NativeArenaHandle _handle;

    /// <summary>The GPU executor that made it, whose calls alone it serves; null for a host one's.</summary>
    private readonly Executor? _vramExecutor;

    /// <summary>Makes host pages for calls on the caller's thread.</summary>
    public Arena() : this(null, Residency.Ram) { }

    /// <summary>Makes an empty arena for the calls of <paramref name="executor"/> in the
    /// <paramref name="residency"/> named. Calls <c>usearch_arena_init</c>.</summary>
    /// <param name="executor">The executor whose calls the arena serves; null makes host pages for
    /// calls on the caller's thread.</param>
    /// <param name="residency">Where the outputs land. <see cref="Residency.Ram"/> is host memory,
    /// page-locked for a GPU executor, whose calls copy their outputs there before they are final;
    /// <see cref="Residency.Vram"/> of any other is refused with <see cref="Status.Device"/>.</param>
    public Arena(Executor? executor, Residency residency)
    {
        using HandleReference pool = HandleReference.Of(executor?.Handle, "executor");
        IntPtr created = IntPtr.Zero;
        NativeOutcome outcome = default;
        NativeArenaInit arguments = new()
        {
            Arena = &created, Executor = pool.Pointer, Residency = residency, Outcome = &outcome,
        };
        usearch_arena_init(&arguments);
        this._handle = EngineHandle.Created<NativeArenaHandle>(created, outcome);
        this._handle.Executor = HandleReference.Of(executor?.Handle, "executor");
        usearch_arena_export_device(created, out int deviceType, out long _);
        this.Device = new ExportDevice(deviceType);
        this.Residency = usearch_arena_residency(created);
        this._vramExecutor = executor?.Residency == Residency.Vram ? executor : null;
    }

    /// <summary>The residency the arena was made with, once disposed as well. Calls
    /// <c>usearch_arena_residency</c> as the arena is made.</summary>
    public Residency Residency { get; }

    /// <summary>Where Arrow says the outputs live, read once as the arena is made.</summary>
    internal ExportDevice Device { get; }

    /// <summary>Closes the arena, so every later call naming it fails with
    /// <see cref="Status.Uninitialized"/>, waits out the calls naming it, and frees every output in
    /// it. Never call it from a callback of a call naming it. Calls <c>usearch_arena_close</c>; the
    /// handle's release calls <c>usearch_arena_free</c>.</summary>
    /// <exception cref="USearchException"><see cref="Status.Contended"/>, the arena left as it was,
    /// while a view of it is being read; <see cref="Status.Device"/>, the arena disposed all the same,
    /// when some memory could not be freed and stays allocated.</exception>
    public void Dispose()
    {
        Status released = Status.Success;
        this._handle.CloseReferenced(arena => released = NativeMethods.usearch_arena_close(arena));
        if (released == Status.Contended)
        {
            throw new USearchException(released, "a view of the arena is still open");
        }

        this._handle.Dispose();
        if (released != Status.Success)
        {
            throw new USearchException(released, "the arena's memory could not be freed and stays allocated");
        }
    }

    /// <summary>HandleReferences the arena for the length of one C call, as every handle is referenced,
    /// refusing a GPU executor's arena in a call on any other.</summary>
    /// <param name="arena">The arena the caller passed; null passes none.</param>
    /// <param name="executor">The executor the call names; null is the caller's thread.</param>
    /// <param name="generation">The generation the call brings the arena to, which stamps its result.</param>
    /// <returns>The reference, whose pointer the call names.</returns>
    internal static HandleReference Reference(Arena? arena, Executor? executor, out ulong generation)
    {
        HandleReference reference = HandleReference.Of(arena?._handle, "arena");
        if (arena?._vramExecutor is { } maker && maker != executor)
        {
            reference.Dispose();
            throw new USearchException(Status.Device, "the arena serves another executor's calls");
        }

        generation = usearch_arena_generation(reference.Pointer) + 1;
        return reference;
    }

    /// <summary>Holds an export of the outputs a call left at <paramref name="generation"/>, so no call
    /// takes the arena until the export is disposed.</summary>
    /// <exception cref="USearchException"><see cref="Status.Contended"/> once a later call took the
    /// arena or while one holds it, <see cref="Status.Uninitialized"/> once it is disposed, and
    /// <see cref="Status.Device"/> over memory the host may not read.</exception>
    internal ArenaExport Export(ulong generation)
    {
        HandleReference reference = HandleReference.Of(this._handle, "arena");
        try
        {
            this.Device.Host();
        }
        catch
        {
            reference.Dispose();
            throw;
        }

        Status opened = usearch_arena_export_open(reference.Pointer);
        if (opened == Status.Success)
        {
            if (usearch_arena_generation(reference.Pointer) == generation)
            {
                return new ArenaExport(reference);
            }

            usearch_arena_export_close(reference.Pointer);
        }

        reference.Dispose();
        throw opened switch
        {
            Status.Success => new USearchException(
                Status.Contended, "a later call took the arena since this result was written"),
            Status.Contended => new USearchException(opened, "a call holds the arena"),
            _ => new USearchException(opened, "the arena is closed"),
        };
    }
}

/// <summary>The arena a result reads, and the generation the call that wrote it brought the arena to;
/// a <c>default</c> result reads none.</summary>
internal readonly record struct Stamp(Arena? Arena, ulong Generation)
{
    /// <summary>Opens the result for one host read; see <see cref="Arena.Export"/>.</summary>
    internal ArenaExport Open() => this.Arena?.Export(this.Generation) ?? default;
}

/// <summary>One host read of an arena's outputs, which refuses calls and closes until disposed.</summary>
internal readonly struct ArenaExport(HandleReference arena) : IDisposable
{
    /// <summary>Ends the export, then lets the arena be released again.</summary>
    public void Dispose()
    {
        if (arena.Holds)
        {
            NativeMethods.usearch_arena_export_close(arena.Pointer);
        }

        arena.Dispose();
    }
}

/// <summary>The Arrow device type of an arena's exports, which guards every host read of its
/// outputs.</summary>
internal readonly record struct ExportDevice(int Type)
{
    /// <summary>Refuses a host read of CUDA's or ROCm's memory, Arrow's device types 2 and 10.</summary>
    /// <exception cref="USearchException"><see cref="Status.Device"/> over either.</exception>
    internal void Host()
    {
        if (this.Type is 2 or 10)
        {
            throw new USearchException(Status.Device, "the outputs are memory the host may not read");
        }
    }
}

#endregion Arenas

#region Receivers

/// <summary>
/// A submitted call, which owns its outcome and the pins on its inputs until the call is final, and
/// uses its index and arena as a blocking call does; the verbs that produce nothing answer this,
/// the rest a <see cref="Deferred{TResult}"/>.
/// </summary>
/// <remarks>
/// <see cref="Status"/> polls without blocking, <see cref="Wait"/> blocks until the call is final and
/// raises its failure, and <c>await</c> runs that wait on the thread pool. Disposing one nobody waited
/// for waits for it, then discards what it produced and lets its arena serve the next call.
/// <para>
/// A deferred call has one owner at a time: its polls, waits and disposal never overlap, and handing
/// it to another thread hands that thread the whole of it.
/// </para>
/// <para>
/// Every wait reads the result again from the outputs the call wrote, so a later one answers the
/// same result or raises a failure of the same status, and
/// <see cref="Status"/> keeps reading the final status. One left unfinished and unreachable is
/// released by the first collection that finds it final, rather than freeing memory the library
/// still reads and writes.
/// </para>
/// </remarks>
public class Deferred : IDisposable
{
    private readonly ICall _call;
    private readonly CallOutputs[] _outputs;

    private bool _settled;

    internal Deferred(ICall call, CallOutputs[] outputs)
    {
        this._call = call;
        this._outputs = outputs;
    }

    /// <summary>Releases a deferred call nobody waited for, once it is final.</summary>
    ~Deferred() => this.Dispose(false);

    /// <summary><see cref="Status.Deferred"/> until the call is final, then its final status, read
    /// without blocking. Calls <c>usearch_outcome_status</c>.</summary>
    public unsafe Status Status => usearch_outcome_status(&this.Pinned->Outcome);

    /// <summary>Blocks until the call is final, then raises its failure. Calls <c>usearch_outcome_wait</c>.</summary>
    public unsafe void Wait()
    {
        this.Settle();
        this._call.Finish(this.Pinned);
    }

    /// <summary>Polls the status, so <c>await</c> suspends the caller and parks no thread on the call.
    /// Binding-only.</summary>
    /// <returns>The awaiter of that poll, which then runs <see cref="Wait()"/>.</returns>
    public TaskAwaiter GetAwaiter() => this.Finished().GetAwaiter();

    private async Task Finished()
    {
        await this.Settled().ConfigureAwait(false);
        this.Wait();
    }

    /// <summary>Yields while the call stays deferred, then sleeps a millisecond at a time, since a
    /// timer cannot wait less.</summary>
    /// <returns>A task final once the call is.</returns>
    private protected async Task Settled()
    {
        for (int yields = 0; this.Status == Status.Deferred; yields++)
        {
            if (yields < YieldsBeforeSleeping)
            {
                await Task.Yield();
            }
            else
            {
                await Task.Delay(1).ConfigureAwait(false);
            }
        }
    }

    /// <summary>Yields to the scheduler before the poll falls back to millisecond sleeps.</summary>
    private const int YieldsBeforeSleeping = 16;

    /// <summary>Waits for an unfinished call and discards what it produced; a call already waited for
    /// is left as it is. Calls <c>usearch_outcome_wait</c>.</summary>
    public void Dispose()
    {
        this.Dispose(true);
        GC.SuppressFinalize(this);
    }

    /// <summary>Waits for an unfinished call and releases what it holds; a finalizer that finds the
    /// call still running looks again after the next collection instead.</summary>
    /// <param name="disposing">False when called from the finalizer, which must not block.</param>
    protected virtual unsafe void Dispose(bool disposing)
    {
        if (disposing)
        {
            this.Settle();
            return;
        }

        if (this.Status == Status.Deferred)
        {
            GC.ReRegisterForFinalize(this);
            return;
        }

        this._call.Release(this.Pinned);
    }

    /// <summary>Waits until the call is final, then releases what it holds, the first time only.</summary>
    private unsafe void Settle()
    {
        if (this._settled)
        {
            return;
        }

        CallOutputs* outputs = this.Pinned;
        usearch_outcome_wait(&outputs->Outcome);
        this._call.Release(outputs);
        GC.SuppressFinalize(this);
        this._settled = true;
    }

    private unsafe CallOutputs* Pinned =>
        (CallOutputs*)Unsafe.AsPointer(ref MemoryMarshal.GetArrayDataReference(this._outputs));
}

/// <summary>A submitted call that answers a <typeparamref name="TResult"/> once final.</summary>
/// <typeparam name="TResult">What the call answers once final.</typeparam>
public sealed class Deferred<TResult> : Deferred
{
    private readonly ICall<TResult> _call;

    internal Deferred(ICall<TResult> call, CallOutputs[] outputs) : base(call, outputs) => this._call = call;

    /// <summary>Blocks until the call is final, then answers what it produced or raises its failure.
    /// Calls <c>usearch_outcome_wait</c>.</summary>
    /// <returns>What the call produced.</returns>
    public new TResult Wait()
    {
        base.Wait();
        return this._call.Result;
    }

    /// <summary>Polls the status, so <c>await</c> suspends the caller and parks no thread on the call.
    /// Binding-only.</summary>
    /// <returns>The awaiter of that poll, which then answers <see cref="Wait()"/>.</returns>
    public new TaskAwaiter<TResult> GetAwaiter() => this.Answered().GetAwaiter();

    private async Task<TResult> Answered()
    {
        await this.Settled().ConfigureAwait(false);
        return this.Wait();
    }
}

/// <summary>Whether a call returns with its final status, or once submitted to its executor.</summary>
internal enum Completion : int
{
    /// <summary>Return with the final status stored and every output readable.</summary>
    Blocking = 0,
    /// <summary>Return once submitted, the status deferred until final.</summary>
    Deferred = 1,
}

/// <summary>
/// Where a call's outcome and the outputs it reports by pointer are written: on the stack of a blocking
/// call, or in the pinned element a <see cref="Deferred"/> keeps until final. <see cref="View"/> holds
/// the one view a verb writes into its arena, and <see cref="Report"/> the one report struct it
/// fills - its telemetry, audit, or description.
/// </summary>
[StructLayout(LayoutKind.Sequential)]
internal unsafe struct CallOutputs
{
    public NativeOutcome Outcome;
    public nuint Written;
    public nuint Required;
    public ulong Generation;
    public fixed ulong View[4];
    // The largest tenant is a refine's traversal stats beside its report: 5 + 29 words.
    public fixed ulong Report[34];
}

/// <summary>
/// One verb's call: what it passes the library, and what it builds once final. A verb is written
/// once as such a struct, and the receiver alone decides whether it blocks or defers.
/// </summary>
internal unsafe interface ICall
{
    /// <summary>Fixes what the call passes, pinning it past the C verb only when deferred, and references its
    /// handles for the C verb alone, then calls it with its outputs written to <paramref name="outputs"/>.
    /// Throws only before the C verb is called.</summary>
    void Submit(CallOutputs* outputs, Completion completion);

    /// <summary>Settles what the call handed over, then unpins what it passed, once
    /// the call is final.</summary>
    void Release(CallOutputs* outputs);

    /// <summary>Raises the failure of a final call, or builds what it produced.</summary>
    void Finish(CallOutputs* outputs);
}

/// <summary>A call that produces a <typeparamref name="TResult"/>, readable once finished.</summary>
/// <typeparam name="TResult">What the call answers once final.</typeparam>
internal interface ICall<TResult> : ICall
{
    /// <summary>What <see cref="ICall.Finish"/> built.</summary>
    TResult Result { get; }
}

/// <summary>
/// The handles every call names, each referenced only while the C verb runs, since freeing a handle waits
/// for the deferred calls naming it.
/// </summary>
internal readonly struct CallHandles(EngineHandle index, Executor? executor)
{
    /// <summary>The executor the call names, null on the caller's thread.</summary>
    internal Executor? Executor => executor;

    /// <summary>HandleReferences the index for the length of the C verb.</summary>
    /// <returns>The reference, whose pointer the call names.</returns>
    internal HandleReference ReferenceIndex() => HandleReference.Of(index, "index");

    /// <summary>HandleReferences the executor for the length of the C verb.</summary>
    /// <returns>The reference, null when the call runs on the caller's thread.</returns>
    internal HandleReference ReferenceExecutor() => HandleReference.Of(executor?.Handle, "executor");
}

/// <summary>Runs one verb's call to completion, or submits it.</summary>
internal static unsafe class Calls
{
    /// <summary>Runs the call with its outputs on the stack, final when the C verb returns.</summary>
    /// <param name="call">The call to run.</param>
    /// <returns>The finished call, holding its result.</returns>
    internal static TCall Block<TCall>(TCall call) where TCall : struct, ICall
    {
        CallOutputs outputs = default;
        try
        {
            call.Submit(&outputs, Completion.Blocking);
        }
        finally
        {
            call.Release(&outputs);
        }

        call.Finish(&outputs);
        return call;
    }

    /// <summary>Submits a call that produces nothing.</summary>
    /// <param name="call">The call, boxed so its pins travel with the handle.</param>
    /// <returns>The handle that owns the call until final.</returns>
    internal static Deferred Defer(ICall call) => new(call, Submitted(call));

    /// <summary>Submits a call that produces a result.</summary>
    /// <param name="call">The call, boxed so its pins travel with the handle.</param>
    /// <returns>The handle that owns the call until final.</returns>
    internal static Deferred<TResult> Defer<TResult>(ICall<TResult> call) => new(call, Submitted(call));

    /// <summary>Lowers a bound on matches per query, refusing a negative one, which no <c>size_t</c> spells.</summary>
    /// <param name="wanted">The bound the caller asked for.</param>
    /// <returns>The bound the library reads.</returns>
    internal static nuint Bound(int wanted) => wanted >= 0
        ? (nuint)wanted
        : throw new USearchException(Status.InvalidArgument, "the wanted count is negative");

    /// <summary>Submits the boxed call with its outputs in a pinned element, which never moves.</summary>
    private static CallOutputs[] Submitted(ICall call)
    {
        CallOutputs[] outputs = GC.AllocateArray<CallOutputs>(1, pinned: true);
        CallOutputs* pinned = (CallOutputs*)Unsafe.AsPointer(ref MemoryMarshal.GetArrayDataReference(outputs));
        try
        {
            call.Submit(pinned, Completion.Deferred);
        }
        catch
        {
            call.Release(pinned);
            throw;
        }

        return outputs;
    }
}

#endregion Receivers

#region Introspection

/// <summary>
/// Library-wide probes, tied to no index instance.
/// </summary>
public static class USearchCapabilities
{
    /// <summary>The version of the linked library. Calls <c>usearch_version_name</c>.</summary>
    public static string Version => Marshal.PtrToStringUTF8(usearch_version_name()) ?? "unknown";

    /// <summary>The hardware capabilities the linked binary was compiled with, comma separated.
    /// Calls <c>usearch_capabilities_compiled</c>.</summary>
    public static string CapabilitiesCompiled =>
        Marshal.PtrToStringUTF8(usearch_capabilities_compiled()) ?? "serial";

    /// <summary>A mask of the dense storage scalars the linked binary was compiled with, bit <c>n</c> set for
    /// the <see cref="Scalar"/> of value <c>n</c>; every other scalar is refused as
    /// <see cref="Status.Unsupported"/>.</summary>
    public static ulong DenseDTypesCompiled => usearch_dense_dtypes_compiled();

    /// <summary>A mask of the shapes metrics the linked binary was compiled with, bit <c>n</c> set for the
    /// <see cref="ShapesMetric"/> of value <c>n</c>; zero when it leaves shapes out.</summary>
    public static ulong ShapesMetricsCompiled => usearch_shapes_metrics_compiled();

    /// <summary>A mask of the shapes storage widths the linked binary was compiled with, bit <c>n</c> set for
    /// the <see cref="Scalar"/> of value <c>n</c>; zero when it leaves shapes out.</summary>
    public static ulong ShapesDTypesCompiled => usearch_shapes_dtypes_compiled();

    /// <summary>A mask of the sequence metrics the linked binary was compiled with, bit <c>n</c> set for the
    /// <see cref="SequenceMetric"/> of value <c>n</c>; zero when it leaves sequences out.</summary>
    public static ulong SequenceMetricsCompiled => usearch_sequence_metrics_compiled();

    /// <summary>A mask of the geospatial relations the linked binary was compiled with, bit <c>n</c> set for
    /// the <see cref="GeospatialRelation"/> of value <c>n</c>; zero when it leaves geospatial indexes out.</summary>
    public static ulong GeospatialRelationsCompiled => usearch_geospatial_relations_compiled();

    /// <summary>The hardware capabilities the current machine offers at runtime, comma separated.
    /// Calls <c>usearch_capabilities_available</c>.</summary>
    public static string CapabilitiesAvailable =>
        Marshal.PtrToStringUTF8(usearch_capabilities_available()) ?? "serial";

    /// <summary>Every GPU this process can drive, NVIDIA devices first, then AMD, then Apple, each at
    /// the position a VRAM placement names it by; empty on a machine without GPUs. Each read opens
    /// every GPU it lists. Calls <c>usearch_gpu_devices</c>.</summary>
    /// <exception cref="USearchException">A vendor's runtime is present but refuses the listing.</exception>
    public static unsafe GpuDevice[] GpuDevices
    {
        get
        {
            NativeOutcome outcome = default;
            nuint count = 0;
            NativeGpuDevices arguments = new() { Outcome = &outcome, DevicesCount = &count };
            usearch_gpu_devices(&arguments);
            outcome.ThrowIfFailed();
            NativeGpuDevice[] listed = new NativeGpuDevice[count];
            fixed (NativeGpuDevice* devices = listed)
            {
                arguments.Devices = devices;
                arguments.DevicesCapacity = count;
                usearch_gpu_devices(&arguments);
            }

            outcome.ThrowIfFailed();
            return Array.ConvertAll(listed, device => new GpuDevice(
                device.Vendor,
                (int)device.VendorOrdinal,
                device.GpuClass == 0 ? null : (GPUClass)device.GpuClass,
                (int)device.ComputeUnits,
                (long)device.MemoryBytes,
                Marshal.PtrToStringUTF8((IntPtr)device.Name) ?? string.Empty));
        }
    }
}

#endregion Introspection

#region Paths

/// <summary>The UTF-8 runs every path argument crosses as.</summary>
internal static unsafe class Paths
{
    /// <summary>Encodes a list of paths into one native block: the views, then the bytes they name.</summary>
    /// <param name="paths">The paths to encode.</param>
    /// <returns>The views, which the caller frees with <see cref="NativeMemory.Free"/>.</returns>
    internal static NativeBytesView* Encode(ReadOnlySpan<string> paths)
    {
        int total = 0;
        foreach (string path in paths)
        {
            total += Encoding.UTF8.GetByteCount(path);
        }

        nuint header = (nuint)(paths.Length * sizeof(NativeBytesView));
        NativeBytesView* views = (NativeBytesView*)NativeMemory.Alloc(header + (nuint)total);
        byte* text = (byte*)views + header;
        for (int position = 0; position < paths.Length; position++)
        {
            int written = Encoding.UTF8.GetBytes(paths[position], new Span<byte>(text, total));
            views[position] = new NativeBytesView { Data = (IntPtr)text, Length = (nuint)written };
            text += written;
            total -= written;
        }

        return views;
    }
}

#endregion Paths

#region Native Vocabulary

/// <summary>
/// A viewed run of bytes and its length, never null-terminated by contract - the shape every
/// path argument and every read-only buffer arrives in.
/// </summary>
[StructLayout(LayoutKind.Sequential)]
internal struct NativeBytesView
{
    /// <summary>The first byte of the run.</summary>
    public IntPtr Data;
    /// <summary>How many bytes the run spans.</summary>
    public nuint Length;
}

/// <summary>
/// A strided run of keys - how a batch names the identities it holds, one per row of the call's
/// count, or one per entry a cursor pull wrote into its arena.
/// </summary>
[StructLayout(LayoutKind.Sequential)]
internal struct NativeKeysView
{
    /// <summary>The first key of the run.</summary>
    public IntPtr Data;
    /// <summary>The bytes between consecutive keys; zero repeats the first, and an output's is one key's size.</summary>
    public nuint Stride;
}

/// <summary>
/// A run of rows along a call's batch axis, holding no row count: viewed from the caller as an
/// input, whose width is checked against the geometry the index froze, or written packed into an
/// arena as an output.
/// </summary>
[StructLayout(LayoutKind.Sequential)]
internal struct NativeRowsView
{
    /// <summary>The base of the first row.</summary>
    public IntPtr Data;
    /// <summary>The bytes between consecutive row starts; zero repeats the first row, and an output's
    /// is one row's bytes.</summary>
    public nuint Stride;
    /// <summary>The logical width of one row, refused on an input when it disagrees with the geometry.</summary>
    public nuint Columns;
    /// <summary>The scalar type the rows hold, converted on the way in where it differs.</summary>
    public Scalar Scalar;
}

/// <summary>A ranked run a call wrote into its arena - one list of packed columns per query of the
/// call's count.</summary>
[StructLayout(LayoutKind.Sequential)]
internal unsafe struct NativeMatchesView
{
    /// <summary>The first query's keys, columns per query.</summary>
    public Key* Keys;
    /// <summary>The first query's scores, positionally paired with the keys.</summary>
    public double* Scores;
    /// <summary>The matches written per query, one count per query.</summary>
    public nuint* Counts;
    /// <summary>The columns per query the call wrote, at most its wanted - the "k" in kANN.</summary>
    public nuint Columns;
}

/// <summary>A ragged run of matches a call wrote into its arena: keys and scores end to end, and one
/// more offset than queries.</summary>
[StructLayout(LayoutKind.Sequential)]
internal unsafe struct NativeMatchesTapeView
{
    /// <summary>Every query's keys, end to end.</summary>
    public Key* Keys;
    /// <summary>Every query's scores, positionally paired with the keys.</summary>
    public double* Scores;
    /// <summary>The call's count plus one non-decreasing offsets into the keys and scores.</summary>
    public nuint* Offsets;
}

/// <summary>A ragged run of keys a call wrote into its arena: every entry's keys end to end, and one
/// more offset than entries.</summary>
[StructLayout(LayoutKind.Sequential)]
internal unsafe struct NativeKeysTapeView
{
    /// <summary>Every entry's keys, end to end.</summary>
    public Key* Keys;
    /// <summary>The call's written count plus one non-decreasing offsets into the keys.</summary>
    public nuint* Offsets;
}

/// <summary>The host memory domains a RAM-resident index places its shards in, one shard apiece.</summary>
[StructLayout(LayoutKind.Sequential)]
internal struct NativeRamOptions
{
    /// <summary>NUMA node IDs to place shards on; null derives every node the process may use.</summary>
    public IntPtr MemoryDomains;
    /// <summary>How many node IDs the list holds; zero derives.</summary>
    public nuint MemoryDomainsCount;
}

/// <summary>The devices a VRAM-resident index places its shards in, sharded and never replicated.</summary>
[StructLayout(LayoutKind.Sequential)]
internal struct NativeVramOptions
{
    /// <summary>GPU positions to place shards on; null puts an index on device zero and an
    /// executor on every listed device of the first vendor with a known class.</summary>
    public IntPtr Devices;
    /// <summary>How many devices the list holds; zero derives.</summary>
    public nuint DevicesCount;
}

/// <summary>The devices an NVMe-resident index serves its shards from, one shard per named path.</summary>
[StructLayout(LayoutKind.Sequential)]
internal struct NativeNvmeOptions
{
    /// <summary>Devices or directories to serve shards from; null leaves each shard where its
    /// manifest points.</summary>
    public IntPtr Paths;
    /// <summary>How many paths the list holds; zero derives.</summary>
    public nuint PathsCount;
}

/// <summary>How a long call reports its advance, laid out as <c>usearch_progress_t</c>.</summary>
[StructLayout(LayoutKind.Sequential)]
internal unsafe struct NativeProgress
{
    /// <summary>The optional handler; null skips every report.</summary>
    public delegate* unmanaged[Cdecl]<nuint, nuint, IntPtr, Continuation> Callback;
    /// <summary>Opaque pointer forwarded into every handler call.</summary>
    public IntPtr State;
    /// <summary>Reports a call makes at most, the last at completion; zero derives to ten.</summary>
    public nuint Steps;
}

/// <summary>Which candidate keys a filtered search may report, laid out as <c>usearch_predicate_t</c>.</summary>
[StructLayout(LayoutKind.Sequential)]
internal unsafe struct NativePredicate
{
    /// <summary>The optional handler; null admits every key.</summary>
    public delegate* unmanaged[Cdecl]<Key*, Admission*, nuint, IntPtr, void> Callback;
    /// <summary>Opaque pointer forwarded into every handler call.</summary>
    public IntPtr State;
    /// <summary>How many keys each handler call holds.</summary>
    public PredicateCost Cost;
}

/// <summary>The arguments of <c>usearch_executor_for_ram</c>.</summary>
[StructLayout(LayoutKind.Sequential)]
internal unsafe struct NativeExecutorForRam
{
    public IntPtr* Executor;
    public NativeOutcome* Outcome;
    public NativeRamOptions Ram;
    public int CpuClassCeiling;
    public nuint Threads;
    public nuint ScratchLimit;
}

/// <summary>The arguments of <c>usearch_executor_for_vram</c>.</summary>
[StructLayout(LayoutKind.Sequential)]
internal unsafe struct NativeExecutorForVram
{
    public IntPtr* Executor;
    public NativeOutcome* Outcome;
    public NativeVramOptions Vram;
    public int GpuClassCeiling;
    public IntPtr Streams;
    public nuint ScratchLimit;
}

/// <summary>One listed GPU, laid out as <c>usearch_gpu_device_t</c>.</summary>
[StructLayout(LayoutKind.Sequential)]
internal unsafe struct NativeGpuDevice
{
    public GpuVendor Vendor;
    public uint VendorOrdinal;
    public int GpuClass;
    public uint ComputeUnits;
    public ulong MemoryBytes;
    public fixed byte Name[64];
}

/// <summary>The arguments of <c>usearch_gpu_devices</c>.</summary>
[StructLayout(LayoutKind.Sequential)]
internal unsafe struct NativeGpuDevices
{
    public NativeOutcome* Outcome;
    public NativeGpuDevice* Devices;
    public nuint DevicesCapacity;
    public nuint* DevicesCount;
}

/// <summary>The arguments of <c>usearch_executor_for_nvme</c>.</summary>
[StructLayout(LayoutKind.Sequential)]
internal unsafe struct NativeExecutorForNvme
{
    public IntPtr* Executor;
    public NativeOutcome* Outcome;
    public NativeNvmeOptions Nvme;
    public NativeRamOptions Ram;
    public int CpuClassCeiling;
    public nuint Threads;
    /// <summary>The NVMe class every ring submits through; zero derives the fastest the host admits.</summary>
    public int NvmeClass;
    public nuint ScratchLimit;
}

/// <summary>The arguments of <c>usearch_arena_init</c>.</summary>
[StructLayout(LayoutKind.Sequential)]
internal unsafe struct NativeArenaInit
{
    public IntPtr* Arena;
    public IntPtr Executor;
    public Residency Residency;
    public NativeOutcome* Outcome;
}

/// <summary>The arguments of <c>usearch_executor_drain</c>.</summary>
[StructLayout(LayoutKind.Sequential)]
internal unsafe struct NativeExecutorDrain
{
    public IntPtr Executor;
    public NativeOutcome* Outcome;
    public Mood Mood;
}

#endregion Native Vocabulary

#region Entry Points

/// <summary>
/// The entry points every modality shares: the introspection probes, the name tables, the
/// executor every fanned-out verb of every modality runs on, the arena every output whose length
/// scales with a call lands in, and the wait every deferred call ends in.
/// </summary>
/// <remarks>
/// The declarations are source-generated rather than reflected, so the marshalling stubs are
/// compiled in and the assembly stays trimmable and ahead-of-time compilable.
/// </remarks>
internal static unsafe partial class NativeMethods
{
    private const string LibraryName = "libusearch_shared";

    [LibraryImport(LibraryName)]
    [UnmanagedCallConv(CallConvs = [typeof(CallConvCdecl)])]
    internal static partial IntPtr usearch_version_name();

    [LibraryImport(LibraryName)]
    [UnmanagedCallConv(CallConvs = [typeof(CallConvCdecl)])]
    internal static partial IntPtr usearch_capabilities_compiled();

    [LibraryImport(LibraryName)]
    [UnmanagedCallConv(CallConvs = [typeof(CallConvCdecl)])]
    internal static partial ulong usearch_dense_dtypes_compiled();

    [LibraryImport(LibraryName)]
    [UnmanagedCallConv(CallConvs = [typeof(CallConvCdecl)])]
    internal static partial ulong usearch_shapes_metrics_compiled();

    [LibraryImport(LibraryName)]
    [UnmanagedCallConv(CallConvs = [typeof(CallConvCdecl)])]
    internal static partial ulong usearch_shapes_dtypes_compiled();

    [LibraryImport(LibraryName)]
    [UnmanagedCallConv(CallConvs = [typeof(CallConvCdecl)])]
    internal static partial ulong usearch_sequence_metrics_compiled();

    [LibraryImport(LibraryName)]
    [UnmanagedCallConv(CallConvs = [typeof(CallConvCdecl)])]
    internal static partial ulong usearch_geospatial_relations_compiled();

    [LibraryImport(LibraryName)]
    [UnmanagedCallConv(CallConvs = [typeof(CallConvCdecl)])]
    internal static partial IntPtr usearch_capabilities_available();

    [LibraryImport(LibraryName)]
    [UnmanagedCallConv(CallConvs = [typeof(CallConvCdecl)])]
    internal static partial IntPtr usearch_cpu_class_name(int cpuClass);

    [LibraryImport(LibraryName)]
    [UnmanagedCallConv(CallConvs = [typeof(CallConvCdecl)])]
    internal static partial Status usearch_cpu_class_from_name(NativeBytesView name, out int cpuClass);

    [LibraryImport(LibraryName)]
    [UnmanagedCallConv(CallConvs = [typeof(CallConvCdecl)])]
    internal static partial IntPtr usearch_gpu_class_name(int gpuClass);

    [LibraryImport(LibraryName)]
    [UnmanagedCallConv(CallConvs = [typeof(CallConvCdecl)])]
    internal static partial Status usearch_gpu_class_from_name(NativeBytesView name, out int gpuClass);

    [LibraryImport(LibraryName)]
    [UnmanagedCallConv(CallConvs = [typeof(CallConvCdecl)])]
    internal static partial IntPtr usearch_nvme_class_name(int nvmeClass);

    [LibraryImport(LibraryName)]
    [UnmanagedCallConv(CallConvs = [typeof(CallConvCdecl)])]
    internal static partial Status usearch_nvme_class_from_name(NativeBytesView name, out int nvmeClass);

    [LibraryImport(LibraryName)]
    [UnmanagedCallConv(CallConvs = [typeof(CallConvCdecl)])]
    internal static partial Status usearch_device_from_name(NativeBytesView name, out int device);

    [LibraryImport(LibraryName)]
    [UnmanagedCallConv(CallConvs = [typeof(CallConvCdecl)])]
    internal static partial IntPtr usearch_status_name(Status status);

    [LibraryImport(LibraryName)]
    [UnmanagedCallConv(CallConvs = [typeof(CallConvCdecl)])]
    internal static partial Status usearch_status_from_name(NativeBytesView name, out Status status);

    [LibraryImport(LibraryName)]
    [UnmanagedCallConv(CallConvs = [typeof(CallConvCdecl)])]
    internal static partial IntPtr usearch_scalar_name(Scalar scalar);

    [LibraryImport(LibraryName)]
    [UnmanagedCallConv(CallConvs = [typeof(CallConvCdecl)])]
    internal static partial Status usearch_scalar_from_name(NativeBytesView name, out Scalar scalar);

    [LibraryImport(LibraryName)]
    [UnmanagedCallConv(CallConvs = [typeof(CallConvCdecl)])]
    internal static partial IntPtr usearch_mood_name(Mood mood);

    [LibraryImport(LibraryName)]
    [UnmanagedCallConv(CallConvs = [typeof(CallConvCdecl)])]
    internal static partial Status usearch_mood_from_name(NativeBytesView name, out Mood mood);

    [LibraryImport(LibraryName)]
    [UnmanagedCallConv(CallConvs = [typeof(CallConvCdecl)])]
    internal static partial IntPtr usearch_residency_name(Residency residency);

    [LibraryImport(LibraryName)]
    [UnmanagedCallConv(CallConvs = [typeof(CallConvCdecl)])]
    internal static partial IntPtr usearch_traversal_name(Traversal traversal);

    [LibraryImport(LibraryName)]
    [UnmanagedCallConv(CallConvs = [typeof(CallConvCdecl)])]
    internal static partial Status usearch_traversal_from_name(NativeBytesView name, out Traversal traversal);

    [LibraryImport(LibraryName)]
    [UnmanagedCallConv(CallConvs = [typeof(CallConvCdecl)])]
    internal static partial Status usearch_outcome_wait(NativeOutcome* outcome);

    [LibraryImport(LibraryName)]
    [UnmanagedCallConv(CallConvs = [typeof(CallConvCdecl)])]
    internal static partial Status usearch_outcome_status(NativeOutcome* outcome);

    [LibraryImport(LibraryName)]
    [UnmanagedCallConv(CallConvs = [typeof(CallConvCdecl)])]
    internal static partial void usearch_executor_for_ram(NativeExecutorForRam* arguments);

    [LibraryImport(LibraryName)]
    [UnmanagedCallConv(CallConvs = [typeof(CallConvCdecl)])]
    internal static partial void usearch_executor_for_nvme(NativeExecutorForNvme* arguments);

    [LibraryImport(LibraryName)]
    [UnmanagedCallConv(CallConvs = [typeof(CallConvCdecl)])]
    internal static partial void usearch_executor_for_vram(NativeExecutorForVram* arguments);

    [LibraryImport(LibraryName)]
    [UnmanagedCallConv(CallConvs = [typeof(CallConvCdecl)])]
    internal static partial void usearch_gpu_devices(NativeGpuDevices* arguments);

    [LibraryImport(LibraryName)]
    [UnmanagedCallConv(CallConvs = [typeof(CallConvCdecl)])]
    internal static partial void usearch_executor_drain(NativeExecutorDrain* arguments);

    [LibraryImport(LibraryName)]
    [UnmanagedCallConv(CallConvs = [typeof(CallConvCdecl)])]
    internal static partial void usearch_executor_free(IntPtr executor);

    [LibraryImport(LibraryName)]
    [UnmanagedCallConv(CallConvs = [typeof(CallConvCdecl)])]
    internal static partial void usearch_executor_close(IntPtr executor);

    [LibraryImport(LibraryName)]
    [UnmanagedCallConv(CallConvs = [typeof(CallConvCdecl)])]
    internal static partial Residency usearch_executor_residency(IntPtr executor);

    [LibraryImport(LibraryName)]
    [UnmanagedCallConv(CallConvs = [typeof(CallConvCdecl)])]
    internal static partial void usearch_arena_init(NativeArenaInit* arguments);

    [LibraryImport(LibraryName)]
    [UnmanagedCallConv(CallConvs = [typeof(CallConvCdecl)])]
    internal static partial void usearch_arena_free(IntPtr arena);

    [LibraryImport(LibraryName)]
    [UnmanagedCallConv(CallConvs = [typeof(CallConvCdecl)])]
    internal static partial Status usearch_arena_close(IntPtr arena);

    [LibraryImport(LibraryName)]
    [UnmanagedCallConv(CallConvs = [typeof(CallConvCdecl)])]
    internal static partial Residency usearch_arena_residency(IntPtr arena);

    [LibraryImport(LibraryName)]
    [UnmanagedCallConv(CallConvs = [typeof(CallConvCdecl)])]
    internal static partial void usearch_arena_export_device(IntPtr arena, out int deviceType, out long deviceId);

    [LibraryImport(LibraryName)]
    [UnmanagedCallConv(CallConvs = [typeof(CallConvCdecl)])]
    internal static partial Status usearch_arena_export_open(IntPtr arena);

    [LibraryImport(LibraryName)]
    [UnmanagedCallConv(CallConvs = [typeof(CallConvCdecl)])]
    internal static partial void usearch_arena_export_close(IntPtr arena);

    [LibraryImport(LibraryName)]
    [UnmanagedCallConv(CallConvs = [typeof(CallConvCdecl)])]
    internal static partial ulong usearch_arena_generation(IntPtr arena);
}

#endregion Entry Points

#region Handles

/// <summary>
/// One engine handle, released exactly once and never while a call is using it.
/// </summary>
/// <remarks>
/// Every verb holds a <see cref="HandleReference"/> on the handles its argument struct names, which is what
/// keeps a finalizer or a concurrent dispose from freeing one out from under a running call.
/// </remarks>
internal abstract class EngineHandle : SafeHandle
{
    private protected EngineHandle() : base(IntPtr.Zero, ownsHandle: true) { }

    /// <summary>Whether the engine handed back nothing, which every factory checks.</summary>
    public override bool IsInvalid => this.handle == IntPtr.Zero;

    /// <summary>Wraps the handle a creating verb wrote, raising its failure.</summary>
    /// <typeparam name="THandle">The wrapper that knows how to free it.</typeparam>
    /// <param name="created">The handle the library wrote, or null.</param>
    /// <param name="outcome">The outcome the verb filled.</param>
    /// <returns>The wrapper owning the handle.</returns>
    internal static THandle Created<THandle>(IntPtr created, NativeOutcome outcome)
        where THandle : EngineHandle, new()
    {
        outcome.ThrowIfFailed();
        THandle handle = new();
        handle.SetHandle(created);
        return handle;
    }

    /// <summary>Calls the C close <paramref name="close"/>, referencing the handle across it so a
    /// release running meanwhile never frees it under the close; a released handle was closed by its
    /// free already.</summary>
    /// <param name="close">The C close of the handle's kind.</param>
    internal void CloseReferenced(Action<IntPtr> close)
    {
        bool added = false;
        try
        {
            this.DangerousAddRef(ref added);
            close(this.DangerousGetHandle());
        }
        catch (ObjectDisposedException)
        {
            // Already released, which freed the handle and closed it first
        }
        finally
        {
            if (added)
            {
                this.DangerousRelease();
            }
        }
    }
}

/// <summary>
/// One call's hold on a handle, which keeps it open until released; the default reference holds nothing
/// and passes null, which is how an absent executor reaches the library.
/// </summary>
internal struct HandleReference : IDisposable
{
    private EngineHandle? _owner;

    /// <summary>Holds the handle open, refusing one already disposed; a null handle passes null.</summary>
    /// <param name="owner">The handle to hold, if any.</param>
    /// <param name="subject">What the handle is, for the failure message.</param>
    /// <returns>The reference.</returns>
    internal static HandleReference Of(EngineHandle? owner, string subject)
    {
        if (owner is null)
        {
            return default;
        }

        if (owner.IsClosed)
        {
            throw new USearchException(Status.Uninitialized, $"the {subject} is disposed");
        }

        bool added = false;
        owner.DangerousAddRef(ref added);
        return new HandleReference { _owner = owner };
    }

    /// <summary>The raw handle to place in an argument struct.</summary>
    internal readonly IntPtr Pointer => this._owner?.DangerousGetHandle() ?? IntPtr.Zero;

    /// <summary>Whether the reference still holds a handle.</summary>
    internal readonly bool Holds => this._owner is not null;

    /// <summary>Lets the handle be released again; a second release does nothing.</summary>
    public void Dispose()
    {
        this._owner?.DangerousRelease();
        this._owner = null;
    }
}

/// <summary>A <c>usearch_executor_t</c>, freed when the wrapper is disposed or collected.</summary>
internal sealed class NativeExecutorHandle : EngineHandle
{
    /// <inheritdoc/>
    /// <remarks>Every arena made with the executor holds a reference to it, so the free runs after
    /// them.</remarks>
    protected override bool ReleaseHandle()
    {
        NativeMethods.usearch_executor_free(this.handle);
        return true;
    }
}

/// <summary>A <c>usearch_arena_t</c>, freed when the owning <see cref="Arena"/> is disposed or
/// collected.</summary>
internal sealed class NativeArenaHandle : EngineHandle
{
    /// <summary>The executor that made the arena, held open until the arena is freed.</summary>
    internal HandleReference Executor;

    /// <inheritdoc/>
    /// <remarks>Every read of the outputs references the arena, so no export outlives it.</remarks>
    protected override bool ReleaseHandle()
    {
        NativeMethods.usearch_arena_free(this.handle);
        this.Executor.Dispose();
        return true;
    }
}

/// <summary>One plan's pinned cell, whose engine plan is freed, finished or not, when the wrapper is
/// disposed or collected.</summary>
internal sealed unsafe class NativePlanHandle : EngineHandle
{
    private readonly PlanCell[] _cell = GC.AllocateArray<PlanCell>(1, pinned: true);
    private readonly Action<IntPtr> _free;

    /// <summary>The indexes and the executor the plan is opened over, held until it is freed, or until
    /// the call opening it is refused.</summary>
    private HandleReference[] _openedOver = [];
    private int _opening;

    /// <param name="free">The C free of the plan's kind.</param>
    internal NativePlanHandle(Action<IntPtr> free)
    {
        this._free = free;
        this.SetHandle((IntPtr)Unsafe.AsPointer(ref MemoryMarshal.GetArrayDataReference(this._cell)));
    }

    /// <summary>Where the library opens the plan and writes how far it got.</summary>
    internal PlanCell* Cell => (PlanCell*)this.handle;

    /// <summary>The engine's plan, or zero before a call opened one.</summary>
    internal IntPtr Opened => Volatile.Read(ref this._cell[0].Handle);

    /// <summary>Where the last call naming the plan stopped.</summary>
    internal PhaseProgress Phase => this._cell[0].Phase.Lift();

    /// <summary>Whether no other call may be opening the plan until the caller calls <see cref="LetOpen"/>.</summary>
    internal bool ClaimOpening() => Interlocked.Exchange(ref this._opening, 1) == 0;

    /// <summary>Ends the claim, letting go of what the plan would open over if no call opened it.</summary>
    internal void LetOpen()
    {
        if (this.Opened == IntPtr.Zero)
        {
            this.LetGo();
        }

        Volatile.Write(ref this._opening, 0);
    }

    /// <summary>Holds what the claiming call opens the plan over.</summary>
    internal void Hold(ReadOnlySpan<EngineHandle?> openedOver)
    {
        this._openedOver = new HandleReference[openedOver.Length];
        for (int position = 0; position < openedOver.Length; position++)
        {
            this._openedOver[position] = HandleReference.Of(openedOver[position], "handle the plan opens over");
        }
    }

    /// <inheritdoc/>
    protected override bool ReleaseHandle()
    {
        this._free(this.Opened);
        this.LetGo();
        return true;
    }

    private void LetGo()
    {
        for (int position = 0; position < this._openedOver.Length; position++)
        {
            this._openedOver[position].Dispose();
        }
    }
}

/// <summary>One call's hold on the plan it names, from its submission until it is final.</summary>
internal unsafe struct PlanReference
{
    private NativePlanHandle? _plan;
    private HandleReference _held;
    private bool _opens;

    /// <summary>Holds <paramref name="plan"/>, which this call opens over <paramref name="openedOver"/>
    /// if none did, refused until the call opening it is waited for.</summary>
    internal void Hold(NativePlanHandle? plan, params ReadOnlySpan<EngineHandle?> openedOver)
    {
        this._held = HandleReference.Of(plan, "plan");
        if (plan is null)
        {
            return;
        }

        if (!plan.ClaimOpening())
        {
            throw new USearchException(Status.Contended, "another call is opening the plan");
        }

        this._plan = plan;
        this._opens = plan.Opened == IntPtr.Zero;
        if (this._opens)
        {
            plan.Hold(openedOver);
        }
        else
        {
            plan.LetOpen();
        }
    }

    /// <summary>Where the call opens or finds the plan; null for no plan.</summary>
    internal readonly IntPtr* Slot => this._plan is null ? null : &this._plan.Cell->Handle;

    /// <summary>Where the call writes how far it got; null for no plan.</summary>
    internal readonly NativePhaseProgress* Phase => this._plan is null ? null : &this._plan.Cell->Phase;

    /// <summary>Lets the plan go; a second release does nothing.</summary>
    internal void Free()
    {
        if (this._opens)
        {
            this._plan!.LetOpen();
        }

        this._opens = false;
        this._held.Dispose();
    }
}

#endregion Handles
