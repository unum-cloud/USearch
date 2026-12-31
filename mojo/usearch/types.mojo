"""The vocabulary every modality shares: keys, dtypes, rows, residencies, and the one error type.

Nothing dense-specific lives here - the metric kinds, the result shapes only a dense index answers,
and the index itself belong to @c dense.mojo, so a second modality adds a module rather than
widening this one.

`Error` is the only error type the binding raises: Mojo allows at most one per function, so a
second would force every caller raising `Error` to catch and convert. A refusal is a failure, not an absence - a key the index does not hold answers zero, but a
call the engine declines raises.

Four Mojo facts shape the descriptors and the pointer aliases below, and all four were measured
rather than assumed.

`MutAnyOrigin` rather than `MutUntrackedOrigin` is load-bearing on anything C writes through: with
a narrower origin the compiler folds a read of the slot back to whatever the caller last stored
there, and every out-parameter reads back as zero.

A typed C pointer that may be null crosses as `Optional[Pointer[T, ...]]`, whose empty case is the
null the ABI asks for and costs nothing to pass, in a field, as an argument, or as a return value.
Opaque handles and `void *` state name no element type, so they cross as `Address`, their numeric
value. A struct holding an `Optional` is not `TrivialRegisterPassable`, so C reads those by address.

Every descriptor that views caller storage holds that storage's origin as a struct parameter,
because Mojo destroys a value at its last use rather than at the end of its scope, and an address
laundered through `Address` is not a use. A descriptor built from a list and handed straight to a
call was measured destroying that list before the call ran, leaving the engine reading a freed
allocation; naming the origin in the descriptor's type moved the destruction after the call. The
pointer fields hold that origin too, so the compiler tracks the pointer itself, and `arguments`
erases it inside the verb, while the descriptor is still alive, to reach the one instantiation the
ABI signatures name. A `Deferred` holds the union of every origin its call
views the same way, which keeps the index, the executor, the arena and the inputs alive until it
is gone. No origin outlasts an assignment to the variable it names, so an `Arena` and a plan share
their executor's handle instead, which the last holder frees.

A struct whose address crosses to C is materialized into a `stack_allocation` slot rather than held
in a local whose address is taken. An `alloca` is not a value Mojo owns, so nothing destroys it and
nothing folds its store away, where a local's last tracked use is the address-taking itself. A
deferred call's slots outlive the verb that submitted them, so they live inside its `Deferred`,
which is built in the caller's place and never moves.

File: mojo/usearch/types.mojo
Author: Ash Vardanian
Date: September 7, 2026
"""

from std.bit import byte_swap
from std.ffi import c_int, c_size_t
from std.builtin._coroutine import AnyCoroutine, _suspend_async
from std.memory import ArcPointer, stack_allocation
from std.os import abort
from std.reflection import reflect
from std.runtime._asyncrt import _async_execute
from std.sys.info import size_of
from std.utils import StaticTuple

from usearch.library import Library

# region Pointers

comptime CString = Pointer[Int8, ImmUntrackedOrigin]
"""A viewed null-terminated C string, such as an enumerator's spelling or an outcome's message."""

comptime Address = Int
"""An opaque handle or a `void *` crossing as its numeric value, zero for null.

A typed slot crosses as `Pointer`, or as `Optional[Pointer]` where it may be null; this is for the
slots that name no element type. The integer is pointer-width and shares the pointer's argument
class on both x86-64 and AArch64, so it lands in the same register a pointer would.
"""

comptime NULL_ADDRESS = 0
"""The null pointer, as `Address` spells it."""

comptime ARROW_DEVICE_CUDA = Int32(2)
"""Arrow's device type of CUDA memory, which the host may not read."""
comptime ARROW_DEVICE_ROCM = Int32(10)
"""Arrow's device type of ROCm memory, which the host may not read."""


def _anchor[origin: Origin]() -> ref[origin] NoneType:
    """A reference of the given origin, read only inside `origin_of` to union parameter origins. A loop
    keeps alive only what an origin names itself, not what the type of a value it names does."""
    var nothing = Pointer[NoneType, origin](unsafe_from_address=NULL_ADDRESS)
    return nothing[]


# endregion Pointers

# region Signatures

comptime ProgressCallback = def(c_size_t, c_size_t, Address) thin abi("C") -> c_int
"""`usearch_progress_callback_t`: the units completed, the units in total, and the state."""

comptime PredicateCallback = def(
    Pointer[Key, ImmUntrackedOrigin], Pointer[Admission, MutUntrackedOrigin], c_size_t, Address
) thin abi("C") -> None
"""`usearch_predicate_callback_t`: the candidate keys, one admission slot apiece, their count, and the state."""


@fieldwise_init
struct RowsViewArguments(ImplicitlyCopyable, TrivialRegisterPassable):
    """`usearch_rows_view_t`, laid out as the ABI declares it: the call's `count` is its row count."""

    var data: Address
    var stride: c_size_t
    var columns: c_size_t
    var dtype: ScalarKind


@fieldwise_init
struct MatchesViewArguments(Defaultable, ImplicitlyCopyable):
    """`usearch_matches_view_t`, laid out as the ABI declares it: `count x columns` keys and scores
    inside the arena, and one count per query."""

    var keys: Address
    var scores: Address
    var counts: Address
    var columns: c_size_t

    def __init__(out self):
        """Nothing written, which is what a failed call leaves."""
        self.keys = NULL_ADDRESS
        self.scores = NULL_ADDRESS
        self.counts = NULL_ADDRESS
        self.columns = c_size_t(0)


@fieldwise_init
struct MatchesTapeViewArguments(Defaultable, ImplicitlyCopyable):
    """`usearch_matches_tape_view_t`, laid out as the ABI declares it: keys and scores end to end
    inside the arena, and one more offset than queries."""

    var keys: Address
    var scores: Address
    var offsets: Address

    def __init__(out self):
        """Nothing written, which is what a failed call leaves."""
        self.keys = NULL_ADDRESS
        self.scores = NULL_ADDRESS
        self.offsets = NULL_ADDRESS


@fieldwise_init
struct KeysTapeViewArguments(Defaultable, ImplicitlyCopyable):
    """`usearch_keys_tape_view_t`, laid out as the ABI declares it: every entry's keys end to end
    inside the arena, and one more offset than entries."""

    var keys: Address
    var offsets: Address

    def __init__(out self):
        """Nothing written, which is what a failed call leaves."""
        self.keys = NULL_ADDRESS
        self.offsets = NULL_ADDRESS


comptime Verb[Arguments: AnyType] = def(Pointer[Arguments, MutAnyOrigin]) thin abi("C") -> None
"""Every struct verb: one argument structure named after it, its outputs written through its pointers."""

comptime Release = def(Address) thin abi("C") -> None
"""The positional `_free` family - executors, arenas, indexes, cursors, streams; `NULL` is safe."""

comptime ArenaGeneration = def(Address) thin abi("C") -> UInt64
"""`usearch_arena_generation`: the calls that rewound an arena, advanced once by each."""

comptime OutcomeStatus = def(Pointer[Outcome, MutAnyOrigin]) thin abi("C") -> c_int
"""`usearch_outcome_wait` and `usearch_outcome_status`: an outcome's status, the first once it is final."""

comptime NameOf = def(c_int) thin abi("C") -> Optional[CString]
"""The `_name` family: an enumerator's static spelling."""

comptime FromName = def(BytesView[ImmUntrackedOrigin], Pointer[c_int, MutAnyOrigin]) thin abi("C") -> c_int
"""The `_from_name` family: reads a spelling back through its pointer, answering a status."""

comptime GPUDevices = Verb[GPUDevicesArguments]
"""`usearch_gpu_devices`."""
comptime ExecutorForRAM = Verb[ExecutorForRAMArguments]
"""`usearch_executor_for_ram`."""
comptime ExecutorForVRAM = Verb[ExecutorForVRAMArguments]
"""`usearch_executor_for_vram`."""
comptime ExecutorForNVME = Verb[ExecutorForNVMEArguments]
"""`usearch_executor_for_nvme`."""
comptime ExecutorDrain = Verb[ExecutorDrainArguments]
"""`usearch_executor_drain`."""
comptime ArenaInit = Verb[ArenaInitArguments]
"""`usearch_arena_init`."""
comptime ArenaHoldOutputs = Verb[ArenaHoldOutputsArguments]
"""`usearch_arena_hold_outputs`."""

comptime ResidencyOf = def(Address) thin abi("C") -> c_int
"""`usearch_arena_residency` and `usearch_executor_residency`: where an arena's outputs live or an executor computes."""
comptime ArenaDevice = def(Address, Pointer[Int32, MutAnyOrigin], Pointer[Int64, MutAnyOrigin]) thin abi("C") -> None
"""`usearch_arena_device`: the Arrow device type and the vendor's ordinal of an arena's outputs."""


@fieldwise_init
struct ExecutorForRAMArguments(ImplicitlyCopyable):
    """`usearch_executor_for_ram_t`, laid out as the ABI declares it."""

    var executor: Pointer[Address, MutUntrackedOrigin]
    var outcome: Pointer[Outcome, MutUntrackedOrigin]
    var ram: RAMOptions[ImmUntrackedOrigin]
    var cpu_class_ceiling: CPUClass
    var threads: c_size_t
    var scratch_limit: c_size_t


@fieldwise_init
struct ExecutorForVRAMArguments(ImplicitlyCopyable):
    """`usearch_executor_for_vram_t`, laid out as the ABI declares it."""

    var executor: Pointer[Address, MutUntrackedOrigin]
    var outcome: Pointer[Outcome, MutUntrackedOrigin]
    var vram: VRAMOptions[ImmUntrackedOrigin]
    var gpu_class_ceiling: GPUClass
    var streams: Address
    var scratch_limit: c_size_t


@fieldwise_init
struct ExecutorForNVMEArguments(ImplicitlyCopyable):
    """`usearch_executor_for_nvme_t`, laid out as the ABI declares it."""

    var executor: Pointer[Address, MutUntrackedOrigin]
    var outcome: Pointer[Outcome, MutUntrackedOrigin]
    var nvme: NVMEOptions[ImmUntrackedOrigin]
    var ram: RAMOptions[ImmUntrackedOrigin]
    var cpu_class_ceiling: CPUClass
    var threads: c_size_t
    var nvme_class: NVMEClass
    var scratch_limit: c_size_t


@fieldwise_init
struct ExecutorDrainArguments(ImplicitlyCopyable):
    """`usearch_executor_drain_t`, laid out as the ABI declares it."""

    var executor: Address
    var outcome: Pointer[Outcome, MutUntrackedOrigin]
    var mood: Mood


@fieldwise_init
struct ArenaInitArguments(ImplicitlyCopyable):
    """`usearch_arena_init_t`, laid out as the ABI declares it."""

    var arena: Pointer[Address, MutUntrackedOrigin]
    var executor: Address
    var residency: Residency
    var outcome: Pointer[Outcome, MutUntrackedOrigin]


@fieldwise_init
struct ArenaHoldOutputsArguments(ImplicitlyCopyable):
    """`usearch_arena_hold_outputs_t`, laid out as the ABI declares it."""

    var arena: Address
    var outcome: Pointer[Outcome, MutUntrackedOrigin]


@fieldwise_init
struct GPUDevicesArguments(ImplicitlyCopyable):
    """`usearch_gpu_devices_t`, laid out as the ABI declares it."""

    var outcome: Pointer[Outcome, MutUntrackedOrigin]
    var devices: Optional[Pointer[GPUDevice, MutUntrackedOrigin]]
    var devices_capacity: c_size_t
    var devices_count: Pointer[c_size_t, MutUntrackedOrigin]


# endregion Signatures

# region Errors


@fieldwise_init
struct Status(Equatable, ImplicitlyCopyable, TrivialRegisterPassable):
    """Why a call into the engine failed - the `usearch_status_t` vocabulary, verbatim.

    An `Error` never holds `SUCCESS` or `DEFERRED`: only a `Deferred` reports the latter, and only
    until its call is final. `Library.status_name` spells each one as the engine does.
    """

    var code: Int32
    """The raw `usearch_status_t` value, kept even when this build does not name it."""
    comptime SUCCESS = Self(0)
    """The call completed."""
    comptime DEFERRED = Self(1)
    """The call was submitted deferred and is not final yet; the one non-final status."""
    comptime OUT_OF_MEMORY = Self(2)
    """An allocation or reservation could not be satisfied."""
    comptime SHAPE_MISMATCH = Self(3)
    """Dimensionality or row counts disagree."""
    comptime UNSUPPORTED_LAYOUT = Self(4)
    """A stride or packing the engine cannot traverse."""
    comptime UNKNOWN_KIND = Self(5)
    """A dtype, metric, or residency tag this build does not know."""
    comptime READ_ONLY = Self(6)
    """A mutating verb on a handle that serves its checkpoint in place."""
    comptime IO = Self(7)
    """A file could not be opened, read, written, or parsed."""
    comptime DEVICE = Self(8)
    """A device could not be selected, or its memory could not be claimed."""
    comptime MALFORMED = Self(9)
    """A caller-supplied representation could not be decoded."""
    comptime INTERNAL = Self(10)
    """The engine reported neither success nor a failure, which names a defect rather than a state."""
    comptime OVERFLOW = Self(11)
    """A hard design ceiling was reached, so a smaller request cannot help."""
    comptime UNINITIALIZED = Self(12)
    """The verb needs a prior successful reservation that never happened."""
    comptime CONFIG_MISMATCH = Self(13)
    """The request contradicts an already-frozen configuration."""
    comptime CONTENDED = Self(14)
    """The call was refused rather than waited for, like a submission to an executor another call holds."""
    comptime CANCELLED = Self(15)
    """A progress handler stopped the operation; it published nothing."""
    comptime UNSUPPORTED = Self(16)
    """The verb is declared for every residency but this one does not implement it."""
    comptime INVALID_ARGUMENT = Self(17)
    """An argument breaks the verb's contract, like a required output left null."""
    comptime LIBRARY_MISSING = Self(-1)
    """Nothing to `dlopen` - the binding's own."""
    comptime SYMBOL_MISSING = Self(-2)
    """The library loaded but does not export a symbol the binding needs - the binding's own."""
    comptime VERSION_MISMATCH = Self(-3)
    """The library loaded but reports a different major version than the binding's - the binding's own."""

    @staticmethod
    def of(code: c_int) -> Self:
        """Lifts a raw `usearch_status_t`, keeping an unnamed one rather than guessing.

        Args:
            code: Whatever the C call reported, named by this build or not.

        Returns:
            The matching status, or one holding the unrecognized code verbatim.
        """
        return Self(Int32(code))


@fieldwise_init
struct Outcome(ImplicitlyCopyable):
    """The `usearch_outcome_t` every verb reports through, laid out as the ABI declares it.

    Never marked as anything richer than this: the engine writes the two words and the binding
    reads them back, so the struct exists to have a stable address rather than an interface.
    """

    var status: c_int
    """The `usearch_status_t` the call reported."""
    var message: Optional[CString]
    """The engine's own static message, or `None` when the call succeeded."""

    def __init__(out self):
        """Zeroes the slot, so a call that writes nothing still reads as a success."""
        self.status = c_int(0)
        self.message = None


@fieldwise_init
struct Error(Copyable, ImplicitlyCopyable, Writable):
    """What went wrong inside the engine, and which entry point it was about."""

    var status: Status
    """Which class of failure the engine reported."""
    var detail: StaticString
    """The entry point it was about, for a reader rather than for a branch."""
    var message: Optional[CString]
    """The engine's own static message, or `None` when it held none.

    Messages are static storage inside the shared object, so keeping the address costs nothing and
    outlives the call. `write_to` walks it; there is nothing to free.
    """
    var name: Optional[CString]
    """The engine's spelling of `status` from `usearch_status_name`, or `None` where no engine named it."""
    var library: Optional[Library]
    """The engine `message` and `name` live in, kept mapped for as long as the error is; Mojo would
    otherwise unload it at the last handle's last use, while the error is still being read."""

    def __init__(out self, status: Status, detail: StaticString):
        """A failure the binding caught before any engine could name it.

        Args:
            status: Which class of failure it is.
            detail: The entry point or binding type it was about.
        """
        self.status = status
        self.detail = detail
        self.message = None
        self.name = None
        self.library = None

    def write_to(self, mut writer: Some[Writer]):
        """Writes the status name, the entry point, and the engine's own message together.

        Args:
            writer: The sink the message is appended to.
        """
        writer.write("USearch: ")
        if case .some(name) = self.name:
            writer.write(text_at(name))
        else:
            match self.status:
                case == Status.LIBRARY_MISSING:
                    writer.write("library-missing")
                case == Status.SYMBOL_MISSING:
                    writer.write("symbol-missing")
                case == Status.VERSION_MISMATCH:
                    writer.write("version-mismatch")
                case == Status.SHAPE_MISMATCH:
                    writer.write("shape-mismatch")
                case == Status.INVALID_ARGUMENT:
                    writer.write("invalid-argument")
                case == Status.CONTENDED:
                    writer.write("contended")
                case == Status.UNINITIALIZED:
                    writer.write("uninitialized")
                case == Status.OVERFLOW:
                    writer.write("overflow")
                case == Status.DEVICE:
                    writer.write("device")
                case _:
                    writer.write("status ", self.status.code)
        writer.write(" [", self.detail, "]")
        if case .some(message) = self.message:
            var text = text_at(message)
            if not self.name or text != text_at(self.name.value()):
                writer.write(": ", text)


def written_in[T: ImplicitlyCopyable, origin: MutOrigin, //](slot: Pointer[T, origin]) -> T:
    """The value a call wrote into a stack slot, read through an origin the compiler knows others write.

    Args:
        slot: The slot, which the call has finished with.

    Returns:
        A copy of what it holds.
    """
    var written = slot.unsafe_origin_cast[MutAnyOrigin]()
    return written[unsafe_offset=0]


def text_at(text: Optional[CString]) -> String:
    """Decodes a null-terminated C string the engine owns, stopping at its terminator.

    Args:
        text: Where the bytes start; `None` reads as the empty string.

    Returns:
        A copy of the bytes, since the caller may keep it longer than it wants a raw address.
    """
    guard case .some(start) = text else:
        return String("")
    return String(unsafe_from_utf8_ptr=start.unsafe_bitcast[UInt8]())


# endregion Errors

# region Keys


@fieldwise_init
struct Key(Equatable, ImplicitlyCopyable, TrivialRegisterPassable, Writable):
    """The sixteen opaque bytes naming one entry - `usearch_key_t`, in two words.

    Mojo cannot put a `UInt8` array in a register-passable struct, and a 16-lane SIMD would take an
    argument class the C ABI never gives a byte array, so the bytes cross as the two integers they
    occupy. Keys need not be unique: several entries may share one, which is what `values_per_key`
    and the late-interaction verb are for.
    """

    var leading: UInt64
    """Bytes 0 through 7, zero for an integer identity."""
    var trailing: UInt64
    """Bytes 8 through 15, holding an integer identity big-endian."""

    def __init__(out self, *, integer: UInt64):
        """Builds the key an integer identity names, with the leading bytes zeroed.

        Args:
            integer: The identity to park in bytes 8 through 15, most significant byte first.
        """
        self.leading = 0
        self.trailing = byte_swap(integer)

    def as_integer(self) -> Optional[UInt64]:
        """The integer identity in bytes 8 through 15, and nothing when the leading ones are set.

        Returns:
            The trailing word read big-endian, or `None` for a key whose leading bytes hold
            identity of their own and so has no 64-bit one.
        """
        if self.leading != 0:
            return None
        return byte_swap(self.trailing)

    def write_to(self, mut writer: Some[Writer]):
        """Writes the key as the lowercase dashed UUID the C header calls canonical. Binding-only.

        Args:
            writer: The sink the key is appended to.
        """
        var bytes = Pointer(to=self).unsafe_bitcast[UInt8]()
        for position in range(16):
            if case 4 | 6 | 8 | 10 = position:
                writer.write("-")
            var byte = Int(bytes[unsafe_offset=position])
            for nibble in [byte >> 4, byte & 15]:
                writer.write(chr(nibble + 48 if nibble < 10 else nibble + 87))


comptime Distance = Float64
"""A distance or similarity score in the metric of the index that produced it - `usearch_distance_t`."""

# endregion Keys

# region DTypes


@fieldwise_init
struct ScalarKind(Equatable, ImplicitlyCopyable, TrivialRegisterPassable):
    """The dtypes the indexes store and exchange - `usearch_dtype_t`, named by width.

    Ordered by shrinking dynamic range, floats first, then signed and unsigned integers. The `xN`
    suffixes spell how many logical dimensions share one byte. `Library.dtype_name` spells each one
    as the engine does.
    """

    var code: c_int
    """The raw `usearch_dtype_t` value the ABI exchanges."""
    comptime UNKNOWN = Self(0)
    """No dtype named - an unset field, or a custom metric owning its own storage."""
    comptime F64 = Self(1)
    """IEEE-754 binary64."""
    comptime F32 = Self(2)
    """IEEE-754 binary32."""
    comptime BF16 = Self(3)
    """Truncated f32 - f32's range on a 7-bit mantissa."""
    comptime F16 = Self(4)
    """IEEE-754 binary16."""
    comptime E5M2 = Self(5)
    """FP8 with a 5-bit exponent - f16's range on two mantissa bits."""
    comptime E4M3 = Self(6)
    """FP8 with a 4-bit exponent, no infinities."""
    comptime E3M2 = Self(7)
    """FP6 with a 3-bit exponent, byte-aligned with two padding bits."""
    comptime E2M3 = Self(8)
    """FP6 with a 2-bit exponent, byte-aligned with two padding bits."""
    comptime I8 = Self(10)
    """8-bit signed integer."""
    comptime I4X2 = Self(11)
    """Two signed nibbles per byte, even dimensions in the low nibble."""
    comptime I32 = Self(12)
    """32-bit signed integer - the coordinates of geospatial points."""
    comptime U8 = Self(20)
    """8-bit unsigned integer."""
    comptime U4X2 = Self(21)
    """Two unsigned nibbles per byte, even dimensions in the low nibble."""
    comptime U1X8 = Self(22)
    """Eight single-bit dimensions per byte - what Hamming and Jaccard score."""
    comptime NVFP4 = Self(30)
    """Block-scaled 4-bit floats, 16 dimensions sharing a UE4M3 scale, a row a multiple of 16 wide."""

    @staticmethod
    def of[dtype: DType]() -> Self:
        """The kind a Mojo scalar type stores one-to-one; the packed and FP6 kinds have none. Binding-only.

        Parameters:
            dtype: The element type of the caller's storage.

        Returns:
            The matching kind, or `UNKNOWN`, which every verb refuses.
        """
        comptime match dtype:
            case == DType.float64:
                return Self.F64
            case == DType.float32:
                return Self.F32
            case == DType.bfloat16:
                return Self.BF16
            case == DType.float16:
                return Self.F16
            case == DType.float8_e5m2:
                return Self.E5M2
            case == DType.float8_e4m3fn:
                return Self.E4M3
            case == DType.int32:
                return Self.I32
            case == DType.int8:
                return Self.I8
            case == DType.uint8:
                return Self.U8
            case _:
                return Self.UNKNOWN

    def bits_per_scalar(self) -> Int:
        """How many bits one logical dimension occupies, which sub-byte kinds share.

        Returns:
            The width in bits, or zero for `UNKNOWN` and block-scaled `NVFP4`.
        """
        match self:
            case == Self.F64:
                return 64
            case == Self.F32 | == Self.I32:
                return 32
            case == Self.BF16 | == Self.F16:
                return 16
            case == Self.E5M2 | == Self.E4M3 | == Self.E3M2 | == Self.E2M3 | == Self.I8 | == Self.U8:
                return 8
            case == Self.I4X2 | == Self.U4X2:
                return 4
            case == Self.U1X8:
                return 1
            case _:
                return 0

    def bytes_for_columns(self, columns: Int) -> Int:
        """The natural width of one row, rounding a sub-byte packing up to whole bytes.

        Args:
            columns: Logical scalars in the row, as the caller counts them.

        Returns:
            The byte count a contiguous row of that width occupies.
        """
        if self == Self.NVFP4:
            return columns // 16 * 9
        var bits = self.bits_per_scalar()
        return (columns * bits + 7) // 8

    def stores[dtype: DType](self) -> Bool:
        """Whether rows of this kind read as whole `dtype` elements: equal widths, or bytes for packed kinds.
        Binding-only.

        Parameters:
            dtype: The element type the caller reads the rows as.

        Returns:
            True when one element of `dtype` spans exactly one scalar, or one byte of a packed kind.
        """
        var bits = self.bits_per_scalar()
        if bits == 0 and self != Self.NVFP4:
            return False
        if bits < 8:
            return size_of[dtype]() == 1
        return size_of[dtype]() * 8 == bits


# endregion DTypes

# region Byte Runs


@fieldwise_init
struct BytesView[origin: ImmOrigin = ImmUntrackedOrigin](ImplicitlyCopyable, TrivialRegisterPassable):
    """A viewed run of bytes and its length - `usearch_bytes_view_t`, never null-terminated.

    Crosses by value, which the two-word argument class handles on both x86-64 and AArch64.

    Parameters:
        origin: The viewed storage, named so it outlives every call this view crosses.
    """

    var data: Pointer[Int8, Self.origin]
    """The first byte, read only during the call."""
    var length: c_size_t
    """How many bytes the run covers, since nothing terminates it."""

    @staticmethod
    def of[text_origin: ImmOrigin, //](text: StringSpan[text_origin]) -> BytesView[text_origin]:
        """Views a Mojo string's bytes, which the caller keeps alive across the call.

        Parameters:
            text_origin: The string's origin, inferred from the argument.

        Args:
            text: The characters to hand over.

        Returns:
            A view of exactly those bytes, with no terminator manufactured.
        """
        return BytesView.of(text.as_bytes())

    @staticmethod
    def of[bytes_origin: ImmOrigin, //](bytes: Span[UInt8, bytes_origin]) -> BytesView[bytes_origin]:
        """Views a run of raw bytes, such as the monolith `save_buffer` returns.

        Parameters:
            bytes_origin: The run's origin, inferred from the argument.

        Args:
            bytes: The bytes to hand over.

        Returns:
            A view of exactly those bytes.
        """
        if len(bytes) == 0:
            return BytesView[bytes_origin](
                StaticString("").unsafe_ptr().unsafe_bitcast[Int8]().unsafe_origin_cast[bytes_origin](), 0
            )
        return BytesView[bytes_origin](bytes.unsafe_ptr().unsafe_bitcast[Int8](), c_size_t(len(bytes)))

    def arguments(self) -> BytesView[ImmUntrackedOrigin]:
        """The same run with its view erased - the one instantiation the ABI signatures name.

        Returns:
            A view of the same bytes, whose type no longer keeps their storage alive.
        """
        return BytesView[ImmUntrackedOrigin](self.data.unsafe_origin_cast[ImmUntrackedOrigin](), self.length)


# endregion Byte Runs

# region Key Runs


@fieldwise_init
struct KeysView[origin: ImmOrigin = ImmUntrackedOrigin](ImplicitlyCopyable, TrivialRegisterPassable):
    """A viewed, strided run of keys - `usearch_keys_view_t`, one per row of the call's count.

    Holds no count: the verb's own count is the one batch axis. A zero stride repeats the first
    key for every row.

    Parameters:
        origin: The viewed storage, named so it outlives every call this view crosses.
    """

    var data: Pointer[Key, Self.origin]
    """The first key, read only during the call."""
    var stride: c_size_t
    """Bytes between consecutive keys; zero repeats the first."""

    @staticmethod
    def of[keys_origin: ImmOrigin, //](keys: Span[Key, keys_origin]) -> KeysView[keys_origin]:
        """Views a contiguous run of keys as the view the engine reads.

        Parameters:
            keys_origin: The run's origin, inferred from the argument.

        Args:
            keys: The identities the batch is published under.

        Returns:
            A view of exactly those keys.
        """
        return KeysView[keys_origin](keys.unsafe_ptr(), c_size_t(size_of[Key]()))

    def arguments(self) -> KeysView[ImmUntrackedOrigin]:
        """The same run with its view erased - the one instantiation the ABI layouts name.

        Returns:
            A view of the same keys, whose type no longer keeps their storage alive.
        """
        return KeysView[ImmUntrackedOrigin](self.data.unsafe_origin_cast[ImmUntrackedOrigin](), self.stride)


@fieldwise_init
struct KeyBytes(ImplicitlyCopyable, TrivialRegisterPassable):
    """A `usearch_key_t` field inside an argument structure, at the byte array's 4-byte-friendly
    alignment rather than the 8 that `Key`'s two words would force, so the C offsets hold."""

    var first: UInt32
    var second: UInt32
    var third: UInt32
    var fourth: UInt32

    @staticmethod
    def of(key: Key) -> Self:
        """Splits a key into the four words its sixteen bytes occupy.

        Args:
            key: The identity to hold.

        Returns:
            The same bytes, in the same order.
        """
        var words = Pointer(to=key).unsafe_bitcast[UInt32]()
        return Self(
            words[unsafe_offset=0],
            words[unsafe_offset=1],
            words[unsafe_offset=2],
            words[unsafe_offset=3],
        )


# endregion Key Runs

# region Rows


@fieldwise_init
struct RowsView[origin: ImmOrigin = ImmUntrackedOrigin](ImplicitlyCopyable):
    """A viewed run of rows of one width - `usearch_rows_view_t`, the batch currency every verb reads.

    One vector is a one-row view. The row count becomes the verb's `count`, and the column count
    crosses with the rows, so the engine checks it against the geometry the index froze. The row
    and column counts are scalars and `stride` alone is in bytes; a zero stride repeats the first
    row for every one of them, as BLAS reads it.

    Parameters:
        origin: The viewed rows, named so they outlive every call this view crosses.
    """

    var data: Pointer[NoneType, Self.origin]
    """Base pointer of the first row, read only during the call."""
    var rows: c_size_t
    """Rows the view holds, which the verb takes as its `count`."""
    var columns: c_size_t
    """Logical scalars per row, as the caller counts them."""
    var stride: c_size_t
    """Bytes between the starts of consecutive rows; zero repeats the first row."""
    var dtype: ScalarKind
    """The dtype the rows hold, converted on the way in where it differs."""

    @staticmethod
    def of[
        dtype: DType, rows_origin: ImmOrigin, //, kind: ScalarKind = ScalarKind.of[dtype]()
    ](rows: Span[Scalar[dtype], rows_origin], columns: Int) raises Error -> RowsView[rows_origin]:
        """Reads a flat run of scalars as contiguous rows of the given width. Binding-only.

        The row count comes from the bytes the run spans divided by the bytes one row of `kind`
        occupies. A sub-byte kind counts logical dimensions, so eight `U1X8` columns are one `UInt8`.

        Parameters:
            dtype: The scalar type of the run, inferred from the argument.
            rows_origin: The run's origin, inferred with it.
            kind: How the engine reads those scalars, which `dtype` must store whole; the kind
                `dtype` stores by default.

        Args:
            rows: The scalars, laid out row after row with no padding between them.
            columns: Logical scalars per row, which must divide the run into whole rows.

        Returns:
            A view of the whole run, strided at its natural row width.

        Raises:
            `Error` when the run does not divide into whole rows of that width.
        """
        comptime assert kind.stores[dtype](), "the element type must store the kind whole"
        var row_bytes = kind.bytes_for_columns(columns)
        var spanned = len(rows) * size_of[Scalar[dtype]]()
        if (
            columns <= 0
            or row_bytes <= 0
            or (kind == ScalarKind.NVFP4 and columns % 16 != 0)
            or spanned % row_bytes != 0
        ):
            raise Error(Status.SHAPE_MISMATCH, "RowsView.of")
        return RowsView[rows_origin](
            rows.unsafe_ptr().unsafe_bitcast[NoneType](),
            c_size_t(spanned // row_bytes),
            c_size_t(columns),
            c_size_t(row_bytes),
            kind,
        )

    def arguments(self) -> RowsViewArguments:
        """The batch-axis form the verbs take, its row count moved into the call's `count`.

        Returns:
            The same base, stride, width, and dtype.
        """
        return RowsViewArguments(Int(self.data), self.stride, self.columns, self.dtype)


# endregion Rows

# region Matches


def _in_arena[T: Copyable, origin: Origin](address: Address, length: Int) -> Span[T, origin]:
    """`length` values a call wrote into an arena; a failed or empty call left `address` null."""
    if length == 0:
        return Span[T, origin]()
    return Span[T, origin](unsafe_ptr=Pointer[T, origin](unsafe_from_address=address), length=length)


@fieldwise_init
struct Matches[origin: ImmOrigin](Movable, Sized):
    """A ranked run a call wrote into its arena - `usearch_matches_view_t`, read in place.

    Every ranking verb - the search, late interaction, and a stream pull - answers exactly this. Each
    count is the number of matches written for its query, never more than `wanted`.

    Parameters:
        origin: The arena the run lives in, held by this result.
    """

    var view: MatchesViewArguments
    """Where the engine wrote the keys, scores and counts, inside the arena."""
    var queries: Int
    """Queries the call answered."""

    var viewing: ArenaRead
    """The arena the result reads and the generation the call that wrote it brought it to."""

    def __len__(self) -> Int:
        """The queries the call answered.

        Returns:
            One per query of that call.
        """
        return self.queries

    def _found(self, query: Int) -> Int:
        """The matches written for one query; a pull with nothing to report left the counts null."""
        if self.view.counts == NULL_ADDRESS:
            return 0
        var counts = Pointer[c_size_t, ImmUntrackedOrigin](unsafe_from_address=self.view.counts)
        return Int(counts[unsafe_offset=query])

    def query_keys(self, query: Int) raises Error -> Span[Key, Self.origin]:
        """One query's keys, nearest first, trimmed to the matches that query found.

        Args:
            query: The query's offset in the batch, below `len(self)`.

        Returns:
            The keys, viewed from the arena this result reads.
        """
        self.viewing.hold("Matches.query_keys")
        var start = self.view.keys + query * Int(self.view.columns) * size_of[Key]()
        var viewed = _in_arena[Key, Self.origin](start, self._found(query))
        self.viewing.release()
        return viewed

    def query_distances(self, query: Int) raises Error -> Span[Distance, Self.origin]:
        """One query's scores, paired positionally with `query_keys`.

        Args:
            query: The query's offset in the batch, below `len(self)`.

        Returns:
            The scores, viewed from the arena this result reads.
        """
        self.viewing.hold("Matches.query_distances")
        var start = self.view.scores + query * Int(self.view.columns) * size_of[Distance]()
        var viewed = _in_arena[Distance, Self.origin](start, self._found(query))
        self.viewing.release()
        return viewed

    def key(self, query: Int, rank: Int) raises Error -> Key:
        """One match's key.

        Args:
            query: The query's offset in the batch, below `len(self)`.
            rank: The match's place among that query's, nearest first.

        Returns:
            The key, copied out of the arena.
        """
        var keys = self.query_keys(query)
        return keys[rank]

    def distance(self, query: Int, rank: Int) raises Error -> Distance:
        """One match's score, that of `key` at the same `query` and `rank`.

        Args:
            query: The query's offset in the batch, below `len(self)`.
            rank: The match's place among that query's, nearest first.

        Returns:
            The score, copied out of the arena.
        """
        var distances = self.query_distances(query)
        return distances[rank]


@fieldwise_init
struct Monolith[origin: ImmOrigin](Movable):
    """The serialized index `save_buffer` lands in its arena, read in place.

    Parameters:
        origin: The arena the bytes live in, held by this result.
    """

    var data: Address
    """The first byte, inside the arena."""
    var length: Int
    """Bytes the monolith spans."""

    var viewing: ArenaRead
    """The arena the result reads and the generation the call that wrote it brought it to."""

    def bytes(self) raises Error -> Span[UInt8, Self.origin]:
        """The monolith, viewed from the arena this result reads.

        Returns:
            The bytes, valid until the arena's next call.
        """
        self.viewing.hold("Monolith.bytes")
        var viewed = _in_arena[UInt8, Self.origin](self.data, self.length)
        self.viewing.release()
        return viewed


# endregion Matches

# region Progress and Classes


def _progress_trampoline[
    State: AnyType, handler: def(Int, Int, Pointer[State, MutAnyOrigin]) thin -> Continuation
](completed: c_size_t, total: c_size_t, state: Address) abi("C") -> c_int:
    """The C handler one Mojo handler compiles into, its state typed again."""
    return handler(Int(completed), Int(total), Pointer[State, MutAnyOrigin](unsafe_from_address=state)).code


@fieldwise_init
struct ProgressArguments[origin: MutOrigin = MutUntrackedOrigin](Defaultable, ImplicitlyCopyable):
    """`usearch_progress_t`: how a long call reports its advance - a handler, its state, and how
    many reports it hears.

    Parameters:
        origin: The handler's state, which this keeps alive; untracked for a handler compiled in C.
    """

    var callback: Address
    """The optional handler; `NULL_ADDRESS` skips every report."""
    var state: Address
    """Forwarded into every `callback` call."""
    var steps: c_size_t
    """Reports a call makes at most, the last at completion; zero derives to ten."""

    def __init__(out self):
        """No handler, so the call runs as one slice and reports nothing."""
        self.callback = NULL_ADDRESS
        self.state = NULL_ADDRESS
        self.steps = c_size_t(0)

    @staticmethod
    def of[
        State: AnyType,
        state_origin: MutOrigin,
        //,
        handler: def(Int, Int, Pointer[State, MutAnyOrigin]) thin -> Continuation,
    ](state: Pointer[State, state_origin], steps: Int = 0) -> ProgressArguments[state_origin]:
        """Installs a Mojo handler, never called concurrently, that may stop the call. Binding-only.

        Parameters:
            State: The handler's state, inferred from the argument.
            state_origin: The state's origin, inferred with it.
            handler: Called with the units completed, the units in total, and the state.

        Args:
            state: What the handler reads and writes, kept alive until the call is final.
            steps: Reports the call makes at most, the last at completion; zero derives to ten.

        Returns:
            The progress slot every config with a `progress` knob takes.
        """
        var callback: ProgressCallback = _progress_trampoline[State, handler]
        var address = Pointer(to=callback).unsafe_bitcast[Address]()
        return {address[], Int(state), c_size_t(steps)}

    def arguments(self) -> ProgressArguments[MutUntrackedOrigin]:
        """The same slot with its origin erased, for the argument structure a call passes. Binding-only.

        Returns:
            A copy, valid while this one is.
        """
        return {self.callback, self.state, self.steps}


@fieldwise_init
struct Continuation(Equatable, ImplicitlyCopyable, TrivialRegisterPassable):
    """Whether the call a progress handler watches continues or unwinds - `usearch_continuation_t`."""

    var code: c_int
    """The raw `usearch_continuation_t` value the ABI exchanges."""
    comptime CONTINUE = Self(0)
    """Carry on to the next unit of work."""
    comptime CANCEL = Self(1)
    """Stop with `CANCELLED`; whether finished units stand is each verb's own contract."""


@fieldwise_init
struct PredicateCost(Equatable, ImplicitlyCopyable, TrivialRegisterPassable):
    """How costly one predicate call is, which decides how many keys each call holds."""

    var code: c_int
    """The raw value the ABI exchanges."""
    comptime CHEAP = Self(0)
    """Asked as candidates arrive, at most four keys a call, with nothing buffered."""
    comptime EXPENSIVE = Self(1)
    """Asked once per traversal round or scan run about every candidate it gathered."""


def _each_trampoline[
    State: AnyType, judge: def(Key, Pointer[State, ImmAnyOrigin]) thin -> Bool
](
    keys: Pointer[Key, ImmUntrackedOrigin],
    admissions: Pointer[Admission, MutUntrackedOrigin],
    count: c_size_t,
    state: Address,
) abi("C"):
    """The C handler one per-key Mojo predicate compiles into, asking it about every key in turn."""
    var typed = Pointer[State, ImmAnyOrigin](unsafe_from_address=state)
    var written = admissions.unsafe_origin_cast[MutAnyOrigin]()
    for position in range(Int(count)):
        var admitted = judge(keys[unsafe_offset=position], typed)
        written[unsafe_offset=position] = Admission.ADMIT if admitted else Admission.REJECT


def _batch_trampoline[
    State: AnyType,
    judge: def(
        Span[Key, ImmUntrackedOrigin], Span[Admission, MutUntrackedOrigin], Pointer[State, ImmAnyOrigin]
    ) thin -> None,
](
    keys: Pointer[Key, ImmUntrackedOrigin],
    admissions: Pointer[Admission, MutUntrackedOrigin],
    count: c_size_t,
    state: Address,
) abi("C"):
    """The C handler one batch Mojo predicate compiles into, its keys and admissions spanned again."""
    judge(
        Span[Key, ImmUntrackedOrigin](unsafe_ptr=keys, length=Int(count)),
        Span[Admission, MutUntrackedOrigin](unsafe_ptr=admissions, length=Int(count)),
        Pointer[State, ImmAnyOrigin](unsafe_from_address=state),
    )


@fieldwise_init
struct PredicateArguments[origin: ImmOrigin = ImmUntrackedOrigin](ImplicitlyCopyable):
    """`usearch_predicate_t`: which candidate keys a filtered search may report - a handler and the
    state it is called with.

    Parameters:
        origin: The handler's state, which this keeps alive; untracked for a handler compiled in C.
    """

    var callback: Address
    """The handler, compiled in Mojo by `each` or `batch`, or in C; `NULL_ADDRESS` admits every key."""
    var state: Address
    """Forwarded into every `callback` call."""
    var cost: PredicateCost
    """How many keys each `callback` call holds."""

    def __init__(out self):
        """No handler, which admits every key."""
        self.callback = NULL_ADDRESS
        self.state = NULL_ADDRESS
        self.cost = PredicateCost.CHEAP

    @staticmethod
    def each[
        State: AnyType, state_origin: Origin, //, judge: def(Key, Pointer[State, ImmAnyOrigin]) thin -> Bool
    ](state: Pointer[State, state_origin]) -> PredicateArguments[ImmOrigin(state_origin)]:
        """Installs a cheap Mojo handler answering one key at a time, asked as candidates are scored and
        called concurrently from the executor's threads. Binding-only.

        Parameters:
            State: The handler's state, inferred from the argument.
            state_origin: The state's origin, inferred with it.
            judge: Whether one candidate key may be reported, reading the state.

        Args:
            state: What the handler reads, kept alive until the call is final.

        Returns:
            The predicate a filtered search takes.
        """
        var callback: PredicateCallback = _each_trampoline[State, judge]
        var address = Pointer(to=callback).unsafe_bitcast[Address]()
        return {address[], Int(state), PredicateCost.CHEAP}

    @staticmethod
    def batch[
        State: AnyType,
        state_origin: Origin,
        //,
        judge: def(
            Span[Key, ImmUntrackedOrigin], Span[Admission, MutUntrackedOrigin], Pointer[State, ImmAnyOrigin]
        ) thin -> None,
    ](state: Pointer[State, state_origin], cost: PredicateCost = PredicateCost.EXPENSIVE) -> PredicateArguments[
        ImmOrigin(state_origin)
    ]:
        """Installs a Mojo handler answering a batch at a time, asked once per round unless told it is
        cheap, and called concurrently from the executor's threads. Binding-only.

        Parameters:
            State: The handler's state, inferred from the argument.
            state_origin: The state's origin, inferred with it.
            judge: Writes one admission per candidate key, reading the state.

        Args:
            state: What the handler reads, kept alive until the call is final.
            cost: How many keys each call holds.

        Returns:
            The predicate a filtered search takes.
        """
        var callback: PredicateCallback = _batch_trampoline[State, judge]
        var address = Pointer(to=callback).unsafe_bitcast[Address]()
        return {address[], Int(state), cost}

    def arguments(self) -> PredicateArguments[ImmUntrackedOrigin]:
        """The same predicate with its origin erased, for the argument structure a call passes. Binding-only.

        Returns:
            A copy, valid while this one is.
        """
        return {self.callback, self.state, self.cost}


@fieldwise_init
struct Admission(Equatable, ImplicitlyCopyable, TrivialRegisterPassable):
    """Whether a filtered search reports one candidate key or passes over it - `usearch_admission_t`."""

    var code: c_int
    """The raw `usearch_admission_t` value the ABI exchanges."""
    comptime REJECT = Self(0)
    """Skip the key; the walk still routes through it."""
    comptime ADMIT = Self(1)
    """Report the key among the matches."""


@fieldwise_init
struct CPUClass(Equatable, ImplicitlyCopyable, TrivialRegisterPassable):
    """The CPU family dispatch picks, or a placement caps - `usearch_cpu_class_t`."""

    var code: c_int
    """The raw `usearch_cpu_class_t` value the ABI exchanges."""
    comptime UNKNOWN = Self(0)
    """Derives the CPU's own class."""
    comptime SERIAL = Self(1)
    """The portable floor: no SIMD assumptions."""
    comptime MONOVERSIONED = Self(2)
    """The one class of a monoversioned build."""
    comptime INTEL_HASWELL = Self(3)
    """Haswell-class x86: AVX2 and FMA."""
    comptime INTEL_SIERRA = Self(4)
    """Sierra Forest-class x86: AVX-VNNI without AVX-512."""
    comptime INTEL_SKYLAKE = Self(5)
    """Skylake-class x86: the AVX-512 foundation tier."""
    comptime INTEL_ICELAKE = Self(6)
    """Icelake-class x86: AVX-512 VNNI and VPOPCNT."""
    comptime AMD_GENOA = Self(7)
    """Genoa-class x86: native bf16 dot products over AVX-512."""
    comptime INTEL_SAPPHIRE = Self(8)
    """Sapphire Rapids-class x86: AVX-512 FP16 and the AMX-BF16 and AMX-INT8 tiles."""
    comptime INTEL_GRANITE = Self(9)
    """Granite Rapids-class x86: the Sapphire Rapids bundle plus the AMX-FP16 tiles."""
    comptime INTEL_DIAMOND = Self(10)
    """Diamond Rapids-class x86: the Granite Rapids bundle plus AVX10.2's FP8 conversions."""
    comptime AWS_G2 = Self(12)
    """Graviton2-class Arm, the bare NEON floor."""
    comptime APPLE_M2 = Self(13)
    """Armv8.6+ NEON: dot products, bf16 and f16 fused multiplies."""
    comptime APPLE_M4 = Self(14)
    """Apple M4-class Arm: the Armv8.6 NEON bundle plus the SME outer-product tiles."""
    comptime AWS_G5 = Self(15)
    """Graviton5-class Arm, Neoverse V3."""
    comptime NVIDIA_VERA = Self(16)
    """Vera-class Arm with FP8 dot products."""
    comptime ALIBABA_C930 = Self(17)
    """Alibaba C930-class RISC-V with RVA23 vectors."""
    comptime IBM_POWER10 = Self(18)
    """IBM POWER10-class Power: VSX vectors and MMA accumulators."""
    comptime WASM32_V128 = Self(19)
    """WebAssembly every engine loads: 32-bit, single-threaded, simd128."""
    comptime WASM64_EXTENDED = Self(20)
    """WebAssembly with relaxed SIMD, shared memory, and 64-bit addressing."""
    comptime LOONGSON_3A6000 = Self(21)
    """Loongson 3A6000-class LoongArch: LSX and LASX vectors."""


@fieldwise_init
struct GPUClass(Equatable, ImplicitlyCopyable, TrivialRegisterPassable):
    """The GPU family dispatch picks, or a placement caps - `usearch_gpu_class_t`."""

    var code: c_int
    """The raw `usearch_gpu_class_t` value the ABI exchanges."""
    comptime UNKNOWN = Self(0)
    """Derives the devices' own class."""
    comptime NVIDIA_AMPERE = Self(1)
    """Ampere-class NVIDIA, and newer GPUs whose driver compiles its PTX."""
    comptime NVIDIA_ADA = Self(2)
    """Ada-class NVIDIA: the fp8 conversions."""
    comptime NVIDIA_HOPPER = Self(3)
    """Hopper-class NVIDIA."""
    comptime NVIDIA_BLACKWELL = Self(4)
    """Blackwell-class NVIDIA datacenter parts."""
    comptime NVIDIA_BLACKWELLRTX = Self(5)
    """Consumer Blackwell NVIDIA."""
    comptime NVIDIA_RUBIN = Self(6)
    """Rubin-class NVIDIA."""
    comptime AMD_CDNA3 = Self(7)
    """CDNA3 AMD: gfx942, FNUZ fp8."""
    comptime AMD_CDNA4 = Self(8)
    """CDNA4 AMD: gfx950, OCP fp8."""
    comptime AMD_CDNA5 = Self(9)
    """CDNA5 AMD: gfx1250."""
    comptime APPLE_METAL7 = Self(10)
    """Apple7-family GPUs and every Apple GPU without a class of its own."""
    comptime APPLE_METAL9 = Self(11)
    """Apple9-family GPUs."""
    comptime APPLE_METAL10 = Self(12)
    """Apple10-family GPUs."""


@fieldwise_init
struct NVMEClass(Equatable, ImplicitlyCopyable, TrivialRegisterPassable):
    """The NVMe I/O engine family an executor drives - `usearch_nvme_class_t`."""

    var code: c_int
    """The raw `usearch_nvme_class_t` value the ABI exchanges."""
    comptime UNKNOWN = Self(0)
    """Derives the newest engine the host and the media admit."""
    comptime POSIX = Self(1)
    """Blocking reads on the calling thread."""
    comptime LINUX_AIO = Self(2)
    """Linux AIO with direct I/O."""
    comptime LINUX_URING = Self(3)
    """Reads through io_uring on files and block devices."""
    comptime LINUX_URING_PASSTHROUGH = Self(4)
    """NVMe passthrough over io_uring on namespace character devices, such as `/dev/ng0n1`."""
    comptime LINUX_SPDK = Self(5)
    """The SPDK user-space driver, over namespaces named by transport identifiers."""
    comptime WINDOWS_IORING = Self(6)
    """I/O Rings, on Windows 11 22H2 and newer."""


@fieldwise_init
struct GPUVendor(Equatable, ImplicitlyCopyable, TrivialRegisterPassable):
    """The vendor whose runtime drives a GPU - `usearch_gpu_vendor_t`."""

    var code: c_int
    """The raw `usearch_gpu_vendor_t` value the ABI exchanges."""
    comptime UNKNOWN = Self(0)
    """No vendor."""
    comptime NVIDIA = Self(1)
    """NVIDIA, through the CUDA driver."""
    comptime AMD = Self(2)
    """AMD, through the HIP runtime."""
    comptime APPLE = Self(3)
    """Apple, through Metal."""


struct GPUDevice(Copyable, Defaultable, Movable):
    """One GPU this process can drive, `usearch_gpu_device_t`, which every VRAM placement names by its
    position in `Library.gpu_devices`."""

    var vendor: GPUVendor
    """The vendor whose runtime drives the device."""
    var vendor_ordinal: UInt32
    """The device's ordinal in its vendor's runtime."""
    var gpu_class: GPUClass
    """The class whose kernels run on it; `UNKNOWN` for one this build has no kernels for."""
    var compute_units: UInt32
    """Streaming multiprocessors, compute units or GPU cores."""
    var memory_bytes: UInt64
    """Device memory in bytes, or the working set Metal recommends for unified memory."""
    var _name: StaticTuple[UInt8, 64]
    """The vendor's own name for the device, NUL-terminated and truncated to fit."""

    def __init__(out self):
        """An empty entry for the listing to fill."""
        self.vendor = GPUVendor.UNKNOWN
        self.vendor_ordinal = 0
        self.gpu_class = GPUClass.UNKNOWN
        self.compute_units = 0
        self.memory_bytes = 0
        self._name = StaticTuple[UInt8, 64](fill=0)

    def name(self) -> String:
        """The vendor's own name for the device."""
        return text_at(Pointer(to=self._name).unsafe_bitcast[Int8]().unsafe_origin_cast[ImmUntrackedOrigin]())


@fieldwise_init
struct Traversal(Equatable, ImplicitlyCopyable, TrivialRegisterPassable):
    """How a search reaches the indexed entries it scores - `usearch_traversal_t`."""

    var code: c_int
    """The raw `usearch_traversal_t` value the ABI exchanges."""
    comptime WALK = Self(1)
    """Walk the graph, scoring the entries the expansion reaches - approximate, the default."""
    comptime SCAN = Self(2)
    """Score every entry published when the query's scan starts - exact, on RAM and NVMe handles."""


@fieldwise_init
struct LoadPath(Equatable, ImplicitlyCopyable, TrivialRegisterPassable):
    """How a load from a path read the parts onto the devices - `usearch_load_path_t`."""

    var code: c_int
    """The raw `usearch_load_path_t` value the ABI exchanges."""
    comptime NONE = Self(0)
    """Never loaded from a path, or an index on RAM or NVMe."""
    comptime HOST_COPY = Self(1)
    """Through host memory, since some part's file took no cuFile registration."""
    comptime CUFILE = Self(2)
    """Every part straight onto the device through cuFile."""


# endregion Progress and Classes

# region Executors


@fieldwise_init
struct Mood(Equatable, ImplicitlyCopyable, TrivialRegisterPassable):
    """What an executor does with its threads or streams once it goes idle - `usearch_mood_t`."""

    var code: c_int
    """The raw `usearch_mood_t` value the ABI exchanges."""
    comptime PARKED = Self(0)
    """Idle threads sleep; the next call pays a wake-up. The default."""
    comptime SPINNING = Self(1)
    """Idle threads stay hot, trading power for the next call's latency."""


@fieldwise_init
struct RAMOptions[origin: ImmOrigin = ImmUntrackedOrigin](ImplicitlyCopyable):
    """The host memory domains a RAM-resident index places its shards in - `usearch_ram_options_t`.

    One shard per named NUMA node, so a dual-socket box names two and gets two graphs whose
    traversals stay local to the cores that walk them. The engine's payload blocks always claim
    huge pages, falling back to base pages where none are provisioned.

    Parameters:
        origin: The viewed node-id array, named so it outlives the constructor that reads it.
    """

    var memory_domains: Optional[Pointer[Int32, Self.origin]]
    """The node ids to place shards on; `None` derives every node the process may use."""
    var memory_domains_count: c_size_t
    """How many ids the array holds; zero derives."""

    def __init__(out self):
        """Derives every memory domain the process may allocate on."""
        self.memory_domains = None
        self.memory_domains_count = c_size_t(0)

    @staticmethod
    def on[domains_origin: ImmOrigin, //](memory_domains: Span[Int32, domains_origin]) -> RAMOptions[domains_origin]:
        """Names the NUMA nodes explicitly, viewing the caller's array for the call.

        Parameters:
            domains_origin: The run's origin, inferred from the argument.

        Args:
            memory_domains: The node ids to place one shard on apiece.

        Returns:
            Options naming exactly those nodes, one shard apiece.
        """
        if len(memory_domains) == 0:
            return RAMOptions[domains_origin]()
        return RAMOptions[domains_origin](memory_domains.unsafe_ptr(), c_size_t(len(memory_domains)))

    def arguments(self) -> RAMOptions[ImmUntrackedOrigin]:
        """The same options with the view erased - the one instantiation the ABI signature names.

        Returns:
            Options naming the same array, whose type no longer keeps it alive.
        """
        var memory_domains: Optional[Pointer[Int32, ImmUntrackedOrigin]] = None
        if case .some(domains) = self.memory_domains:
            memory_domains = domains.unsafe_origin_cast[ImmUntrackedOrigin]()
        return RAMOptions[ImmUntrackedOrigin](memory_domains, self.memory_domains_count)


@fieldwise_init
struct VRAMOptions[origin: ImmOrigin = ImmUntrackedOrigin](ImplicitlyCopyable):
    """The devices a VRAM-resident index places its shards in - `usearch_vram_options_t`.

    Sharded and never replicated, so eight devices host eight slices of one graph rather than eight
    copies of it. Planes are device-resident: an index outgrowing the named devices fails rather
    than paging to the host, and the answer is to name more devices.

    Parameters:
        origin: The viewed array of positions, named so it outlives the constructor that reads it.
    """

    var devices: Optional[Pointer[Int32, Self.origin]]
    """The positions in `Library.gpu_devices` to place shards on.

    `None` puts an executor on every listed device of the first vendor with a known class, and an
    index refuses it.
    """
    var devices_count: c_size_t
    """How many devices the array holds."""

    def __init__(out self):
        """Names no device, which an executor alone takes, driving every listed device of the first
        vendor with a known class."""
        self.devices = None
        self.devices_count = c_size_t(0)

    @staticmethod
    def on[devices_origin: ImmOrigin, //](devices: Span[Int32, devices_origin]) -> VRAMOptions[devices_origin]:
        """Names the devices by their positions in `Library.gpu_devices`, viewing the caller's array for the call.

        Parameters:
            devices_origin: The run's origin, inferred from the argument.

        Args:
            devices: The GPU positions to place one shard on apiece.

        Returns:
            Options naming exactly those devices, one shard apiece.
        """
        if len(devices) == 0:
            return VRAMOptions[devices_origin]()
        return VRAMOptions[devices_origin](devices.unsafe_ptr(), c_size_t(len(devices)))

    def arguments(self) -> VRAMOptions[ImmUntrackedOrigin]:
        """The same options with the view erased - the one instantiation the ABI signature names.

        Returns:
            Options naming the same array, whose type no longer keeps it alive.
        """
        var devices: Optional[Pointer[Int32, ImmUntrackedOrigin]] = None
        if case .some(ordinals) = self.devices:
            devices = ordinals.unsafe_origin_cast[ImmUntrackedOrigin]()
        return VRAMOptions[ImmUntrackedOrigin](devices, self.devices_count)


@fieldwise_init
struct NVMEOptions[origin: ImmOrigin = ImmUntrackedOrigin](ImplicitlyCopyable):
    """The devices an NVMe-resident index places its shards on - `usearch_nvme_options_t`.

    A path is whatever identifies a device to the engine that can reach it, so the string is the
    extension point rather than a field per transport: a filesystem path names a kernel device, a
    transport identifier names a namespace the kernel no longer owns, and a FUSE mount is a path
    too. Naming nothing opens every shard where its manifest already points and moves no bytes.

    Parameters:
        origin: The viewed path array, named so it outlives the constructor that reads it.
    """

    var paths: Optional[Pointer[BytesView[ImmUntrackedOrigin], Self.origin]]
    """The device or directory names; `None` leaves every shard where its manifest points."""
    var paths_count: c_size_t
    """How many paths the array holds; zero derives."""

    def __init__(out self):
        """Leaves every shard where its own manifest points."""
        self.paths = None
        self.paths_count = c_size_t(0)

    @staticmethod
    def on[
        paths_origin: ImmOrigin, //
    ](paths: Span[BytesView[ImmUntrackedOrigin], paths_origin]) -> NVMEOptions[paths_origin]:
        """Names the devices or directories explicitly, viewing the caller's array for the call.

        Parameters:
            paths_origin: The run's origin, inferred from the argument.

        Args:
            paths: The device or directory names, one shard apiece.

        Returns:
            Options naming exactly those paths, one shard apiece.
        """
        if len(paths) == 0:
            return NVMEOptions[paths_origin]()
        return NVMEOptions[paths_origin](paths.unsafe_ptr(), c_size_t(len(paths)))

    def arguments(self) -> NVMEOptions[ImmUntrackedOrigin]:
        """The same options with the view erased - the one instantiation the ABI signature names.

        Returns:
            Options naming the same array, whose type no longer keeps it alive.
        """
        var paths: Optional[Pointer[BytesView[ImmUntrackedOrigin], ImmUntrackedOrigin]] = None
        if case .some(names) = self.paths:
            paths = names.unsafe_origin_cast[ImmUntrackedOrigin]()
        return NVMEOptions[ImmUntrackedOrigin](paths, self.paths_count)


struct _Spawned:
    """An executor's handle and the engine that frees it, kept together so neither outlives the other."""

    var library: Library
    """The loaded engine, held so its symbol table outlives every call made through the handle."""
    var address: Address
    """The opaque `usearch_executor_t` every verb hands back to the engine; `NULL_ADDRESS` runs inline."""

    def __init__(out self, library: Library, address: Address):
        """Adopts a spawned handle, or `NULL_ADDRESS`."""
        self.library = library
        self.address = address

    def __deinit__(deinit self):
        """Drains every thread or stream, releases the scratch, and frees the executor.
        Calls `usearch_executor_free`.

        The loader reference is surrendered only after the call: reading the entry point is the
        last use of `library`, so without the trailing move Mojo drops the last reference - and
        `dlclose`s the engine - between the load and the branch to it.
        """
        self.library.symbols().executor_free(self.address)
        _ = self.library^


struct _Opened:
    """An index's handle and the engine that frees it, shared by every cursor, stream and plan made from it."""

    var library: Library
    """The loaded engine, held so its symbol table outlives every call made through the handle."""
    var address: Address
    """The opaque index, of any modality."""
    var release: Release
    """The free of the index's modality."""

    def __init__(out self, library: Library, address: Address, release: Release):
        """Adopts a handle the engine just created."""
        self.library = library
        self.address = address
        self.release = release

    def __deinit__(deinit self):
        """Frees the index, then lets go of the engine, which `dlclose` would otherwise unload before the call."""
        self.release(self.address)
        _ = self.library^


def _holds_negative_count[Arguments: AnyType, //](arguments: Arguments) -> Bool:
    """Whether a `size_t` of the structure, or of one nested in it, was a negative `Int` before its conversion."""
    comptime fields = reflect[Arguments].field_types()
    comptime for position in range(reflect[Arguments].field_count()):
        comptime Field = fields[position]
        ref field = reflect[Arguments].field_ref[position](arguments)
        comptime if Field == c_size_t:
            if Int(rebind[c_size_t](field)) < 0:
                return True
        elif not conforms_to(Field, TrivialRegisterPassable):  # Handles, enums and views hold no caller's count
            if _holds_negative_count(field):
                return True
    return False


def _cross[Arguments: ImplicitlyCopyable & Deinitable, //](arguments: Arguments, verb: Verb[Arguments]):
    """Materializes one argument structure in a stack slot and hands its address to `verb`, or finishes the call
    as `INVALID_ARGUMENT` for a negative count, which C would read as a huge one."""
    if _holds_negative_count(arguments):
        ref outcome = reflect[Arguments].field_ref[reflect[Arguments].field_index["outcome"]()](arguments)
        var reason = StaticString("Counts and limits must not be negative\0").unsafe_ptr().unsafe_bitcast[Int8]()
        rebind[Pointer[Outcome, MutUntrackedOrigin]](outcome)[] = Outcome(
            c_int(Status.INVALID_ARGUMENT.code), reason.unsafe_origin_cast[ImmUntrackedOrigin]()
        )
        return
    var slot = stack_allocation[1, Arguments]()
    slot[unsafe_offset=0] = arguments
    verb(slot.unsafe_origin_cast[MutAnyOrigin]())


struct Executor:
    """The threads or streams a verb runs on, freed once it, every arena and every plan made with it are gone.

    `Executor(library)` owns nothing: every verb handed it runs on the calling thread -
    single-threaded on RAM, on the handle's device and default stream on VRAM. The spawning
    constructors fix a kind that must match the residency of every handle they drive. One call holds
    an executor at a time, and a second finding it held finishes `Status.CONTENDED`, as nothing
    queues, so threads that genuinely overlap take one apiece. A deferred call on a RAM or NVMe
    executor is handed to its pool, whose first worker runs the sequential steps and forks and joins
    each parallel step, so polling alone finishes it; a call without an executor, or any call in a
    build without OS threads, runs inline, and a VRAM verb returns final unless its documentation
    says its stream finishes it.
    """

    var shared: ArcPointer[_Spawned]
    """The handle and its engine, refcounted so the last holder frees the executor."""

    def __init__(out self, library: Library):
        """The caller-thread executor, which every verb accepts whatever the handle's residency.

        Args:
            library: The loaded engine, kept so the shared object stays mapped.
        """
        self = Self(library=library, address=NULL_ADDRESS)

    def __init__(out self, *, library: Library, address: Address):
        """Adopts a handle that is already spawned, which is how the factories hand one back.

        Args:
            library: The loaded engine the handle was created through, and is freed through.
            address: A `usearch_executor_t` whose lifetime this executor takes over.
        """
        self.shared = ArcPointer(_Spawned(library, address))

    def residency(self) -> Residency:
        """Where its calls compute: `VRAM` where it drives GPUs, else `RAM`. Calls `usearch_executor_residency`."""
        return Residency(self.shared[].library.symbols().executor_residency(self.shared[].address))

    @staticmethod
    def for_ram[
        ram_origin: ImmOrigin, //
    ](
        library: Library,
        ram: RAMOptions[ram_origin] = RAMOptions(),
        cpu_class_ceiling: CPUClass = CPUClass.UNKNOWN,
        threads: Int = 0,
        scratch_limit: Int = 0,
    ) raises Error -> Self:
        """Spawns host workers for RAM-resident indexes. Calls `usearch_executor_for_ram`.

        Passing the very options the indexes were built with is what makes compute and memory
        domains agree, leaving no second place to name hardware.

        Parameters:
            ram_origin: The options' viewed node-id array, inferred from the argument.

        Args:
            library: The loaded engine, kept so the shared object stays mapped.
            ram: The same options the indexes were initialized with; copied, not viewed.
            cpu_class_ceiling: The newest class the threads wait with, never limiting an index; `UNKNOWN` sets no ceiling.
            threads: Worker threads; zero takes 7/8 of the cores those domains hold.
            scratch_limit: The ceiling on each thread's scratch bytes; zero takes 1 GiB.

        Returns:
            An executor that may drive RAM-resident handles and no others.

        Raises:
            `Error` if the domains cannot be resolved or the OS refuses the threads.
        """
        var created = stack_allocation[1, Address]()
        created[unsafe_offset=0] = NULL_ADDRESS
        var outcome = stack_allocation[1, Outcome]()
        outcome[unsafe_offset=0] = Outcome()
        _cross(
            ExecutorForRAMArguments(
                created.unsafe_origin_cast[MutUntrackedOrigin](),
                outcome.unsafe_origin_cast[MutUntrackedOrigin](),
                ram.arguments(),
                cpu_class_ceiling,
                c_size_t(threads),
                c_size_t(scratch_limit),
            ),
            library.symbols().executor_for_ram,
        )
        library._check(written_in(outcome), "usearch_executor_for_ram")
        return Self(
            library=library,
            address=written_in(created),
        )

    @staticmethod
    def for_nvme[
        nvme_origin: ImmOrigin, ram_origin: ImmOrigin, //
    ](
        library: Library,
        nvme: NVMEOptions[nvme_origin] = NVMEOptions(),
        ram: RAMOptions[ram_origin] = RAMOptions(),
        cpu_class_ceiling: CPUClass = CPUClass.UNKNOWN,
        threads: Int = 0,
        nvme_class: NVMEClass = NVMEClass.UNKNOWN,
        scratch_limit: Int = 0,
    ) raises Error -> Self:
        """Spawns host workers for NVMe-resident indexes, one submission ring apiece.
        Calls `usearch_executor_for_nvme`.

        One ring per thread is what keeps submission lock-free: a thread owns its queue outright,
        so an external-memory walk never coordinates with a sibling to issue a read.

        Parameters:
            nvme_origin: The options' viewed path array, inferred from the argument.
            ram_origin: The options' viewed node-id array, inferred from the argument.

        Args:
            library: The loaded engine, kept so the shared object stays mapped.
            nvme: The same options the indexes were initialized with; copied, not viewed.
            ram: The memory domains the threads, their scratch and the key tables of views opened on
                the executor sit on.
            cpu_class_ceiling: The newest class the threads wait with, never limiting an index; `UNKNOWN` sets no ceiling.
            threads: Worker threads; zero derives from the devices' queue capabilities.
            nvme_class: The I/O engine every ring submits through, opened exactly or refused;
                `UNKNOWN` tries io_uring, then AIO, then blocking reads.
            scratch_limit: The ceiling on each thread's scratch bytes; zero takes 1 GiB.

        Returns:
            An executor that may drive NVMe-resident and RAM-resident handles.

        Raises:
            `Error` if a path cannot be opened or the OS refuses the threads.
        """
        var created = stack_allocation[1, Address]()
        created[unsafe_offset=0] = NULL_ADDRESS
        var outcome = stack_allocation[1, Outcome]()
        outcome[unsafe_offset=0] = Outcome()
        _cross(
            ExecutorForNVMEArguments(
                created.unsafe_origin_cast[MutUntrackedOrigin](),
                outcome.unsafe_origin_cast[MutUntrackedOrigin](),
                nvme.arguments(),
                ram.arguments(),
                cpu_class_ceiling,
                c_size_t(threads),
                nvme_class,
                c_size_t(scratch_limit),
            ),
            library.symbols().executor_for_nvme,
        )
        library._check(written_in(outcome), "usearch_executor_for_nvme")
        return Self(
            library=library,
            address=written_in(created),
        )

    @staticmethod
    def for_vram[
        vram_origin: ImmOrigin, streams_origin: ImmOrigin, //
    ](
        library: Library,
        vram: VRAMOptions[vram_origin] = VRAMOptions(),
        gpu_class_ceiling: GPUClass = GPUClass.UNKNOWN,
        streams: Span[Address, streams_origin] = Span[Address, ImmUntrackedOrigin](),
        scratch_limit: Int = 0,
    ) raises Error -> Self:
        """Orders work on one stream on every named device, all driven by the calling thread.
        Calls `usearch_executor_for_vram`.

        One stream per device is the whole design: a single host thread keeps every device fed, and
        adding host threads would buy nothing, which is why this constructor takes no thread count.

        Parameters:
            vram_origin: The options' viewed device array, inferred from the argument.
            streams_origin: The viewed streams, inferred from the argument.

        Args:
            library: The loaded engine, kept so the shared object stays mapped.
            vram: The same options the indexes were initialized with; copied, not viewed.
            gpu_class_ceiling: Limits which devices it accepts, all of which must load one class at or under
                it, while an index names its own; `UNKNOWN` means no ceiling.
            streams: The caller's streams to adopt, one per device in `vram` order, an
                `id<MTLCommandQueue>` on Apple. The stream stays yours: the executor waits for it
                when it closes, and you destroy it after. None opens one non-blocking stream per device.
            scratch_limit: Ceiling on scratch bytes per device; zero lets scratch grow as geometry asks.

        Returns:
            An executor that may drive VRAM-resident handles and no others.

        Raises:
            `Error` if a device cannot be selected or its memory cannot be claimed, or with
            `SHAPE_MISMATCH` for any count of streams but none or one per device.
        """
        if len(streams) != 0 and len(streams) != Int(vram.devices_count):
            raise Error(Status.SHAPE_MISMATCH, "pass no streams or one per device")
        var created = stack_allocation[1, Address]()
        created[unsafe_offset=0] = NULL_ADDRESS
        var outcome = stack_allocation[1, Outcome]()
        outcome[unsafe_offset=0] = Outcome()
        _cross(
            ExecutorForVRAMArguments(
                created.unsafe_origin_cast[MutUntrackedOrigin](),
                outcome.unsafe_origin_cast[MutUntrackedOrigin](),
                vram.arguments(),
                gpu_class_ceiling,
                Int(streams.unsafe_ptr()) if len(streams) != 0 else NULL_ADDRESS,
                c_size_t(scratch_limit),
            ),
            library.symbols().executor_for_vram,
        )
        library._check(written_in(outcome), "usearch_executor_for_vram")
        return Self(
            library=library,
            address=written_in(created),
        )

    def drain(self, mood: Mood = Mood.PARKED) raises Error:
        """Waits until no call holds the executor, then adopts `mood` until the next call.
        Calls `usearch_executor_drain`.

        It only waits, never runs a call itself.

        Args:
            mood: What the threads or streams do once idle; the last drain wins.

        Raises:
            `Error` for a failure of the executor itself, such as a lost device - never one of a
            drained call, which reports through its own outcome.
        """
        var outcome = stack_allocation[1, Outcome]()
        outcome[unsafe_offset=0] = Outcome()
        _cross(
            ExecutorDrainArguments(self.shared[].address, outcome.unsafe_origin_cast[MutUntrackedOrigin](), mood),
            self.shared[].library.symbols().executor_drain,
        )
        self.shared[].library._check(written_in(outcome), "usearch_executor_drain")


# endregion Executors

# region Arenas


@fieldwise_init
struct Residency(Equatable, ImplicitlyCopyable, TrivialRegisterPassable):
    """Where an index's payload lives and which engine traverses it - `usearch_residency_t`.

    Each lifecycle verb names its residency, as `DenseIndex.init_vram` does, so this tag only travels
    to its spelling, `Library.residency_name`, into `Arena`, and back from `Arena.residency`.
    """

    var code: c_int
    """The raw `usearch_residency_t` value the ABI exchanges."""
    comptime UNKNOWN = Self(0)
    """Names no side, which only an arena made without an executor accepts."""
    comptime RAM = Self(1)
    """Volatile memory traversed by CPU threads - the concurrent baseline."""
    comptime VRAM = Self(2)
    """Accelerator memory traversed by GPU warps on the chosen devices."""
    comptime NVME = Self(3)
    """Persisted storage traversed through pluggable I/O engines, sized past RAM."""


def _arena_init(library: Library, executor: Address, residency: Residency) raises Error -> Address:
    """Makes an arena in `residency`, or host pages for a null executor. Calls `usearch_arena_init`."""
    var created = stack_allocation[1, Address]()
    created[unsafe_offset=0] = NULL_ADDRESS
    var outcome = stack_allocation[1, Outcome]()
    outcome[unsafe_offset=0] = Outcome()
    _cross(
        ArenaInitArguments(
            created.unsafe_origin_cast[MutUntrackedOrigin](),
            executor,
            residency,
            outcome.unsafe_origin_cast[MutUntrackedOrigin](),
        ),
        library.symbols().arena_init,
    )
    library._check(written_in(outcome), "usearch_arena_init")
    return written_in(created)


@fieldwise_init
struct ArenaHandle(Defaultable, ImplicitlyCopyable):
    """The arena a call names, with the GPU executor whose calls alone it serves. Binding-only."""

    var address: Address
    """The `usearch_arena_t`; null for a call with none."""
    var vram_executor: Address
    """The `usearch_executor_t` of the GPU executor that made it; null for a host one's or none."""

    def __init__(out self):
        """No arena."""
        self.address = NULL_ADDRESS
        self.vram_executor = NULL_ADDRESS

    def serves(self, executor: Address) -> Bool:
        """Whether a call on `executor` may fill the arena."""
        return self.vram_executor == NULL_ADDRESS or self.vram_executor == executor


struct PlanHandle(Movable):
    """What a refine or reshard plan of any modality boxes, freed when it goes out of scope. Binding-only."""

    var address: Address
    """The opaque handle, `NULL_ADDRESS` until a call opens it."""
    var made_over: List[Address]
    """The index and executor of a refine plan, or a reshard's sources, its executor and its targets."""
    var indexes: List[ArcPointer[_Opened]]
    """The indexes it was made over, which their last holders free after the plan."""
    var executor: ArcPointer[_Spawned]
    """The executor it was made with, which its last holder frees after the plan."""
    var release: Release
    """The free of the plan's kind."""

    def __init__(
        out self,
        executor: Executor,
        release: Release,
        var made_over: List[Address],
        var indexes: List[ArcPointer[_Opened]],
    ):
        """A plan no call opened yet."""
        self.address = NULL_ADDRESS
        self.made_over = made_over^
        self.indexes = indexes^
        self.executor = executor.shared
        self.release = release

    def __deinit__(deinit self):
        """Frees the plan, finished or not, letting go of its indexes and executor only after it."""
        self.release(self.address)
        _ = self.indexes^
        _ = self.executor^


def _made_over(sources: List[Address], executor: Address, targets: List[Address]) -> List[Address]:
    """What a reshard plan is made over, its executor parting the sources from the targets."""
    var handles = sources.copy()
    handles.append(executor)
    handles.extend(targets.copy())
    return handles^


def _opened(plan: Optional[Pointer[PlanHandle, MutUntrackedOrigin]]) -> Optional[Pointer[Address, MutUntrackedOrigin]]:
    """Where the engine opens or finds the plan a call names, or `None` for a call naming none."""
    if plan:
        return Pointer(to=plan.value()[].address)
    return None


struct Arena:
    """The memory every output whose length scales with a call lands in - `usearch_arena_t`, freed
    when it goes out of scope.

    Made in the residency its executor needs named, or of host pages without one, decided once;
    nothing is allocated until a call writes into it. Every call handed it rewinds and refills it, which
    invalidates the previous call's outputs, so a steady loop allocates once. One arena serves one
    call at a time; a second concurrent use is refused by the engine as `CONTENDED`, which leaves
    the holder's results readable.

    Every verb takes it as its last required argument, deferred ones too, and the result views it
    in turn, so the arena outlives both; a failed call leaves it valid.

    A result reads the arena in place until its next call rewinds it, and every result here is a
    host view, so reading one in memory the host may not read raises `Status.DEVICE`, while
    `Residency.RAM` of a GPU executor and Apple's shared memory read. An arena of a GPU executor serves
    only that executor's calls. An arena shares the executor that made it, so a variable given another
    executor frees the old one only with its last arena.
    """

    var _executor: ArcPointer[_Spawned]
    """The executor that made it, which its last holder frees after the arena."""
    var _handle: ArenaHandle
    """The `usearch_arena_t`, never null, and the GPU executor it serves."""

    def __init__(out self, library: Library) raises Error:
        """Host pages for calls on the calling thread. Calls `usearch_arena_init`.

        Args:
            library: The loaded engine, kept so the shared object stays mapped.

        Raises:
            `Error` if the engine cannot allocate the handle.
        """
        self = Self(Executor(library), Residency.RAM)

    def __init__(out self, executor: Executor, residency: Residency) raises Error:
        """Memory for the calls of `executor` in the `residency` named. Calls `usearch_arena_init`.

        Args:
            executor: The executor whose calls it serves, held until the arena is freed.
            residency: `RAM` is host memory, page-locked for a GPU executor, which the host reads, and
                `VRAM` leaves the outputs on the device.

        Raises:
            `Error` if the engine cannot allocate the handle, with `Status.DEVICE` for `VRAM` without a GPU
            executor, and with `Status.INVALID_ARGUMENT` for a `residency` that is neither.
        """
        ref spawned = executor.shared[]
        var address = _arena_init(spawned.library, spawned.address, residency)
        self._executor = executor.shared
        self._handle = ArenaHandle(address, spawned.address if executor.residency() == Residency.VRAM else NULL_ADDRESS)

    def __deinit__(deinit self):
        """Frees the arena and every output in it, then lets go of its executor. Calls `usearch_arena_free`.

        No Mojo view opens an Arrow export of the outputs, so none outlives the arena.
        """
        self._executor[].library.symbols().arena_free(self._handle.address)
        _ = self._executor^

    def residency(self) -> Residency:
        """The residency it was made with, `RAM` or `VRAM`. Calls `usearch_arena_residency`."""
        return Residency(self._executor[].library.symbols().arena_residency(self._handle.address))


# endregion Arenas

# region Deferred Calls


@fieldwise_init
struct Completion(Equatable, ImplicitlyCopyable, TrivialRegisterPassable):
    """Whether a verb returns with its final status or once submitted - `usearch_completion_t`.

    The receiver picks it: the index and `index.on(executor)` pass `BLOCKING`, and
    `index.deferred(executor)` passes `DEFERRED`, so no verb takes it as an argument.
    """

    var code: c_int
    """The raw `usearch_completion_t` value the ABI exchanges."""
    comptime BLOCKING = Self(0)
    """Return with the final status stored and every output readable."""
    comptime DEFERRED = Self(1)
    """Return once submitted; the status reads `DEFERRED` until final."""


struct Unwritten(Defaultable, ImplicitlyCopyable):
    """The outputs of a verb that writes nothing but its outcome."""

    def __init__(out self):
        """Holds nothing."""
        pass


@fieldwise_init
struct CallSlots[Outputs: ImplicitlyCopyable & Defaultable & Deinitable](ImplicitlyCopyable):
    """The outcome and the scalar outputs one call writes through, at one stable address."""

    var outcome: Outcome
    var outputs: Self.Outputs

    def __init__(out self):
        """Zeroes the outcome and defaults every output."""
        self.outcome = Outcome()
        self.outputs = Self.Outputs()


@fieldwise_init
struct CallHead(ImplicitlyCopyable):
    """What every verb's arguments name beside its own inputs: the index, the executor, the outcome
    and the completion. A verb naming no index reads only the last three."""

    var index: Address
    var executor: Address
    var outcome: Pointer[Outcome, MutUntrackedOrigin]
    var completion: Completion


def _host_reads(library: Library, arena: Address) -> Bool:
    """Whether the host may read an arena's outputs. Calls `usearch_arena_device`."""
    var device_type = stack_allocation[1, Int32]()
    device_type[unsafe_offset=0] = 0
    var device_id = stack_allocation[1, Int64]()
    device_id[unsafe_offset=0] = 0
    library.symbols().arena_device(
        arena, device_type.unsafe_origin_cast[MutAnyOrigin](), device_id.unsafe_origin_cast[MutAnyOrigin]()
    )
    var device = written_in(device_type)
    return device != ARROW_DEVICE_CUDA and device != ARROW_DEVICE_ROCM


@fieldwise_init
struct ArenaRead(ImplicitlyCopyable):
    """The arena a result reads, and the generation the call that wrote it brought the arena to."""

    var library: Library
    """The loaded engine, held so a read can still hold the arena's outputs."""
    var address: Address
    """The `usearch_arena_t` the call wrote into; null for a call that named none."""
    var generation: Int
    """The arena's generation once the call rewound it, which a later call advances."""

    @staticmethod
    def stamp(library: Library, address: Address) -> Self:
        """Names the arena a call about to take it writes into, at the generation it brings it to."""
        if address == NULL_ADDRESS:
            return Self(library, address, 0)
        return Self(library, address, Int(library.symbols().arena_generation(address)) + 1)

    def hold(self, detail: StaticString) raises Error:
        """Holds the arena's outputs, so no call takes it until `release`, raising the status the engine refused it
        with, `CONTENDED` for a result a later call rewound, and `DEVICE` for memory the host may not read."""
        if self.address == NULL_ADDRESS:
            return
        var outcome = stack_allocation[1, Outcome]()
        outcome[unsafe_offset=0] = Outcome()
        _cross(
            ArenaHoldOutputsArguments(self.address, outcome.unsafe_origin_cast[MutUntrackedOrigin]()),
            self.library.symbols().arena_hold_outputs,
        )
        var held = Status(written_in(outcome).status)
        if held != Status.SUCCESS:
            raise Error(held, detail)
        if Int(self.library.symbols().arena_generation(self.address)) != self.generation:
            self.library.symbols().arena_release_outputs(self.address)
            raise Error(Status.CONTENDED, detail)
        if not _host_reads(self.library, self.address):
            self.library.symbols().arena_release_outputs(self.address)
            raise Error(Status.DEVICE, "the outputs are memory the host may not read")

    def release(self):
        """Releases what `hold` took."""
        if self.address != NULL_ADDRESS:
            self.library.symbols().arena_release_outputs(self.address)


trait Call(Deinitable, Movable):
    """One verb crossing into the engine: what it passes until final, and how its outputs become a result.

    Each receiver routes the same `Call` - the index and `index.on(executor)` block on it, and
    `index.deferred(executor)` wraps it in a `Deferred` - which is what keeps the verbs symmetric.
    """

    comptime Arguments: ImplicitlyCopyable & Deinitable
    """The argument structure the entry point reads, laid out as the ABI declares it."""
    comptime Outputs: ImplicitlyCopyable & Defaultable & Deinitable
    """The fixed-size outputs the engine writes through, such as a count or a view into the arena."""
    comptime Result: Movable & Deinitable
    """What a successful call answers."""
    comptime symbol: StaticString
    """The C entry point, held into every error."""

    @staticmethod
    def verb(library: Library) -> Verb[Self.Arguments]:
        """The resolved entry point."""
        ...

    def arguments(self, head: CallHead, outputs: Pointer[Self.Outputs, MutUntrackedOrigin]) -> Self.Arguments:
        """The argument structure, its outputs pointing into `outputs`."""
        ...

    def lengths_agree(self) -> Bool:
        """Whether inputs the call reads under one count hold as many rows apiece; the binding refuses
        the call as `SHAPE_MISMATCH` otherwise, as only it sees both lengths."""
        return True

    def continues(self, head: CallHead) -> Bool:
        """Whether the call names what its plan was made over; the binding refuses the call as
        `INVALID_ARGUMENT` otherwise, as the plan keeps no other index or executor alive."""
        return True

    def arena_handle(self) -> ArenaHandle:
        """The arena the call writes into, which stamps its result; an empty handle for a call with none."""
        return ArenaHandle()

    def conclude(deinit self, outputs: Self.Outputs, viewing: ArenaRead) -> Self.Result:
        """Adopts what the final call wrote, success or not, and builds the result around its arena."""
        ...


def _submit[C: Call, //](library: Library, call: C, head: CallHead, outputs: Pointer[C.Outputs, MutUntrackedOrigin]):
    """Crosses into the engine, or finishes a call the binding refuses without crossing."""
    if not call.lengths_agree():
        head.outcome[] = Outcome(c_int(Status.SHAPE_MISMATCH.code), None)
        return
    if not call.continues(head):
        head.outcome[] = Outcome(c_int(Status.INVALID_ARGUMENT.code), None)
        return
    if not call.arena_handle().serves(head.executor):
        head.outcome[] = Outcome(c_int(Status.DEVICE.code), None)
        return
    _cross(call.arguments(head, outputs), C.verb(library))


def _block[C: Call](library: Library, var call: C, index: Address, executor: Address) raises Error -> C.Result:
    """Runs one call to its final status, its slots on the stack, and answers its result or raises."""
    var slots = stack_allocation[1, CallSlots[C.Outputs]]()
    slots[unsafe_offset=0] = CallSlots[C.Outputs]()
    var mutable_slots = slots.unsafe_origin_cast[MutAnyOrigin]()
    var viewing = ArenaRead.stamp(library, call.arena_handle().address)
    _submit(
        library,
        call,
        CallHead(
            index,
            executor,
            Pointer(to=mutable_slots[unsafe_offset=0].outcome).unsafe_origin_cast[MutUntrackedOrigin](),
            Completion.BLOCKING,
        ),
        Pointer(to=mutable_slots[unsafe_offset=0].outputs).unsafe_origin_cast[MutUntrackedOrigin](),
    )
    ref written = mutable_slots[unsafe_offset=0]
    var result = call^.conclude(written.outputs, viewing)
    library._check(written.outcome, C.symbol)
    return result^


def _requeue(handle: AnyCoroutine):
    """Returns the suspended coroutine to the runtime while the engine works."""
    _async_execute[NoneType](handle, -1)


union _DeferredState[C: Call]:
    case pending(Optional[Self.C])
    case completed(Self.C.Result)
    case failed(Error)


struct Deferred[C: Call, origin: ImmOrigin]:
    """A call submitted to an executor, which holds its outcome and outputs inline until it is final. Binding-only.

    It never moves: a receiver builds it in the caller's place and submits it there, so the engine
    writes into it directly. `status` reads `DEFERRED` until then, without blocking, and `wait`
    blocks until the call is final and answers its result or raises its failure, as many times as
    it is asked. `await` answers the same, yielding to the runtime while the call is pending. The
    result is the view a blocking call answers, viewing the same arena. Dropping an unfinished one
    waits, so nothing the engine still writes is ever freed under it. The origins keep the index,
    the executor, the arena and every viewed input alive for as long as this is.

    A deferred call on a RAM or NVMe executor is handed to its pool, whose first worker runs the
    sequential steps and forks and joins each parallel step, so polling alone finishes it; a call
    without an executor, or any call in a build without OS threads, runs inline, and a VRAM verb
    returns final unless its documentation says its stream finishes it; a `wait` - or the last use
    of the `Deferred`, which Mojo destroys at once - only waits.

    Parameters:
        C: The verb's crossing, which names the result.
        origin: The union of everything the call views.
    """

    var library: Library
    """The loaded engine, held so the wait can still reach `usearch_outcome_wait`."""
    var slots: CallSlots[Self.C.Outputs]
    """The outcome and outputs the engine writes."""
    var state: _DeferredState[Self.C]
    """The submitted call until its first wait, then the cached result or error."""
    var viewing: ArenaRead
    """The arena the call took and the generation it brought it to, which its result reads."""

    def _slots(mut self) -> Pointer[CallSlots[Self.C.Outputs], MutAnyOrigin]:
        """The slots, through the origin the engine's writes need."""
        return Pointer(to=self.slots).unsafe_origin_cast[MutAnyOrigin]()

    def __init__(out self, library: Library, var call: Self.C, index: Address, executor: Address):
        """Submits `call` deferred, on the receiver's executor."""
        self.library = library
        self.slots = CallSlots[Self.C.Outputs]()
        self.state = .pending(call^)
        self.viewing = ArenaRead(library, NULL_ADDRESS, 0)
        var slots = self._slots()
        guard case .pending(ref pending) = self.state else:
            abort()
        self.viewing = ArenaRead.stamp(self.library, pending.value().arena_handle().address)
        _submit(
            self.library,
            pending.value(),
            CallHead(
                index,
                executor,
                Pointer(to=slots[].outcome).unsafe_origin_cast[MutUntrackedOrigin](),
                Completion.DEFERRED,
            ),
            Pointer(to=slots[].outputs).unsafe_origin_cast[MutUntrackedOrigin](),
        )

    def __deinit__(deinit self):
        """Waits until the call is final, then frees what it passed. Calls `usearch_outcome_wait`."""
        var slots = self._slots()
        if case .pending(ref pending) = self.state:
            _ = self.library.symbols().outcome_wait(Pointer(to=slots[].outcome))
            _ = pending.take().conclude(slots[].outputs, self.viewing)
        _ = self.library^

    def _outcome(self) -> Pointer[Outcome, MutAnyOrigin]:
        """The status word and detail shared with the engine."""
        return Pointer(to=self.slots.outcome).unsafe_mut_cast[True]().unsafe_origin_cast[MutAnyOrigin]()

    def status(self) -> Status:
        """`DEFERRED` until the call is final, then its final status; never blocks. Calls `usearch_outcome_status`."""
        if case .pending(_) = self.state:
            return Status(self.library.symbols().outcome_status(self._outcome()))
        return Status(self.slots.outcome.status)

    def _finish(mut self) raises Error -> ref[self] Self.C.Result:
        """Concludes the call once a wait or a final status has published its outputs."""
        var slots = self._slots()
        if case .pending(ref pending) = self.state:
            ref written = slots[]
            var result = pending.take().conclude(written.outputs, self.viewing)
            if written.outcome.status == c_int(0):
                self.state = .completed(result^)
            else:
                self.state = .failed(self.library._error(written.outcome, Self.C.symbol))
        match self.state:
            case .completed(ref answer):
                var kept = Pointer(to=answer).unsafe_origin_cast[origin_of(self)]()
                return kept[]
            case .failed(error):
                raise error
            case .pending(_):
                abort()

    def wait(mut self) raises Error -> ref[self] Self.C.Result:
        """Blocks until the call is final, then answers its result or raises its failure, every time it
        is asked. Calls `usearch_outcome_wait`.

        Returns:
            The result, owned by this `Deferred` and viewed for as long as it is.

        Raises:
            `Error` holding the call's failure, whether the engine or the binding refused it.
        """
        if case .pending(_) = self.state:
            _ = self.library.symbols().outcome_wait(self._outcome())
        return self._finish()

    @always_inline
    def __await__(mut self) raises Error -> ref[self] Self.C.Result:
        """Yields to the runtime until the call is final, then answers as `wait` does.
        Calls `usearch_outcome_status`.

        Returns:
            The result, owned by this `Deferred` and viewed for as long as it is.

        Raises:
            `Error` carrying the call's failure, whether the engine or the binding refused it.
        """
        while self.status() == Status.DEFERRED:
            _suspend_async(_requeue)
        return self._finish()


# endregion Deferred Calls
