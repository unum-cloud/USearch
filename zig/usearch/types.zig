//! Shared vocabulary of every USearch modality.
//!
//! Holds the `Status`/`Error` pair every call reports through, the 128-bit `Key` and the
//! `Distance` it is scored by, the `DType` encodings rows travel in, the `RowsView` every
//! modality's batches ride, the `Executor` that drives every verb, the `Arena` every output whose
//! length scales with a call lands in, and the `Matches` a ranked run comes back as.
//!
//! The library's entry points are declared by hand rather than pulled through `@cImport`, so the
//! module needs no include path from its dependents and no cast at a call site: an `extern struct`
//! already has the library's layout, and an `enum(c_int)` already has its width.
//!
//! File: zig/usearch/types.zig
//! Author: Ash Vardanian
//! Date: September 7, 2026

const std = @import("std");

// region: Raw Declarations

/// Mirrors `usearch_cpu_class_t`, whose zero as a ceiling means none.
const usearch_cpu_class_t = c_int;
/// Mirrors `usearch_gpu_class_t`, whose zero as a ceiling means none.
const usearch_gpu_class_t = c_int;
/// Mirrors `usearch_load_path_t`, whose zero names no load from a path.
const usearch_load_path_t = c_int;

extern fn usearch_executor_for_ram(arguments: *usearch_executor_for_ram_t) void;
extern fn usearch_executor_for_nvme(arguments: *usearch_executor_for_nvme_t) void;
extern fn usearch_executor_for_vram(arguments: *usearch_executor_for_vram_t) void;
extern fn usearch_gpu_devices(arguments: *usearch_gpu_devices_t) void;
extern fn usearch_executor_drain(arguments: *usearch_executor_drain_t) void;
extern fn usearch_executor_free(executor: ?*anyopaque) void;
extern fn usearch_executor_residency(executor: ?*anyopaque) Residency;
extern fn usearch_arena_init(arguments: *usearch_arena_init_t) void;
extern fn usearch_arena_free(arena: ?*anyopaque) void;
extern fn usearch_arena_hold_outputs(arguments: *usearch_arena_hold_outputs_t) void;
extern fn usearch_arena_release_outputs(arena: ?*anyopaque) void;
extern fn usearch_arena_generation(arena: ?*anyopaque) u64;
extern fn usearch_arena_residency(arena: ?*anyopaque) Residency;
extern fn usearch_arena_device(arena: ?*anyopaque, device_type: *i32, device_id: *i64) void;

extern fn usearch_status_name(status: Status) [*:0]const u8;
extern fn usearch_status_from_name(name: BytesView, status: *Status) Status;
extern fn usearch_dtype_name(dtype: DType) [*:0]const u8;
extern fn usearch_dtype_from_name(name: BytesView, dtype: *DType) Status;
extern fn usearch_residency_name(residency: Residency) [*:0]const u8;
extern fn usearch_traversal_name(traversal: Traversal) [*:0]const u8;
extern fn usearch_traversal_from_name(name: BytesView, traversal: *Traversal) Status;
extern fn usearch_mood_name(mood: Mood) [*:0]const u8;
extern fn usearch_mood_from_name(name: BytesView, mood: *Mood) Status;
extern fn usearch_phase_name(phase: Phase) [*:0]const u8;
extern fn usearch_phase_from_name(name: BytesView, phase: *Phase) Status;
extern fn usearch_nvme_class_name(nvme_class: NVMEClass) [*:0]const u8;
extern fn usearch_device_from_name(name: BytesView, device: *i32) Status;
extern fn usearch_nvme_class_from_name(name: BytesView, nvme_class: *NVMEClass) Status;
extern fn usearch_load_path_name(load_path: usearch_load_path_t) [*:0]const u8;

extern fn usearch_version_name() [*:0]const u8;
extern fn usearch_cpu_class_name(cpu_class: usearch_cpu_class_t) [*:0]const u8;
extern fn usearch_gpu_class_name(gpu_class: usearch_gpu_class_t) [*:0]const u8;

extern fn usearch_capabilities_compiled(names: [*]u8, capacity: usize) usize;
extern fn usearch_capabilities_available(names: [*]u8, capacity: usize) usize;
extern fn usearch_dense_dtypes_compiled() u64;
extern fn usearch_shapes_metrics_compiled() u64;
extern fn usearch_shapes_dtypes_compiled() u64;
extern fn usearch_sequence_metrics_compiled() u64;
extern fn usearch_geospatial_relations_compiled() u64;

/// A strided run of keys - how a batch names the identity of each of its rows, or a cursor pull the
/// keys it wrote into its arena. Mirrors `usearch_keys_view_t`; the call's own count bounds it.
const usearch_keys_view_t = extern struct {
    /// First key of the run; null names an absent argument.
    data: ?[*]const Key = null,
    /// Bytes between consecutive keys; zero repeats the first.
    stride: usize = 0,

    /// Views a packed slice as the view the C interface accepts.
    pub fn of(keys: []const Key) usearch_keys_view_t {
        return .{ .data = keys.ptr, .stride = @sizeOf(Key) };
    }
};

/// A run of rows along a call's batch axis, as the C interface reads an input or writes an output
/// into an arena. Mirrors `usearch_rows_view_t`; an input is built from a `RowsView`, whose row
/// count becomes the call's count.
const usearch_rows_view_t = extern struct {
    data: ?*const anyopaque = null,
    stride: usize = 0,
    columns: usize = 0,
    dtype: DType = .unknown,

    /// The rows the C interface reads; the row count travels separately, as the call's count.
    pub fn of(rows: RowsView) usearch_rows_view_t {
        return .{ .data = rows.data, .stride = rows.stride, .columns = rows.columns, .dtype = rows.dtype };
    }
};

/// A ranked run a call wrote into its arena: one list of `columns` packed columns per query, at
/// most the call's `wanted`, the first `counts[i]` of query `i` written. Mirrors
/// `usearch_matches_view_t`.
const usearch_matches_view_t = extern struct {
    keys: ?[*]const Key = null,
    scores: ?[*]const Distance = null,
    counts: ?[*]const usize = null,
    columns: usize = 0,
};

/// A ragged run of matches a call wrote into its arena, query `i` spanning `offsets[i]` up to
/// `offsets[i + 1]`. Mirrors `usearch_matches_tape_view_t`.
const usearch_matches_tape_view_t = extern struct {
    keys: ?[*]const Key = null,
    scores: ?[*]const Distance = null,
    offsets: ?[*]const usize = null,
};

/// A ragged run of keys a call wrote into its arena, entry `i` spanning `offsets[i]` up to
/// `offsets[i + 1]`. Mirrors `usearch_keys_tape_view_t`.
const usearch_keys_tape_view_t = extern struct {
    keys: ?[*]const Key = null,
    offsets: ?[*]const usize = null,
};

/// The host memory domains a RAM-resident index places its shards in. Mirrors
/// `usearch_ram_options_t`.
const usearch_ram_options_t = extern struct {
    /// NUMA node IDs to place shards on; null derives every node the process may allocate on.
    memory_domains: ?[*]const i32 = null,
    /// Entries in `memory_domains`; zero derives.
    memory_domains_count: usize = 0,

    pub fn of(memory_domains: []const i32) usearch_ram_options_t {
        return .{ .memory_domains = memory_domains.ptr, .memory_domains_count = memory_domains.len };
    }
};

/// The devices a VRAM-resident index places its shards in. Mirrors `usearch_vram_options_t`.
const usearch_vram_options_t = extern struct {
    /// GPU positions to place shards on; null puts an executor on every listed device of the first
    /// vendor with a known class, and is refused for an index.
    devices: ?[*]const i32 = null,
    /// Entries in `devices`; zero derives.
    devices_count: usize = 0,

    pub fn of(devices: []const i32) usearch_vram_options_t {
        return .{ .devices = devices.ptr, .devices_count = devices.len };
    }
};

/// The devices an NVMe-resident index serves its shards from. Mirrors `usearch_nvme_options_t`.
const usearch_nvme_options_t = extern struct {
    /// Devices or directories to serve shards from; null leaves every shard where its manifest
    /// points.
    paths: ?[*]const BytesView = null,
    /// Entries in `paths`; zero derives.
    paths_count: usize = 0,

    pub fn of(paths: []const BytesView) usearch_nvme_options_t {
        return .{ .paths = paths.ptr, .paths_count = paths.len };
    }
};

/// How a long call reports its advance: a handler, its state, and how many reports it hears.
/// Mirrors `usearch_progress_t`.
const usearch_progress_t = extern struct {
    /// The optional handler; null skips every report.
    callback: ?ProgressFunction = null,
    /// Opaque pointer forwarded into every `callback` call.
    state: ?*anyopaque = null,
    /// Reports a call makes at most, the last at completion; zero derives to ten.
    steps: usize = 0,

    pub fn of(progress: ProgressCallback, steps: usize) usearch_progress_t {
        return .{ .callback = progress.callback, .state = progress.state, .steps = steps };
    }
};

/// The library's own layouts of the views, options and classes above, and the class spellings,
/// for the modality files to fill; the package root never exports them.
pub const abi = struct {
    pub const cpu_class_t = usearch_cpu_class_t;
    pub const gpu_class_t = usearch_gpu_class_t;
    pub const keys_view_t = usearch_keys_view_t;
    pub const rows_view_t = usearch_rows_view_t;
    pub const matches_view_t = usearch_matches_view_t;
    pub const matches_tape_view_t = usearch_matches_tape_view_t;
    pub const keys_tape_view_t = usearch_keys_tape_view_t;
    pub const ram_options_t = usearch_ram_options_t;
    pub const vram_options_t = usearch_vram_options_t;
    pub const nvme_options_t = usearch_nvme_options_t;
    pub const progress_t = usearch_progress_t;
    pub const cpu_class_name = usearch_cpu_class_name;
    pub const gpu_class_name = usearch_gpu_class_name;
    pub const load_path_t = usearch_load_path_t;
    pub const load_path_name = usearch_load_path_name;
};

const usearch_executor_for_ram_t = extern struct {
    executor: *?*anyopaque,
    outcome: *Outcome,
    ram: usearch_ram_options_t,
    cpu_class_ceiling: usearch_cpu_class_t = 0,
    threads: usize,
    scratch_limit: usize = 0,
};

const usearch_gpu_devices_t = extern struct {
    outcome: *Outcome,
    devices: ?[*]GPUDevice,
    devices_capacity: usize,
    devices_count: *usize,
};

const usearch_executor_for_vram_t = extern struct {
    executor: *?*anyopaque,
    outcome: *Outcome,
    vram: usearch_vram_options_t,
    gpu_class_ceiling: usearch_gpu_class_t = 0,
    streams: ?[*]const ?*anyopaque,
    scratch_limit: usize,
};

const usearch_executor_for_nvme_t = extern struct {
    executor: *?*anyopaque,
    outcome: *Outcome,
    nvme: usearch_nvme_options_t,
    ram: usearch_ram_options_t = .{},
    cpu_class_ceiling: usearch_cpu_class_t = 0,
    threads: usize,
    nvme_class: NVMEClass = .unknown,
    scratch_limit: usize = 0,
};

const usearch_arena_init_t = extern struct {
    arena: *?*anyopaque,
    executor: ?*anyopaque,
    residency: Residency,
    outcome: *Outcome,
};

const usearch_arena_hold_outputs_t = extern struct {
    arena: ?*anyopaque,
    outcome: *Outcome,
};

const usearch_executor_drain_t = extern struct {
    executor: ?*anyopaque,
    outcome: *Outcome,
    mood: Mood,
};

// endregion: Raw Declarations

// region: Errors

/// What went wrong, mirroring `usearch_status_t` value-for-value.
///
/// Non-exhaustive, so a status a newer engine reports arrives intact rather than coerced.
pub const Status = enum(c_int) {
    /// The call completed; the outcome's message holds nothing.
    success = 0,
    /// The call was submitted deferred and is not final yet; the one non-final status.
    deferred = 1,
    /// An allocation or reservation could not be satisfied.
    out_of_memory = 2,
    /// Dimensionality or row counts disagree.
    shape_mismatch = 3,
    /// A stride or packing the engine cannot traverse.
    unsupported_layout = 4,
    /// A dtype, metric, or residency tag this build does not know.
    unknown_kind = 5,
    /// A mutating verb on a handle that serves its checkpoint in place.
    read_only = 6,
    /// A file could not be opened, read, written, or parsed.
    io = 7,
    /// A device could not be selected, or its memory could not be claimed.
    device = 8,
    /// A caller-supplied representation could not be decoded.
    malformed = 9,
    /// The library reported neither success nor a failure - a defect, not a state.
    internal = 10,
    /// A hard design ceiling was reached, like the 32-bit ID space.
    overflow = 11,
    /// The verb needs a prior successful reservation that never happened.
    uninitialized = 12,
    /// The request contradicts an already-frozen configuration.
    config_mismatch = 13,
    /// The call was refused rather than waited for - an executor or an arena serving another call.
    contended = 14,
    /// A progress handler asked the operation to stop.
    cancelled = 15,
    /// The verb is declared for every residency but this one does not implement it.
    unsupported = 16,
    /// An argument breaks the verb's contract.
    invalid_argument = 17,
    _,

    /// The canonical spelling, "unrecognized" for a value no status holds. Calls
    /// `usearch_status_name`.
    pub fn name(self: Status) [:0]const u8 {
        return std.mem.span(usearch_status_name(self));
    }

    /// Reads a spelling back, or null when no status spells it. Calls `usearch_status_from_name`.
    pub fn fromName(text: []const u8) ?Status {
        var status: Status = undefined;
        return if (usearch_status_from_name(.of(text), &status) == .success) status else null;
    }
};

/// One error per final failure status, so `@errorName` holds as much as the status itself does.
///
/// Zig error values hold no payload, so neither the static message nor the symbol that failed can
/// travel with the error. Pass an `Outcome` as a call's diagnostics, or read `Deferred.message`,
/// where that detail matters.
///
/// One set serves every verb rather than a narrower one per verb: the engine answers each call
/// through the same `Outcome`, and nothing in the ABI bounds which status a given verb may report,
/// so a narrower signature would be a promise this boundary cannot keep.
pub const Error = error{
    OutOfMemory,
    ShapeMismatch,
    UnsupportedLayout,
    UnknownKind,
    ReadOnly,
    IO,
    Device,
    Malformed,
    Internal,
    Overflow,
    Uninitialized,
    ConfigMismatch,
    Contended,
    Cancelled,
    Unsupported,
    InvalidArgument,
};

/// Outcome of one call: a status to branch on, and a static message holding what the status
/// cannot. Mirrors `usearch_outcome_t`, which every verb's argument structure points at.
///
/// Every verb answers `Error!T`, and a caller wanting the message too passes an `Outcome` as the
/// call's diagnostics, which the call's final outcome is copied into. Messages are static and need
/// no deallocation.
pub const Outcome = extern struct {
    /// What the call reported; `.success` is the only non-error.
    status: Status = .success,
    /// Static, English detail, null exactly when the status is `.success`.
    message: ?[*:0]const u8 = null,

    /// Lifts the status into the error set; `.success` is the only non-error.
    pub fn check(self: Outcome) Error!void {
        if (self.status == .success) return;
        return refuse(self.status);
    }

    /// The static detail the status could not hold; empty where the call reported none.
    pub fn text(self: Outcome) [:0]const u8 {
        return if (self.message) |message| std.mem.span(message) else "";
    }

    /// Copies the outcome into `diagnostics` where one was passed, then lifts it as `check` does.
    pub fn checkInto(self: Outcome, diagnostics: ?*Outcome) Error!void {
        if (diagnostics) |passed| passed.* = self;
        return self.check();
    }
};

/// The error one status names. Fails a call the binding refused before it crossed the ABI too,
/// reporting the status the engine would have reported had it seen the same thing.
///
/// Every shape the binding checks itself funnels through here, so a caller cannot tell a
/// locally-rejected call from an engine-rejected one by its error value. A `.deferred` status
/// reaching a final check is a defect and answers `Internal`; a value this build has no name for
/// answers `InvalidArgument`, as C names it.
pub fn refuse(status: Status) Error {
    return switch (status) {
        .out_of_memory => Error.OutOfMemory,
        .shape_mismatch => Error.ShapeMismatch,
        .unsupported_layout => Error.UnsupportedLayout,
        .unknown_kind => Error.UnknownKind,
        .read_only => Error.ReadOnly,
        .io => Error.IO,
        .device => Error.Device,
        .malformed => Error.Malformed,
        .overflow => Error.Overflow,
        .uninitialized => Error.Uninitialized,
        .config_mismatch => Error.ConfigMismatch,
        .contended => Error.Contended,
        .cancelled => Error.Cancelled,
        .unsupported => Error.Unsupported,
        .success, .internal, .deferred => Error.Internal,
        else => Error.InvalidArgument,
    };
}

/// `refuse`, leaving the binding's own `message` in `diagnostics` where one was passed.
pub fn refuseInto(diagnostics: ?*Outcome, status: Status, message: [*:0]const u8) Error {
    if (diagnostics) |passed| passed.* = .{ .status = status, .message = message };
    return refuse(status);
}

// endregion: Errors

// region: Keys

/// Distance or similarity score between two entries, in the metric of the index that produced it.
pub const Distance = f64;

/// A 128-bit entry identity, rendered canonically as a lowercase dashed UUID.
///
/// Keys need not be unique: several entries may share one, and `DenseIndex.count` reports how
/// many. Integer identities park in the low eight bytes, so `Key.fromInteger(42)` renders as
/// `00000000-0000-0000-0000-00000000002a`.
pub const Key = extern struct {
    /// The sixteen identity bytes, most significant first.
    bytes: [16]u8,

    /// The all-zero key.
    pub const nil: Key = .{ .bytes = @splat(0) };

    /// Parks an integer identity in the low eight bytes, zeroing the rest.
    pub fn fromInteger(value: u64) Key {
        var key: Key = nil;
        std.mem.writeInt(u64, key.bytes[8..16], value, .big);
        return key;
    }

    /// The integer identity in the low eight bytes, or null when the high eight are not zero.
    pub fn asInteger(self: Key) ?u64 {
        if (std.mem.readInt(u64, self.bytes[0..8], .big) != 0) return null;
        return std.mem.readInt(u64, self.bytes[8..16], .big);
    }

    /// Renders the canonical lowercase dashed UUID, which is what `{f}` prints.
    pub fn format(self: Key, writer: *std.Io.Writer) std.Io.Writer.Error!void {
        for (self.bytes, 0..) |byte, position| {
            if (position == 4 or position == 6 or position == 8 or position == 10) try writer.writeByte('-');
            try writer.print("{x:0>2}", .{byte});
        }
    }

    /// Reads the rendering `format` produces, where dashes may sit anywhere or nowhere.
    ///
    /// Anything but thirty-two hexadecimal digits, of either case, is `Error.Malformed`.
    pub fn parse(text: []const u8) Error!Key {
        var digits: [32]u8 = undefined;
        var written: usize = 0;
        for (text) |character| {
            if (character == '-') continue;
            if (written == digits.len) return refuse(.malformed);
            digits[written] = std.fmt.charToDigit(character, 16) catch return refuse(.malformed);
            written += 1;
        }
        if (written != digits.len) return refuse(.malformed);

        var key: Key = undefined;
        for (&key.bytes, 0..) |*byte, position| byte.* = digits[position * 2] << 4 | digits[position * 2 + 1];
        return key;
    }
};

// endregion: Keys

// region: DTypes

/// DTypes the indexes store and exchange, named by width and encoding. Sub-byte types pack
/// several dimensions per byte, as their `xN` suffixes spell.
///
/// Non-exhaustive, so an encoding a newer engine reports arrives intact rather than coerced.
pub const DType = enum(c_int) {
    /// No dtype named - an unset field, or a custom metric owning its own storage.
    unknown = 0,

    /// IEEE-754 binary64.
    f64 = 1,
    /// IEEE-754 binary32.
    f32 = 2,
    /// Truncated f32 - 8-bit exponent, 7-bit mantissa.
    bf16 = 3,
    /// IEEE-754 binary16.
    f16 = 4,
    /// FP8 with a 5-bit exponent.
    e5m2 = 5,
    /// FP8 with a 4-bit exponent.
    e4m3 = 6,
    /// FP6 with a 3-bit exponent, byte-aligned with two padding bits.
    e3m2 = 7,
    /// FP6 with a 2-bit exponent, byte-aligned with two padding bits.
    e2m3 = 8,

    /// 8-bit signed integer.
    i8 = 10,
    /// Two signed nibbles per byte, even dimensions low.
    i4x2 = 11,
    /// 32-bit signed integer - the coordinates of geospatial points.
    i32 = 12,

    /// 8-bit unsigned integer.
    u8 = 20,
    /// Two unsigned nibbles per byte, even dimensions low.
    u4x2 = 21,
    /// Eight single-bit dimensions per byte - what Hamming and Jaccard score.
    u1x8 = 22,
    /// Block-scaled 4-bit floats, 16 dimensions sharing a UE4M3 scale.
    nvfp4 = 30,
    _,

    /// The raw bits of one `.bf16` value, for the encodings Zig has no primitive for.
    pub const BF16 = extern struct { bits: u16 };
    /// The raw bits of one `.e5m2` value.
    pub const E5M2 = extern struct { bits: u8 };
    /// The raw bits of one `.e4m3` value.
    pub const E4M3 = extern struct { bits: u8 };
    /// The raw bits of one `.e3m2` value, two padding bits high.
    pub const E3M2 = extern struct { bits: u8 };
    /// The raw bits of one `.e2m3` value, two padding bits high.
    pub const E2M3 = extern struct { bits: u8 };
    /// Two signed nibbles of `.i4x2`, the even dimension low.
    pub const I4x2 = extern struct { bits: u8 };
    /// Two unsigned nibbles of `.u4x2`, the even dimension low.
    pub const U4x2 = extern struct { bits: u8 };
    /// Eight single-bit dimensions of `.u1x8`, the first one lowest.
    pub const U1x8 = extern struct { bits: u8 };

    /// The encoding a Zig element type stores as: a primitive, or one of the raw-bit types above.
    pub fn of(comptime Element: type) DType {
        return switch (Element) {
            f64 => .f64,
            f32 => .f32,
            BF16 => .bf16,
            f16 => .f16,
            E5M2 => .e5m2,
            E4M3 => .e4m3,
            E3M2 => .e3m2,
            E2M3 => .e2m3,
            i8 => .i8,
            I4x2 => .i4x2,
            i32 => .i32,
            u8 => .u8,
            U4x2 => .u4x2,
            U1x8 => .u1x8,
            else => @compileError("`" ++ @typeName(Element) ++ "` names no dtype"),
        };
    }

    /// Logical dimensions one stored value holds: more than one for the packed kinds. Binding-only.
    pub fn dimensionsPerValue(self: DType) usize {
        return switch (self) {
            .i4x2, .u4x2 => 2,
            .u1x8 => 8,
            else => 1,
        };
    }

    /// The canonical spelling, as `.f32` spells "f32". Calls `usearch_dtype_name`.
    pub fn name(self: DType) [:0]const u8 {
        return std.mem.span(usearch_dtype_name(self));
    }

    /// Reads a spelling back, or null when no kind spells it. Calls `usearch_dtype_from_name`.
    pub fn fromName(text: []const u8) ?DType {
        var dtype: DType = undefined;
        return if (usearch_dtype_from_name(.of(text), &dtype) == .success) dtype else null;
    }
};

// endregion: DTypes

// region: Rows

/// A viewed run of bytes and its length, never null-terminated by contract - the shape every
/// string argument arrives in. Mirrors `usearch_bytes_view_t`.
pub const BytesView = extern struct {
    /// Base pointer of the run; null names an absent argument.
    data: ?[*]const u8,
    /// Bytes the run covers.
    length: usize,

    /// Views a slice as the view the C interface accepts - no terminator, no copy.
    pub fn of(bytes: []const u8) BytesView {
        return .{ .data = bytes.ptr, .length = bytes.len };
    }
};

/// The values of `Element` one row of `columns` dimensions takes, refusing a slab of `length`
/// values that is not a whole number of such rows.
fn valuesPerRow(comptime Element: type, length: usize, columns: usize) Error!usize {
    const per_value = comptime DType.of(Element).dimensionsPerValue();
    if (columns == 0 or columns % per_value != 0) return refuse(.shape_mismatch);
    const values = columns / per_value;
    if (length % values != 0) return refuse(.shape_mismatch);
    return values;
}

/// A viewed run of rows - the batch currency every modality's row inputs take, mirroring
/// `usearch_rows_view_t` with the row count it leaves to the call.
///
/// One vector is a one-row run, so a caller never packs a special case. `rows` is the batch axis a
/// verb passes on as its count, and `columns` travels with the rows for the engine to check
/// against the frozen geometry. A zero `stride` repeats the first row.
pub const RowsView = struct {
    /// Base pointer of the first row.
    data: ?*const anyopaque,
    /// Rows the run holds.
    rows: usize,
    /// Logical scalars per row, as the caller counts them - dimensions, never bytes.
    columns: usize,
    /// Bytes between the starts of consecutive rows; zero repeats the first row.
    stride: usize,
    /// The dtype the rows hold, converted on the way in where it differs.
    dtype: DType,

    /// Reads a contiguous slab as rows of `columns` dimensions, which a packed kind counts in
    /// dimensions rather than values, so 128 dimensions of `DType.U1x8` take sixteen values a row.
    ///
    /// A zero column count, a width that does not fill whole values, or a slab that is not a whole
    /// number of rows is a shape the engine would refuse too, so it is refused here rather than
    /// divided by.
    pub fn of(comptime Element: type, data: []const Element, columns: usize) Error!RowsView {
        const values = try valuesPerRow(Element, data.len, columns);
        return .{
            .data = data.ptr,
            .rows = data.len / values,
            .columns = columns,
            .stride = values * @sizeOf(Element),
            .dtype = DType.of(Element),
        };
    }

    /// Reads one contiguous vector as a one-row run; an empty vector is no row at all.
    pub fn ofRow(comptime Element: type, data: []const Element) Error!RowsView {
        return of(Element, data, data.len * comptime DType.of(Element).dimensionsPerValue());
    }
};

// endregion: Rows

// region: Matches

/// The matches of one query: nearest first for a search, largest first for a `maxsim`, and in
/// traversal order for a `multiply`. Binding-only.
pub const QueryMatches = struct {
    /// The keys written for the query.
    keys: []const Key,
    /// Positionally paired with `keys`: distances for a search, similarities for the linear-algebra verbs.
    scores: []const Distance,
};

/// The ranked matches a search or a stream pull wrote into an arena, one list per query, each
/// holding up to the `wanted` the call asked for, readable until the arena's next call.
/// Mirrors `usearch_matches_view_t`.
pub const Matches = struct {
    write: ArenaWrite = .{},
    view: usearch_matches_view_t = .{},
    /// Queries the call resolved.
    queries: usize,

    /// The matches written for one query, `position` below `queries`.
    pub fn query(self: Matches, position: usize) Error!QueryMatches {
        try self.write.hold();
        defer self.write.release();
        const first = position * self.view.columns;
        const written = if (self.view.counts) |counts| counts[0..self.queries][position] else 0;
        return .{ .keys = outputSlice(Key, self.view.keys, first, written), .scores = outputSlice(Distance, self.view.scores, first, written) };
    }
};

/// Views `length` elements from `first` on, of a run a call wrote into an arena; a failed or
/// empty call leaves the run null. Binding-only.
pub fn outputSlice(comptime Element: type, data: ?[*]const Element, first: usize, length: usize) []const Element {
    return if (length == 0) &.{} else data.?[first..][0..length];
}

// endregion: Matches

// region: Callbacks

/// Whether a filtered search admits one candidate key or passes over it. Mirrors `usearch_admission_t`.
pub const Admission = enum(c_int) {
    /// Skip the key; the walk still routes through it.
    reject = 0,
    /// Report the key among the matches.
    admit = 1,
};

/// Whether the operation a handler is watching continues or unwinds. Mirrors
/// `usearch_continuation_t`.
pub const Continuation = enum(c_int) {
    /// Carry on to the next unit of work.
    @"continue" = 0,
    /// Stop; what the finished increments leave behind is each verb's own contract.
    cancel = 1,
};

/// Mirrors `usearch_progress_callback_t`.
pub const ProgressFunction = *const fn (usize, usize, ?*anyopaque) callconv(.c) Continuation;
/// Mirrors `usearch_predicate_callback_t`.
pub const PredicateFunction = *const fn ([*]const Key, [*]Admission, usize, ?*anyopaque) callconv(.c) void;

/// A progress handler as the C interface holds it: a `usearch_progress_callback_t` and the state
/// forwarded into it. Build one with `ProgressCallback.of`; the default reports nowhere.
pub const ProgressCallback = struct {
    callback: ?ProgressFunction = null,
    state: ?*anyopaque = null,

    /// Wraps `reports` in a trampoline generated per call site, so it reads a typed context rather
    /// than an `anyopaque`. Pass `{}` for a handler needing no context, and a single-item pointer
    /// otherwise.
    ///
    /// The handler arrives on whichever thread advanced the work and never on two at once, so it
    /// needs no synchronization of its own; answering `.cancel` stops the call.
    pub fn of(context: anytype, comptime reports: fn (@TypeOf(context), usize, usize) Continuation) ProgressCallback {
        const Context = @TypeOf(context);
        checkContext(Context);
        return .{
            .callback = struct {
                fn advance(completed: usize, total: usize, state: ?*anyopaque) callconv(.c) Continuation {
                    if (Context == void) return reports({}, completed, total);
                    return reports(@ptrCast(@alignCast(state.?)), completed, total);
                }
            }.advance,
            .state = contextPointer(Context, context),
        };
    }
};

/// How costly one predicate call is, which decides how many keys each call holds.
pub const PredicateCost = enum(c_int) {
    /// Asked as candidates arrive, at most four keys a call, with nothing buffered.
    cheap = 0,
    /// Asked once per traversal round or scan run about every candidate it gathered.
    expensive = 1,
};

/// Which candidate keys a filtered search may report: a handler and the state forwarded into it.
/// Build one with `Predicate.of`; the default admits everything. Mirrors `usearch_predicate_t`.
pub const Predicate = extern struct {
    /// The optional handler; null admits every key.
    callback: ?PredicateFunction = null,
    /// Opaque pointer forwarded into every `callback` call.
    state: ?*anyopaque = null,
    /// How many keys each `callback` call holds.
    cost: PredicateCost = .cheap,

    /// Wraps `admits` in a trampoline generated per call site, asking it about each key of a batch.
    /// Pass `{}` for a predicate needing no context, and a single-item pointer otherwise.
    ///
    /// It judges every scored candidate, far more than `wanted`, and runs concurrently from the
    /// executor's threads - so it belongs on the caller's fast path and must tolerate that.
    pub fn of(context: anytype, comptime admits: fn (@TypeOf(context), Key) Admission) Predicate {
        const Context = @TypeOf(context);
        checkContext(Context);
        return .{
            .callback = struct {
                fn admit(keys: [*]const Key, admissions: [*]Admission, count: usize, state: ?*anyopaque) callconv(.c) void {
                    for (keys[0..count], admissions[0..count]) |key, *admission| admission.* =
                        if (Context == void) admits({}, key) else admits(@ptrCast(@alignCast(state.?)), key);
                }
            }.admit,
            .state = contextPointer(Context, context),
        };
    }
};

/// Rejects a context that cannot cross the FFI boundary. A callback's state travels as one
/// `*anyopaque`, so a slice or a many-item pointer has no single address to pass.
pub inline fn checkContext(comptime Context: type) void {
    if (Context == void) return;
    const info = @typeInfo(Context);
    if (info != .pointer or info.pointer.size != .one)
        @compileError(std.fmt.comptimePrint(
            "Context must be `void` or a single-item pointer like `&my_context`, got `{s}`",
            .{@typeName(Context)},
        ));
}

/// The pointer a callback travels with. A `void` context travels as null and is never read.
pub inline fn contextPointer(comptime Context: type, context: Context) ?*anyopaque {
    return if (Context == void) null else @ptrCast(@constCast(context));
}

// endregion: Callbacks

// region: Progress

/// The kind of work a refine or reshard plan is doing. Mirrors `usearch_phase_t`.
///
/// Non-exhaustive, so a phase a newer engine reports arrives intact rather than coerced.
pub const Phase = enum(c_int) {
    /// No plan, or one that has not started.
    none = 0,
    /// A reshard moving keys and values into a target, with the links it keeps.
    copy = 1,
    /// A reshard on NVMe building blocks of a target's rows in RAM and writing their links.
    build = 2,
    /// A reshard cutting a source into one part per target.
    partition = 3,
    /// A reshard moving each part into its target.
    scatter = 4,
    /// A round's health check, opening or closing it.
    health = 5,
    /// A round linking each island with the root's component.
    heal = 6,
    /// A round drawing the hubs its gather streams entries past.
    hubs = 7,
    /// A round gathering every entry into a neighborhood.
    gather = 8,
    /// A round re-stitching each neighborhood.
    restitch = 9,
    /// A round linking island entries by walks from the root.
    reach = 10,
    /// A round on NVMe rewriting each tile of links from what its restitch changed.
    write = 11,
    /// The plan ended its round, and nothing more is pending.
    done = 12,
    _,

    /// The canonical spelling, as `.restitch` spells "restitch". Calls `usearch_phase_name`.
    pub fn name(self: Phase) [:0]const u8 {
        return std.mem.span(usearch_phase_name(self));
    }

    /// Reads a spelling back, or null when no phase spells it. Calls `usearch_phase_from_name`.
    pub fn fromName(text: []const u8) ?Phase {
        var phase: Phase = undefined;
        return if (usearch_phase_from_name(.of(text), &phase) == .success) phase else null;
    }
};

/// Where a plan stands: its phase, that phase's position in the plan, and its own count.
/// Mirrors `usearch_phase_progress_t`.
pub const PhaseProgress = extern struct {
    /// The kind of work in hand.
    phase: Phase = .none,
    /// This phase's position among the ones the plan runs.
    ordinal: usize = 0,
    /// Units of this phase done, entries or islands.
    completed: usize = 0,
    /// Units of this phase in all.
    total: usize = 0,
};

/// Whether a call returns with its final status, or once submitted. Mirrors `usearch_completion_t`;
/// a receiver's type picks it, so no verb takes it as an argument.
pub const Completion = enum(c_int) {
    blocking = 0,
    deferred = 1,
};

// endregion: Progress

// region: Classes and Devices

/// The I/O engine an NVMe executor submits through, newest first. Mirrors `usearch_nvme_class_t`.
pub const NVMEClass = enum(c_int) {
    /// Tries io_uring, then Linux AIO, then blocking reads. The default.
    unknown = 0,
    /// `pread` or `ReadFile` on the calling thread.
    posix = 1,
    /// Linux AIO over `io_submit` and `io_getevents`, with `O_DIRECT`.
    linux_aio = 2,
    /// io_uring reads on files and block devices.
    linux_uring = 3,
    /// io_uring NVMe passthrough on namespace character devices, such as `/dev/ng0n1`.
    linux_uring_passthrough = 4,
    /// The SPDK user-space driver, over namespaces named by transport identifiers.
    linux_spdk = 5,
    /// I/O Rings, on Windows 11 22H2 and newer.
    windows_ioring = 6,

    /// The canonical spelling, as `.posix` spells "posix". Calls `usearch_nvme_class_name`.
    pub fn name(self: NVMEClass) [:0]const u8 {
        return std.mem.span(usearch_nvme_class_name(self));
    }

    /// Reads a spelling back, or null when none matches. Calls `usearch_nvme_class_from_name`.
    pub fn fromName(text: []const u8) ?NVMEClass {
        var nvme_class: NVMEClass = undefined;
        return if (usearch_nvme_class_from_name(.of(text), &nvme_class) == .success) nvme_class else null;
    }
};

/// The GPU vendor whose runtime drives a device. Mirrors `usearch_gpu_vendor_t`.
pub const GPUVendor = enum(c_int) {
    unknown = 0,
    /// NVIDIA, through the CUDA driver.
    nvidia = 1,
    /// AMD, through the HIP runtime.
    amd = 2,
    /// Apple, through Metal.
    apple = 3,
    _,
};

/// One GPU, which every VRAM placement names by its position in what `gpuDevices` lists. Mirrors
/// `usearch_gpu_device_t`, so the library writes it in place.
pub const GPUDevice = extern struct {
    /// The vendor whose runtime drives the device.
    vendor: GPUVendor = .unknown,
    /// The device's ordinal in its vendor's runtime.
    vendor_ordinal: u32 = 0,
    /// The class whose kernels run on it, as the library numbers it; zero for none in this build.
    gpu_class: c_int = 0,
    /// Streaming multiprocessors, compute units or GPU cores.
    compute_units: u32 = 0,
    /// Device memory in bytes, or the working set Metal recommends for unified memory.
    memory_bytes: u64 = 0,
    /// The vendor's own name for the device, null-terminated.
    name: [64]u8 = @splat(0),
};

/// Lists every GPU this process can drive into `devices`, NVIDIA devices first, then AMD, then
/// Apple, and answers how many there are, which may exceed `devices.len`. The listing opens every
/// GPU in it. Calls `usearch_gpu_devices`.
pub fn gpuDevices(devices: []GPUDevice) Error!usize {
    var outcome: Outcome = .{};
    var count: usize = 0;
    var arguments: usearch_gpu_devices_t = .{
        .outcome = &outcome,
        .devices = devices.ptr,
        .devices_capacity = devices.len,
        .devices_count = &count,
    };
    usearch_gpu_devices(&arguments);
    try outcome.check();
    return count;
}

/// Reads a GPU's position in what `gpuDevices` lists from its vendor's name for it: `cuda:N`,
/// `rocm:N` or `metal:N`, where `N` is its ordinal in that vendor's runtime. Any other spelling
/// fails with `Error.InvalidArgument`, and a device this process cannot drive with `Error.Device`.
/// Calls `usearch_device_from_name`.
pub fn deviceFromName(text: []const u8) Error!i32 {
    var device: i32 = undefined;
    const status = usearch_device_from_name(.of(text), &device);
    return if (status == .success) device else refuse(status);
}

// endregion: Classes and Devices

// region: Executors

/// How a search reaches the indexed entries it scores. Mirrors `usearch_traversal_t`.
pub const Traversal = enum(c_int) {
    /// Walk the graph, scoring the entries the expansion reaches - approximate, the default.
    walk = 1,
    /// Score every entry published when the query's scan starts - exact, on RAM and NVMe handles.
    scan = 2,

    /// The canonical spelling, as `.scan` spells "scan". Calls `usearch_traversal_name`.
    pub fn name(self: Traversal) [:0]const u8 {
        return std.mem.span(usearch_traversal_name(self));
    }

    /// Reads a spelling back, or null when no traversal spells it. Calls
    /// `usearch_traversal_from_name`.
    pub fn fromName(text: []const u8) ?Traversal {
        var traversal: Traversal = undefined;
        return if (usearch_traversal_from_name(.of(text), &traversal) == .success) traversal else null;
    }
};

/// What an executor does with its threads or streams once it goes idle. Mirrors `usearch_mood_t`.
pub const Mood = enum(c_int) {
    /// Park them; the next call pays a wake-up. The default.
    parked = 0,
    /// Keep them spinning, trading power for the next call's latency.
    spinning = 1,

    /// The canonical spelling, as `.parked` spells "parked". Calls `usearch_mood_name`.
    pub fn name(self: Mood) [:0]const u8 {
        return std.mem.span(usearch_mood_name(self));
    }

    /// Reads a spelling back, or null when no mood spells it. Calls `usearch_mood_from_name`.
    pub fn fromName(text: []const u8) ?Mood {
        var mood: Mood = undefined;
        return if (usearch_mood_from_name(.of(text), &mood) == .success) mood else null;
    }
};

/// Optional settings of `Executor.forRAM`, mirroring `usearch_executor_for_ram_t`.
pub const ExecutorForRAMConfig = struct {
    /// The memory domains of the indexes it will drive; empty derives every node the process may use.
    memory_domains: []const i32 = &.{},
    /// Threads to spawn; zero takes 7/8 of the cores those domains hold.
    threads: usize = 0,
    /// The ceiling on each thread's scratch bytes; zero takes 1 GiB.
    scratch_limit: usize = 0,
    /// Where the call's final outcome, its static message included, is copied; null copies nothing.
    diagnostics: ?*Outcome = null,
};

/// Optional settings of `Executor.forVRAM`, mirroring `usearch_executor_for_vram_t`.
pub const ExecutorForVRAMConfig = struct {
    /// The devices of the indexes it will drive, as positions in what `gpuDevices` lists; empty
    /// drives every listed device of the first vendor with a known class.
    devices: []const i32 = &.{},
    /// The caller's streams to adopt, one per device in `devices` order, an `id<MTLCommandQueue>`
    /// on Apple. The stream stays yours: the executor waits for it when it closes, and you destroy
    /// it after. Null opens one non-blocking stream per device.
    streams: ?[]const ?*anyopaque = null,
    /// The ceiling on scratch bytes per device; zero lets scratch grow as geometry asks.
    scratch_limit: usize = 0,
    /// Where the call's final outcome, its static message included, is copied; null copies nothing.
    diagnostics: ?*Outcome = null,
};

/// Optional settings of `Executor.forNVME`, mirroring `usearch_executor_for_nvme_t`.
pub const ExecutorForNVMEConfig = struct {
    /// The devices of the indexes it will drive; empty leaves every shard where its manifest points.
    paths: []const BytesView = &.{},
    /// The memory domains the threads and their scratch sit on; empty takes the devices' domain.
    memory_domains: []const i32 = &.{},
    /// The newest class the threads wait with, intersected with what the machine runs, never
    /// limiting an index; zero sets no ceiling.
    cpu_class_ceiling: usearch_cpu_class_t = 0,
    /// Threads to spawn, one submission ring apiece; zero derives from the devices' queue
    /// capabilities.
    threads: usize = 0,
    /// The I/O engine every ring submits through, opened exactly or refused; `.unknown` tries
    /// io_uring, then AIO, then blocking reads.
    nvme_class: NVMEClass = .unknown,
    /// The ceiling on each thread's scratch bytes; zero takes 1 GiB.
    scratch_limit: usize = 0,
    /// Where the call's final outcome, its static message included, is copied; null copies nothing.
    diagnostics: ?*Outcome = null,
};

/// The host threads or device streams that advance a call, and the traversal scratch each of them
/// walks with - everything a verb needs to run but an index does not own.
///
/// One executor serves any number of index handles, and its kind is fixed by the constructor that
/// produced it: it must match the residency of every handle it drives, or the call reports
/// `Error.Device`. A verb called on the index itself takes no executor and runs on the calling thread.
///
/// One call holds an executor at a time, and a second finding it held fails with `Error.Contended`,
/// as nothing queues; handles stay freely concurrent, since the executor serializes, not the index.
/// A deferred call on a RAM or NVMe executor is handed to its pool, whose first worker runs the
/// sequential steps and forks and joins each parallel step, so polling alone finishes it; a call
/// without an executor, or any call in a build without OS threads, runs inline, and a VRAM verb
/// returns final unless its documentation says its stream finishes it.
pub const Executor = struct {
    /// The opaque `usearch_executor_t` the ABI hands back.
    handle: ?*anyopaque,

    fn adopt(handle: ?*anyopaque, outcome: Outcome, diagnostics: ?*Outcome) Error!Executor {
        errdefer usearch_executor_free(handle);
        try outcome.checkInto(diagnostics);
        return .{ .handle = handle };
    }

    /// Creates an executor of host threads for RAM-resident indexes across the domains local to
    /// `memory_domains`, which should be the very slice the indexes were placed with.
    ///
    /// Zero `threads` takes 7/8 of the cores those domains hold, because full occupancy starves
    /// the ordered publication path. Calls `usearch_executor_for_ram`.
    pub fn forRAM(config: ExecutorForRAMConfig) Error!Executor {
        var handle: ?*anyopaque = null;
        var outcome: Outcome = .{};
        var arguments: usearch_executor_for_ram_t = .{
            .executor = &handle,
            .outcome = &outcome,
            .ram = .of(config.memory_domains),
            .threads = config.threads,
            .scratch_limit = config.scratch_limit,
        };
        usearch_executor_for_ram(&arguments);
        return adopt(handle, outcome, config.diagnostics);
    }

    /// Creates an executor of host threads for NVMe-resident indexes, one submission ring apiece,
    /// across the domains local to the devices `paths` names. Calls `usearch_executor_for_nvme`.
    pub fn forNVME(config: ExecutorForNVMEConfig) Error!Executor {
        var handle: ?*anyopaque = null;
        var outcome: Outcome = .{};
        var arguments: usearch_executor_for_nvme_t = .{
            .executor = &handle,
            .outcome = &outcome,
            .nvme = .of(config.paths),
            .ram = .of(config.memory_domains),
            .cpu_class_ceiling = config.cpu_class_ceiling,
            .threads = config.threads,
            .nvme_class = config.nvme_class,
            .scratch_limit = config.scratch_limit,
        };
        usearch_executor_for_nvme(&arguments);
        return adopt(handle, outcome, config.diagnostics);
    }

    /// Opens or adopts one stream on every named device, all driven by whichever host thread
    /// submits.
    /// Calls `usearch_executor_for_vram`.
    pub fn forVRAM(config: ExecutorForVRAMConfig) Error!Executor {
        // C reads one stream per device and has no count of its own to check them against.
        if (config.streams) |viewed| if (viewed.len != config.devices.len)
            return refuseInto(config.diagnostics, .shape_mismatch, "The streams must number one per device");
        var handle: ?*anyopaque = null;
        var outcome: Outcome = .{};
        var arguments: usearch_executor_for_vram_t = .{
            .executor = &handle,
            .outcome = &outcome,
            .vram = .of(config.devices),
            .streams = if (config.streams) |viewed| viewed.ptr else null,
            .scratch_limit = config.scratch_limit,
        };
        usearch_executor_for_vram(&arguments);
        return adopt(handle, outcome, config.diagnostics);
    }

    /// Waits until no call holds the executor, then sets the mood its threads take until the next
    /// call. Reports only what befell the executor itself.
    /// Calls `usearch_executor_drain`.
    pub fn drain(self: Executor, mood: Mood) Error!void {
        var outcome: Outcome = .{};
        var arguments: usearch_executor_drain_t = .{ .executor = self.handle, .outcome = &outcome, .mood = mood };
        usearch_executor_drain(&arguments);
        try outcome.check();
    }

    /// Waits out the call holding it, releases the scratch and the streams it owns, and frees the
    /// executor, whose second `deinit` does nothing. Every arena made with it must be deinitialized
    /// first. Calls `usearch_executor_free`.
    pub fn deinit(self: *Executor) void {
        usearch_executor_free(self.handle);
        self.handle = null;
    }

    /// Where its calls compute: `.vram` when it drives GPUs, whose arenas serve only its own calls,
    /// else `.ram`. Calls `usearch_executor_residency`.
    pub fn residency(self: Executor) Residency {
        return usearch_executor_residency(self.handle);
    }
};

// endregion: Executors

// region: Arenas

/// Where an index's payload lives and which engine traverses it - the vocabulary the lifecycle
/// verbs spell in their names, as `DenseIndex.initVRAM` does. Kept for its name table.
pub const Residency = enum(c_int) {
    /// Volatile-memory index traversed by CPU threads.
    ram = 1,
    /// Accelerator-memory index traversed by GPU warps.
    vram = 2,
    /// Persisted index traversed through pluggable I/O engines.
    nvme = 3,

    /// The canonical spelling, as `.ram` spells "ram". Calls `usearch_residency_name`.
    pub fn name(self: Residency) [:0]const u8 {
        return std.mem.span(usearch_residency_name(self));
    }
};

/// The arena a result reads, and the generation the call that wrote it brought the arena to.
pub const ArenaWrite = struct {
    handle: ?*anyopaque = null,
    generation: u64 = 0,

    /// Names the arena a call about to take it writes into, at the generation it brings it to.
    pub fn stamp(handle: ?*anyopaque) ArenaWrite {
        return .{ .handle = handle, .generation = usearch_arena_generation(handle) + 1 };
    }

    /// Holds the arena's outputs, so no call takes it until `release`, and answers the error the
    /// engine refused it with, or `Error.Contended` when a later call took it since the result was
    /// written.
    pub fn hold(self: ArenaWrite) Error!void {
        if (self.handle == null) return;
        var outcome: Outcome = .{};
        var arguments: usearch_arena_hold_outputs_t = .{ .arena = self.handle, .outcome = &outcome };
        usearch_arena_hold_outputs(&arguments);
        try outcome.check();
        if (usearch_arena_generation(self.handle) != self.generation) {
            usearch_arena_release_outputs(self.handle);
            return Error.Contended;
        }
    }

    /// Releases what `hold` took.
    pub fn release(self: ArenaWrite) void {
        if (self.handle != null) usearch_arena_release_outputs(self.handle);
    }
};

/// Whether the host reads outputs Arrow places on `device_type`: all but CUDA's 2 and ROCm's 10.
fn hostReads(device_type: i32) bool {
    return device_type != 2 and device_type != 10;
}

/// Memory the library writes every output whose length scales with a call into - matches, rows,
/// products, monoliths and cursor batches - mirroring `usearch_arena_t`.
///
/// Every verb writing such outputs views one as `*Arena`, blocking or deferred alike. Each call
/// rewinds it, ending the previous call's views, whose accessors then answer `Error.Contended`, and
/// refills it, growing only past its high-water mark, so a steady loop allocates once. An arena
/// serves one call at a time: a second use while a call holds it fails with `Error.Contended` and
/// leaves that call's views alone.
///
/// Every output an arena hands back is a host slice, so `init` refuses with `Error.Device` a
/// residency whose memory the host may not read; page-locked, Apple's shared and CUDA's managed
/// memory pass. A GPU executor's arena is filled on the first stream of the executor that made it,
/// so it serves only calls on that executor, any other or none answering `Error.Device`, and must
/// be freed before that executor is.
pub const Arena = struct {
    /// The opaque `usearch_arena_t` the ABI hands back; null once freed.
    handle: ?*anyopaque,

    /// The GPU executor that made it, whose stream fills it; null for a host one's.
    vram_executor: ?*anyopaque = null,

    /// Makes an arena for the calls of `executor`, or of the calling thread when null, `.ram` for a
    /// CPU or NVMe one; every arena is freed before its executor. `.ram` of a GPU executor is
    /// page-locked, its calls copying their outputs there before they are final.
    /// Refuses with `Error.Device` memory the host may not read. Calls `usearch_arena_init`.
    pub fn init(executor: ?Executor, outputs_residency: Residency) Error!Arena {
        var arena: Arena = .{ .handle = null };
        var outcome: Outcome = .{};
        var arguments: usearch_arena_init_t = .{
            .arena = &arena.handle,
            .executor = if (executor) |chosen| chosen.handle else null,
            .residency = outputs_residency,
            .outcome = &outcome,
        };
        usearch_arena_init(&arguments);
        errdefer usearch_arena_free(arena.handle);
        try outcome.check();
        var device_type: i32 = undefined;
        var device_id: i64 = undefined;
        usearch_arena_device(arena.handle, &device_type, &device_id);
        if (!hostReads(device_type)) return Error.Device;
        if (executor) |chosen| if (chosen.residency() == .vram) {
            arena.vram_executor = chosen.handle;
        };
        return arena;
    }

    /// Whether a call on `executor` may fill it, which another GPU executor's never may.
    pub fn serves(self: Arena, executor: ?*anyopaque) bool {
        return self.vram_executor == null or self.vram_executor == executor;
    }

    /// Frees every output in it, waiting for every deferred call naming it. Zig opens no export,
    /// so none outlives it. Calls `usearch_arena_free`.
    pub fn deinit(self: *Arena) void {
        usearch_arena_free(self.handle);
        self.* = .{ .handle = null };
    }

    /// The residency it was made with, or null once freed. Calls `usearch_arena_residency`.
    pub fn residency(self: Arena) ?Residency {
        return if (self.handle == null) null else usearch_arena_residency(self.handle);
    }
};

// endregion: Arenas

// region: Introspection

/// The library's version, as a static null-terminated string. Calls `usearch_version_name`.
pub fn version() [:0]const u8 {
    return std.mem.span(usearch_version_name());
}

/// Writes the hardware capabilities this binary was compiled with into `names`, comma-separated and
/// null-terminated, and answers the part written. At one byte short of `names.len` the list may be
/// cut, so grow it and call again. Calls `usearch_capabilities_compiled`.
pub fn capabilitiesCompiled(names: []u8) []u8 {
    return names[0..usearch_capabilities_compiled(names.ptr, names.len)];
}

/// Writes the hardware capabilities the current machine offers at runtime, as
/// `capabilitiesCompiled` does. Calls `usearch_capabilities_available`.
pub fn capabilitiesAvailable(names: []u8) []u8 {
    return names[0..usearch_capabilities_available(names.ptr, names.len)];
}

/// A mask of the dense storage dtypes this binary was compiled with, bit `n` set for the `DType`
/// of value `n`; every other dtype is refused with `Error.Unsupported`.
pub fn denseDTypesCompiled() u64 {
    return usearch_dense_dtypes_compiled();
}

/// A mask of the shapes metrics this binary was compiled with, bit `n` set for the `ShapesMetric`
/// of value `n`; zero when it leaves shapes out.
pub fn shapesMetricsCompiled() u64 {
    return usearch_shapes_metrics_compiled();
}

/// A mask of the shapes storage widths this binary was compiled with, bit `n` set for the `DType`
/// of value `n`; zero when it leaves shapes out.
pub fn shapesDTypesCompiled() u64 {
    return usearch_shapes_dtypes_compiled();
}

/// A mask of the sequence metrics this binary was compiled with, bit `n` set for the
/// `SequenceMetric` of value `n`; zero when it leaves sequences out.
pub fn sequenceMetricsCompiled() u64 {
    return usearch_sequence_metrics_compiled();
}

/// A mask of the geospatial relations this binary was compiled with, bit `n` set for the
/// `GeospatialRelation` of value `n`; zero when it leaves geospatial indexes out.
pub fn geospatialRelationsCompiled() u64 {
    return usearch_geospatial_relations_compiled();
}

// endregion: Introspection

// region: Tests

test "statuses lift into the error set one for one" {
    const success: Outcome = .{};
    try success.check();
    try std.testing.expectEqualStrings("", success.text());

    const contended: Outcome = .{ .status = .contended };
    try std.testing.expectError(Error.Contended, contended.check());
    try std.testing.expectError(Error.InvalidArgument, (Outcome{ .status = .invalid_argument }).check());
    try std.testing.expectError(Error.Unsupported, (Outcome{ .status = .unsupported }).check());

    // A deferred status reaching a final check is a defect rather than a state.
    try std.testing.expectError(Error.Internal, (Outcome{ .status = .deferred }).check());

    // A status this build has no name for is still a failure, named as C names it.
    const unnamed: Outcome = .{ .status = @enumFromInt(9999) };
    try std.testing.expectError(Error.InvalidArgument, unnamed.check());
}

/// Every named tag of `Enum` with its underscores spelled as dashes, which is how the C tables
/// spell them.
fn expectSpellings(comptime Enum: type) !void {
    inline for (@typeInfo(Enum).@"enum".fields) |field| {
        const value: Enum = @enumFromInt(field.value);
        var dashed: [field.name.len]u8 = field.name[0..].*;
        std.mem.replaceScalar(u8, &dashed, '_', '-');
        try std.testing.expectEqualStrings(&dashed, value.name());
        // Every declared enumerator reads back, "unknown" included.
        try std.testing.expectEqual(@as(?Enum, value), Enum.fromName(&dashed));
    }
}

test "every enumerator keeps the value the linked library spells it by" {
    // A renumbered header shifts the spellings, which is what this catches.
    try expectSpellings(Status);
    try expectSpellings(DType);
    try expectSpellings(Traversal);
    try expectSpellings(Mood);
    try expectSpellings(Phase);
    try std.testing.expectEqualStrings("vram", Residency.vram.name());
    try std.testing.expectEqualStrings("unrecognized", (@as(Status, @enumFromInt(9999))).name());
    try std.testing.expectEqual(@as(?Status, null), Status.fromName("pending"));
    try std.testing.expectEqual(@as(?Mood, null), Mood.fromName("chill"));
    try std.testing.expectEqual(@as(?Phase, null), Phase.fromName("stage"));
    try std.testing.expectEqual(@as(?Traversal, null), Traversal.fromName("exact"));
    try std.testing.expectEqual(@as(?DType, null), DType.fromName("f128"));
}

test "integer identities park in the low eight bytes" {
    const key = Key.fromInteger(42);
    try std.testing.expectEqual(@as(?u64, 42), key.asInteger());
    try std.testing.expectEqualSlices(u8, &(.{0} ** 15 ++ .{0x2a}), &key.bytes);

    // A key whose high half is set is no integer identity, and says so rather than truncating.
    var wide: Key = Key.fromInteger(7);
    wide.bytes[0] = 1;
    try std.testing.expectEqual(@as(?u64, null), wide.asInteger());
}

test "keys render as dashed UUIDs and read back" {
    var buffer: [64]u8 = undefined;
    try std.testing.expectEqualStrings(
        "00000000-0000-0000-0000-00000000002a",
        try std.fmt.bufPrint(&buffer, "{f}", .{Key.fromInteger(42)}),
    );

    // Every one of the sixteen bytes survives the round trip, in order.
    var wide: Key = undefined;
    for (&wide.bytes, 0..) |*byte, position| byte.* = @intCast(position * 16 + position);
    const rendered = try std.fmt.bufPrint(&buffer, "{f}", .{wide});
    try std.testing.expectEqualStrings("00112233-4455-6677-8899-aabbccddeeff", rendered);
    try std.testing.expectEqual(wide, try Key.parse(rendered));

    // Dashes may sit anywhere or nowhere, and either case of digit reads the same.
    try std.testing.expectEqual(wide, try Key.parse("00112233445566778899AABBCCDDEEFF"));
    try std.testing.expectEqual(wide, try Key.parse("0-0-1-12233445566778899aabbccddeeff"));

    try std.testing.expectError(Error.Malformed, Key.parse(""));
    try std.testing.expectError(Error.Malformed, Key.parse("00112233-4455-6677-8899-aabbccddeef"));
    try std.testing.expectError(Error.Malformed, Key.parse("00112233-4455-6677-8899-aabbccddeeff0"));
    try std.testing.expectError(Error.Malformed, Key.parse("00112233-4455-6677-8899-aabbccddeefg"));
}

test "packed kinds count dimensions, never bytes" {
    const bits = [_]DType.U1x8{ .{ .bits = 0x0f }, .{ .bits = 0xf0 }, .{ .bits = 0xff }, .{ .bits = 0x00 } };
    const rows = try RowsView.of(DType.U1x8, &bits, 16);
    try std.testing.expectEqual(RowsView{ .data = &bits, .rows = 2, .columns = 16, .stride = 2, .dtype = .u1x8 }, rows);
    try std.testing.expectEqual(@as(usize, 32), (try RowsView.ofRow(DType.U1x8, &bits)).columns);

    // A width that does not fill whole packed values is no shape at all.
    try std.testing.expectError(Error.ShapeMismatch, RowsView.of(DType.U1x8, &bits, 12));
    try std.testing.expectError(Error.ShapeMismatch, RowsView.of(DType.U1x8, &bits, 24));
}

test "GPU names read as positions" {
    try std.testing.expectError(Error.InvalidArgument, deviceFromName("cuda"));
    try std.testing.expectError(Error.InvalidArgument, deviceFromName("0"));
    try std.testing.expectError(Error.Device, deviceFromName("cuda:4096"));
}

test "host reads refuse memory the host may not read" {
    try std.testing.expectError(Error.Device, Arena.init(null, .vram));
    var arena = try Arena.init(null, .ram);
    defer arena.deinit();
    try std.testing.expectEqual(@as(?Residency, .ram), arena.residency());
    // Arrow's numbers for CUDA, ROCm, page-locked CUDA and Metal memory.
    try std.testing.expect(!hostReads(2) and !hostReads(10));
    try std.testing.expect(hostReads(3) and hostReads(8));
    arena.deinit();
    try std.testing.expectEqual(@as(?Residency, null), arena.residency());
}

test "a GPU executor's outputs read back from page-locked memory" {
    var executor = Executor.forVRAM(.{ .devices = &.{0} }) catch return error.SkipZigTest;
    defer executor.deinit();
    var arena = try Arena.init(executor, .ram);
    defer arena.deinit();
    try std.testing.expectEqual(@as(?Residency, .ram), arena.residency());
    try std.testing.expectEqual(Residency.vram, executor.residency());
    var other = try Executor.forVRAM(.{ .devices = &.{0} });
    defer other.deinit();
    try std.testing.expect(arena.serves(executor.handle) and !arena.serves(other.handle));
}

test "capability lists fill the buffer they are given" {
    for ([_]*const @TypeOf(capabilitiesCompiled){ capabilitiesCompiled, capabilitiesAvailable }) |list| {
        var names = try std.testing.allocator.alloc(u8, 4);
        defer std.testing.allocator.free(names);
        try std.testing.expectEqualStrings("ser", list(names));
        while (list(names).len + 1 >= names.len) names = try std.testing.allocator.realloc(names, 2 * names.len);
        try std.testing.expect(std.mem.startsWith(u8, list(names), "serial"));
    }
}

test { // analyze every declaration, the methods on each handle included
    std.testing.refAllDecls(@This());
    std.testing.refAllDecls(Executor);
    std.testing.refAllDecls(Arena);
    std.testing.refAllDecls(Outcome);
    std.testing.refAllDecls(Key);
    std.testing.refAllDecls(DType);
    std.testing.refAllDecls(BytesView);
}

// endregion: Tests
