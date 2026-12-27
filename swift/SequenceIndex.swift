/**
 *  @file swift/SequenceIndex.swift
 *  @author Ash Vardanian
 *  @date November 16, 2026
 *  @brief Similarity search over variable-length sequences: proteins under alignment, DNA and RNA
 *      under shifted overlap, and UTF-8 text under window containment.
 *
 *  Every batch crosses as one tape of bytes, so a sequence is a byte array and a batch an array of
 *  them; the verbs, receivers, plans and reports are the dense index's.
 */

import USearchC

// MARK: - Options

/// A sequence metric, spelled as the library spells it: what the sequences are, the form they are
/// stored in, and the score ranking them. Every metric stores a sequence folded, and a get returns
/// the stored form, never the bytes an insertion passed.
public struct SequenceMetric: Hashable, Sendable, CustomStringConvertible {
    /// The engine's own value.
    let raw: usearch_sequence_metric_t
    /// The number the library gives this metric, its bit in `sequenceMetricsCompiled`.
    public var code: UInt64 { UInt64(raw.rawValue) }

    /// No metric named - an unset field, refused by every constructor.
    public static let unknown = SequenceMetric(raw: usearch_sequence_metric_unknown_k)
    /// Global alignment of proteins with linear gaps: BLOSUM62 with a gap of 7 over the 20 amino
    /// acids, B, Z, X and the stop in either case, any other byte as X, unless the index names its
    /// own costs. A stored sequence reads back as its class codes, five bits apiece, little-endian
    /// behind one byte counting the slots the last bytes leave unused.
    public static let proteinAlignment = SequenceMetric(raw: usearch_sequence_metric_protein_alignment_k)
    /// Shifted overlap of DNA or RNA: the cost of aligning two sequences where one slides over the
    /// other, at the shift most windows of 12 and 19 symbols vote for, on either strand. Bytes fold
    /// into the classes of A, C, G and T in either case, U read as T and any other byte as T. A
    /// stored sequence reads back as its class codes, one byte apiece.
    public static let dnaOverlap = SequenceMetric(raw: usearch_sequence_metric_dna_overlap_k)
    /// Window containment of UTF-8 text: the share of the query's distinct windows of 5 and 8
    /// bytes the stored side lacks, whatever the case. Text is case-folded before it is stored or
    /// scored, which may lengthen it up to three times, and a stored text reads back folded.
    /// Takes no costs.
    public static let utf8Containment = SequenceMetric(raw: usearch_sequence_metric_utf8_containment_k)

    /// The metric rendered as the library spells it.
    public var description: String { String(cString: usearch_sequence_metric_name(raw)) }

    /// Reads a spelling back, and nil for one no metric holds.
    public init?(name: String) {
        guard let raw = parsed(name, usearch_sequence_metric_from_name, usearch_sequence_metric_unknown_k) else {
            return nil
        }
        self.raw = raw
    }

    init(raw: usearch_sequence_metric_t) { self.raw = raw }
}

/// How alike two bytes are, and the cost of leaving one unaligned, where an index scores by other
/// costs than its metric's own. Similarities fold bytes sharing their rows and columns into at most
/// 32 classes; a DNA overlap needs costs folding bytes into exactly four classes holding A, C, G
/// and T apart. Checkpoints record the costs, so loads and views take none.
public struct SequenceCosts: Sendable {
    /// Row-major 256×256 signed similarities between raw bytes.
    public var similarities: [Int8]
    /// The cost of one unaligned symbol.
    public var gap: Int8

    public init(similarities: [Int8], gap: Int8) {
        self.similarities = similarities
        self.gap = gap
    }
}

extension CallState {
    /// Passes optional costs as the pointer both creation verbs take; nil passes none.
    func pass<Value>(
        _ costs: SequenceCosts?,
        _ body: (UnsafePointer<usearch_sequence_costs_t>?) throws(USearchError) -> Value
    ) throws(USearchError) -> Value {
        guard let costs else { return try body(nil) }
        // The table crosses as a pointer with no count, so only this side can see one short.
        guard costs.similarities.count == 256 * 256 else {
            throw USearchError(status: .shapeMismatch, message: "the similarities are not 256×256")
        }
        return try pass(costs.similarities) { (similarities) throws(USearchError) -> Value in
            try body(slots(usearch_sequence_costs_t(similarities: similarities, gap: costs.gap)))
        }
    }
}

/// The construction options of a sequence index, as `initRam` and `initVram` freeze them.
public struct SequenceOptions: Sendable {
    /// What the sequences are and the score ranking them.
    public var metric: SequenceMetric
    /// The optional costs; nil for the metric's own, and refused for `utf8Containment`.
    public var costs: SequenceCosts?
    /// The bound on connections per node in the graph; zero derives.
    public var connectivity: Int
    /// The bytes of the sketch in front of each stored sequence, a multiple of four; zero takes the
    /// metric's default, and `dnaOverlap` keeps none and refuses any.
    public var sketchBytes: Int
    /// The bound on entries sharing one key; zero is unbounded.
    public var valuesPerKey: Int
    /// Entries one shard may hold before the index opens another shard; zero derives.
    public var shardCapacity: Int
    /// The newest class dispatch may pick, intersected with what the machine runs; nil means no
    /// ceiling.
    public var cpuClassCeiling: CPUClass?
    /// The newest class dispatch may pick on the named devices; nil means no ceiling.
    public var gpuClassCeiling: GPUClass?

    /// A UTF-8 containment index, with every optional field derived.
    public init(
        metric: SequenceMetric = .utf8Containment,
        costs: SequenceCosts? = nil,
        connectivity: Int = 0,
        sketchBytes: Int = 0,
        valuesPerKey: Int = 0,
        shardCapacity: Int = 0,
        cpuClassCeiling: CPUClass? = nil,
        gpuClassCeiling: GPUClass? = nil
    ) {
        self.metric = metric
        self.costs = costs
        self.connectivity = connectivity
        self.sketchBytes = sketchBytes
        self.valuesPerKey = valuesPerKey
        self.shardCapacity = shardCapacity
        self.cpuClassCeiling = cpuClassCeiling
        self.gpuClassCeiling = gpuClassCeiling
    }
}

/// The metric and geometry a checkpoint froze - everything a reader learns without opening it.
public struct SequenceMetadata: Sendable {
    /// The library's own record.
    var raw = usearch_sequence_metadata_t()

    /// The scoring kind the checkpoint was built under.
    public var metric: SequenceMetric { SequenceMetric(raw: raw.metric) }
    /// The connections-per-node bound the graph was built with.
    public var connectivity: Int { raw.connectivity }
    /// The classes the recorded costs folded bytes into; zero for a containment.
    public var classes: Int { raw.classes }
    /// The bytes of the sketch in front of each stored sequence; zero when the metric keeps none.
    public var sketchBytes: Int { raw.sketch_bytes }
}

/// A live index's frozen metadata and current counters, each read once.
public struct SequenceIndexDescription: Sendable {
    /// The library's own record.
    var raw = usearch_sequence_index_description_t()

    /// The frozen metric and connectivity, as a checkpoint reports them.
    public var metadata: SequenceMetadata { SequenceMetadata(raw: raw.metadata) }
    /// The stored entries.
    public var size: Int { raw.size }
    /// The entries hosted without growing again.
    public var capacity: Int { raw.capacity }
    /// The bytes the handle holds, payload storage included.
    public var memoryUsage: Int { raw.memory_usage }
    /// The CPU class whose kits the index dispatched to on RAM and NVMe; nil on VRAM.
    public var cpuClass: CPUClass? {
        raw.cpu_class == usearch_cpu_class_unknown_k ? nil : CPUClass(raw: raw.cpu_class)
    }
    /// The GPU class whose kernels the index dispatched to on VRAM; nil on RAM and NVMe.
    public var gpuClass: GPUClass? {
        raw.gpu_class == usearch_gpu_class_unknown_k ? nil : GPUClass(raw: raw.gpu_class)
    }
    /// The live shards, each a graph of its own.
    public var shardsCount: Int { raw.shards_count }
    /// How the last load from a path read the parts onto the devices.
    public var loadPath: LoadPath { LoadPath(raw: raw.load_path) }
}

/// The entries one key holds, and the extent of their bytes.
public struct SequenceKeyStats: Equatable, Sendable {
    /// The library's own record.
    var raw = usearch_sequence_key_stats_t()

    /// The entries stored under the key; zero means the index holds none.
    public var entries: Int { raw.entries }
    /// Their bytes summed.
    public var totalBytes: Int { raw.total_bytes }
    /// The bytes of the longest of them.
    public var largestBytes: Int { raw.largest_bytes }

    /// Equal in every count the call reported.
    public static func == (left: SequenceKeyStats, right: SequenceKeyStats) -> Bool {
        (left.entries, left.totalBytes, left.largestBytes) == (right.entries, right.totalBytes, right.largestBytes)
    }
}

/// The knobs of `refine` on a sequence index.
public typealias SequenceRefineConfig = BasicRefineConfig<SequenceRefinePlan>

/// The knobs of `reshard` on sequence indexes.
public typealias SequenceReshardConfig = BasicReshardConfig<SequenceReshardPlan>

/// One sequence refine kept live across calls; see `DenseRefinePlan`, whose rules it follows.
public final class SequenceRefinePlan {
    /// The handle the library opens, and the phase its last call stopped in, at addresses that hold
    /// for a deferred call.
    let raw: UnsafeMutablePointer<(handle: usearch_sequence_refine_plan_t?, phase: PhaseProgress)>
    /// The index the plan refines, held from its first call until it is freed.
    var index: SequenceIndex?
    /// The executor the plan runs on, which freeing it may touch.
    var executor: Executor?
    /// The call opening the plan, gone once it is final.
    weak var opener: CallState?

    public init() {
        raw = .allocate(capacity: 1)
        raw.initialize(to: (nil, PhaseProgress()))
    }

    /// Frees the plan, finished or not, before the indexes and the executor it holds.
    deinit {
        usearch_sequence_refine_plan_free(raw.pointee.handle)
        raw.deallocate()
    }

    /// Where the last call naming the plan stopped, `done` once its round ended.
    public var phase: PhaseProgress { raw.pointee.phase }
}

/// One sequence reshard kept live across calls; see `DenseReshardPlan`, whose rules it follows.
public final class SequenceReshardPlan {
    /// The handle the library opens, and the phase its last call stopped in, at addresses that hold
    /// for a deferred call.
    let raw: UnsafeMutablePointer<(handle: usearch_sequence_reshard_plan_t?, phase: PhaseProgress)>
    /// The indexes the plan moves entries out of, held from its first call until it is freed.
    var sources: [SequenceIndex] = []
    /// The indexes the plan moves entries into, held from its first call until it is freed.
    var targets: [SequenceIndex] = []
    /// The executor the plan runs on, which freeing it may touch.
    var executor: Executor?
    /// The call opening the plan, gone once it is final.
    weak var opener: CallState?

    public init() {
        raw = .allocate(capacity: 1)
        raw.initialize(to: (nil, PhaseProgress()))
    }

    /// Frees the plan, finished or not, before the indexes and the executor it holds.
    deinit {
        usearch_sequence_reshard_plan_free(raw.pointee.handle)
        raw.deallocate()
    }

    /// Where the last call naming the plan stopped, `done` once its rounds ended.
    public var phase: PhaseProgress { raw.pointee.phase }
}

// MARK: - Index

/// A Similarity Search Index over variable-length sequences, in RAM or VRAM, or viewed from
/// NVMe.
///
/// A handle may be shared across threads, so no method here takes a lock: insertions and searches
/// overlap freely, and saving demands a mutation-free window. Every verb called on the index runs
/// on the calling thread; `on(_:)` runs the same verbs on an executor, and `deferred(_:)` submits
/// them there.
public final class SequenceIndex: @unchecked Sendable {
    /// The native handle, released by `deinit`.
    let raw: usearch_sequence_index_t

    private init(raw: usearch_sequence_index_t) { self.raw = raw }

    /// Frees the index once every deferred call naming it is final.
    deinit { usearch_sequence_free(raw) }

    /// Waits out the calls running on the index, then releases its memory and files at once, so
    /// every later call on it and on its cursors, plans and streams throws `.uninitialized`;
    /// closing again does nothing, and `deinit` frees the small handle left.
    public func close() { usearch_sequence_close(raw) }

    /// Initializes an empty, mutable index in host memory, one shard per memory domain; an empty
    /// list derives every node the process may allocate on.
    public static func initRam(
        _ options: SequenceOptions = SequenceOptions(),
        memoryDomains: [Int32] = []
    ) throws(USearchError) -> SequenceIndex {
        let callState = CallState()
        let index = callState.slots(usearch_sequence_index_t?.none)
        try callState.pass(options.costs) { (costs) throws(USearchError) in
            try callState.pass(memoryDomains) { (domains) throws(USearchError) in
                var arguments = usearch_sequence_init_ram_t(
                    index: index,
                    outcome: callState.outcome,
                    metric: options.metric.raw,
                    costs: costs,
                    connectivity: options.connectivity,
                    sketch_bytes: options.sketchBytes,
                    values_per_key: options.valuesPerKey,
                    ram: ramOptions(domains, memoryDomains.count),
                    cpu_class_ceiling: options.cpuClassCeiling?.raw ?? usearch_cpu_class_unknown_k,
                    shard_capacity: options.shardCapacity,
                    memory_limit: 0
                )
                usearch_sequence_init_ram(&arguments)
            }
        }
        return try adopted(index, callState)
    }

    /// Initializes an empty, mutable index in device memory; an empty list takes device zero.
    public static func initVram(
        _ options: SequenceOptions = SequenceOptions(),
        devices: [Int32] = []
    ) throws(USearchError) -> SequenceIndex {
        let callState = CallState()
        let index = callState.slots(usearch_sequence_index_t?.none)
        try callState.pass(options.costs) { (costs) throws(USearchError) in
            try callState.pass(devices) { (passedDevices) throws(USearchError) in
                var arguments = usearch_sequence_init_vram_t(
                    index: index,
                    outcome: callState.outcome,
                    metric: options.metric.raw,
                    costs: costs,
                    connectivity: options.connectivity,
                    sketch_bytes: options.sketchBytes,
                    values_per_key: options.valuesPerKey,
                    vram: vramOptions(passedDevices, devices.count),
                    gpu_class_ceiling: options.gpuClassCeiling?.raw ?? usearch_gpu_class_unknown_k,
                    shard_capacity: options.shardCapacity
                )
                usearch_sequence_init_vram(&arguments)
            }
        }
        return try adopted(index, callState)
    }

    /// Copies a checkpoint into a new, mutable index in host memory; the checkpoint records the
    /// costs. A cancelled or failed load creates no index.
    public static func loadRam(
        _ path: String,
        config: DenseLoadRamConfig = DenseLoadRamConfig(),
        sketchBytes: Int = 0
    ) throws(USearchError) -> SequenceIndex {
        let callState = CallState()
        let index = callState.slots(usearch_sequence_index_t?.none)
        let progress = callState.pass(config.progress, steps: config.progressSteps)
        try callState.pass(path) { (path) throws(USearchError) in
            try callState.pass(config.memoryDomains) { (domains) throws(USearchError) in
                var arguments = usearch_sequence_load_ram_t(
                    index: index,
                    executor: config.executor?.raw,
                    outcome: callState.outcome,
                    completion: callState.completion,
                    path: path,
                    ram: ramOptions(domains, config.memoryDomains.count),
                    cpu_class_ceiling: config.cpuClassCeiling?.raw ?? usearch_cpu_class_unknown_k,
                    shard_capacity: config.shardCapacity,
                    memory_limit: 0,
                    connectivity: config.connectivity,
                    sketch_bytes: sketchBytes,
                    values_per_key: config.valuesPerKey,
                    progress: progress
                )
                usearch_sequence_load_ram(&arguments)
            }
        }
        return try adopted(index, callState)
    }

    /// Copies a checkpoint into a new, mutable index in device memory.
    public static func loadVram(
        _ path: String,
        config: DenseLoadVramConfig = DenseLoadVramConfig(),
        sketchBytes: Int = 0
    ) throws(USearchError) -> SequenceIndex {
        let callState = CallState()
        let index = callState.slots(usearch_sequence_index_t?.none)
        let progress = callState.pass(config.progress, steps: config.progressSteps)
        try callState.pass(path) { (path) throws(USearchError) in
            try callState.pass(config.devices) { (devices) throws(USearchError) in
                var arguments = usearch_sequence_load_vram_t(
                    index: index,
                    executor: config.executor?.raw,
                    outcome: callState.outcome,
                    completion: callState.completion,
                    path: path,
                    vram: vramOptions(devices, config.devices.count),
                    gpu_class_ceiling: config.gpuClassCeiling?.raw ?? usearch_gpu_class_unknown_k,
                    shard_capacity: config.shardCapacity,
                    connectivity: config.connectivity,
                    sketch_bytes: sketchBytes,
                    values_per_key: config.valuesPerKey,
                    progress: progress
                )
                usearch_sequence_load_vram(&arguments)
            }
        }
        return try adopted(index, callState)
    }

    /// Copies a checkpoint from a buffer into a new index in host memory, as `loadRam` does a path.
    public static func loadRamBuffer(
        _ buffer: RawSpan,
        config: DenseLoadRamBufferConfig = DenseLoadRamBufferConfig(),
        sketchBytes: Int = 0
    ) throws(USearchError) -> SequenceIndex {
        let callState = CallState()
        let index = callState.slots(usearch_sequence_index_t?.none)
        let progress = callState.pass(config.progress, steps: config.progressSteps)
        try buffer.withUnsafeBytes { (bytes) throws(USearchError) in
            try callState.pass(config.memoryDomains) { (domains) throws(USearchError) in
                var arguments = usearch_sequence_load_ram_buffer_t(
                    index: index,
                    executor: config.executor?.raw,
                    outcome: callState.outcome,
                    completion: callState.completion,
                    buffer: usearch_bytes_view_t(bytes),
                    ram: ramOptions(domains, config.memoryDomains.count),
                    cpu_class_ceiling: config.cpuClassCeiling?.raw ?? usearch_cpu_class_unknown_k,
                    shard_capacity: config.shardCapacity,
                    memory_limit: 0,
                    connectivity: config.connectivity,
                    sketch_bytes: sketchBytes,
                    values_per_key: config.valuesPerKey,
                    progress: progress
                )
                usearch_sequence_load_ram_buffer(&arguments)
            }
        }
        return try adopted(index, callState)
    }

    /// Copies a checkpoint from a buffer into a new index in device memory, as `loadVram` does a
    /// path.
    public static func loadVramBuffer(
        _ buffer: RawSpan,
        config: DenseLoadVramBufferConfig = DenseLoadVramBufferConfig(),
        sketchBytes: Int = 0
    ) throws(USearchError) -> SequenceIndex {
        let callState = CallState()
        let index = callState.slots(usearch_sequence_index_t?.none)
        let progress = callState.pass(config.progress, steps: config.progressSteps)
        try buffer.withUnsafeBytes { (bytes) throws(USearchError) in
            try callState.pass(config.devices) { (devices) throws(USearchError) in
                var arguments = usearch_sequence_load_vram_buffer_t(
                    index: index,
                    executor: config.executor?.raw,
                    outcome: callState.outcome,
                    completion: callState.completion,
                    buffer: usearch_bytes_view_t(bytes),
                    vram: vramOptions(devices, config.devices.count),
                    gpu_class_ceiling: config.gpuClassCeiling?.raw ?? usearch_gpu_class_unknown_k,
                    shard_capacity: config.shardCapacity,
                    connectivity: config.connectivity,
                    sketch_bytes: sketchBytes,
                    values_per_key: config.valuesPerKey,
                    progress: progress
                )
                usearch_sequence_load_vram_buffer(&arguments)
            }
        }
        return try adopted(index, callState)
    }

    /// Serves a checkpoint in place through a memory mapping, as a read-only index.
    public static func viewRam(
        _ path: String,
        cpuClassCeiling: CPUClass? = nil
    ) throws(USearchError) -> SequenceIndex {
        let callState = CallState()
        let index = callState.slots(usearch_sequence_index_t?.none)
        try callState.pass(path) { (path) throws(USearchError) in
            var arguments = usearch_sequence_view_ram_t(
                index: index,
                outcome: callState.outcome,
                path: path,
                cpu_class_ceiling: cpuClassCeiling?.raw ?? usearch_cpu_class_unknown_k
            )
            usearch_sequence_view_ram(&arguments)
        }
        return try adopted(index, callState)
    }

    /// Serves a checkpoint in place from NVMe drives, read through the executor's submission rings,
    /// as a read-only index; `sketchBytes` sketches each fetched sequence anew, zero keeping the
    /// checkpoint's.
    public static func viewNvme(
        _ path: String,
        config: BasicViewNvmeConfig = BasicViewNvmeConfig(),
        sketchBytes: Int = 0
    ) throws(USearchError) -> SequenceIndex {
        let callState = CallState()
        let index = callState.slots(usearch_sequence_index_t?.none)
        try callState.pass(path) { (path) throws(USearchError) in
            withPaths(config.paths) { nvme in
                var arguments = usearch_sequence_view_nvme_t(
                    index: index,
                    executor: config.executor?.raw,
                    outcome: callState.outcome,
                    completion: callState.completion,
                    path: path,
                    nvme: nvme,
                    cpu_class_ceiling: config.cpuClassCeiling?.raw ?? usearch_cpu_class_unknown_k,
                    sketch_bytes: sketchBytes,
                    key_table_limit: config.keyTableLimit
                )
                usearch_sequence_view_nvme(&arguments)
            }
        }
        return try adopted(index, callState)
    }

    /// Reads a checkpoint's metric and connectivity without loading it.
    public static func metadataRead(
        _ path: String,
        executor: Executor? = nil
    ) throws(USearchError) -> SequenceMetadata {
        let callState = CallState()
        let metadata = callState.slots(SequenceMetadata())
        try callState.pass(path) { (path) throws(USearchError) in
            var arguments = usearch_sequence_metadata_read_t(
                executor: executor?.raw,
                outcome: callState.outcome,
                completion: callState.completion,
                path: path,
                metadata: metadata.pointer(to: \.raw)!
            )
            usearch_sequence_metadata_read(&arguments)
        }
        try callState.wait()
        return metadata.pointee
    }

    /// Reads the metric and connectivity a checkpoint in a buffer froze, without loading it.
    public static func metadataReadBuffer(
        _ buffer: RawSpan,
        executor: Executor? = nil
    ) throws(USearchError) -> SequenceMetadata {
        let callState = CallState()
        let metadata = callState.slots(SequenceMetadata())
        buffer.withUnsafeBytes { bytes in
            var arguments = usearch_sequence_metadata_read_buffer_t(
                executor: executor?.raw,
                outcome: callState.outcome,
                completion: callState.completion,
                buffer: usearch_bytes_view_t(bytes),
                metadata: metadata.pointer(to: \.raw)!
            )
            usearch_sequence_metadata_read_buffer(&arguments)
        }
        try callState.wait()
        return metadata.pointee
    }

    /// Adopts the handle a blocking lifecycle verb wrote, or throws its failure.
    private static func adopted(
        _ index: UnsafeMutablePointer<usearch_sequence_index_t?>,
        _ callState: CallState
    ) throws(USearchError) -> SequenceIndex {
        try callState.wait()
        return SequenceIndex(raw: try created(index))
    }

    /// The same verbs, blocking on `executor`. Binding-only: names the executor every call passes.
    public func on(_ executor: Executor) -> SequenceIndexOn { SequenceIndexOn(index: self, executor: executor) }

    /// The same verbs, submitted to `executor` and answered at once as a `Deferred`. Binding-only:
    /// names the executor and the deferred completion every call passes.
    public func deferred(_ executor: Executor) -> SequenceIndexDeferredOn {
        SequenceIndexDeferredOn(index: self, executor: executor)
    }

    /// The verbs on the calling thread.
    private var here: SequenceIndexOn { SequenceIndexOn(index: self, executor: nil) }

    /// Reserves room for a total number of entries and payload bytes, the current ones included.
    public func reserve(entries: Int, payloadBytes: Int = 0) throws(USearchError) {
        try here.reserve(entries: entries, payloadBytes: payloadBytes)
    }

    /// Erases all entries, keeping the reserved capacity and the frozen metric.
    public func clear() throws(USearchError) { try here.clear() }

    /// Reports the frozen metadata and the current counters in one call.
    public func describe() throws(USearchError) -> SequenceIndexDescription { try here.describe() }

    /// The entries stored under a key, with the extent of their bytes.
    public func count(key: Key) throws(USearchError) -> SequenceKeyStats { try here.count(key: key) }

    /// Retrieves every sequence stored under a key into `arena`, in insertion order; an absent key
    /// yields none.
    public func get(key: Key, arena: Arena) throws(USearchError) -> TapeEntries<UInt8> {
        try here.get(key: key, arena: arena)
    }

    /// Inserts byte sequences under their keys, all or nothing, visible at once.
    public func insert(
        keys: [Key],
        sequences: [[UInt8]],
        config: DenseInsertConfig = DenseInsertConfig()
    ) throws(USearchError) {
        try here.insert(keys: keys, sequences: sequences, config: config)
    }

    /// Re-selects the neighbors of every stored entry against the finished graph, healing islands.
    @discardableResult
    public func refine(config: SequenceRefineConfig = SequenceRefineConfig()) throws(USearchError) -> DenseRefineReport
    {
        try here.refine(config: config)
    }

    /// Measures how much of the graph a search reaches from the root.
    public func health() throws(USearchError) -> DenseReachability { try here.health() }

    /// Resolves byte-sequence queries into up to `wanted` matches apiece, written in `arena`.
    public func search(
        _ queries: [[UInt8]],
        wanted: Int,
        arena: Arena,
        config: DenseSearchConfig = DenseSearchConfig()
    ) throws(USearchError) -> Matches {
        try here.search(queries, wanted: wanted, arena: arena, config: config)
    }

    /// Moves the entries of `sources` into `targets`, keeping their links, then runs a round on
    /// every target that took entries: several sources gather into one, one source cuts into
    /// several. A refusal moves nothing.
    @discardableResult
    public func reshard(
        sources: [SequenceIndex],
        targets: [SequenceIndex],
        config: SequenceReshardConfig = SequenceReshardConfig()
    ) throws(USearchError) -> DenseRefineReport {
        try here.reshard(sources: sources, targets: targets, config: config)
    }

    /// Draws up to `wanted` keys around `config.focus`, or across the whole index, into `arena`.
    public func sample(
        wanted: Int,
        arena: Arena,
        config: DenseSampleConfig = DenseSampleConfig()
    ) throws(USearchError) -> DenseDraws {
        try here.sample(wanted: wanted, arena: arena, config: config)
    }

    /// Writes the index under a path: one monolith for a lone shard, or a manifest beside the
    /// parts.
    public func save(path: String, config: DenseSaveConfig = DenseSaveConfig()) throws(USearchError) {
        try here.save(path: path, config: config)
    }

    /// Writes the index into `arena`, the bytes `save(path:)` writes for a lone shard.
    public func saveBuffer(
        arena: Arena,
        config: DenseSaveBufferConfig = DenseSaveBufferConfig()
    ) throws(USearchError) -> Monolith {
        try here.saveBuffer(arena: arena, config: config)
    }

    /// Opens a snapshot walk over the current contents; with `starts`, from those keys
    /// breadth-first.
    public func cursor(starts: [Key] = []) throws(USearchError) -> SequenceCursor {
        try SequenceCall(index: self, executor: nil, callState: CallState()).cursor(starts: starts)
    }
}

// MARK: - Receivers

/// A sequence index's verbs on an executor, each blocking until final; see `SequenceIndex`.
public struct SequenceIndexOn: Sendable {
    /// The index every verb addresses.
    let index: SequenceIndex
    /// The executor every verb runs on, or nil for the calling thread.
    let executor: Executor?

    /// Runs one verb, blocking until it is final.
    private func run<Value>(
        _ verb: (SequenceCall) throws(USearchError) -> Submission<Value>
    ) throws(USearchError) -> Value {
        try verb(SequenceCall(index: index, executor: executor, callState: CallState())).wait()
    }

    /// Reserves room for a total number of entries and payload bytes.
    public func reserve(entries: Int, payloadBytes: Int = 0) throws(USearchError) {
        try run { (call) throws(USearchError) in try call.reserve(entries, payloadBytes) }
    }

    /// Erases all entries.
    public func clear() throws(USearchError) { try run { (call) throws(USearchError) in try call.clear() } }

    /// Reports the frozen metadata and the current counters.
    public func describe() throws(USearchError) -> SequenceIndexDescription {
        try run { (call) throws(USearchError) in try call.describe() }
    }

    /// The entries stored under a key, with the extent of their bytes.
    public func count(key: Key) throws(USearchError) -> SequenceKeyStats {
        try run { (call) throws(USearchError) in try call.count(key) }
    }

    /// Retrieves every sequence stored under a key into `arena`.
    public func get(key: Key, arena: Arena) throws(USearchError) -> TapeEntries<UInt8> {
        try run { (call) throws(USearchError) in try call.get(key, arena: arena) }
    }

    /// Inserts byte sequences under their keys, all or nothing.
    public func insert(
        keys: [Key],
        sequences: [[UInt8]],
        config: DenseInsertConfig = DenseInsertConfig()
    ) throws(USearchError) {
        try run { (call) throws(USearchError) in try call.insert(keys, sequences, config: config) }
    }

    /// Re-selects the neighbors of every stored entry, healing islands.
    @discardableResult
    public func refine(config: SequenceRefineConfig = SequenceRefineConfig()) throws(USearchError) -> DenseRefineReport
    {
        try run { (call) throws(USearchError) in try call.refine(config: config) }
    }

    /// Measures how much of the graph a search reaches from the root.
    public func health() throws(USearchError) -> DenseReachability {
        try run { (call) throws(USearchError) in try call.health() }
    }

    /// Resolves byte-sequence queries into up to `wanted` matches apiece.
    public func search(
        _ queries: [[UInt8]],
        wanted: Int,
        arena: Arena,
        config: DenseSearchConfig = DenseSearchConfig()
    ) throws(USearchError) -> Matches {
        try run { (call) throws(USearchError) in try call.search(queries, wanted: wanted, arena: arena, config: config)
        }
    }

    /// Moves the entries of `sources` into `targets`, then runs a round on every target that took
    /// entries.
    @discardableResult
    public func reshard(
        sources: [SequenceIndex],
        targets: [SequenceIndex],
        config: SequenceReshardConfig = SequenceReshardConfig()
    ) throws(USearchError) -> DenseRefineReport {
        try run { (call) throws(USearchError) in try call.reshard(sources: sources, targets: targets, config: config) }
    }

    /// Closes a live refine plan, or leaves it live when refused.
    @discardableResult
    public func finish(_ plan: SequenceRefinePlan) throws(USearchError) -> DenseRefineReport {
        try run { (call) throws(USearchError) in try call.finish(plan) }
    }

    /// Closes a live reshard plan, or leaves it live when refused.
    @discardableResult
    public func finish(_ plan: SequenceReshardPlan) throws(USearchError) -> DenseRefineReport {
        try run { (call) throws(USearchError) in try call.finish(plan) }
    }

    /// Draws up to `wanted` keys into `arena`.
    public func sample(
        wanted: Int,
        arena: Arena,
        config: DenseSampleConfig = DenseSampleConfig()
    ) throws(USearchError) -> DenseDraws {
        try run { (call) throws(USearchError) in try call.sample(wanted: wanted, arena: arena, config: config) }
    }

    /// Writes the index under a path.
    public func save(path: String, config: DenseSaveConfig = DenseSaveConfig()) throws(USearchError) {
        try run { (call) throws(USearchError) in try call.save(path, config: config) }
    }

    /// Writes the index into `arena`.
    public func saveBuffer(
        arena: Arena,
        config: DenseSaveBufferConfig = DenseSaveBufferConfig()
    ) throws(USearchError) -> Monolith {
        try run { (call) throws(USearchError) in try call.saveBuffer(arena: arena, config: config) }
    }

}

/// A sequence index's verbs submitted to an executor, each answering a `Deferred` at once; see
/// `SequenceIndex` and `DenseIndexDeferredOn`, whose viewing rules these follow.
public struct SequenceIndexDeferredOn: Sendable {
    /// The index every verb addresses.
    let index: SequenceIndex
    /// The executor every verb is submitted to.
    let executor: Executor

    /// Submits one verb, whose call state its `Deferred` keeps until final.
    private func submit<Value>(
        _ verb: (SequenceCall) throws(USearchError) -> Submission<Value>
    ) throws(USearchError) -> Deferred<Value> {
        Deferred(
            try verb(
                SequenceCall(index: index, executor: executor, callState: CallState(usearch_completion_deferred_k))
            )
        )
    }

    /// Reserves room for a total number of entries and payload bytes.
    public func reserve(entries: Int, payloadBytes: Int = 0) throws(USearchError) -> Deferred<Void> {
        try submit { (call) throws(USearchError) in try call.reserve(entries, payloadBytes) }
    }

    /// Erases all entries.
    public func clear() throws(USearchError) -> Deferred<Void> {
        try submit { (call) throws(USearchError) in try call.clear() }
    }

    /// Reports the frozen metadata and the current counters.
    public func describe() throws(USearchError) -> Deferred<SequenceIndexDescription> {
        try submit { (call) throws(USearchError) in try call.describe() }
    }

    /// The entries stored under a key, with the extent of their bytes.
    public func count(key: Key) throws(USearchError) -> Deferred<SequenceKeyStats> {
        try submit { (call) throws(USearchError) in try call.count(key) }
    }

    /// Retrieves every sequence stored under a key into `arena`.
    public func get(key: Key, arena: Arena) throws(USearchError) -> Deferred<TapeEntries<UInt8>> {
        try submit { (call) throws(USearchError) in try call.get(key, arena: arena) }
    }

    /// Inserts byte sequences under their keys, all or nothing.
    public func insert(
        keys: [Key],
        sequences: [[UInt8]],
        config: DenseInsertConfig = DenseInsertConfig()
    ) throws(USearchError) -> Deferred<Void> {
        try submit { (call) throws(USearchError) in try call.insert(keys, sequences, config: config) }
    }

    /// Re-selects the neighbors of every stored entry, healing islands.
    public func refine(
        config: SequenceRefineConfig = SequenceRefineConfig()
    ) throws(USearchError) -> Deferred<DenseRefineReport> {
        try submit { (call) throws(USearchError) in try call.refine(config: config) }
    }

    /// Measures how much of the graph a search reaches from the root.
    public func health() throws(USearchError) -> Deferred<DenseReachability> {
        try submit { (call) throws(USearchError) in try call.health() }
    }

    /// Resolves byte-sequence queries into up to `wanted` matches apiece.
    public func search(
        _ queries: [[UInt8]],
        wanted: Int,
        arena: Arena,
        config: DenseSearchConfig = DenseSearchConfig()
    ) throws(USearchError) -> Deferred<Matches> {
        try submit { (call) throws(USearchError) in
            try call.search(queries, wanted: wanted, arena: arena, config: config)
        }
    }

    /// Moves the entries of `sources` into `targets`, then runs a round on every target that took
    /// entries.
    public func reshard(
        sources: [SequenceIndex],
        targets: [SequenceIndex],
        config: SequenceReshardConfig = SequenceReshardConfig()
    ) throws(USearchError) -> Deferred<DenseRefineReport> {
        try submit { (call) throws(USearchError) in
            try call.reshard(sources: sources, targets: targets, config: config)
        }
    }

    /// Closes a live refine plan, or leaves it live when refused.
    public func finish(_ plan: SequenceRefinePlan) throws(USearchError) -> Deferred<DenseRefineReport> {
        try submit { (call) throws(USearchError) in try call.finish(plan) }
    }

    /// Closes a live reshard plan, or leaves it live when refused.
    public func finish(_ plan: SequenceReshardPlan) throws(USearchError) -> Deferred<DenseRefineReport> {
        try submit { (call) throws(USearchError) in try call.finish(plan) }
    }

    /// Draws up to `wanted` keys into `arena`.
    public func sample(
        wanted: Int,
        arena: Arena,
        config: DenseSampleConfig = DenseSampleConfig()
    ) throws(USearchError) -> Deferred<DenseDraws> {
        try submit { (call) throws(USearchError) in try call.sample(wanted: wanted, arena: arena, config: config) }
    }

    /// Writes the index under a path.
    public func save(path: String, config: DenseSaveConfig = DenseSaveConfig()) throws(USearchError) -> Deferred<Void> {
        try submit { (call) throws(USearchError) in try call.save(path, config: config) }
    }

    /// Writes the index into `arena`.
    public func saveBuffer(
        arena: Arena,
        config: DenseSaveBufferConfig = DenseSaveBufferConfig()
    ) throws(USearchError) -> Deferred<Monolith> {
        try submit { (call) throws(USearchError) in try call.saveBuffer(arena: arena, config: config) }
    }
}

// MARK: - Calls

/// The index, executor and call state one verb lowers into its argument structure, and the one
/// place each sequence verb is written.
struct SequenceCall {
    /// The index the call addresses.
    let index: SequenceIndex
    /// The executor the call runs on, or nil for the calling thread.
    let executor: Executor?
    /// Where the call's outcome and slots live until it is final.
    let callState: CallState

    /// Whether the call blocks or returns once submitted.
    private var completion: usearch_completion_t { callState.completion }

    func reserve(_ entries: Int, _ payloadBytes: Int) throws(USearchError) -> Submission<Void> {
        var arguments = usearch_sequence_reserve_t(
            index: index.raw,
            executor: executor?.raw,
            outcome: callState.outcome,
            completion: completion,
            entries: entries,
            payload_bytes: payloadBytes
        )
        usearch_sequence_reserve(&arguments)
        return try callState.submitted()
    }

    func clear() throws(USearchError) -> Submission<Void> {
        var arguments = usearch_sequence_clear_t(
            index: index.raw,
            executor: executor?.raw,
            outcome: callState.outcome,
            completion: completion
        )
        usearch_sequence_clear(&arguments)
        return try callState.submitted()
    }

    func describe() throws(USearchError) -> Submission<SequenceIndexDescription> {
        let description = callState.slots(SequenceIndexDescription())
        var arguments = usearch_sequence_describe_t(
            index: index.raw,
            executor: executor?.raw,
            outcome: callState.outcome,
            completion: completion,
            description: description.pointer(to: \.raw)!
        )
        usearch_sequence_describe(&arguments)
        return try callState.submitted(description)
    }

    func count(_ key: Key) throws(USearchError) -> Submission<SequenceKeyStats> {
        let stats = callState.slots(SequenceKeyStats())
        var arguments = usearch_sequence_count_t(
            index: index.raw,
            executor: executor?.raw,
            outcome: callState.outcome,
            completion: completion,
            key: key.raw,
            key_stats: stats.pointer(to: \.raw)!
        )
        usearch_sequence_count(&arguments)
        return try callState.submitted(stats)
    }

    func get(_ key: Key, arena: Arena) throws(USearchError) -> Submission<TapeEntries<UInt8>> {
        try arena.serves(executor)
        let entries = callState.slots(TapeEntries<UInt8>(arena: ArenaWrite(arena), endIndex: 0, valuesPerElement: 1))
        var arguments = usearch_sequence_get_t(
            index: index.raw,
            executor: executor?.raw,
            outcome: callState.outcome,
            completion: completion,
            key: key.raw,
            sequences: entries.pointer(to: \.tape)!,
            written: entries.pointer(to: \.endIndex)!,
            arena: arena.raw
        )
        usearch_sequence_get(&arguments)
        return try callState.submitted(entries)
    }

    func insert(
        _ keys: [Key],
        _ sequences: [[UInt8]],
        config: DenseInsertConfig
    ) throws(USearchError) -> Submission<Void> {
        // The key run holds no count of its own, so only this side can see it disagree.
        guard keys.count == sequences.count else {
            throw USearchError(status: .shapeMismatch, message: "the key count does not match the sequence count")
        }
        callState.stats = config.stats
        let progress = callState.pass(config.progress, steps: config.progressSteps)
        try callState.pass(keys) { (keys) throws(USearchError) in
            try callState.pass(tape: sequences, valuesPerElement: 1) { (tape) throws(USearchError) in
                var arguments = usearch_sequence_insert_t(
                    index: index.raw,
                    executor: executor?.raw,
                    outcome: callState.outcome,
                    completion: completion,
                    count: sequences.count,
                    keys: keysView(keys),
                    sequences: tape,
                    expansion_factor: config.expansionFactor,
                    progress: progress,
                    stats: config.stats?.raw
                )
                usearch_sequence_insert(&arguments)
            }
        }
        return try callState.submitted()
    }

    func refine(config: SequenceRefineConfig) throws(USearchError) -> Submission<DenseRefineReport> {
        callState.stats = config.stats
        callState.plan = config.plan
        try CallState.requireFinal(config.plan?.opener)
        if let plan = config.plan, plan.raw.pointee.handle == nil {
            plan.opener = callState
            plan.index = index
            plan.executor = executor
        }
        let report = callState.slots(DenseRefineReport())
        var arguments = usearch_sequence_refine_t(
            index: index.raw,
            executor: executor?.raw,
            outcome: callState.outcome,
            completion: completion,
            report: report.pointer(to: \.raw)!,
            refine: config.options,
            progress: callState.pass(config.progress, steps: config.progressSteps),
            stats: config.stats?.raw,
            plan: config.plan?.raw.pointer(to: \.handle),
            phase: config.plan?.raw.pointer(to: \.phase.raw)
        )
        usearch_sequence_refine(&arguments)
        return try callState.submitted(report)
    }

    func finish(_ plan: SequenceRefinePlan) throws(USearchError) -> Submission<DenseRefineReport> {
        callState.plan = plan
        try CallState.requireFinal(plan.opener)
        let report = callState.slots(DenseRefineReport())
        var arguments = usearch_sequence_refine_plan_finish_t(
            index: index.raw,
            executor: executor?.raw,
            outcome: callState.outcome,
            completion: completion,
            plan: plan.raw.pointee.handle,
            report: report.pointer(to: \.raw)!
        )
        usearch_sequence_refine_plan_finish(&arguments)
        return try callState.submitted(report)
    }

    func health() throws(USearchError) -> Submission<DenseReachability> {
        let reachability = callState.slots(DenseReachability())
        var arguments = usearch_sequence_health_t(
            index: index.raw,
            executor: executor?.raw,
            outcome: callState.outcome,
            completion: completion,
            reachability: reachability.pointer(to: \.raw)!
        )
        usearch_sequence_health(&arguments)
        return try callState.submitted(reachability)
    }

    func search(
        _ queries: [[UInt8]],
        wanted: Int,
        arena: Arena,
        config: DenseSearchConfig
    ) throws(USearchError) -> Submission<Matches> {
        callState.stats = config.stats
        try arena.serves(executor)
        let matches = callState.slots(Matches(arena: ArenaWrite(arena), endIndex: queries.count))
        try callState.pass(tape: queries, valuesPerElement: 1) { (tape) throws(USearchError) in
            var arguments = usearch_sequence_search_t(
                index: index.raw,
                executor: executor?.raw,
                outcome: callState.outcome,
                completion: completion,
                count: queries.count,
                queries: tape,
                matches: matches.pointer(to: \.view)!,
                arena: arena.raw,
                wanted: wanted,
                expansion_factor: config.expansionFactor,
                traversal: config.traversal.raw,
                predicate: callState.pass(config.predicate),
                hints: nil,
                progress: callState.pass(config.progress, steps: config.progressSteps),
                stats: config.stats?.raw
            )
            usearch_sequence_search(&arguments)
        }
        return try callState.submitted(matches)
    }

    func reshard(
        sources: [SequenceIndex],
        targets: [SequenceIndex],
        config: SequenceReshardConfig
    ) throws(USearchError) -> Submission<DenseRefineReport> {
        callState.sources = sources
        callState.targets = targets
        callState.stats = config.stats
        callState.plan = config.plan
        try CallState.requireFinal(config.plan?.opener)
        if let plan = config.plan, plan.raw.pointee.handle == nil {
            plan.opener = callState
            plan.sources = sources
            plan.targets = targets
            plan.executor = executor
        }
        let report = callState.slots(DenseRefineReport())
        var arguments = usearch_sequence_reshard_t(
            sources_count: sources.count,
            sources: callState.copied(sources.map { Optional($0.raw) }),
            targets_count: targets.count,
            targets: callState.copied(targets.map { Optional($0.raw) }),
            executor: executor?.raw,
            outcome: callState.outcome,
            completion: completion,
            report: report.pointer(to: \.raw)!,
            refine: config.options,
            seed: config.seed,
            progress: callState.pass(config.progress, steps: config.progressSteps),
            stats: config.stats?.raw,
            plan: config.plan?.raw.pointer(to: \.handle),
            phase: config.plan?.raw.pointer(to: \.phase.raw)
        )
        usearch_sequence_reshard(&arguments)
        return try callState.submitted(report)
    }

    func finish(_ plan: SequenceReshardPlan) throws(USearchError) -> Submission<DenseRefineReport> {
        callState.plan = plan
        try CallState.requireFinal(plan.opener)
        let report = callState.slots(DenseRefineReport())
        var arguments = usearch_sequence_reshard_plan_finish_t(
            executor: executor?.raw,
            outcome: callState.outcome,
            completion: completion,
            plan: plan.raw.pointee.handle,
            report: report.pointer(to: \.raw)!
        )
        usearch_sequence_reshard_plan_finish(&arguments)
        return try callState.submitted(report)
    }

    func sample(wanted: Int, arena: Arena, config: DenseSampleConfig) throws(USearchError) -> Submission<DenseDraws> {
        // The call reads one count for both, so only this side can see the keys and places
        // disagree.
        guard config.shownCoordinates.count == 3 * config.shown.count else {
            throw USearchError(status: .shapeMismatch, message: "the shown keys need three coordinates apiece")
        }
        callState.stats = config.stats
        try arena.serves(executor)
        let draws = callState.slots(DenseDraws(arena: ArenaWrite(arena)))
        let progress = callState.pass(config.progress, steps: config.progressSteps)
        try callState.pass(config.shown) { (shown) throws(USearchError) in
            try callState.pass(config.focus) { (focus) throws(USearchError) in
                try callState.pass(config.shownCoordinates) { (shownCoordinates) throws(USearchError) in
                    var arguments = usearch_sequence_sample_t(
                        index: index.raw,
                        executor: executor?.raw,
                        outcome: callState.outcome,
                        completion: completion,
                        shown_count: config.shown.count,
                        shown: keysView(shown),
                        shown_coordinates: shownPlaces(shownCoordinates),
                        focus_count: config.focus.count,
                        focus: keysView(focus),
                        keys: draws.pointer(to: \.drawnKeys)!,
                        entry_ordinals: draws.pointer(to: \.entryOrdinals)!,
                        parents: draws.pointer(to: \.drawnParents)!,
                        coordinates: draws.pointer(to: \.drawnCoordinates)!,
                        written: draws.pointer(to: \.count)!,
                        arena: arena.raw,
                        wanted: wanted,
                        seed: config.seed,
                        expansion_factor: config.expansionFactor,
                        progress: progress,
                        stats: config.stats?.raw
                    )
                    usearch_sequence_sample(&arguments)
                }
            }
        }
        return try callState.submitted(draws)
    }

    func save(_ path: String, config: DenseSaveConfig) throws(USearchError) -> Submission<Void> {
        let progress = callState.pass(config.progress, steps: config.progressSteps)
        try callState.pass(path) { (path) throws(USearchError) in
            var arguments = usearch_sequence_save_t(
                index: index.raw,
                executor: executor?.raw,
                outcome: callState.outcome,
                completion: completion,
                path: path,
                progress: progress
            )
            usearch_sequence_save(&arguments)
        }
        return try callState.submitted()
    }

    func saveBuffer(arena: Arena, config: DenseSaveBufferConfig) throws(USearchError) -> Submission<Monolith> {
        try arena.serves(executor)
        let monolith = callState.slots(Monolith(arena: ArenaWrite(arena)))
        var arguments = usearch_sequence_save_buffer_t(
            index: index.raw,
            executor: executor?.raw,
            outcome: callState.outcome,
            completion: completion,
            monolith: monolith.pointer(to: \.monolith)!,
            arena: arena.raw,
            progress: callState.pass(config.progress, steps: config.progressSteps)
        )
        usearch_sequence_save_buffer(&arguments)
        return try callState.submitted(monolith)
    }

    func cursor(starts: [Key]) throws(USearchError) -> SequenceCursor {
        let cursor = callState.slots(usearch_sequence_cursor_t?.none)
        try callState.pass(starts) { (run) throws(USearchError) in
            var arguments = usearch_sequence_cursor_init_t(
                index: index.raw,
                executor: nil,
                outcome: callState.outcome,
                starts_count: starts.count,
                starts: UnsafeRawPointer(run)?.assumingMemoryBound(to: usearch_key_t.self),
                cursor: cursor
            )
            usearch_sequence_cursor_init(&arguments)
        }
        try callState.wait()
        return SequenceCursor(raw: try created(cursor), index: index)
    }
}

// MARK: - Cursors

/// A snapshot walk over a sequence index's contents; see `DenseCursor`, whose rules it follows.
public final class SequenceCursor {
    /// The native handle, released by `deinit` and never reassigned.
    private let raw: usearch_sequence_cursor_t
    /// The index the walk covers, held so the cursor cannot outlive it.
    private let index: SequenceIndex

    init(raw: usearch_sequence_cursor_t, index: SequenceIndex) {
        self.raw = raw
        self.index = index
    }

    deinit { usearch_sequence_cursor_free(raw) }

    /// Copies up to `wanted` next keys into `arena`; an empty batch means the walk is exhausted.
    public func next(wanted: Int, arena: Arena) throws(USearchError) -> DenseKeys {
        try pull(wanted, false, arena, nil).keys
    }

    /// Copies up to `wanted` next keys into `arena`, each with the keys it links to.
    public func nextLinks(wanted: Int, arena: Arena) throws(USearchError) -> (keys: DenseKeys, links: DenseLinks) {
        let (keys, links) = try pull(wanted, true, arena, nil)
        return (keys, DenseLinks(arena: keys.arena, links: links, endIndex: keys.count))
    }

    /// The receiver whose pulls block on `executor`, named again for every pull. Binding-only.
    public func on(_ executor: Executor) -> SequenceCursorOn { SequenceCursorOn(cursor: self, executor: executor) }

    /// Advances the walk by one batch on `executor`, or the calling thread when nil, exporting each
    /// entry's links only when `linked` asks.
    fileprivate func pull(
        _ wanted: Int,
        _ linked: Bool,
        _ arena: Arena,
        _ executor: Executor?
    ) throws(USearchError) -> (keys: DenseKeys, links: usearch_keys_tape_view_t) {
        let callState = CallState()
        try arena.serves(executor)
        let keys = callState.slots(DenseKeys(arena: ArenaWrite(arena), endIndex: 0))
        let links = callState.slots(usearch_keys_tape_view_t())
        var arguments = usearch_sequence_cursor_next_t(
            index: index.raw,
            executor: executor?.raw,
            outcome: callState.outcome,
            completion: callState.completion,
            cursor: raw,
            keys: keys.pointer(to: \.keys)!,
            links: linked ? links : nil,
            written: keys.pointer(to: \.endIndex)!,
            arena: arena.raw,
            wanted: wanted
        )
        usearch_sequence_cursor_next(&arguments)
        try callState.wait()
        return (keys.pointee, links.pointee)
    }
}

/// A cursor's pulls blocking on one executor, as `SequenceCursor.on(_:)` makes them. Binding-only.
public struct SequenceCursorOn {
    /// The cursor the pulls advance.
    let cursor: SequenceCursor
    /// The executor every pull blocks on.
    let executor: Executor

    /// Copies up to `wanted` next keys into `arena` on the executor; an empty batch means the walk
    /// is exhausted.
    public func next(wanted: Int, arena: Arena) throws(USearchError) -> DenseKeys {
        try cursor.pull(wanted, false, arena, executor).keys
    }

    /// Copies up to `wanted` next keys into `arena` on the executor, with the keys each links to.
    public func nextLinks(wanted: Int, arena: Arena) throws(USearchError) -> (keys: DenseKeys, links: DenseLinks) {
        let (keys, links) = try cursor.pull(wanted, true, arena, executor)
        return (keys, DenseLinks(arena: keys.arena, links: links, endIndex: keys.count))
    }
}
