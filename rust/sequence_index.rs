//! Sequence Search over byte strings, UTF-8 text, DNA, RNA and proteins, under global alignment,
//! window containment and shifted overlap.
//!
//! Sequences cross as one [`TapeView`]: their bytes end to end, and one more offset than entries,
//! as an Apache Arrow `Binary` or `LargeBinary` column lays them out. Every verb comes from
//! [`SequenceVerbs`], written once over the receiver: a [`SequenceIndex`] blocks on the calling
//! thread, `index.on(&executor)` blocks on an executor, and `index.deferred(&executor)` answers a
//! [`Deferred`](crate::Deferred) from the same verbs given owned arguments.
//!
//! File: rust/sequence_index.rs
//! Author: Ash Vardanian
//! Date: November 16, 2026

// The C mirror keeps the C spelling of every name.
#![allow(non_camel_case_types)]

use core::borrow::{Borrow, BorrowMut};
use core::ffi::{c_char, c_int, c_void};
use core::fmt;
use core::marker::PhantomData;
use core::ops::Deref;
use core::ptr;
use core::str::FromStr;
use std::path::Path;

use crate::dense_index::{
    DenseBatch, DenseReachability, DenseSampleConfig, DenseSaveBufferConfig, DenseSaveConfig, DenseTraversalStats,
    Monolith, RefineReport, Sample, usearch_phase_progress_t, usearch_reachability_t, usearch_refine_options_t,
    usearch_refine_report_t, usearch_traversal_stats_t,
};
use crate::types::{
    Accepts, Arena, Blocking, CPUClass, Calling, Completion, DType, Deferring, Error, Executor, GPUClass, Handles, Key,
    Matches, On, PhaseProgress, Predicate, Progress, ReshardHandles, Result, Status, Tape, TapeOffset, TapeView,
    Traversal, check, fail, lower_predicate, lower_progress, nvme_options, output_slot, path_view, path_views,
    ram_options, read_named, spelling, usearch_arena_t, usearch_bytes_view_t, usearch_completion_blocking_k,
    usearch_completion_t, usearch_cpu_class_t, usearch_executor_t, usearch_gpu_class_t, usearch_key_t,
    usearch_keys_tape_view_t, usearch_keys_view_t, usearch_load_path_name, usearch_load_path_t, usearch_matches_view_t,
    usearch_nvme_options_t, usearch_outcome_t, usearch_predicate_t, usearch_progress_t, usearch_ram_options_t,
    usearch_rows_view_t, usearch_status_t, usearch_tape_view_t, usearch_traversal_t, usearch_vram_options_t,
    vram_options,
};

// region: Raw Declarations

pub type usearch_sequence_index_t = *mut c_void;
pub type usearch_sequence_cursor_t = *mut c_void;
pub type usearch_sequence_refine_plan_t = *mut c_void;
pub type usearch_sequence_reshard_plan_t = *mut c_void;
pub type usearch_sequence_metric_t = c_int;

pub type usearch_sequence_costs_t = SequenceCosts<'static>;

#[repr(C)]
pub struct usearch_sequence_init_ram_t {
    pub index: *mut usearch_sequence_index_t,
    pub outcome: *mut usearch_outcome_t,
    pub metric: usearch_sequence_metric_t,
    pub costs: *const usearch_sequence_costs_t,
    pub connectivity: usize,
    pub sketch_bytes: usize,
    pub values_per_key: usize,
    pub ram: usearch_ram_options_t,
    pub cpu_class_ceiling: usearch_cpu_class_t,
    pub shard_capacity: usize,
    pub memory_limit: usize,
}

#[repr(C)]
pub struct usearch_sequence_init_vram_t {
    pub index: *mut usearch_sequence_index_t,
    pub outcome: *mut usearch_outcome_t,
    pub metric: usearch_sequence_metric_t,
    pub costs: *const usearch_sequence_costs_t,
    pub connectivity: usize,
    pub sketch_bytes: usize,
    pub values_per_key: usize,
    pub vram: usearch_vram_options_t,
    pub gpu_class_ceiling: usearch_gpu_class_t,
    pub shard_capacity: usize,
}

#[repr(C)]
pub struct usearch_sequence_load_ram_t {
    pub index: *mut usearch_sequence_index_t,
    pub executor: usearch_executor_t,
    pub outcome: *mut usearch_outcome_t,
    pub completion: usearch_completion_t,
    pub path: usearch_bytes_view_t,
    pub ram: usearch_ram_options_t,
    pub cpu_class_ceiling: usearch_cpu_class_t,
    pub shard_capacity: usize,
    pub memory_limit: usize,
    pub connectivity: usize,
    pub sketch_bytes: usize,
    pub values_per_key: usize,
    pub progress: usearch_progress_t,
}

#[repr(C)]
pub struct usearch_sequence_load_ram_buffer_t {
    pub index: *mut usearch_sequence_index_t,
    pub executor: usearch_executor_t,
    pub outcome: *mut usearch_outcome_t,
    pub completion: usearch_completion_t,
    pub buffer: usearch_bytes_view_t,
    pub ram: usearch_ram_options_t,
    pub cpu_class_ceiling: usearch_cpu_class_t,
    pub shard_capacity: usize,
    pub memory_limit: usize,
    pub connectivity: usize,
    pub sketch_bytes: usize,
    pub values_per_key: usize,
    pub progress: usearch_progress_t,
}

#[repr(C)]
pub struct usearch_sequence_load_vram_t {
    pub index: *mut usearch_sequence_index_t,
    pub executor: usearch_executor_t,
    pub outcome: *mut usearch_outcome_t,
    pub completion: usearch_completion_t,
    pub path: usearch_bytes_view_t,
    pub vram: usearch_vram_options_t,
    pub gpu_class_ceiling: usearch_gpu_class_t,
    pub shard_capacity: usize,
    pub connectivity: usize,
    pub sketch_bytes: usize,
    pub values_per_key: usize,
    pub progress: usearch_progress_t,
}

#[repr(C)]
pub struct usearch_sequence_load_vram_buffer_t {
    pub index: *mut usearch_sequence_index_t,
    pub executor: usearch_executor_t,
    pub outcome: *mut usearch_outcome_t,
    pub completion: usearch_completion_t,
    pub buffer: usearch_bytes_view_t,
    pub vram: usearch_vram_options_t,
    pub gpu_class_ceiling: usearch_gpu_class_t,
    pub shard_capacity: usize,
    pub connectivity: usize,
    pub sketch_bytes: usize,
    pub values_per_key: usize,
    pub progress: usearch_progress_t,
}

#[repr(C)]
pub struct usearch_sequence_view_ram_t {
    pub index: *mut usearch_sequence_index_t,
    pub outcome: *mut usearch_outcome_t,
    pub path: usearch_bytes_view_t,
    pub cpu_class_ceiling: usearch_cpu_class_t,
}

#[repr(C)]
pub struct usearch_sequence_view_nvme_t {
    pub index: *mut usearch_sequence_index_t,
    pub executor: usearch_executor_t,
    pub outcome: *mut usearch_outcome_t,
    pub completion: usearch_completion_t,
    pub path: usearch_bytes_view_t,
    pub nvme: usearch_nvme_options_t,
    pub cpu_class_ceiling: usearch_cpu_class_t,
    pub sketch_bytes: usize,
    pub key_table_limit: usize,
}

#[repr(C)]
pub struct usearch_sequence_reserve_t {
    pub index: usearch_sequence_index_t,
    pub executor: usearch_executor_t,
    pub outcome: *mut usearch_outcome_t,
    pub completion: usearch_completion_t,
    pub entries: usize,
    pub payload_bytes: usize,
}

#[repr(C)]
pub struct usearch_sequence_clear_t {
    pub index: usearch_sequence_index_t,
    pub executor: usearch_executor_t,
    pub outcome: *mut usearch_outcome_t,
    pub completion: usearch_completion_t,
}

#[repr(C)]
pub struct usearch_sequence_insert_t {
    pub index: usearch_sequence_index_t,
    pub executor: usearch_executor_t,
    pub outcome: *mut usearch_outcome_t,
    pub completion: usearch_completion_t,
    pub count: usize,
    pub keys: usearch_keys_view_t,
    pub sequences: usearch_tape_view_t,
    pub expansion_factor: usize,
    pub progress: usearch_progress_t,
    pub stats: *mut usearch_traversal_stats_t,
}

#[repr(C)]
pub struct usearch_sequence_refine_t {
    pub index: usearch_sequence_index_t,
    pub executor: usearch_executor_t,
    pub outcome: *mut usearch_outcome_t,
    pub completion: usearch_completion_t,
    pub report: *mut usearch_refine_report_t,
    pub refine: usearch_refine_options_t,
    pub progress: usearch_progress_t,
    pub stats: *mut usearch_traversal_stats_t,
    pub plan: *mut usearch_sequence_refine_plan_t,
    pub phase: *mut usearch_phase_progress_t,
}

#[repr(C)]
pub struct usearch_sequence_refine_plan_finish_t {
    pub index: usearch_sequence_index_t,
    pub executor: usearch_executor_t,
    pub outcome: *mut usearch_outcome_t,
    pub completion: usearch_completion_t,
    pub plan: usearch_sequence_refine_plan_t,
    pub report: *mut usearch_refine_report_t,
}

#[repr(C)]
pub struct usearch_sequence_health_t {
    pub index: usearch_sequence_index_t,
    pub executor: usearch_executor_t,
    pub outcome: *mut usearch_outcome_t,
    pub completion: usearch_completion_t,
    pub reachability: *mut usearch_reachability_t,
}

#[repr(C)]
pub struct usearch_sequence_search_t {
    pub index: usearch_sequence_index_t,
    pub executor: usearch_executor_t,
    pub outcome: *mut usearch_outcome_t,
    pub completion: usearch_completion_t,
    pub count: usize,
    pub queries: usearch_tape_view_t,
    pub matches: *mut usearch_matches_view_t,
    pub arena: usearch_arena_t,
    pub wanted: usize,
    pub expansion_factor: usize,
    pub traversal: usearch_traversal_t,
    pub predicate: usearch_predicate_t,
    pub hints: *const usearch_matches_view_t,
    pub progress: usearch_progress_t,
    pub stats: *mut usearch_traversal_stats_t,
}

pub type usearch_sequence_key_stats_t = SequenceKeyStats;

#[repr(C)]
pub struct usearch_sequence_count_t {
    pub index: usearch_sequence_index_t,
    pub executor: usearch_executor_t,
    pub outcome: *mut usearch_outcome_t,
    pub completion: usearch_completion_t,
    pub key: usearch_key_t,
    pub key_stats: *mut usearch_sequence_key_stats_t,
}

#[repr(C)]
pub struct usearch_sequence_get_t {
    pub index: usearch_sequence_index_t,
    pub executor: usearch_executor_t,
    pub outcome: *mut usearch_outcome_t,
    pub completion: usearch_completion_t,
    pub key: usearch_key_t,
    pub sequences: *mut usearch_tape_view_t,
    pub written: *mut usize,
    pub arena: usearch_arena_t,
}

#[repr(C)]
pub struct usearch_sequence_reshard_t {
    pub sources_count: usize,
    pub sources: *const usearch_sequence_index_t,
    pub targets_count: usize,
    pub targets: *const usearch_sequence_index_t,
    pub executor: usearch_executor_t,
    pub outcome: *mut usearch_outcome_t,
    pub completion: usearch_completion_t,
    pub report: *mut usearch_refine_report_t,
    pub refine: usearch_refine_options_t,
    pub seed: u64,
    pub progress: usearch_progress_t,
    pub stats: *mut usearch_traversal_stats_t,
    pub plan: *mut usearch_sequence_reshard_plan_t,
    pub phase: *mut usearch_phase_progress_t,
}

#[repr(C)]
pub struct usearch_sequence_reshard_plan_finish_t {
    pub executor: usearch_executor_t,
    pub outcome: *mut usearch_outcome_t,
    pub completion: usearch_completion_t,
    pub plan: usearch_sequence_reshard_plan_t,
    pub report: *mut usearch_refine_report_t,
}

#[repr(C)]
pub struct usearch_sequence_cursor_init_t {
    pub cursor: *mut usearch_sequence_cursor_t,
    pub outcome: *mut usearch_outcome_t,
    pub index: usearch_sequence_index_t,
    pub executor: usearch_executor_t,
    pub starts_count: usize,
    pub starts: *const usearch_key_t,
}

#[repr(C)]
pub struct usearch_sequence_cursor_next_t {
    pub cursor: usearch_sequence_cursor_t,
    pub outcome: *mut usearch_outcome_t,
    pub index: usearch_sequence_index_t,
    pub executor: usearch_executor_t,
    pub completion: usearch_completion_t,
    pub keys: *mut usearch_keys_view_t,
    pub links: *mut usearch_keys_tape_view_t,
    pub written: *mut usize,
    pub arena: usearch_arena_t,
    pub wanted: usize,
}

#[repr(C)]
pub struct usearch_sequence_sample_t {
    pub index: usearch_sequence_index_t,
    pub executor: usearch_executor_t,
    pub outcome: *mut usearch_outcome_t,
    pub completion: usearch_completion_t,
    pub shown_count: usize,
    pub shown: usearch_keys_view_t,
    pub shown_coordinates: usearch_rows_view_t,
    pub focus_count: usize,
    pub focus: usearch_keys_view_t,
    pub keys: *mut usearch_keys_view_t,
    pub entry_ordinals: *mut *const usize,
    pub parents: *mut usearch_matches_view_t,
    pub coordinates: *mut usearch_rows_view_t,
    pub written: *mut usize,
    pub arena: usearch_arena_t,
    pub wanted: usize,
    pub seed: u64,
    pub expansion_factor: usize,
    pub progress: usearch_progress_t,
    pub stats: *mut usearch_traversal_stats_t,
}

#[repr(C)]
pub struct usearch_sequence_save_t {
    pub index: usearch_sequence_index_t,
    pub executor: usearch_executor_t,
    pub outcome: *mut usearch_outcome_t,
    pub completion: usearch_completion_t,
    pub path: usearch_bytes_view_t,
    pub progress: usearch_progress_t,
}

#[repr(C)]
pub struct usearch_sequence_save_buffer_t {
    pub index: usearch_sequence_index_t,
    pub executor: usearch_executor_t,
    pub outcome: *mut usearch_outcome_t,
    pub completion: usearch_completion_t,
    pub monolith: *mut usearch_bytes_view_t,
    pub arena: usearch_arena_t,
    pub progress: usearch_progress_t,
}

pub type usearch_sequence_metadata_t = SequenceMetadata;

#[repr(C)]
pub struct usearch_sequence_metadata_read_t {
    pub executor: usearch_executor_t,
    pub outcome: *mut usearch_outcome_t,
    pub completion: usearch_completion_t,
    pub path: usearch_bytes_view_t,
    pub metadata: *mut usearch_sequence_metadata_t,
}

#[repr(C)]
pub struct usearch_sequence_metadata_read_buffer_t {
    pub executor: usearch_executor_t,
    pub outcome: *mut usearch_outcome_t,
    pub completion: usearch_completion_t,
    pub buffer: usearch_bytes_view_t,
    pub metadata: *mut usearch_sequence_metadata_t,
}

pub type usearch_sequence_index_description_t = SequenceIndexDescription;

#[repr(C)]
pub struct usearch_sequence_describe_t {
    pub index: usearch_sequence_index_t,
    pub executor: usearch_executor_t,
    pub outcome: *mut usearch_outcome_t,
    pub completion: usearch_completion_t,
    pub description: *mut usearch_sequence_index_description_t,
}

unsafe extern "C" {
    pub fn usearch_sequence_metric_name(metric: usearch_sequence_metric_t) -> *const c_char;
    pub fn usearch_sequence_metric_from_name(
        name: usearch_bytes_view_t,
        metric: *mut usearch_sequence_metric_t,
    ) -> usearch_status_t;

    pub fn usearch_sequence_init_ram(arguments: *mut usearch_sequence_init_ram_t);
    pub fn usearch_sequence_init_vram(arguments: *mut usearch_sequence_init_vram_t);
    pub fn usearch_sequence_load_ram(arguments: *mut usearch_sequence_load_ram_t);
    pub fn usearch_sequence_load_ram_buffer(arguments: *mut usearch_sequence_load_ram_buffer_t);
    pub fn usearch_sequence_load_vram(arguments: *mut usearch_sequence_load_vram_t);
    pub fn usearch_sequence_load_vram_buffer(arguments: *mut usearch_sequence_load_vram_buffer_t);
    pub fn usearch_sequence_view_ram(arguments: *mut usearch_sequence_view_ram_t);
    pub fn usearch_sequence_view_nvme(arguments: *mut usearch_sequence_view_nvme_t);
    pub fn usearch_sequence_free(index: usearch_sequence_index_t);

    pub fn usearch_sequence_reserve(arguments: *mut usearch_sequence_reserve_t);
    pub fn usearch_sequence_clear(arguments: *mut usearch_sequence_clear_t);
    pub fn usearch_sequence_insert(arguments: *mut usearch_sequence_insert_t);
    pub fn usearch_sequence_refine(arguments: *mut usearch_sequence_refine_t);
    pub fn usearch_sequence_refine_plan_finish(arguments: *mut usearch_sequence_refine_plan_finish_t);
    pub fn usearch_sequence_refine_plan_free(plan: usearch_sequence_refine_plan_t);
    pub fn usearch_sequence_health(arguments: *mut usearch_sequence_health_t);
    pub fn usearch_sequence_search(arguments: *mut usearch_sequence_search_t);
    pub fn usearch_sequence_count(arguments: *mut usearch_sequence_count_t);
    pub fn usearch_sequence_get(arguments: *mut usearch_sequence_get_t);
    pub fn usearch_sequence_reshard(arguments: *mut usearch_sequence_reshard_t);
    pub fn usearch_sequence_reshard_plan_finish(arguments: *mut usearch_sequence_reshard_plan_finish_t);
    pub fn usearch_sequence_reshard_plan_free(plan: usearch_sequence_reshard_plan_t);
    pub fn usearch_sequence_sample(arguments: *mut usearch_sequence_sample_t);

    pub fn usearch_sequence_cursor_init(arguments: *mut usearch_sequence_cursor_init_t);
    pub fn usearch_sequence_cursor_next(arguments: *mut usearch_sequence_cursor_next_t);
    pub fn usearch_sequence_cursor_free(cursor: usearch_sequence_cursor_t);

    pub fn usearch_sequence_save(arguments: *mut usearch_sequence_save_t);
    pub fn usearch_sequence_save_buffer(arguments: *mut usearch_sequence_save_buffer_t);
    pub fn usearch_sequence_metadata_read(arguments: *mut usearch_sequence_metadata_read_t);
    pub fn usearch_sequence_metadata_read_buffer(arguments: *mut usearch_sequence_metadata_read_buffer_t);
    pub fn usearch_sequence_describe(arguments: *mut usearch_sequence_describe_t);
}

// endregion: Raw Declarations

// region: Geometry

/// The sequence metrics: each names what the sequences are, the form they are stored in, and the
/// score ranking them.
///
/// Every metric stores a sequence folded, and `get` returns the stored form, never the bytes an
/// insertion passed: packed class codes for a protein alignment, one class code a byte for a DNA
/// overlap, and case-folded UTF-8 for a containment.
#[repr(i32)]
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default, Hash)]
#[non_exhaustive]
pub enum SequenceMetric {
    /// Global alignment of proteins with linear gap costs: BLOSUM62 with a gap of 7 over the 20
    /// amino acids unless the index names its own [`SequenceCosts`].
    ///
    /// Both sequences are aligned end to end over the classes the costs fold bytes into, and every
    /// unaligned symbol is charged the gap cost, so a score is quadratic in time. A stored
    /// sequence reads back as its class codes, five bits apiece, little-endian behind one byte
    /// counting the slots the last bytes leave unused.
    ProteinAlignment = 1,
    /// Shifted overlap of DNA or RNA: the cost of aligning the two sequences where one slides over
    /// the other, at the shift most windows vote for, on either strand.
    ///
    /// Bytes fold into the four classes of A, C, G and T in either case, U read as T, under costs
    /// that charge a transition half a transversion and a gap of 2, unless the index names its
    /// own. The query also scores as its reverse complement, and the lower distance counts. A
    /// stored sequence reads back as its class codes, one byte apiece.
    DNAOverlap = 2,
    /// Window containment of UTF-8 text: the share of the query's distinct windows the stored side
    /// lacks, whatever the case.
    ///
    /// A text is case-folded as Unicode folds it before it is stored or scored, which may lengthen
    /// it up to three times. Asymmetric, and exact at every radius. A stored text reads back
    /// folded. Takes no costs.
    #[default]
    UTF8Containment = 3,
}

impl SequenceMetric {
    fn from_raw(value: usearch_sequence_metric_t) -> Option<Self> {
        let metric = match value {
            1 => SequenceMetric::ProteinAlignment,
            2 => SequenceMetric::DNAOverlap,
            3 => SequenceMetric::UTF8Containment,
            _ => return None,
        };
        Some(metric)
    }
}

impl fmt::Display for SequenceMetric {
    /// Writes the metric's name, which `from_str` reads back.
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(spelling(usearch_sequence_metric_name, *self as c_int))
    }
}

impl FromStr for SequenceMetric {
    type Err = Error;

    /// Reads a metric back from the name `Display` writes, refusing any other.
    fn from_str(text: &str) -> Result<Self> {
        read_named(text, usearch_sequence_metric_from_name, SequenceMetric::from_raw)
    }
}

/// How alike two bytes are and the cost of leaving one unaligned, where an index scores by other
/// costs than its metric's own. The similarities fold bytes into at most 32 classes, and a
/// checkpoint records the classes and costs, so loads and views take none. A DNA overlap needs
/// costs folding bytes into exactly the four classes of A, C, G and T.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct SequenceCosts<'tables> {
    /// Signed similarities of every raw byte against every raw byte, row-major, so `A` against `C`
    /// sits at `[b'A'][b'C']`.
    pub similarities: Option<&'tables [[i8; 256]; 256]>,
    /// Cost of one unaligned symbol.
    pub gap: i8,
}

/// The pointer a call reads `costs` through, null for the metric's own.
fn costs_pointer(costs: Option<&SequenceCosts>) -> *const usearch_sequence_costs_t {
    costs.map_or(ptr::null(), |costs| ptr::from_ref(costs).cast())
}

/// Construction options of a sequence index; [`SequenceIndex::init_ram`] and
/// [`SequenceIndex::init_vram`] both take it.
#[derive(Clone, Debug, Default)]
pub struct SequenceOptions<'options> {
    /// What the sequences are and the score ranking every pair.
    pub metric: SequenceMetric,
    /// The costs to score by; `None` for the metric's own, and refused for
    /// [`SequenceMetric::UTF8Containment`].
    pub costs: Option<SequenceCosts<'options>>,
    /// Graph links per node; zero derives it.
    pub connectivity: usize,
    /// Bytes of the sketch in front of each stored sequence, a multiple of four; zero takes the
    /// metric's default, and [`SequenceMetric::DNAOverlap`] keeps none.
    pub sketch_bytes: usize,
    /// Upper bound on entries sharing one key; zero is unbounded.
    pub values_per_key: usize,
    /// Entries one shard holds before the index opens another; zero derives it.
    pub shard_capacity: usize,
    /// The newest class dispatch may pick, intersected with what the machine runs, so a class the
    /// machine lacks narrows rather than refuses; `None` means no ceiling.
    pub cpu_class_ceiling: Option<CPUClass>,
    /// The newest class dispatch may pick on the devices; `None` means no ceiling.
    pub gpu_class_ceiling: Option<GPUClass>,
}

/// The kind and graph a checkpoint froze - everything a reader learns without opening it.
#[repr(C)]
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default, Hash)]
#[non_exhaustive]
pub struct SequenceMetadata {
    /// The metric the checkpoint scores with.
    pub metric: SequenceMetric,
    /// Connections per node the graph was built with.
    pub connectivity: usize,
    /// Classes the recorded costs folded bytes into; zero for a containment.
    pub classes: usize,
    /// Bytes of the sketch in front of each stored sequence; zero when the metric keeps none.
    pub sketch_bytes: usize,
}

/// A live index's frozen metadata and current counters, each read once, so under concurrent
/// insertions they may come from slightly different moments.
#[repr(C)]
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default, Hash)]
#[non_exhaustive]
pub struct SequenceIndexDescription {
    /// The frozen metric and connectivity, as a checkpoint reports them.
    pub metadata: SequenceMetadata,
    /// Stored entries.
    pub size: usize,
    /// Entries hosted without growing again.
    pub capacity: usize,
    /// Bytes the handle holds, payload storage included; traversal scratch is the executor's.
    pub memory_usage: usize,
    /// The CPU class dispatch picked, read by [`SequenceIndexDescription::cpu_class`].
    cpu_class: usearch_cpu_class_t,
    /// The GPU class dispatch picked, read by [`SequenceIndexDescription::gpu_class`].
    gpu_class: usearch_gpu_class_t,
    /// Live shards.
    pub shards_count: usize,
    /// How the last load read the parts, spelled by [`SequenceIndexDescription::load_path`].
    load_path: usearch_load_path_t,
}

impl SequenceIndexDescription {
    /// The CPU class dispatch picked on this machine; `None` for a device index.
    pub fn cpu_class(&self) -> Option<CPUClass> {
        CPUClass::from_raw(self.cpu_class)
    }

    /// The GPU class dispatch picked on the index's devices; `None` for a host index.
    pub fn gpu_class(&self) -> Option<GPUClass> {
        GPUClass::from_raw(self.gpu_class)
    }

    /// How the last load from a path read the parts: "none", "host-copy" or "cufile".
    pub fn load_path(&self) -> &'static str {
        spelling(usearch_load_path_name, self.load_path)
    }
}

/// What one key holds: its entries, and their byte lengths in total and at most.
#[repr(C)]
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default, Hash)]
#[non_exhaustive]
pub struct SequenceKeyStats {
    /// Entries stored under the key; zero means the index holds none.
    pub entries: usize,
    /// Bytes across those entries.
    pub total_bytes: usize,
    /// Bytes of the longest of them.
    pub largest_bytes: usize,
}

// endregion: Geometry

// region: Configs

/// A checkpoint path and how it is copied into a new index in host memory; see
/// [`SequenceIndex::load_ram`].
pub struct SequenceLoadRAMConfig<'config> {
    /// A `.safegraphs` monolith or a `.safegraphs.json` manifest.
    pub path: &'config Path,
    /// The executor the read fans out over; `None` reads on the calling thread.
    pub executor: Option<&'config Executor>,
    /// NUMA node IDs to place the parts on; empty derives every node the process may use.
    pub memory_domains: &'config [i32],
    /// The newest class dispatch may pick, intersected with what the machine runs, so a class the
    /// machine lacks narrows rather than refuses; `None` means no ceiling.
    pub cpu_class_ceiling: Option<CPUClass>,
    /// Upper bound on entries sharing one key, which no checkpoint records; zero is unbounded.
    pub values_per_key: usize,
    /// Entries one shard holds before the index opens another; zero derives it.
    pub shard_capacity: usize,
    /// Neighbor IDs per node, at least the checkpoint's, the wider rows left for a refine to fill;
    /// zero keeps the checkpoint's.
    pub connectivity: usize,
    /// Bytes of the sketch in front of each stored sequence, a multiple of four, written afresh as
    /// the sequences load; zero keeps the checkpoint's.
    pub sketch_bytes: usize,
    /// Reports the shards placed and stops wherever it says to; a stopped load creates no index.
    pub progress: Option<Progress<'config>>,
    /// Reports the call makes at most, the last at completion; zero derives to ten.
    pub progress_steps: usize,
}

impl<'config, Location: AsRef<Path> + ?Sized> From<&'config Location> for SequenceLoadRAMConfig<'config> {
    fn from(path: &'config Location) -> Self {
        SequenceLoadRAMConfig {
            path: path.as_ref(),
            executor: None,
            memory_domains: &[],
            cpu_class_ceiling: None,
            values_per_key: 0,
            shard_capacity: 0,
            connectivity: 0,
            sketch_bytes: 0,
            progress: None,
            progress_steps: 0,
        }
    }
}

/// A checkpoint path and how it is uploaded into a new index on devices; see
/// [`SequenceIndex::load_vram`].
pub struct SequenceLoadVRAMConfig<'config> {
    /// A `.safegraphs` monolith or a `.safegraphs.json` manifest.
    pub path: &'config Path,
    /// The executor the upload fans out over; `None` reads on the calling thread.
    pub executor: Option<&'config Executor>,
    /// The newest class dispatch may pick on the devices; `None` means no ceiling.
    pub gpu_class_ceiling: Option<GPUClass>,
    /// Upper bound on entries sharing one key, which no checkpoint records; zero is unbounded.
    pub values_per_key: usize,
    /// Entries one shard holds before the index opens another; zero derives it.
    pub shard_capacity: usize,
    /// Neighbor IDs per node, at least the checkpoint's, the wider rows left for a refine to fill;
    /// zero keeps the checkpoint's.
    pub connectivity: usize,
    /// Bytes of the sketch in front of each stored sequence, a multiple of four, written afresh as
    /// the sequences load; zero keeps the checkpoint's.
    pub sketch_bytes: usize,
    /// Reports the shards placed and stops wherever it says to; a stopped load creates no index.
    pub progress: Option<Progress<'config>>,
    /// Reports the call makes at most, the last at completion; zero derives to ten.
    pub progress_steps: usize,
}

impl<'config, Location: AsRef<Path> + ?Sized> From<&'config Location> for SequenceLoadVRAMConfig<'config> {
    fn from(path: &'config Location) -> Self {
        SequenceLoadVRAMConfig {
            path: path.as_ref(),
            executor: None,
            gpu_class_ceiling: None,
            values_per_key: 0,
            shard_capacity: 0,
            connectivity: 0,
            sketch_bytes: 0,
            progress: None,
            progress_steps: 0,
        }
    }
}

/// A serialized monolith and how it is copied into a new index in host memory; see
/// [`SequenceIndex::load_ram_buffer`].
pub struct SequenceLoadRAMBufferConfig<'config> {
    /// One serialized monolith, or a manifest leading its parts.
    pub buffer: &'config [u8],
    /// The executor the read fans out over; `None` reads on the calling thread.
    pub executor: Option<&'config Executor>,
    /// NUMA node IDs to place shards on; empty derives every node the process may use.
    pub memory_domains: &'config [i32],
    /// The newest class dispatch may pick, intersected with what the machine runs, so a class the
    /// machine lacks narrows rather than refuses; `None` means no ceiling.
    pub cpu_class_ceiling: Option<CPUClass>,
    /// Upper bound on entries sharing one key, which no checkpoint records; zero is unbounded.
    pub values_per_key: usize,
    /// Entries one shard holds before the index opens another; zero derives it.
    pub shard_capacity: usize,
    /// Neighbor IDs per node, at least the checkpoint's, the wider rows left for a refine to fill;
    /// zero keeps the checkpoint's.
    pub connectivity: usize,
    /// Bytes of the sketch in front of each stored sequence, a multiple of four, written afresh as
    /// the sequences load; zero keeps the checkpoint's.
    pub sketch_bytes: usize,
    /// Reports the shards placed and stops wherever it says to; a stopped load creates no index.
    pub progress: Option<Progress<'config>>,
    /// Reports the call makes at most, the last at completion; zero derives to ten.
    pub progress_steps: usize,
}

impl<'config> From<&'config [u8]> for SequenceLoadRAMBufferConfig<'config> {
    fn from(buffer: &'config [u8]) -> Self {
        SequenceLoadRAMBufferConfig {
            buffer,
            executor: None,
            memory_domains: &[],
            cpu_class_ceiling: None,
            values_per_key: 0,
            shard_capacity: 0,
            connectivity: 0,
            sketch_bytes: 0,
            progress: None,
            progress_steps: 0,
        }
    }
}

impl<'config, Bytes: Deref<Target = [u8]>> From<&'config Bytes> for SequenceLoadRAMBufferConfig<'config> {
    fn from(bytes: &'config Bytes) -> Self {
        SequenceLoadRAMBufferConfig::from(&**bytes)
    }
}

/// A serialized monolith and how it is uploaded into a new index on devices; see
/// [`SequenceIndex::load_vram_buffer`].
pub struct SequenceLoadVRAMBufferConfig<'config> {
    /// One serialized monolith, or a manifest leading its parts.
    pub buffer: &'config [u8],
    /// The executor the upload fans out over; `None` reads on the calling thread.
    pub executor: Option<&'config Executor>,
    /// The newest class dispatch may pick on the devices; `None` means no ceiling.
    pub gpu_class_ceiling: Option<GPUClass>,
    /// Upper bound on entries sharing one key, which no checkpoint records; zero is unbounded.
    pub values_per_key: usize,
    /// Entries one shard holds before the index opens another; zero derives it.
    pub shard_capacity: usize,
    /// Neighbor IDs per node, at least the checkpoint's, the wider rows left for a refine to fill;
    /// zero keeps the checkpoint's.
    pub connectivity: usize,
    /// Bytes of the sketch in front of each stored sequence, a multiple of four, written afresh as
    /// the sequences load; zero keeps the checkpoint's.
    pub sketch_bytes: usize,
    /// Reports the shards placed and stops wherever it says to; a stopped load creates no index.
    pub progress: Option<Progress<'config>>,
    /// Reports the call makes at most, the last at completion; zero derives to ten.
    pub progress_steps: usize,
}

impl<'config> From<&'config [u8]> for SequenceLoadVRAMBufferConfig<'config> {
    fn from(buffer: &'config [u8]) -> Self {
        SequenceLoadVRAMBufferConfig {
            buffer,
            executor: None,
            gpu_class_ceiling: None,
            values_per_key: 0,
            shard_capacity: 0,
            connectivity: 0,
            sketch_bytes: 0,
            progress: None,
            progress_steps: 0,
        }
    }
}

impl<'config, Bytes: Deref<Target = [u8]>> From<&'config Bytes> for SequenceLoadVRAMBufferConfig<'config> {
    fn from(bytes: &'config Bytes) -> Self {
        SequenceLoadVRAMBufferConfig::from(&**bytes)
    }
}

/// A checkpoint path and the drives it is served from in place; see [`SequenceIndex::view_nvme`].
pub struct SequenceViewNVMEConfig<'config> {
    /// A `.safegraphs` monolith or a `.safegraphs.json` manifest.
    pub path: &'config Path,
    /// The executor the open fans out over; `None` opens on the calling thread.
    pub executor: Option<&'config Executor>,
    /// Devices or directories to serve the parts from; empty serves each where its manifest points.
    pub paths: &'config [&'config Path],
    /// The newest class dispatch may pick, intersected with what the machine runs, so a class the
    /// machine lacks narrows rather than refuses; `None` means no ceiling.
    pub cpu_class_ceiling: Option<CPUClass>,
    /// Bytes of the sketch each fetched sequence is sketched into as it lands, a multiple of four;
    /// zero keeps the checkpoint's.
    pub sketch_bytes: usize,
    /// Bytes of a key table held on the executor's memory domain, which `count`, `get`, `sample`
    /// and cursors from start keys read; zero holds none.
    pub key_table_limit: usize,
}

impl<'config, Location: AsRef<Path> + ?Sized> From<&'config Location> for SequenceViewNVMEConfig<'config> {
    fn from(path: &'config Location) -> Self {
        SequenceViewNVMEConfig {
            path: path.as_ref(),
            executor: None,
            paths: &[],
            cpu_class_ceiling: None,
            sketch_bytes: 0,
            key_table_limit: 0,
        }
    }
}

/// The sequences an insertion adds and the knobs of its walks; see [`SequenceVerbs::insert`].
pub struct SequenceInsertConfig<'config, Offset: Clone = u64, Stats = &'config mut DenseTraversalStats> {
    /// One entry per key, its bytes end to end.
    pub sequences: TapeView<'config, u8, Offset>,
    /// The breadth of the candidates the walk explores; zero derives it.
    pub expansion_factor: usize,
    /// Reports the entries inserted; every entry is claimed before the first report, so a `Break`
    /// is ignored.
    pub progress: Option<Progress<'config>>,
    /// Reports the call makes at most, the last at completion; zero derives to ten.
    pub progress_steps: usize,
    /// Where the traversal telemetry lands, overwritten by the call.
    pub stats: Option<Stats>,
}

impl<'config, Offset: Clone, Stats> From<TapeView<'config, u8, Offset>>
    for SequenceInsertConfig<'config, Offset, Stats>
{
    fn from(sequences: TapeView<'config, u8, Offset>) -> Self {
        SequenceInsertConfig { sequences, expansion_factor: 0, progress: None, progress_steps: 0, stats: None }
    }
}

/// The matches a search keeps and the knobs of its walk; see [`SequenceVerbs::search`].
pub struct SequenceSearchConfig<'config, Stats = &'config mut DenseTraversalStats> {
    /// Matches kept per query.
    pub wanted: usize,
    /// The breadth of the candidates the walk explores; zero derives it.
    pub expansion_factor: usize,
    /// Walks the graph by default; [`Traversal::Scan`] scores every entry exactly.
    pub traversal: Traversal,
    /// Admits only the keys it approves; the rest still route the walk.
    pub predicate: Option<Predicate<'config>>,
    /// Reports the queries resolved and stops wherever it says to.
    pub progress: Option<Progress<'config>>,
    /// Reports the call makes at most, the last at completion; zero derives to ten.
    pub progress_steps: usize,
    /// Where the traversal telemetry lands, overwritten by the call.
    pub stats: Option<Stats>,
}

impl<Stats> From<usize> for SequenceSearchConfig<'_, Stats> {
    fn from(wanted: usize) -> Self {
        SequenceSearchConfig {
            wanted,
            expansion_factor: 0,
            traversal: Traversal::Walk,
            predicate: None,
            progress: None,
            progress_steps: 0,
            stats: None,
        }
    }
}

/// How [`SequenceVerbs::refine`] runs; a blocking call takes its plan and reports by reference, a
/// deferred one owns them.
pub struct SequenceRefineConfig<
    'config,
    Plan = &'config mut SequenceRefinePlan<'config>,
    Stats = &'config mut DenseTraversalStats,
    Phase = &'config mut PhaseProgress,
> {
    /// The breadth of any walk beside the round; zero derives it.
    pub expansion_factor: usize,
    /// Bytes a loaded NVMe handle holds for the one part it rewrites; zero derives it.
    pub memory_limit: usize,
    /// Reports every phase's units at its barriers and stops wherever it says to.
    pub progress: Option<Progress<'config>>,
    /// Reports the call makes at most, the last at completion; zero derives to ten.
    pub progress_steps: usize,
    /// Where the traversal telemetry lands, overwritten by the call.
    pub stats: Option<Stats>,
    /// A plan a stop leaves live and the next call continues, opened when fresh; `None` runs one
    /// round to its end.
    pub plan: Option<Plan>,
    /// Where the call stopped, [`Phase::Done`](crate::Phase::Done) once its round ended.
    pub phase: Option<Phase>,
}

impl<Plan, Stats, Phase> Default for SequenceRefineConfig<'_, Plan, Stats, Phase> {
    fn default() -> Self {
        SequenceRefineConfig::with_plan(None)
    }
}

impl<'index, Stats, Phase> From<SequenceRefinePlan<'index>>
    for SequenceRefineConfig<'_, SequenceRefinePlan<'index>, Stats, Phase>
{
    /// A deferred call owning `plan`, with every other knob derived.
    fn from(plan: SequenceRefinePlan<'index>) -> Self {
        SequenceRefineConfig::with_plan(Some(plan))
    }
}

impl<Plan, Stats, Phase> SequenceRefineConfig<'_, Plan, Stats, Phase> {
    fn with_plan(plan: Option<Plan>) -> Self {
        SequenceRefineConfig {
            expansion_factor: 0,
            memory_limit: 0,
            progress: None,
            progress_steps: 0,
            stats: None,
            plan,
            phase: None,
        }
    }
}

/// The handles a reshard moves between and its knobs; see [`SequenceVerbs::reshard`].
pub struct SequenceReshardConfig<
    'config,
    Plan = &'config mut SequenceReshardPlan<'config>,
    Stats = &'config mut DenseTraversalStats,
    Phase = &'config mut PhaseProgress,
> {
    /// The handles whose entries move, each named once; a call holding a plan moves the plan's.
    pub sources: &'config [&'config SequenceIndex],
    /// The handles the entries move into, each a source itself or empty; a plan names its own.
    pub targets: &'config [&'config SequenceIndex],
    /// The breadth of any walk beside the closing rounds; zero derives it.
    pub expansion_factor: usize,
    /// Bytes a loaded NVMe target holds for the one part it rewrites; zero derives it.
    pub memory_limit: usize,
    /// Picks the part roots of a source cut among several targets.
    pub seed: u64,
    /// Reports the closing rounds' phases and stops them wherever it says to, never a move.
    pub progress: Option<Progress<'config>>,
    /// Reports the call makes at most, the last at completion; zero derives to ten.
    pub progress_steps: usize,
    /// Where the traversal telemetry lands, overwritten by the call.
    pub stats: Option<Stats>,
    /// A plan a stop leaves live and the next call continues, opened when fresh; `None` moves and
    /// runs to the end.
    pub plan: Option<Plan>,
    /// Where the call stopped, [`Phase::Done`](crate::Phase::Done) once its rounds ended.
    pub phase: Option<Phase>,
}

impl<Plan, Stats, Phase> Default for SequenceReshardConfig<'_, Plan, Stats, Phase> {
    fn default() -> Self {
        SequenceReshardConfig::with_plan(None)
    }
}

impl<'indexes, Stats, Phase> From<SequenceReshardPlan<'indexes>>
    for SequenceReshardConfig<'_, SequenceReshardPlan<'indexes>, Stats, Phase>
{
    /// A deferred call owning `plan`, naming no handle, since the plan holds its own.
    fn from(plan: SequenceReshardPlan<'indexes>) -> Self {
        SequenceReshardConfig::with_plan(Some(plan))
    }
}

impl<Plan, Stats, Phase> SequenceReshardConfig<'_, Plan, Stats, Phase> {
    fn with_plan(plan: Option<Plan>) -> Self {
        SequenceReshardConfig {
            sources: &[],
            targets: &[],
            expansion_factor: 0,
            memory_limit: 0,
            seed: 0,
            progress: None,
            progress_steps: 0,
            stats: None,
            plan,
            phase: None,
        }
    }
}

/// A refine between calls, which [`SequenceVerbs::refine_plan_finish`] closes and its
/// drop frees, finished or not.
#[derive(Debug)]
pub struct SequenceRefinePlan<'index> {
    handle: usearch_sequence_refine_plan_t,
    opened_over: PhantomData<(&'index SequenceIndex, &'index Executor)>,
}

/// A reshard between calls, which [`SequenceVerbs::reshard_plan_finish`] closes and its
/// drop frees, finished or not.
#[derive(Debug)]
pub struct SequenceReshardPlan<'indexes> {
    handle: usearch_sequence_reshard_plan_t,
    sources: Vec<usearch_sequence_index_t>,
    targets: Vec<usearch_sequence_index_t>,
    opened_over: PhantomData<(&'indexes SequenceIndex, &'indexes Executor)>,
}

impl<'indexes> SequenceReshardPlan<'indexes> {
    /// Makes a fresh plan moving the entries of `sources` into `targets`, which the first call
    /// holding it opens on its executor; every call holding it moves these handles rather than its
    /// config's.
    pub fn over(sources: &[&'indexes SequenceIndex], targets: &[&'indexes SequenceIndex]) -> Self {
        SequenceReshardPlan {
            handle: ptr::null_mut(),
            sources: sources.iter().map(|named| named.handle).collect(),
            targets: targets.iter().map(|named| named.handle).collect(),
            opened_over: PhantomData,
        }
    }
}

// Safety: a plan is driven by one call at a time, which the `&mut` holding it enforces.
unsafe impl Send for SequenceRefinePlan<'_> {}
unsafe impl Send for SequenceReshardPlan<'_> {}

impl Drop for SequenceRefinePlan<'_> {
    fn drop(&mut self) {
        unsafe { usearch_sequence_refine_plan_free(self.handle) }
    }
}

impl Drop for SequenceReshardPlan<'_> {
    fn drop(&mut self) {
        unsafe { usearch_sequence_reshard_plan_free(self.handle) }
    }
}

impl<Offset: Clone + 'static> Accepts<SequenceInsertConfig<'static, Offset, DenseTraversalStats>> for Deferring {}
impl Accepts<SequenceSearchConfig<'static, DenseTraversalStats>> for Deferring {}
impl Accepts<SequenceRefineConfig<'static, SequenceRefinePlan<'_>, DenseTraversalStats, PhaseProgress>> for Deferring {}
impl Accepts<SequenceReshardConfig<'static, SequenceReshardPlan<'_>, DenseTraversalStats, PhaseProgress>>
    for Deferring
{
}

// endregion: Configs

// region: Sequence Index

/// Sequence Search Index over byte strings under edit distances and alignments, whose verbs come
/// from [`SequenceVerbs`]. [`SequenceIndex::clear`] alone takes `&mut self`.
///
/// ```no_run
/// use usearch::*;
///
/// let index = SequenceIndex::init_ram(&SequenceOptions::default(), &[])?;
/// index.insert([Key::from(1u64), Key::from(2u64)], TapeView::of(["kitten", "sitting"]))?;
/// let mut arena = Arena::new()?;
/// let matches = index.search(TapeView::of(["sitten"]), 1, &mut arena)?;
/// assert_eq!(matches.query(0)?.keys, [Key::from(1u64)]);
/// # Ok::<(), usearch::Error>(())
/// ```
///
/// Dropping it waits for every deferred call naming the index, then frees it.
#[derive(Debug)]
pub struct SequenceIndex {
    handle: usearch_sequence_index_t,
}

// Safety: the library documents a handle as shareable across threads.
unsafe impl Send for SequenceIndex {}
unsafe impl Sync for SequenceIndex {}

impl Drop for SequenceIndex {
    fn drop(&mut self) {
        unsafe { usearch_sequence_free(self.handle) };
    }
}

impl SequenceIndex {
    /// An index whose handle a constructor is about to fill.
    fn null() -> Self {
        SequenceIndex { handle: ptr::null_mut() }
    }

    /// The receiver whose verbs block on `executor`, contended while another call holds it.
    ///
    /// Rust-only.
    pub fn on<'index>(&'index self, executor: &'index Executor) -> On<'index, SequenceIndex> {
        On { index: self, executor, completion: PhantomData }
    }

    /// The receiver whose verbs submit their calls to `executor`, answering a
    /// [`Deferred`](crate::Deferred) from the same verbs given owned arguments.
    ///
    /// Rust-only.
    pub fn deferred<'index>(&'index self, executor: &'index Executor) -> On<'index, SequenceIndex, Deferring> {
        On { index: self, executor, completion: PhantomData }
    }

    /// Makes a fresh refine plan for this index, opened by the first call given it on its executor.
    pub fn refine_plan(&self) -> SequenceRefinePlan<'_> {
        SequenceRefinePlan { handle: ptr::null_mut(), opened_over: PhantomData }
    }

    /// Erases all entries on the calling thread, keeping the reserved capacity and frozen kind.
    pub fn clear(&mut self) -> Result<()> {
        let mut outcome = usearch_outcome_t::default();
        unsafe {
            usearch_sequence_clear(&mut usearch_sequence_clear_t {
                index: self.handle,
                executor: ptr::null_mut(),
                outcome: &mut outcome,
                completion: usearch_completion_blocking_k,
            })
        };
        check(outcome)
    }

    /// Creates an empty, mutable index in host memory, one shard per NUMA node `memory_domains`
    /// names; empty derives every node the process may use.
    pub fn init_ram(options: &SequenceOptions, memory_domains: &[i32]) -> Result<Self> {
        let mut index = SequenceIndex::null();
        let mut outcome = usearch_outcome_t::default();
        unsafe {
            usearch_sequence_init_ram(&mut usearch_sequence_init_ram_t {
                index: &mut index.handle,
                outcome: &mut outcome,
                metric: options.metric as usearch_sequence_metric_t,
                costs: costs_pointer(options.costs.as_ref()),
                connectivity: options.connectivity,
                sketch_bytes: options.sketch_bytes,
                values_per_key: options.values_per_key,
                ram: ram_options(memory_domains),
                cpu_class_ceiling: options.cpu_class_ceiling.map_or(0, |class| class as _),
                shard_capacity: options.shard_capacity,
                memory_limit: 0,
            })
        };
        check(outcome).map(|()| index)
    }

    /// Creates an empty, mutable index in device memory, sharded across the GPUs at `devices`,
    /// their positions in what [`gpu_devices`](crate::gpu_devices) lists, and never replicated;
    /// naming none fails with [`Status::InvalidArgument`].
    pub fn init_vram(options: &SequenceOptions, devices: &[i32]) -> Result<Self> {
        let mut index = SequenceIndex::null();
        let mut outcome = usearch_outcome_t::default();
        unsafe {
            usearch_sequence_init_vram(&mut usearch_sequence_init_vram_t {
                index: &mut index.handle,
                outcome: &mut outcome,
                metric: options.metric as usearch_sequence_metric_t,
                costs: costs_pointer(options.costs.as_ref()),
                connectivity: options.connectivity,
                sketch_bytes: options.sketch_bytes,
                values_per_key: options.values_per_key,
                vram: vram_options(devices),
                gpu_class_ceiling: options.gpu_class_ceiling.map_or(0, |class| class as _),
                shard_capacity: options.shard_capacity,
            })
        };
        check(outcome).map(|()| index)
    }

    /// Copies a checkpoint into a new, mutable index in host memory, shard by shard.
    pub fn load_ram<'config>(config: impl Into<SequenceLoadRAMConfig<'config>>) -> Result<Self> {
        let config = config.into();
        let mut index = SequenceIndex::null();
        let mut outcome = usearch_outcome_t::default();
        let progress = lower_progress(&config.progress, config.progress_steps);
        unsafe {
            usearch_sequence_load_ram(&mut usearch_sequence_load_ram_t {
                index: &mut index.handle,
                executor: config.executor.map_or(ptr::null_mut(), |executor| executor.handle),
                outcome: &mut outcome,
                completion: usearch_completion_blocking_k,
                path: path_view(config.path)?,
                ram: ram_options(config.memory_domains),
                cpu_class_ceiling: config.cpu_class_ceiling.map_or(0, |class| class as _),
                shard_capacity: config.shard_capacity,
                memory_limit: 0,
                connectivity: config.connectivity,
                sketch_bytes: config.sketch_bytes,
                values_per_key: config.values_per_key,
                progress,
            })
        };
        check(outcome).map(|()| index)
    }

    /// Uploads a checkpoint into a new, mutable index in device memory, part `p` loading whole onto
    /// device `p` modulo the count of `devices`; naming none fails with
    /// [`Status::InvalidArgument`].
    pub fn load_vram<'config>(config: impl Into<SequenceLoadVRAMConfig<'config>>, devices: &[i32]) -> Result<Self> {
        let config = config.into();
        let mut index = SequenceIndex::null();
        let mut outcome = usearch_outcome_t::default();
        let progress = lower_progress(&config.progress, config.progress_steps);
        unsafe {
            usearch_sequence_load_vram(&mut usearch_sequence_load_vram_t {
                index: &mut index.handle,
                executor: config.executor.map_or(ptr::null_mut(), |executor| executor.handle),
                outcome: &mut outcome,
                completion: usearch_completion_blocking_k,
                path: path_view(config.path)?,
                vram: vram_options(devices),
                gpu_class_ceiling: config.gpu_class_ceiling.map_or(0, |class| class as _),
                shard_capacity: config.shard_capacity,
                connectivity: config.connectivity,
                sketch_bytes: config.sketch_bytes,
                values_per_key: config.values_per_key,
                progress,
            })
        };
        check(outcome).map(|()| index)
    }

    /// Copies a serialized monolith into a new, mutable index in host memory.
    pub fn load_ram_buffer<'config>(config: impl Into<SequenceLoadRAMBufferConfig<'config>>) -> Result<Self> {
        let config = config.into();
        let mut index = SequenceIndex::null();
        let mut outcome = usearch_outcome_t::default();
        let progress = lower_progress(&config.progress, config.progress_steps);
        unsafe {
            usearch_sequence_load_ram_buffer(&mut usearch_sequence_load_ram_buffer_t {
                index: &mut index.handle,
                executor: config.executor.map_or(ptr::null_mut(), |executor| executor.handle),
                outcome: &mut outcome,
                completion: usearch_completion_blocking_k,
                buffer: config.buffer.into(),
                ram: ram_options(config.memory_domains),
                cpu_class_ceiling: config.cpu_class_ceiling.map_or(0, |class| class as _),
                shard_capacity: config.shard_capacity,
                memory_limit: 0,
                connectivity: config.connectivity,
                sketch_bytes: config.sketch_bytes,
                values_per_key: config.values_per_key,
                progress,
            })
        };
        check(outcome).map(|()| index)
    }

    /// Uploads a monolith from a buffer into a new, mutable index in device memory, whole onto the
    /// first of `devices`; naming none fails with [`Status::InvalidArgument`].
    pub fn load_vram_buffer<'config>(
        config: impl Into<SequenceLoadVRAMBufferConfig<'config>>,
        devices: &[i32],
    ) -> Result<Self> {
        let config = config.into();
        let mut index = SequenceIndex::null();
        let mut outcome = usearch_outcome_t::default();
        let progress = lower_progress(&config.progress, config.progress_steps);
        unsafe {
            usearch_sequence_load_vram_buffer(&mut usearch_sequence_load_vram_buffer_t {
                index: &mut index.handle,
                executor: config.executor.map_or(ptr::null_mut(), |executor| executor.handle),
                outcome: &mut outcome,
                completion: usearch_completion_blocking_k,
                buffer: config.buffer.into(),
                vram: vram_options(devices),
                gpu_class_ceiling: config.gpu_class_ceiling.map_or(0, |class| class as _),
                shard_capacity: config.shard_capacity,
                connectivity: config.connectivity,
                sketch_bytes: config.sketch_bytes,
                values_per_key: config.values_per_key,
                progress,
            })
        };
        check(outcome).map(|()| index)
    }

    /// Serves a checkpoint in place through a memory mapping, read-only; the files must stay
    /// unmodified while it lives.
    pub fn view_ram(path: impl AsRef<Path>) -> Result<Self> {
        let mut index = SequenceIndex::null();
        let mut outcome = usearch_outcome_t::default();
        unsafe {
            usearch_sequence_view_ram(&mut usearch_sequence_view_ram_t {
                index: &mut index.handle,
                outcome: &mut outcome,
                path: path_view(path.as_ref())?,
                cpu_class_ceiling: 0,
            })
        };
        check(outcome).map(|()| index)
    }

    /// Serves a checkpoint in place from NVMe drives, read-only and sized past RAM.
    pub fn view_nvme<'config>(config: impl Into<SequenceViewNVMEConfig<'config>>) -> Result<Self> {
        let config = config.into();
        let views = path_views(config.paths)?;
        let mut index = SequenceIndex::null();
        let mut outcome = usearch_outcome_t::default();
        unsafe {
            usearch_sequence_view_nvme(&mut usearch_sequence_view_nvme_t {
                index: &mut index.handle,
                executor: config.executor.map_or(ptr::null_mut(), |executor| executor.handle),
                outcome: &mut outcome,
                completion: usearch_completion_blocking_k,
                path: path_view(config.path)?,
                nvme: nvme_options(&views),
                cpu_class_ceiling: config.cpu_class_ceiling.map_or(0, |class| class as _),
                sketch_bytes: config.sketch_bytes,
                key_table_limit: config.key_table_limit,
            })
        };
        check(outcome).map(|()| index)
    }

    /// Reads a checkpoint's kind and graph without loading it.
    pub fn metadata(path: impl AsRef<Path>) -> Result<SequenceMetadata> {
        let path = path_view(path.as_ref())?;
        let mut metadata = SequenceMetadata::default();
        let mut outcome = usearch_outcome_t::default();
        unsafe {
            usearch_sequence_metadata_read(&mut usearch_sequence_metadata_read_t {
                executor: ptr::null_mut(),
                outcome: &mut outcome,
                completion: usearch_completion_blocking_k,
                path,
                metadata: &mut metadata,
            })
        };
        check(outcome).map(|()| metadata)
    }

    /// Reads a checkpoint's kind and graph out of a serialized monolith buffer.
    pub fn metadata_buffer(buffer: &[u8]) -> Result<SequenceMetadata> {
        let mut metadata = SequenceMetadata::default();
        let mut outcome = usearch_outcome_t::default();
        unsafe {
            usearch_sequence_metadata_read_buffer(&mut usearch_sequence_metadata_read_buffer_t {
                executor: ptr::null_mut(),
                outcome: &mut outcome,
                completion: usearch_completion_blocking_k,
                buffer: buffer.into(),
                metadata: &mut metadata,
            })
        };
        check(outcome).map(|()| metadata)
    }
}

/// What a verb answers through `Receiver`: what the call produced, or a
/// [`Deferred`](crate::Deferred).
type Deferrable<'index, Receiver, Verb> =
    Result<<<Receiver as SequenceVerbs<'index>>::Completion as Completion>::Deferrable<'index, Verb>>;

/// How a verb takes a plan or a report through `Receiver`: by `&mut`, or owned until the call
/// hands it back.
type Held<'index, 'held, Receiver, Value> =
    <<Receiver as SequenceVerbs<'index>>::Completion as Completion>::Held<'held, Value>;
type HeldRefinePlan<'index, 'plan, Receiver> = Held<'index, 'plan, Receiver, SequenceRefinePlan<'index>>;
type HeldReshardPlan<'index, 'plan, Receiver> = Held<'index, 'plan, Receiver, SequenceReshardPlan<'index>>;
type HeldStats<'index, 'config, Receiver> = Held<'index, 'config, Receiver, DenseTraversalStats>;
type HeldPhase<'index, 'config, Receiver> = Held<'index, 'config, Receiver, PhaseProgress>;

/// What `refine` and `reshard` take and run through `Receiver`.
type HeldRefineConfig<'index, 'config, 'plan, Receiver> = SequenceRefineConfig<
    'config,
    HeldRefinePlan<'index, 'plan, Receiver>,
    HeldStats<'index, 'config, Receiver>,
    HeldPhase<'index, 'config, Receiver>,
>;
type HeldRefine<'index, 'config, 'plan, Receiver> = SequenceRefine<
    'config,
    HeldRefinePlan<'index, 'plan, Receiver>,
    HeldStats<'index, 'config, Receiver>,
    HeldPhase<'index, 'config, Receiver>,
>;
type HeldReshardConfig<'index, 'config, 'plan, Receiver> = SequenceReshardConfig<
    'config,
    HeldReshardPlan<'index, 'plan, Receiver>,
    HeldStats<'index, 'config, Receiver>,
    HeldPhase<'index, 'config, Receiver>,
>;
type HeldReshard<'index, 'config, 'plan, Receiver> = SequenceReshard<
    'config,
    HeldReshardPlan<'index, 'plan, Receiver>,
    HeldStats<'index, 'config, Receiver>,
    HeldPhase<'index, 'config, Receiver>,
>;

/// Every sequence verb, written once for every receiver: `&SequenceIndex` blocks on the calling
/// thread, and the [`On`] that [`SequenceIndex::on`] or [`SequenceIndex::deferred`] makes runs on
/// an executor.
///
/// Rust-only.
pub trait SequenceVerbs<'index>: Copy {
    /// [`Blocking`] or [`Deferring`].
    type Completion: Completion;

    /// The index this receiver reaches and the executor its calls run on.
    #[doc(hidden)]
    fn handles(&self) -> (usearch_sequence_index_t, usearch_executor_t);

    /// Reserves room for `entries` entries and `payload_bytes` bytes across them, a hint, since
    /// insertions grow the index on demand.
    fn reserve(self, entries: usize, payload_bytes: usize) -> Deferrable<'index, Self, SequenceReserve> {
        let (index, executor) = self.handles();
        Self::Completion::answer(SequenceReserve { handles: Handles::of(index, executor), entries, payload_bytes })
    }

    /// Reports the frozen metadata and the current counters in one call.
    fn describe(self) -> Deferrable<'index, Self, SequenceDescribe> {
        let (index, executor) = self.handles();
        Self::Completion::answer(SequenceDescribe {
            handles: Handles::of(index, executor),
            description: SequenceIndexDescription::default(),
        })
    }

    /// The entries stored under `key`, with their total and largest byte lengths.
    fn count(self, key: Key) -> Deferrable<'index, Self, SequenceCount> {
        let (index, executor) = self.handles();
        Self::Completion::answer(SequenceCount {
            handles: Handles::of(index, executor),
            key,
            key_stats: SequenceKeyStats::default(),
        })
    }

    /// Whether the index holds at least one entry under `key`.
    ///
    /// Rust-only.
    fn contains(self, key: Key) -> Result<bool>
    where
        Self: SequenceVerbs<'index, Completion = Blocking>,
    {
        Ok(self.count(key)?.entries != 0)
    }

    /// Retrieves every sequence stored under `key` into `arena`, which the result points into; an
    /// absent key yields none.
    fn get<'arena>(self, key: Key, arena: &'arena mut Arena<'_>) -> Deferrable<'index, Self, SequenceGet<'arena>> {
        let (index, executor) = self.handles();
        let arena = arena.serving(executor)?;
        Self::Completion::answer(SequenceGet {
            handles: Handles::of(index, executor),
            key,
            arena,
            sequences: Tape::new(arena),
        })
    }

    /// Adds a tape of sequences under their keys, all-or-nothing and visible at once.
    fn insert<'config, Keys: AsRef<[Key]>, Offset: TapeOffset>(
        self,
        keys: Keys,
        config: impl Into<SequenceInsertConfig<'config, Offset, HeldStats<'index, 'config, Self>>>,
    ) -> Deferrable<'index, Self, SequenceInsert<'config, Keys, Offset, HeldStats<'index, 'config, Self>>>
    where
        Self::Completion:
            Accepts<Keys> + Accepts<SequenceInsertConfig<'config, Offset, HeldStats<'index, 'config, Self>>>,
    {
        let (index, executor) = self.handles();
        let config = config.into();
        // The keys view holds no count, so only this side can see the two disagree.
        if config.sequences.count() != keys.as_ref().len() {
            return Err(fail(Status::ShapeMismatch, "the key count does not match the tape's entries"));
        }
        Self::Completion::answer(SequenceInsert { handles: Handles::of(index, executor), keys, config })
    }

    /// Runs one refine round over the whole graph, answering a [`RefineReport`].
    fn refine<'config, 'plan>(
        self,
        config: HeldRefineConfig<'index, 'config, 'plan, Self>,
    ) -> Deferrable<'index, Self, HeldRefine<'index, 'config, 'plan, Self>>
    where
        'index: 'plan,
        Self::Completion: Accepts<HeldRefineConfig<'index, 'config, 'plan, Self>>,
    {
        let (index, executor) = self.handles();
        Self::Completion::answer(SequenceRefine {
            handles: Handles::of(index, executor),
            config,
            report: RefineReport::default(),
        })
    }

    /// Closes a refine plan and answers what the whole plan did; a refused call leaves it live,
    /// and a deferred one hands it back through [`Deferred::with_inputs`].
    fn refine_plan_finish<'plan>(
        self,
        plan: HeldRefinePlan<'index, 'plan, Self>,
    ) -> Deferrable<'index, Self, SequenceRefinePlanFinish<HeldRefinePlan<'index, 'plan, Self>>>
    where
        'index: 'plan,
    {
        let (index, executor) = self.handles();
        Self::Completion::answer(SequenceRefinePlanFinish {
            handles: Handles::of(index, executor),
            plan,
            report: RefineReport::default(),
        })
    }

    /// Measures how much of the graph a search reaches from the root.
    fn health(self) -> Deferrable<'index, Self, SequenceHealth> {
        let (index, executor) = self.handles();
        Self::Completion::answer(SequenceHealth {
            handles: Handles::of(index, executor),
            reachability: DenseReachability::default(),
        })
    }

    /// Resolves a tape of queries into up to `wanted` nearest matches apiece, writing them into
    /// `arena` as [`Matches`].
    fn search<'config, 'arena, Offset: TapeOffset>(
        self,
        queries: TapeView<'config, u8, Offset>,
        config: impl Into<SequenceSearchConfig<'config, HeldStats<'index, 'config, Self>>>,
        arena: &'arena mut Arena<'_>,
    ) -> Deferrable<'index, Self, SequenceSearch<'config, 'arena, Offset, HeldStats<'index, 'config, Self>>>
    where
        Self::Completion: Accepts<TapeView<'config, u8, Offset>>
            + Accepts<SequenceSearchConfig<'config, HeldStats<'index, 'config, Self>>>,
    {
        let (index, executor) = self.handles();
        let arena = arena.serving(executor)?;
        let mut matches = Matches::new(arena);
        matches.queries = queries.count();
        Self::Completion::answer(SequenceSearch {
            handles: Handles::of(index, executor),
            queries,
            config: config.into(),
            matches,
        })
    }

    /// Moves the entries of the sources into the targets, keeping their links, then runs a round
    /// on every target that took entries: several sources into one target gather, one source into
    /// several targets cuts, and one handle as its only source and target recuts in place.
    fn reshard<'config, 'plan>(
        self,
        config: HeldReshardConfig<'index, 'config, 'plan, Self>,
    ) -> Deferrable<'index, Self, HeldReshard<'index, 'config, 'plan, Self>>
    where
        'index: 'plan,
        Self::Completion: Accepts<HeldReshardConfig<'index, 'config, 'plan, Self>>,
    {
        let (_, executor) = self.handles();
        let handles = |named: &[&SequenceIndex]| named.iter().map(|named| named.handle).collect();
        let (sources, targets) = match &config.plan {
            Some(plan) => {
                let plan: &SequenceReshardPlan = plan.borrow();
                (plan.sources.clone(), plan.targets.clone())
            }
            None => (handles(config.sources), handles(config.targets)),
        };
        let lists = ReshardHandles { sources, targets };
        Self::Completion::answer(SequenceReshard {
            handles: Handles::of(ptr::null_mut(), executor),
            config,
            lists,
            report: RefineReport::default(),
        })
    }

    /// Closes a reshard plan and answers what the whole plan did; a refused call leaves it live,
    /// and a deferred one hands it back through [`Deferred::with_inputs`].
    fn reshard_plan_finish<'plan>(
        self,
        plan: HeldReshardPlan<'index, 'plan, Self>,
    ) -> Deferrable<'index, Self, SequenceReshardPlanFinish<HeldReshardPlan<'index, 'plan, Self>>>
    where
        'index: 'plan,
    {
        let (_, executor) = self.handles();
        Self::Completion::answer(SequenceReshardPlanFinish {
            handles: Handles::of(ptr::null_mut(), executor),
            plan,
            report: RefineReport::default(),
        })
    }

    /// Draws keys around the focus, or across the whole index, writing up to `wanted` of them
    /// into `arena` as a [`Sample`].
    fn sample<'config, 'arena>(
        self,
        wanted: usize,
        arena: &'arena mut Arena<'_>,
        config: DenseSampleConfig<'config, HeldStats<'index, 'config, Self>>,
    ) -> Deferrable<'index, Self, SequenceSample<'config, 'arena, HeldStats<'index, 'config, Self>>>
    where
        Self::Completion: Accepts<DenseSampleConfig<'config, HeldStats<'index, 'config, Self>>>,
    {
        // Two slices name the shown keys and their places, so only this side sees them disagree.
        if config.shown.len() != config.shown_coordinates.len() {
            return Err(fail(Status::InvalidArgument, "every shown key needs its coordinates"));
        }
        let (index, executor) = self.handles();
        let arena = arena.serving(executor)?;
        Self::Completion::answer(SequenceSample {
            handles: Handles::of(index, executor),
            wanted,
            config,
            sample: Sample::new(arena),
        })
    }

    /// Saves the index in the layout the path extension picks - one `.safegraphs` monolith, or a
    /// `.safegraphs.json` manifest beside its shards.
    fn save<'config, Location: AsRef<Path>>(
        self,
        config: impl Into<DenseSaveConfig<'config, Location>>,
    ) -> Deferrable<'index, Self, SequenceSave<'config, Location>>
    where
        Self::Completion: Accepts<DenseSaveConfig<'config, Location>>,
    {
        let (index, executor) = self.handles();
        let config = config.into();
        path_view(config.path.as_ref())?;
        Self::Completion::answer(SequenceSave { handles: Handles::of(index, executor), config })
    }

    /// Saves the index as one monolith into the arena its config holds.
    fn save_buffer<'config, 'arena, 'executor>(
        self,
        config: impl Into<DenseSaveBufferConfig<'config, 'arena, 'executor>>,
    ) -> Deferrable<'index, Self, SequenceSaveBuffer<'config, 'arena>>
    where
        'executor: 'arena,
        Self::Completion: Accepts<DenseSaveBufferConfig<'config, 'arena, 'executor>>,
    {
        let (index, executor) = self.handles();
        let DenseSaveBufferConfig { arena, progress, progress_steps } = config.into();
        let arena = arena.serving(executor)?;
        Self::Completion::answer(SequenceSaveBuffer {
            handles: Handles::of(index, executor),
            progress,
            progress_steps,
            monolith: Monolith::new(arena),
        })
    }
}

impl<'index> SequenceVerbs<'index> for &'index SequenceIndex {
    type Completion = Blocking;

    fn handles(&self) -> (usearch_sequence_index_t, usearch_executor_t) {
        (self.handle, ptr::null_mut())
    }
}

impl<'index, Completion: crate::types::Completion> SequenceVerbs<'index> for On<'index, SequenceIndex, Completion> {
    type Completion = Completion;

    fn handles(&self) -> (usearch_sequence_index_t, usearch_executor_t) {
        (self.index.handle, self.executor.handle)
    }
}

impl SequenceIndex {
    /// Opens a walk over the current contents: without `starts` every entry as stored, with them
    /// the start keys' entries first, then the entries those link to breadth-first.
    pub fn cursor(&self, starts: &[Key]) -> Result<SequenceCursor<'_>> {
        let mut cursor = SequenceCursor { handle: ptr::null_mut(), index: self.handle, owner: PhantomData };
        let mut outcome = usearch_outcome_t::default();
        unsafe {
            usearch_sequence_cursor_init(&mut usearch_sequence_cursor_init_t {
                index: self.handle,
                executor: ptr::null_mut(),
                outcome: &mut outcome,
                starts_count: starts.len(),
                starts: starts.as_ptr(),
                cursor: &mut cursor.handle,
            })
        };
        check(outcome).map(|()| cursor)
    }
}

/// A walk over the index contents; see [`SequenceIndex::cursor`].
///
/// Its pulls run on the calling thread, or blocking on the executor [`SequenceCursor::on`] names
/// for them; the cursor keeps none.
///
/// Dropping it waits for every deferred call naming the cursor, then releases it.
#[derive(Debug)]
pub struct SequenceCursor<'index> {
    handle: usearch_sequence_cursor_t,
    index: usearch_sequence_index_t,
    owner: PhantomData<&'index SequenceIndex>,
}

impl<'index> SequenceCursor<'index> {
    /// The receiver whose pulls block on `executor`, contended while another call holds it.
    ///
    /// Rust-only.
    pub fn on<'cursor>(&'cursor mut self, executor: &'cursor Executor) -> On<'cursor, SequenceCursor<'index>> {
        On { index: self, executor, completion: PhantomData }
    }

    /// Copies up to `wanted` next keys into `arena` on the calling thread; an empty batch means the
    /// walk is exhausted.
    pub fn next_keys<'arena>(&mut self, wanted: usize, arena: &'arena mut Arena<'_>) -> Result<DenseBatch<'arena>> {
        self.pull(ptr::null_mut(), false, wanted, arena)
    }

    /// Copies up to `wanted` next keys into `arena` on the calling thread, each with the keys it
    /// links to.
    pub fn next_links<'arena>(&mut self, wanted: usize, arena: &'arena mut Arena<'_>) -> Result<DenseBatch<'arena>> {
        self.pull(ptr::null_mut(), true, wanted, arena)
    }

    /// Pulls a batch on `executor`, exporting each entry's links only when `linked` asks.
    fn pull<'arena>(
        &self,
        executor: usearch_executor_t,
        linked: bool,
        wanted: usize,
        arena: &'arena mut Arena<'_>,
    ) -> Result<DenseBatch<'arena>> {
        let arena = arena.serving(executor)?;
        let mut batch = DenseBatch {
            arena,
            keys: usearch_keys_view_t::default(),
            links: linked.then(usearch_keys_tape_view_t::default),
            written: 0,
        };
        let mut outcome = usearch_outcome_t::default();
        unsafe {
            usearch_sequence_cursor_next(&mut usearch_sequence_cursor_next_t {
                index: self.index,
                executor,
                outcome: &mut outcome,
                completion: usearch_completion_blocking_k,
                cursor: self.handle,
                keys: &mut batch.keys,
                links: batch.links.as_mut().map_or(ptr::null_mut(), ptr::from_mut),
                written: &mut batch.written,
                arena: arena.handle,
                wanted,
            })
        };
        check(outcome).map(|()| batch)
    }
}

impl On<'_, SequenceCursor<'_>> {
    /// Copies up to `wanted` next keys into `arena` on this receiver's executor.
    pub fn next_keys<'arena>(self, wanted: usize, arena: &'arena mut Arena<'_>) -> Result<DenseBatch<'arena>> {
        self.index.pull(self.executor.handle, false, wanted, arena)
    }

    /// Copies up to `wanted` next keys into `arena` on this receiver's executor, each with the keys
    /// it links to.
    pub fn next_links<'arena>(self, wanted: usize, arena: &'arena mut Arena<'_>) -> Result<DenseBatch<'arena>> {
        self.index.pull(self.executor.handle, true, wanted, arena)
    }
}

impl Drop for SequenceCursor<'_> {
    fn drop(&mut self) {
        unsafe { usearch_sequence_cursor_free(self.handle) }
    }
}

// endregion: Sequence Index

// region: Calls

/// What [`SequenceVerbs::reserve`] runs.
pub struct SequenceReserve {
    handles: Handles,
    entries: usize,
    payload_bytes: usize,
}

impl Calling for SequenceReserve {
    type Arguments = usearch_sequence_reserve_t;
    type Output = ();
    type Inputs = ();

    fn arguments(&mut self, outcome: *mut usearch_outcome_t, completion: usearch_completion_t) -> Self::Arguments {
        let Handles { handle: index, executor } = self.handles;
        usearch_sequence_reserve_t {
            index,
            executor,
            outcome,
            completion,
            entries: self.entries,
            payload_bytes: self.payload_bytes,
        }
    }

    unsafe fn call(arguments: *mut Self::Arguments) {
        unsafe { usearch_sequence_reserve(arguments) }
    }

    fn finish(self, status: Result<()>) -> (Result<()>, ()) {
        (status, ())
    }
}

/// What [`SequenceVerbs::describe`] runs, and the description it fills.
pub struct SequenceDescribe {
    handles: Handles,
    description: SequenceIndexDescription,
}

impl Calling for SequenceDescribe {
    type Arguments = usearch_sequence_describe_t;
    type Output = SequenceIndexDescription;
    type Inputs = ();

    fn arguments(&mut self, outcome: *mut usearch_outcome_t, completion: usearch_completion_t) -> Self::Arguments {
        let Handles { handle: index, executor } = self.handles;
        usearch_sequence_describe_t { index, executor, outcome, completion, description: &mut self.description }
    }

    unsafe fn call(arguments: *mut Self::Arguments) {
        unsafe { usearch_sequence_describe(arguments) }
    }

    fn finish(self, status: Result<()>) -> (Result<SequenceIndexDescription>, ()) {
        (status.map(|()| self.description), ())
    }
}

/// What [`SequenceVerbs::count`] runs, and the key's stats it fills.
pub struct SequenceCount {
    handles: Handles,
    key: Key,
    key_stats: SequenceKeyStats,
}

impl Calling for SequenceCount {
    type Arguments = usearch_sequence_count_t;
    type Output = SequenceKeyStats;
    type Inputs = ();

    fn arguments(&mut self, outcome: *mut usearch_outcome_t, completion: usearch_completion_t) -> Self::Arguments {
        let Handles { handle: index, executor } = self.handles;
        usearch_sequence_count_t { index, executor, outcome, completion, key: self.key, key_stats: &mut self.key_stats }
    }

    unsafe fn call(arguments: *mut Self::Arguments) {
        unsafe { usearch_sequence_count(arguments) }
    }

    fn finish(self, status: Result<()>) -> (Result<SequenceKeyStats>, ()) {
        (status.map(|()| self.key_stats), ())
    }
}

/// What [`SequenceVerbs::get`] runs, and the tape it exports.
pub struct SequenceGet<'arena> {
    handles: Handles,
    key: Key,
    arena: &'arena Arena<'arena>,
    sequences: Tape<'arena, u8>,
}

impl<'arena> Calling for SequenceGet<'arena> {
    type Arguments = usearch_sequence_get_t;
    type Output = Tape<'arena, u8>;
    type Inputs = ();

    fn arguments(&mut self, outcome: *mut usearch_outcome_t, completion: usearch_completion_t) -> Self::Arguments {
        let Handles { handle: index, executor } = self.handles;
        usearch_sequence_get_t {
            index,
            executor,
            outcome,
            completion,
            key: self.key,
            sequences: &mut self.sequences.view,
            written: &mut self.sequences.written,
            arena: self.arena.handle,
        }
    }

    unsafe fn call(arguments: *mut Self::Arguments) {
        unsafe { usearch_sequence_get(arguments) }
    }

    fn finish(self, status: Result<()>) -> (Result<Tape<'arena, u8>>, ()) {
        (status.map(|()| self.sequences), ())
    }
}

/// What [`SequenceVerbs::insert`] runs: the keys and the config holding their tape.
pub struct SequenceInsert<'config, Keys, Offset: Clone, Stats> {
    handles: Handles,
    keys: Keys,
    config: SequenceInsertConfig<'config, Offset, Stats>,
}

impl<'config, Keys: AsRef<[Key]>, Offset: TapeOffset, Stats: BorrowMut<DenseTraversalStats>> Calling
    for SequenceInsert<'config, Keys, Offset, Stats>
{
    type Arguments = usearch_sequence_insert_t;
    type Output = ();
    type Inputs = (Keys, SequenceInsertConfig<'config, Offset, Stats>);

    fn arguments(&mut self, outcome: *mut usearch_outcome_t, completion: usearch_completion_t) -> Self::Arguments {
        let Handles { handle: index, executor } = self.handles;
        let config = &mut self.config;
        let count = config.sequences.count();
        usearch_sequence_insert_t {
            index,
            executor,
            outcome,
            completion,
            count,
            keys: usearch_keys_view_t::first(self.keys.as_ref(), count),
            sequences: config.sequences.view(DType::U8),
            expansion_factor: config.expansion_factor,
            progress: lower_progress(&config.progress, config.progress_steps),
            stats: output_slot(&mut config.stats),
        }
    }

    unsafe fn call(arguments: *mut Self::Arguments) {
        unsafe { usearch_sequence_insert(arguments) }
    }

    fn finish(self, status: Result<()>) -> (Result<()>, Self::Inputs) {
        (status, (self.keys, self.config))
    }
}

/// What [`SequenceVerbs::refine`] runs: its config, plan included, and the report it fills.
pub struct SequenceRefine<'config, Plan, Stats, Phase> {
    handles: Handles,
    config: SequenceRefineConfig<'config, Plan, Stats, Phase>,
    report: RefineReport,
}

impl<
    'config,
    'plan,
    Plan: BorrowMut<SequenceRefinePlan<'plan>>,
    Stats: BorrowMut<DenseTraversalStats>,
    Phase: BorrowMut<PhaseProgress>,
> Calling for SequenceRefine<'config, Plan, Stats, Phase>
{
    type Arguments = usearch_sequence_refine_t;
    type Output = RefineReport;
    type Inputs = SequenceRefineConfig<'config, Plan, Stats, Phase>;

    fn arguments(&mut self, outcome: *mut usearch_outcome_t, completion: usearch_completion_t) -> Self::Arguments {
        let Handles { handle: index, executor } = self.handles;
        let config = &mut self.config;
        usearch_sequence_refine_t {
            index,
            executor,
            outcome,
            completion,
            report: &mut self.report,
            refine: usearch_refine_options_t {
                expansion_factor: config.expansion_factor,
                memory_limit: config.memory_limit,
            },
            progress: lower_progress(&config.progress, config.progress_steps),
            stats: output_slot(&mut config.stats),
            plan: config.plan.as_mut().map_or(ptr::null_mut(), |plan| &mut plan.borrow_mut().handle),
            phase: output_slot(&mut config.phase),
        }
    }

    unsafe fn call(arguments: *mut Self::Arguments) {
        unsafe { usearch_sequence_refine(arguments) }
    }

    fn finish(self, status: Result<()>) -> (Result<RefineReport>, Self::Inputs) {
        (status.map(|()| self.report), self.config)
    }
}

/// What [`SequenceVerbs::refine_plan_finish`] runs: the plan it closes and the report it fills.
pub struct SequenceRefinePlanFinish<Plan> {
    handles: Handles,
    plan: Plan,
    report: RefineReport,
}

impl<'plan, Plan: BorrowMut<SequenceRefinePlan<'plan>>> Calling for SequenceRefinePlanFinish<Plan> {
    type Arguments = usearch_sequence_refine_plan_finish_t;
    type Output = RefineReport;
    type Inputs = Plan;

    fn arguments(&mut self, outcome: *mut usearch_outcome_t, completion: usearch_completion_t) -> Self::Arguments {
        let Handles { handle: index, executor } = self.handles;
        usearch_sequence_refine_plan_finish_t {
            index,
            executor,
            outcome,
            completion,
            plan: self.plan.borrow_mut().handle,
            report: &mut self.report,
        }
    }

    unsafe fn call(arguments: *mut Self::Arguments) {
        unsafe { usearch_sequence_refine_plan_finish(arguments) }
    }

    fn finish(self, status: Result<()>) -> (Result<RefineReport>, Plan) {
        (status.map(|()| self.report), self.plan)
    }
}

/// What [`SequenceVerbs::health`] runs, and the reachability it fills.
pub struct SequenceHealth {
    handles: Handles,
    reachability: DenseReachability,
}

impl Calling for SequenceHealth {
    type Arguments = usearch_sequence_health_t;
    type Output = DenseReachability;
    type Inputs = ();

    fn arguments(&mut self, outcome: *mut usearch_outcome_t, completion: usearch_completion_t) -> Self::Arguments {
        let Handles { handle: index, executor } = self.handles;
        usearch_sequence_health_t { index, executor, outcome, completion, reachability: &mut self.reachability }
    }

    unsafe fn call(arguments: *mut Self::Arguments) {
        unsafe { usearch_sequence_health(arguments) }
    }

    fn finish(self, status: Result<()>) -> (Result<DenseReachability>, ()) {
        (status.map(|()| self.reachability), ())
    }
}

/// What [`SequenceVerbs::search`] runs: its query tape and config, and the matches it writes.
pub struct SequenceSearch<'config, 'arena, Offset: Clone, Stats> {
    handles: Handles,
    queries: TapeView<'config, u8, Offset>,
    config: SequenceSearchConfig<'config, Stats>,
    matches: Matches<'arena>,
}

impl<'config, 'arena, Offset: TapeOffset, Stats: BorrowMut<DenseTraversalStats>> Calling
    for SequenceSearch<'config, 'arena, Offset, Stats>
{
    type Arguments = usearch_sequence_search_t;
    type Output = Matches<'arena>;
    type Inputs = (TapeView<'config, u8, Offset>, SequenceSearchConfig<'config, Stats>);

    fn arguments(&mut self, outcome: *mut usearch_outcome_t, completion: usearch_completion_t) -> Self::Arguments {
        let Handles { handle: index, executor } = self.handles;
        let config = &mut self.config;
        usearch_sequence_search_t {
            index,
            executor,
            outcome,
            completion,
            count: self.queries.count(),
            queries: self.queries.view(DType::U8),
            matches: &mut self.matches.view,
            arena: self.matches.arena.handle,
            wanted: config.wanted,
            expansion_factor: config.expansion_factor,
            traversal: config.traversal as usearch_traversal_t,
            predicate: lower_predicate(&config.predicate),
            hints: ptr::null(),
            progress: lower_progress(&config.progress, config.progress_steps),
            stats: output_slot(&mut config.stats),
        }
    }

    unsafe fn call(arguments: *mut Self::Arguments) {
        unsafe { usearch_sequence_search(arguments) }
    }

    fn finish(self, status: Result<()>) -> (Result<Matches<'arena>>, Self::Inputs) {
        (status.map(|()| self.matches), (self.queries, self.config))
    }
}

/// What [`SequenceVerbs::reshard`] runs: its config, plan included, the handles it passes and the
/// report it fills.
pub struct SequenceReshard<'config, Plan, Stats, Phase> {
    handles: Handles,
    config: SequenceReshardConfig<'config, Plan, Stats, Phase>,
    lists: ReshardHandles,
    report: RefineReport,
}

impl<
    'config,
    'indexes,
    Plan: BorrowMut<SequenceReshardPlan<'indexes>>,
    Stats: BorrowMut<DenseTraversalStats>,
    Phase: BorrowMut<PhaseProgress>,
> Calling for SequenceReshard<'config, Plan, Stats, Phase>
{
    type Arguments = usearch_sequence_reshard_t;
    type Output = RefineReport;
    type Inputs = SequenceReshardConfig<'config, Plan, Stats, Phase>;

    fn arguments(&mut self, outcome: *mut usearch_outcome_t, completion: usearch_completion_t) -> Self::Arguments {
        let (config, lists) = (&mut self.config, &self.lists);
        usearch_sequence_reshard_t {
            sources_count: lists.sources.len(),
            sources: lists.sources.as_ptr(),
            targets_count: lists.targets.len(),
            targets: lists.targets.as_ptr(),
            executor: self.handles.executor,
            outcome,
            completion,
            report: &mut self.report,
            refine: usearch_refine_options_t {
                expansion_factor: config.expansion_factor,
                memory_limit: config.memory_limit,
            },
            seed: config.seed,
            progress: lower_progress(&config.progress, config.progress_steps),
            stats: output_slot(&mut config.stats),
            plan: config.plan.as_mut().map_or(ptr::null_mut(), |plan| &mut plan.borrow_mut().handle),
            phase: output_slot(&mut config.phase),
        }
    }

    unsafe fn call(arguments: *mut Self::Arguments) {
        unsafe { usearch_sequence_reshard(arguments) }
    }

    fn finish(self, status: Result<()>) -> (Result<RefineReport>, Self::Inputs) {
        (status.map(|()| self.report), self.config)
    }
}

/// What [`SequenceVerbs::reshard_plan_finish`] runs: the plan it closes and the report it fills.
pub struct SequenceReshardPlanFinish<Plan> {
    handles: Handles,
    plan: Plan,
    report: RefineReport,
}

impl<'indexes, Plan: BorrowMut<SequenceReshardPlan<'indexes>>> Calling for SequenceReshardPlanFinish<Plan> {
    type Arguments = usearch_sequence_reshard_plan_finish_t;
    type Output = RefineReport;
    type Inputs = Plan;

    fn arguments(&mut self, outcome: *mut usearch_outcome_t, completion: usearch_completion_t) -> Self::Arguments {
        usearch_sequence_reshard_plan_finish_t {
            executor: self.handles.executor,
            outcome,
            completion,
            plan: self.plan.borrow_mut().handle,
            report: &mut self.report,
        }
    }

    unsafe fn call(arguments: *mut Self::Arguments) {
        unsafe { usearch_sequence_reshard_plan_finish(arguments) }
    }

    fn finish(self, status: Result<()>) -> (Result<RefineReport>, Plan) {
        (status.map(|()| self.report), self.plan)
    }
}

/// What [`SequenceVerbs::sample`] runs: its config and the draws it writes.
pub struct SequenceSample<'config, 'arena, Stats> {
    handles: Handles,
    wanted: usize,
    config: DenseSampleConfig<'config, Stats>,
    sample: Sample<'arena>,
}

impl<'config, 'arena, Stats: BorrowMut<DenseTraversalStats>> Calling for SequenceSample<'config, 'arena, Stats> {
    type Arguments = usearch_sequence_sample_t;
    type Output = Sample<'arena>;
    type Inputs = DenseSampleConfig<'config, Stats>;

    fn arguments(&mut self, outcome: *mut usearch_outcome_t, completion: usearch_completion_t) -> Self::Arguments {
        let Handles { handle: index, executor } = self.handles;
        let (config, sample) = (&mut self.config, &mut self.sample);
        usearch_sequence_sample_t {
            index,
            executor,
            outcome,
            completion,
            shown_count: config.shown.len(),
            shown: usearch_keys_view_t::of(config.shown),
            shown_coordinates: usearch_rows_view_t {
                data: config.shown_coordinates.as_ptr().cast(),
                stride: core::mem::size_of::<[f32; 3]>(),
                columns: 3,
                dtype: DType::F32 as crate::types::usearch_dtype_t,
            },
            focus_count: config.focus.len(),
            focus: usearch_keys_view_t::of(config.focus),
            keys: &mut sample.keys,
            entry_ordinals: &mut sample.entry_ordinals,
            parents: &mut sample.parents,
            coordinates: &mut sample.coordinates,
            written: &mut sample.written,
            arena: sample.arena.handle,
            wanted: self.wanted,
            seed: config.seed,
            expansion_factor: config.expansion_factor,
            progress: lower_progress(&config.progress, config.progress_steps),
            stats: output_slot(&mut config.stats),
        }
    }

    unsafe fn call(arguments: *mut Self::Arguments) {
        unsafe { usearch_sequence_sample(arguments) }
    }

    fn finish(self, status: Result<()>) -> (Result<Sample<'arena>>, Self::Inputs) {
        (status.map(|()| self.sample), self.config)
    }
}

/// What [`SequenceVerbs::save`] runs: its config.
pub struct SequenceSave<'config, Location> {
    handles: Handles,
    config: DenseSaveConfig<'config, Location>,
}

impl<'config, Location: AsRef<Path>> Calling for SequenceSave<'config, Location> {
    type Arguments = usearch_sequence_save_t;
    type Output = ();
    type Inputs = DenseSaveConfig<'config, Location>;

    fn arguments(&mut self, outcome: *mut usearch_outcome_t, completion: usearch_completion_t) -> Self::Arguments {
        let Handles { handle: index, executor } = self.handles;
        usearch_sequence_save_t {
            index,
            executor,
            outcome,
            completion,
            // Viewed once `self` stays in place, as a path may hold its bytes inline.
            path: path_view(self.config.path.as_ref()).unwrap_or([].as_slice().into()),
            progress: lower_progress(&self.config.progress, self.config.progress_steps),
        }
    }

    unsafe fn call(arguments: *mut Self::Arguments) {
        unsafe { usearch_sequence_save(arguments) }
    }

    fn finish(self, status: Result<()>) -> (Result<()>, Self::Inputs) {
        (status, self.config)
    }
}

/// What [`SequenceVerbs::save_buffer`] runs: its progress and the monolith it writes.
pub struct SequenceSaveBuffer<'config, 'arena> {
    handles: Handles,
    progress: Option<Progress<'config>>,
    progress_steps: usize,
    monolith: Monolith<'arena>,
}

impl<'config, 'arena> Calling for SequenceSaveBuffer<'config, 'arena> {
    type Arguments = usearch_sequence_save_buffer_t;
    type Output = Monolith<'arena>;
    type Inputs = Option<Progress<'config>>;

    fn arguments(&mut self, outcome: *mut usearch_outcome_t, completion: usearch_completion_t) -> Self::Arguments {
        let Handles { handle: index, executor } = self.handles;
        usearch_sequence_save_buffer_t {
            index,
            executor,
            outcome,
            completion,
            monolith: &mut self.monolith.monolith,
            arena: self.monolith.arena.handle,
            progress: lower_progress(&self.progress, self.progress_steps),
        }
    }

    unsafe fn call(arguments: *mut Self::Arguments) {
        unsafe { usearch_sequence_save_buffer(arguments) }
    }

    fn finish(self, status: Result<()>) -> (Result<Monolith<'arena>>, Self::Inputs) {
        (status.map(|()| self.monolith), self.progress)
    }
}

// endregion: Calls

// region: Tests

#[cfg(test)]
mod tests {
    use core::ops::ControlFlow;

    use rand::{RngExt, SeedableRng};

    use super::*;
    use crate::testing::{ScratchDirectory, case_stream_key, executor, keys, refused, skipped};
    use crate::types::{Phase, sequence_metrics_compiled};

    // region: Helpers

    /// Random lowercase words of 8 to 16 letters, the same for the same seed.
    fn words(count: usize, seed: u64) -> Vec<Vec<u8>> {
        let mut generator = rand_chacha::ChaCha8Rng::seed_from_u64(seed);
        (0..count)
            .map(|_| {
                let length = generator.random_range(8..17);
                (0..length).map(|_| generator.random_range(b'a'..=b'z')).collect()
            })
            .collect()
    }

    /// A host index holding `count` random words under consecutive keys from `first`.
    fn populated_index(count: usize, first: u64, seed: u64) -> Result<SequenceIndex> {
        let index = SequenceIndex::init_ram(&SequenceOptions::default(), &[])?;
        if count != 0 {
            index.on(&executor()).insert(keys(first, count), TapeView::of(words(count, seed)))?;
        }
        Ok(index)
    }

    /// Whether this build holds `metric`, announcing the skip when it does not.
    fn built_with(metric: SequenceMetric) -> bool {
        let held = (sequence_metrics_compiled() >> metric as u32) & 1 != 0;
        if !held {
            skipped(&format!("built without {metric} in USEARCH_SEQUENCE_METRICS"));
        }
        held
    }

    fn size(index: &SequenceIndex) -> Result<usize> {
        Ok(index.describe()?.size)
    }

    // endregion: Helpers

    // region: Construction

    #[test]
    fn init_ram_starts_empty_and_keeps_the_metric() {
        if !built_with(SequenceMetric::DNAOverlap) {
            return;
        }
        let options = SequenceOptions { metric: SequenceMetric::DNAOverlap, ..SequenceOptions::default() };
        let described = SequenceIndex::init_ram(&options, &[]).unwrap().describe().unwrap();
        assert_eq!(described.size, 0);
        assert_eq!(described.metadata.metric, SequenceMetric::DNAOverlap);
        assert_eq!(described.metadata.classes, 4);
        assert_eq!(described.gpu_class(), None, "a host index names no GPU class");
    }

    #[test]
    fn spells_every_metric_back() {
        for metric in [SequenceMetric::ProteinAlignment, SequenceMetric::DNAOverlap, SequenceMetric::UTF8Containment] {
            assert_eq!(metric.to_string().parse(), Ok(metric), "the library spells it back");
        }
        assert!("hamming".parse::<SequenceMetric>().is_err());
    }

    /// A build leaving out the default metric refuses a bare `init_ram` as unsupported, never as an
    /// unknown kind.
    #[test]
    fn init_ram_without_the_default_member_is_unsupported() {
        if (sequence_metrics_compiled() >> SequenceMetric::default() as u32) & 1 != 0 {
            return skipped("built with the default member");
        }
        assert!(refused(SequenceIndex::init_ram(&SequenceOptions::default(), &[]), Status::Unsupported));
    }

    /// A VRAM index either opens on a GPU or answers the library's own refusal.
    #[test]
    fn init_vram_surfaces_the_library_status() {
        match SequenceIndex::init_vram(&SequenceOptions::default(), &[0]) {
            Ok(index) => assert_ne!(index.describe().unwrap().gpu_class(), None),
            Err(error) => assert_ne!(error.status, Status::Deferred, "a refusal is final"),
        }
    }

    // endregion: Construction

    // region: Ingest and Retrieval

    /// Mirrors the Sequence Indexes snippet of rust/README.md line by line; only the function
    /// around it, the build gate and its closing `Ok(())` differ.
    #[test]
    fn readme_quickstart() -> Result<()> {
        if !built_with(SequenceMetric::UTF8Containment) {
            return Ok(());
        }
        let options = SequenceOptions { metric: SequenceMetric::UTF8Containment, ..SequenceOptions::default() };
        let index = SequenceIndex::init_ram(&options, &[])?;
        let words = TapeView::of(["The Quick Brown Fox", "jumps over the lazy dog", "a single step"]);
        index.insert([Key::from(1u64), Key::from(2u64), Key::from(3u64)], words)?;

        let mut arena = Arena::new()?;
        let matches = index.search(TapeView::of(["LAZY DOG"]), 1, &mut arena)?;
        assert_eq!(matches.query(0)?.keys, [Key::from(2u64)]);
        Ok(())
    }

    /// Every sequence searched for comes back first under its own key, at distance zero.
    #[test]
    fn finds_the_inserted_entry() {
        if !built_with(SequenceMetric::default()) {
            return;
        }
        let index = SequenceIndex::init_ram(&SequenceOptions::default(), &[]).unwrap();
        index.insert(keys(1, 3), TapeView::of(["MKTAYIAKQR", "MKSAYIAKQR", "GAVLIMFWPS"])).unwrap();
        assert_eq!(size(&index).unwrap(), 3);

        let mut arena = Arena::new().unwrap();
        let matches = index.search(TapeView::of(["MKSAYIAKQR"]), 1, &mut arena).unwrap();
        let best = matches.query(0).unwrap();
        assert_eq!((best.keys, best.distances[0]), (&[Key::from(2u64)][..], 0.0));
    }

    /// Scores `matched` between equal nucleotides and `near` between `A` and `G`, zero elsewhere.
    fn nucleotide_similarities(matched: i8, near: i8) -> Box<[[i8; 256]; 256]> {
        let mut similarities = Box::new([[0i8; 256]; 256]);
        for nucleotide in *b"ACGT" {
            similarities[usize::from(nucleotide)][usize::from(nucleotide)] = matched;
        }
        similarities[usize::from(b'A')][usize::from(b'G')] = near;
        similarities[usize::from(b'G')][usize::from(b'A')] = near;
        similarities
    }

    /// A query that is the reverse complement of a read finds that read first, at distance zero.
    #[test]
    fn overlap_scores_the_reverse_complement() {
        if !built_with(SequenceMetric::DNAOverlap) {
            return;
        }
        let options = SequenceOptions { metric: SequenceMetric::DNAOverlap, ..SequenceOptions::default() };
        let index = SequenceIndex::init_ram(&options, &[]).unwrap();
        let reads =
            ["ACGTTGCAAGGCTTAACCGGTTACGATCGA", "GGCTTAACCGGTTACGATCGATTTGCAGCA", "TTTTTTTTTTTTTTTTTTTTTTTTTTTTTT"];
        index.insert(keys(1, 3), TapeView::of(reads)).unwrap();

        let mut arena = Arena::new().unwrap();
        let matches = index.search(TapeView::of(["TGCTGCAAATCGATCGTAACCGGTTAAGCC"]), 2, &mut arena).unwrap();
        let best = matches.query(0).unwrap();
        assert_eq!((best.keys[0], best.distances[0]), (Key::from(2u64), 0.0));
    }

    /// Under similarities where `A` and `G` are near, an `A` to `G` substitution ranks above an
    /// `A` to `C` one.
    #[test]
    fn alignment_ranks_by_similarities() {
        if !built_with(SequenceMetric::ProteinAlignment) {
            return;
        }
        let similarities = nucleotide_similarities(4, 3);
        let costs = SequenceCosts { similarities: Some(&similarities), gap: 4 };
        let options = SequenceOptions {
            metric: SequenceMetric::ProteinAlignment,
            costs: Some(costs),
            ..SequenceOptions::default()
        };
        let index = SequenceIndex::init_ram(&options, &[]).unwrap();
        index.insert(keys(1, 2), TapeView::of(["GCGTTGCAACGT", "CCGTTGCAACGT"])).unwrap();

        let mut arena = Arena::new().unwrap();
        let matches = index.search(TapeView::of(["ACGTTGCAACGT"]), 2, &mut arena).unwrap();
        let ranked = matches.query(0).unwrap();
        assert_eq!(ranked.keys, [Key::from(1u64), Key::from(2u64)]);
        assert!(ranked.distances[0] < ranked.distances[1]);
    }

    /// A substring of one entry finds that entry first, whatever its case, and a containment takes
    /// no costs.
    #[test]
    fn containment_finds_the_holding_text() {
        if !built_with(SequenceMetric::UTF8Containment) {
            return;
        }
        let options = SequenceOptions { metric: SequenceMetric::UTF8Containment, ..SequenceOptions::default() };
        let index = SequenceIndex::init_ram(&options, &[]).unwrap();
        let texts =
            ["The Quick Brown Fox jumps over the lazy dog", "a journey of a thousand miles begins with a single step"];
        index.insert(keys(1, 2), TapeView::of(texts)).unwrap();

        let mut arena = Arena::new().unwrap();
        let matches = index.search(TapeView::of(["BROWN FOX JUMPS"]), 2, &mut arena).unwrap();
        let hits = matches.query(0).unwrap();
        assert_eq!(hits.keys[0], Key::from(1u64));

        let costs = SequenceCosts { similarities: Some(&nucleotide_similarities(2, 0)), gap: 2 };
        let costed = SequenceOptions { costs: Some(costs), ..options };
        assert!(refused(SequenceIndex::init_ram(&costed, &[]), Status::ConfigMismatch));
    }

    #[test]
    fn gets_and_counts_every_entry_under_a_key() {
        if !built_with(SequenceMetric::UTF8Containment) {
            return;
        }
        let options = SequenceOptions { metric: SequenceMetric::UTF8Containment, ..SequenceOptions::default() };
        let index = SequenceIndex::init_ram(&options, &[]).unwrap();
        let shared = Key::from(7u64);
        index.insert([shared, shared], TapeView::of(["kitten", "sitting"])).unwrap();

        let stats = index.count(shared).unwrap();
        assert_eq!((stats.entries, stats.total_bytes, stats.largest_bytes), (2, 13, 7));
        assert!(index.contains(shared).unwrap() && !index.contains(Key::from(8u64)).unwrap());

        let mut arena = Arena::new().unwrap();
        let stored = index.get(shared, &mut arena).unwrap();
        assert_eq!(stored.iter().unwrap().collect::<Vec<_>>(), [&b"kitten"[..], &b"sitting"[..]]);
        assert_eq!(index.get(Key::from(8u64), &mut arena).unwrap().written(), 0, "an absent key yields none");
    }

    #[test]
    fn rejects_mismatched_key_and_entry_counts() {
        if !built_with(SequenceMetric::default()) {
            return;
        }
        let index = SequenceIndex::init_ram(&SequenceOptions::default(), &[]).unwrap();
        assert!(refused(index.insert(keys(0, 3), TapeView::of(["kitten"])), Status::ShapeMismatch));
        assert_eq!(size(&index).unwrap(), 0);
    }

    // endregion: Ingest and Retrieval

    // region: Serialization

    #[test]
    fn saves_and_loads_a_file() {
        if !built_with(SequenceMetric::default()) {
            return;
        }
        let scratch = ScratchDirectory::new("usearch-sequence-saves_and_loads_a_file");
        let path = scratch.path().join("index.safegraphs");
        let index = populated_index(32, 0, case_stream_key(0)).unwrap();
        index.on(&executor()).save(&path).unwrap();

        assert_eq!(SequenceIndex::metadata(&path).unwrap().metric, SequenceMetric::UTF8Containment);
        let restored = SequenceIndex::load_ram(&path).unwrap();
        assert_eq!(size(&restored).unwrap(), 32);
        assert!(restored.contains(Key::from(17u64)).unwrap());

        // A view serves the checkpoint in place and refuses changes, where RAM serves views at all.
        match SequenceIndex::view_ram(&path) {
            Ok(viewed) => {
                assert_eq!(size(&viewed).unwrap(), 32);
                assert!(refused(viewed.reserve(64, 0), Status::ReadOnly));
            }
            Err(error) => assert_eq!(error.status, Status::Unsupported),
        }
    }

    #[test]
    fn saves_and_loads_a_buffer() {
        if !built_with(SequenceMetric::default()) {
            return;
        }
        let index = populated_index(32, 0, case_stream_key(0)).unwrap();
        let mut arena = Arena::new().unwrap();
        let saved = index.save_buffer(&mut arena).unwrap();
        let monolith = saved.view().unwrap();
        assert!(!monolith.is_empty());

        assert_eq!(SequenceIndex::metadata_buffer(monolith).unwrap().metric, SequenceMetric::UTF8Containment);
        assert_eq!(size(&SequenceIndex::load_ram_buffer(monolith).unwrap()).unwrap(), 32);
        assert!(
            SequenceIndex::load_ram_buffer(&monolith[..monolith.len() - 1]).is_err(),
            "a short buffer must not be read"
        );
    }

    // endregion: Serialization

    // region: Refinement

    /// A round reports what it did, its closing audit judging every entry, and leaves each entry
    /// findable.
    #[test]
    fn refine_reports_a_round_over_every_entry() {
        if !built_with(SequenceMetric::default()) {
            return;
        }
        let index = populated_index(64, 0, case_stream_key(0)).unwrap();
        let report = index.on(&executor()).refine(SequenceRefineConfig::default()).unwrap();
        assert!(report.changed <= report.reselected);
        assert_eq!(report.reachability.audited, 64);
        assert!(index.contains(Key::from(17u64)).unwrap());
    }

    /// A plan keeps a stopped round live for the next call, and its finish reports the whole plan.
    #[test]
    fn a_refine_plan_resumes_and_finishes() {
        if !built_with(SequenceMetric::default()) {
            return;
        }
        let index = populated_index(64, 0, case_stream_key(0)).unwrap();
        let executor = executor();
        let (mut plan, mut phase) = (index.refine_plan(), PhaseProgress::default());
        let stopped = index.on(&executor).refine(SequenceRefineConfig {
            progress: Some(Progress::new(&mut |_, _| ControlFlow::Break(()))),
            plan: Some(&mut plan),
            phase: Some(&mut phase),
            ..SequenceRefineConfig::default()
        });
        if let Err(failure) = stopped {
            assert_eq!(failure.status, Status::Cancelled);
            assert!(phase.phase != Phase::Done && phase.completed <= phase.total);
            index
                .on(&executor)
                .refine(SequenceRefineConfig {
                    plan: Some(&mut plan),
                    phase: Some(&mut phase),
                    ..SequenceRefineConfig::default()
                })
                .unwrap();
        }
        assert_eq!(phase.phase, Phase::Done);
        assert_eq!(index.on(&executor).refine_plan_finish(&mut plan).unwrap().reachability.audited, 64);
    }

    /// A plan lives across calls on one executor, so a call on the calling thread cannot open one.
    #[test]
    fn a_refine_plan_needs_an_executor() {
        if !built_with(SequenceMetric::default()) {
            return;
        }
        let index = populated_index(0, 0, case_stream_key(0)).unwrap();
        let mut plan = index.refine_plan();
        let refined = index.refine(SequenceRefineConfig { plan: Some(&mut plan), ..SequenceRefineConfig::default() });
        assert!(refused(refined, Status::InvalidArgument));
    }

    // endregion: Refinement

    // region: Resharding

    /// Several sources into one target gather every entry there, and the other sources end empty
    /// and live.
    #[test]
    fn gathers_several_sources_into_one_target() {
        if !built_with(SequenceMetric::default()) {
            return;
        }
        let first = populated_index(32, 0, case_stream_key(0)).unwrap();
        let (second, third) = (
            populated_index(32, 32, case_stream_key(1)).unwrap(),
            populated_index(32, 64, case_stream_key(2)).unwrap(),
        );
        first
            .on(&executor())
            .reshard(SequenceReshardConfig {
                sources: &[&first, &second, &third],
                targets: &[&first],
                ..SequenceReshardConfig::default()
            })
            .unwrap();
        assert_eq!(size(&first).unwrap(), 96);
        assert!(first.contains(Key::from(40u64)).unwrap() && first.contains(Key::from(80u64)).unwrap());
        assert_eq!((size(&second).unwrap(), size(&third).unwrap()), (0, 0));
    }

    /// A stop cuts only the closing rounds, so every entry has moved; the plan it leaves live
    /// continues where it stopped, and a deferred receiver closes it.
    #[test]
    fn a_stopped_gather_continues_through_its_plan() {
        if !built_with(SequenceMetric::default()) {
            return;
        }
        let first = populated_index(16, 0, case_stream_key(0)).unwrap();
        let second = populated_index(16, 16, case_stream_key(1)).unwrap();
        let executor = executor();
        let (mut plan, mut phase) =
            (SequenceReshardPlan::over(&[&first, &second], &[&first]), PhaseProgress::default());
        let stopped = first.on(&executor).reshard(SequenceReshardConfig {
            progress: Some(Progress::new(&mut |_, _| ControlFlow::Break(()))),
            plan: Some(&mut plan),
            phase: Some(&mut phase),
            ..SequenceReshardConfig::default()
        });
        if let Err(failure) = stopped {
            assert_eq!(failure.status, Status::Cancelled);
            assert_ne!(phase.phase, Phase::Done, "a stop names the phase it stopped in");
        }
        assert_eq!(size(&first).unwrap(), 32);

        // A deferred call owns the plan it continues and hands it back once final.
        let continued = first.deferred(&executor).reshard(SequenceReshardConfig::from(plan)).unwrap();
        let (finished, config) = continued.with_inputs().wait();
        finished.unwrap();
        let plan = config.plan.expect("the call hands its plan back");
        let report = first.deferred(&executor).reshard_plan_finish(plan).unwrap().wait().unwrap();
        assert!(report.changed <= report.reselected);
    }

    /// One source into several targets cuts it between them, and the source stays live but empty.
    #[test]
    fn reshards_one_source_into_several_targets() {
        if !built_with(SequenceMetric::default()) {
            return;
        }
        let source = populated_index(64, 0, case_stream_key(0)).unwrap();
        let targets =
            [populated_index(0, 0, case_stream_key(0)).unwrap(), populated_index(0, 0, case_stream_key(0)).unwrap()];
        let report = source
            .on(&executor())
            .reshard(SequenceReshardConfig {
                sources: &[&source],
                targets: &[&targets[0], &targets[1]],
                seed: case_stream_key(1),
                ..SequenceReshardConfig::default()
            })
            .unwrap();
        assert!(report.changed <= report.reselected);
        let (left, right) = (size(&targets[0]).unwrap(), size(&targets[1]).unwrap());
        assert!(left != 0 && right != 0 && left + right == 64);
        assert_eq!(size(&source).unwrap(), 0);
    }

    /// A cut a stop interrupts keeps every entry moved, the next call naming the plan ends its
    /// rounds, and a deferred receiver closes it.
    #[test]
    fn reshards_one_source_into_several_targets_through_a_plan() {
        if !built_with(SequenceMetric::default()) {
            return;
        }
        let source = populated_index(64, 0, case_stream_key(0)).unwrap();
        let targets =
            [populated_index(0, 0, case_stream_key(0)).unwrap(), populated_index(0, 0, case_stream_key(0)).unwrap()];
        let executor = executor();
        let (mut plan, mut phase) =
            (SequenceReshardPlan::over(&[&source], &[&targets[0], &targets[1]]), PhaseProgress::default());
        let stopped = source.on(&executor).reshard(SequenceReshardConfig {
            progress: Some(Progress::new(&mut |_, _| ControlFlow::Break(()))),
            plan: Some(&mut plan),
            phase: Some(&mut phase),
            ..SequenceReshardConfig::default()
        });
        assert_eq!(size(&targets[0]).unwrap() + size(&targets[1]).unwrap(), 64);
        if stopped.is_err() {
            source
                .on(&executor)
                .reshard(SequenceReshardConfig {
                    plan: Some(&mut plan),
                    phase: Some(&mut phase),
                    ..SequenceReshardConfig::default()
                })
                .unwrap();
        }
        assert_eq!(phase.phase, Phase::Done);
        source.deferred(&executor).reshard_plan_finish(plan).unwrap().wait().unwrap();
    }

    /// One index as its only source and target has a single shard to recut, which the library
    /// refuses.
    #[test]
    fn a_recut_of_one_handle_is_unsupported() {
        if !built_with(SequenceMetric::default()) {
            return;
        }
        let index = populated_index(16, 0, case_stream_key(0)).unwrap();
        let recut = index.on(&executor()).reshard(SequenceReshardConfig {
            sources: &[&index],
            targets: &[&index],
            ..SequenceReshardConfig::default()
        });
        assert!(refused(recut, Status::Unsupported));
        assert_eq!(size(&index).unwrap(), 16);
    }

    /// Empty or repeated lists are malformed and a target holding foreign entries mismatches;
    /// every refusal leaves the entries where they were.
    #[test]
    fn refuses_malformed_lists_and_moves_nothing() {
        if !built_with(SequenceMetric::default()) {
            return;
        }
        let (first, second) =
            (populated_index(8, 0, case_stream_key(0)).unwrap(), populated_index(8, 8, case_stream_key(1)).unwrap());
        let executor = executor();
        let reshard = |sources: &[&SequenceIndex], targets: &[&SequenceIndex]| {
            first.on(&executor).reshard(SequenceReshardConfig { sources, targets, ..SequenceReshardConfig::default() })
        };
        assert!(refused(reshard(&[], &[&first]), Status::InvalidArgument));
        assert!(refused(reshard(&[&first, &first], &[&first]), Status::InvalidArgument));
        assert!(refused(reshard(&[&first], &[&second]), Status::ConfigMismatch));
        assert_eq!((size(&first).unwrap(), size(&second).unwrap()), (8, 8));
    }

    // endregion: Resharding
}

// endregion: Tests
