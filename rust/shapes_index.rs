//! Shape Search over 3D point clouds of any size, like molecules, conformers and protein backbones.
//!
//! Shapes cross as one [`TapeView`]: their points end to end, `x`, `y` and `z` together, and one
//! more offset than entries, counted in points, as an Apache Arrow `List` column lays them out.
//! Every verb comes from [`ShapesVerbs`], written once over the receiver: a [`ShapesIndex`] blocks
//! on the calling thread, `index.on(&executor)` blocks on an executor, and
//! `index.deferred(&executor)` answers a [`Deferred`](crate::Deferred) from the same verbs given
//! owned arguments.
//!
//! File: rust/shapes_index.rs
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
    Accepts, Arena, Blocking, CPUClass, Calling, Completion, DType, Deferring, Element, Error, Executor, GPUClass,
    Handles, Key, Matches, On, PhaseProgress, Predicate, Progress, ReshardHandles, Result, Status, Tape, TapeOffset,
    TapeView, Traversal, check, fail, lower_predicate, lower_progress, nvme_options, output_slot, path_view,
    path_views, ram_options, read_named, spelling, usearch_arena_t, usearch_bytes_view_t,
    usearch_completion_blocking_k, usearch_completion_t, usearch_cpu_class_t, usearch_dtype_t, usearch_executor_t,
    usearch_gpu_class_t, usearch_key_t, usearch_keys_tape_view_t, usearch_keys_view_t, usearch_load_path_name,
    usearch_load_path_t, usearch_matches_view_t, usearch_nvme_options_t, usearch_outcome_t, usearch_predicate_t,
    usearch_progress_t, usearch_ram_options_t, usearch_rows_view_t, usearch_status_t, usearch_tape_view_t,
    usearch_traversal_t, usearch_vram_options_t, vram_options,
};

// region: Raw Declarations

pub type usearch_shapes_index_t = *mut c_void;
pub type usearch_shapes_cursor_t = *mut c_void;
pub type usearch_shapes_refine_plan_t = *mut c_void;
pub type usearch_shapes_reshard_plan_t = *mut c_void;
pub type usearch_shapes_metric_t = c_int;

#[repr(C)]
pub struct usearch_shapes_init_ram_t {
    pub index: *mut usearch_shapes_index_t,
    pub outcome: *mut usearch_outcome_t,
    pub metric: usearch_shapes_metric_t,
    pub quantization: usearch_dtype_t,
    pub points: usize,
    pub connectivity: usize,
    pub values_per_key: usize,
    pub ram: usearch_ram_options_t,
    pub cpu_class_ceiling: usearch_cpu_class_t,
    pub shard_capacity: usize,
    pub memory_limit: usize,
}

#[repr(C)]
pub struct usearch_shapes_init_vram_t {
    pub index: *mut usearch_shapes_index_t,
    pub outcome: *mut usearch_outcome_t,
    pub metric: usearch_shapes_metric_t,
    pub quantization: usearch_dtype_t,
    pub points: usize,
    pub connectivity: usize,
    pub values_per_key: usize,
    pub vram: usearch_vram_options_t,
    pub gpu_class_ceiling: usearch_gpu_class_t,
    pub shard_capacity: usize,
}

#[repr(C)]
pub struct usearch_shapes_load_ram_t {
    pub index: *mut usearch_shapes_index_t,
    pub executor: usearch_executor_t,
    pub outcome: *mut usearch_outcome_t,
    pub completion: usearch_completion_t,
    pub path: usearch_bytes_view_t,
    pub ram: usearch_ram_options_t,
    pub cpu_class_ceiling: usearch_cpu_class_t,
    pub shard_capacity: usize,
    pub memory_limit: usize,
    pub connectivity: usize,
    pub values_per_key: usize,
    pub progress: usearch_progress_t,
}

#[repr(C)]
pub struct usearch_shapes_load_ram_buffer_t {
    pub index: *mut usearch_shapes_index_t,
    pub executor: usearch_executor_t,
    pub outcome: *mut usearch_outcome_t,
    pub completion: usearch_completion_t,
    pub buffer: usearch_bytes_view_t,
    pub ram: usearch_ram_options_t,
    pub cpu_class_ceiling: usearch_cpu_class_t,
    pub shard_capacity: usize,
    pub memory_limit: usize,
    pub connectivity: usize,
    pub values_per_key: usize,
    pub progress: usearch_progress_t,
}

#[repr(C)]
pub struct usearch_shapes_load_vram_t {
    pub index: *mut usearch_shapes_index_t,
    pub executor: usearch_executor_t,
    pub outcome: *mut usearch_outcome_t,
    pub completion: usearch_completion_t,
    pub path: usearch_bytes_view_t,
    pub vram: usearch_vram_options_t,
    pub gpu_class_ceiling: usearch_gpu_class_t,
    pub shard_capacity: usize,
    pub connectivity: usize,
    pub values_per_key: usize,
    pub progress: usearch_progress_t,
}

#[repr(C)]
pub struct usearch_shapes_load_vram_buffer_t {
    pub index: *mut usearch_shapes_index_t,
    pub executor: usearch_executor_t,
    pub outcome: *mut usearch_outcome_t,
    pub completion: usearch_completion_t,
    pub buffer: usearch_bytes_view_t,
    pub vram: usearch_vram_options_t,
    pub gpu_class_ceiling: usearch_gpu_class_t,
    pub shard_capacity: usize,
    pub connectivity: usize,
    pub values_per_key: usize,
    pub progress: usearch_progress_t,
}

#[repr(C)]
pub struct usearch_shapes_view_ram_t {
    pub index: *mut usearch_shapes_index_t,
    pub outcome: *mut usearch_outcome_t,
    pub path: usearch_bytes_view_t,
    pub cpu_class_ceiling: usearch_cpu_class_t,
}

#[repr(C)]
pub struct usearch_shapes_view_nvme_t {
    pub index: *mut usearch_shapes_index_t,
    pub executor: usearch_executor_t,
    pub outcome: *mut usearch_outcome_t,
    pub completion: usearch_completion_t,
    pub path: usearch_bytes_view_t,
    pub nvme: usearch_nvme_options_t,
    pub cpu_class_ceiling: usearch_cpu_class_t,
    pub key_table_limit: usize,
}

#[repr(C)]
pub struct usearch_shapes_reserve_t {
    pub index: usearch_shapes_index_t,
    pub executor: usearch_executor_t,
    pub outcome: *mut usearch_outcome_t,
    pub completion: usearch_completion_t,
    pub entries: usize,
    pub points: usize,
}

#[repr(C)]
pub struct usearch_shapes_clear_t {
    pub index: usearch_shapes_index_t,
    pub executor: usearch_executor_t,
    pub outcome: *mut usearch_outcome_t,
    pub completion: usearch_completion_t,
}

#[repr(C)]
pub struct usearch_shapes_insert_t {
    pub index: usearch_shapes_index_t,
    pub executor: usearch_executor_t,
    pub outcome: *mut usearch_outcome_t,
    pub completion: usearch_completion_t,
    pub count: usize,
    pub keys: usearch_keys_view_t,
    pub shapes: usearch_tape_view_t,
    pub expansion_factor: usize,
    pub progress: usearch_progress_t,
    pub stats: *mut usearch_traversal_stats_t,
}

#[repr(C)]
pub struct usearch_shapes_refine_t {
    pub index: usearch_shapes_index_t,
    pub executor: usearch_executor_t,
    pub outcome: *mut usearch_outcome_t,
    pub completion: usearch_completion_t,
    pub report: *mut usearch_refine_report_t,
    pub refine: usearch_refine_options_t,
    pub progress: usearch_progress_t,
    pub stats: *mut usearch_traversal_stats_t,
    pub plan: *mut usearch_shapes_refine_plan_t,
    pub phase: *mut usearch_phase_progress_t,
}

#[repr(C)]
pub struct usearch_shapes_refine_plan_finish_t {
    pub index: usearch_shapes_index_t,
    pub executor: usearch_executor_t,
    pub outcome: *mut usearch_outcome_t,
    pub completion: usearch_completion_t,
    pub plan: usearch_shapes_refine_plan_t,
    pub report: *mut usearch_refine_report_t,
}

#[repr(C)]
pub struct usearch_shapes_health_t {
    pub index: usearch_shapes_index_t,
    pub executor: usearch_executor_t,
    pub outcome: *mut usearch_outcome_t,
    pub completion: usearch_completion_t,
    pub reachability: *mut usearch_reachability_t,
}

#[repr(C)]
pub struct usearch_shapes_search_t {
    pub index: usearch_shapes_index_t,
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

pub type usearch_shapes_key_stats_t = ShapesKeyStats;

#[repr(C)]
pub struct usearch_shapes_count_t {
    pub index: usearch_shapes_index_t,
    pub executor: usearch_executor_t,
    pub outcome: *mut usearch_outcome_t,
    pub completion: usearch_completion_t,
    pub key: usearch_key_t,
    pub key_stats: *mut usearch_shapes_key_stats_t,
}

#[repr(C)]
pub struct usearch_shapes_get_t {
    pub index: usearch_shapes_index_t,
    pub executor: usearch_executor_t,
    pub outcome: *mut usearch_outcome_t,
    pub completion: usearch_completion_t,
    pub key: usearch_key_t,
    pub shapes: *mut usearch_tape_view_t,
    pub written: *mut usize,
    pub arena: usearch_arena_t,
    pub outputs_dtype: usearch_dtype_t,
}

#[repr(C)]
pub struct usearch_shapes_reshard_t {
    pub sources_count: usize,
    pub sources: *const usearch_shapes_index_t,
    pub targets_count: usize,
    pub targets: *const usearch_shapes_index_t,
    pub executor: usearch_executor_t,
    pub outcome: *mut usearch_outcome_t,
    pub completion: usearch_completion_t,
    pub report: *mut usearch_refine_report_t,
    pub refine: usearch_refine_options_t,
    pub seed: u64,
    pub progress: usearch_progress_t,
    pub stats: *mut usearch_traversal_stats_t,
    pub plan: *mut usearch_shapes_reshard_plan_t,
    pub phase: *mut usearch_phase_progress_t,
}

#[repr(C)]
pub struct usearch_shapes_reshard_plan_finish_t {
    pub executor: usearch_executor_t,
    pub outcome: *mut usearch_outcome_t,
    pub completion: usearch_completion_t,
    pub plan: usearch_shapes_reshard_plan_t,
    pub report: *mut usearch_refine_report_t,
}

#[repr(C)]
pub struct usearch_shapes_cursor_init_t {
    pub cursor: *mut usearch_shapes_cursor_t,
    pub outcome: *mut usearch_outcome_t,
    pub index: usearch_shapes_index_t,
    pub executor: usearch_executor_t,
    pub starts_count: usize,
    pub starts: *const usearch_key_t,
}

#[repr(C)]
pub struct usearch_shapes_cursor_next_t {
    pub cursor: usearch_shapes_cursor_t,
    pub outcome: *mut usearch_outcome_t,
    pub index: usearch_shapes_index_t,
    pub executor: usearch_executor_t,
    pub completion: usearch_completion_t,
    pub keys: *mut usearch_keys_view_t,
    pub links: *mut usearch_keys_tape_view_t,
    pub written: *mut usize,
    pub arena: usearch_arena_t,
    pub wanted: usize,
}

#[repr(C)]
pub struct usearch_shapes_sample_t {
    pub index: usearch_shapes_index_t,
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
pub struct usearch_shapes_save_t {
    pub index: usearch_shapes_index_t,
    pub executor: usearch_executor_t,
    pub outcome: *mut usearch_outcome_t,
    pub completion: usearch_completion_t,
    pub path: usearch_bytes_view_t,
    pub progress: usearch_progress_t,
}

#[repr(C)]
pub struct usearch_shapes_save_buffer_t {
    pub index: usearch_shapes_index_t,
    pub executor: usearch_executor_t,
    pub outcome: *mut usearch_outcome_t,
    pub completion: usearch_completion_t,
    pub monolith: *mut usearch_bytes_view_t,
    pub arena: usearch_arena_t,
    pub progress: usearch_progress_t,
}

pub type usearch_shapes_metadata_t = ShapesMetadata;

#[repr(C)]
pub struct usearch_shapes_metadata_read_t {
    pub executor: usearch_executor_t,
    pub outcome: *mut usearch_outcome_t,
    pub completion: usearch_completion_t,
    pub path: usearch_bytes_view_t,
    pub metadata: *mut usearch_shapes_metadata_t,
}

#[repr(C)]
pub struct usearch_shapes_metadata_read_buffer_t {
    pub executor: usearch_executor_t,
    pub outcome: *mut usearch_outcome_t,
    pub completion: usearch_completion_t,
    pub buffer: usearch_bytes_view_t,
    pub metadata: *mut usearch_shapes_metadata_t,
}

pub type usearch_shapes_index_description_t = ShapesIndexDescription;

#[repr(C)]
pub struct usearch_shapes_describe_t {
    pub index: usearch_shapes_index_t,
    pub executor: usearch_executor_t,
    pub outcome: *mut usearch_outcome_t,
    pub completion: usearch_completion_t,
    pub description: *mut usearch_shapes_index_description_t,
}

unsafe extern "C" {
    pub fn usearch_shapes_metric_name(metric: usearch_shapes_metric_t) -> *const c_char;
    pub fn usearch_shapes_metric_from_name(
        name: usearch_bytes_view_t,
        metric: *mut usearch_shapes_metric_t,
    ) -> usearch_status_t;

    pub fn usearch_shapes_init_ram(arguments: *mut usearch_shapes_init_ram_t);
    pub fn usearch_shapes_init_vram(arguments: *mut usearch_shapes_init_vram_t);
    pub fn usearch_shapes_load_ram(arguments: *mut usearch_shapes_load_ram_t);
    pub fn usearch_shapes_load_ram_buffer(arguments: *mut usearch_shapes_load_ram_buffer_t);
    pub fn usearch_shapes_load_vram(arguments: *mut usearch_shapes_load_vram_t);
    pub fn usearch_shapes_load_vram_buffer(arguments: *mut usearch_shapes_load_vram_buffer_t);
    pub fn usearch_shapes_view_ram(arguments: *mut usearch_shapes_view_ram_t);
    pub fn usearch_shapes_view_nvme(arguments: *mut usearch_shapes_view_nvme_t);
    pub fn usearch_shapes_free(index: usearch_shapes_index_t);

    pub fn usearch_shapes_reserve(arguments: *mut usearch_shapes_reserve_t);
    pub fn usearch_shapes_clear(arguments: *mut usearch_shapes_clear_t);
    pub fn usearch_shapes_insert(arguments: *mut usearch_shapes_insert_t);
    pub fn usearch_shapes_refine(arguments: *mut usearch_shapes_refine_t);
    pub fn usearch_shapes_refine_plan_finish(arguments: *mut usearch_shapes_refine_plan_finish_t);
    pub fn usearch_shapes_refine_plan_free(plan: usearch_shapes_refine_plan_t);
    pub fn usearch_shapes_health(arguments: *mut usearch_shapes_health_t);
    pub fn usearch_shapes_search(arguments: *mut usearch_shapes_search_t);
    pub fn usearch_shapes_count(arguments: *mut usearch_shapes_count_t);
    pub fn usearch_shapes_get(arguments: *mut usearch_shapes_get_t);
    pub fn usearch_shapes_reshard(arguments: *mut usearch_shapes_reshard_t);
    pub fn usearch_shapes_reshard_plan_finish(arguments: *mut usearch_shapes_reshard_plan_finish_t);
    pub fn usearch_shapes_reshard_plan_free(plan: usearch_shapes_reshard_plan_t);
    pub fn usearch_shapes_sample(arguments: *mut usearch_shapes_sample_t);

    pub fn usearch_shapes_cursor_init(arguments: *mut usearch_shapes_cursor_init_t);
    pub fn usearch_shapes_cursor_next(arguments: *mut usearch_shapes_cursor_next_t);
    pub fn usearch_shapes_cursor_free(cursor: usearch_shapes_cursor_t);

    pub fn usearch_shapes_save(arguments: *mut usearch_shapes_save_t);
    pub fn usearch_shapes_save_buffer(arguments: *mut usearch_shapes_save_buffer_t);
    pub fn usearch_shapes_metadata_read(arguments: *mut usearch_shapes_metadata_read_t);
    pub fn usearch_shapes_metadata_read_buffer(arguments: *mut usearch_shapes_metadata_read_buffer_t);
    pub fn usearch_shapes_describe(arguments: *mut usearch_shapes_describe_t);
}

// endregion: Raw Declarations

// region: Geometry

/// The shape kinds, every one invariant to rotation and translation, the unordered ones to
/// reflection and point order as well.
#[repr(i32)]
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default, Hash)]
#[non_exhaustive]
pub enum ShapesMetric {
    /// The mean distance from every point to its nearest partner, both ways, after aligning the
    /// principal axes under all eight sign flips.
    #[default]
    Chamfer = 1,
    /// The largest distance from any point to its nearest partner, aligned as Chamfer aligns.
    Hausdorff = 2,
    /// How far apart each side's internal distances are under the best transport plan.
    GromovWasserstein = 3,
    /// An exact transport plan between the points, alternated with the best rotation or reflection.
    WassersteinProcrustes = 4,
    /// A monotone path along two ordered chains, alternated with the best proper rotation.
    WarpingProcrustes = 5,
    /// Ordered C-alpha backbones superposed by proper rotations, scored like TM-score.
    ProteinSuperposition = 6,
    /// Ordered RNA C3' traces, as the protein kind at US-align's RNA scale.
    RNASuperposition = 7,
}

impl ShapesMetric {
    fn from_raw(value: usearch_shapes_metric_t) -> Option<Self> {
        let metric = match value {
            1 => ShapesMetric::Chamfer,
            2 => ShapesMetric::Hausdorff,
            3 => ShapesMetric::GromovWasserstein,
            4 => ShapesMetric::WassersteinProcrustes,
            5 => ShapesMetric::WarpingProcrustes,
            6 => ShapesMetric::ProteinSuperposition,
            7 => ShapesMetric::RNASuperposition,
            _ => return None,
        };
        Some(metric)
    }
}

impl fmt::Display for ShapesMetric {
    /// Writes the metric's name, which `from_str` reads back.
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(spelling(usearch_shapes_metric_name, *self as c_int))
    }
}

impl FromStr for ShapesMetric {
    type Err = Error;

    /// Reads a metric back from the name `Display` writes, refusing any other.
    fn from_str(text: &str) -> Result<Self> {
        read_named(text, usearch_shapes_metric_from_name, ShapesMetric::from_raw)
    }
}

/// Construction options of a shape index; [`ShapesIndex::init_ram`] and [`ShapesIndex::init_vram`]
/// both take it.
#[derive(Clone, PartialEq, Eq, Debug, Hash)]
pub struct ShapesOptions {
    /// The kind every pair is scored under.
    pub metric: ShapesMetric,
    /// The dtype points are stored in, `f16` or `f32`.
    pub quantization: DType,
    /// The frozen point count, when every entry has one; zero admits any count.
    pub points: usize,
    /// Graph links per node; zero derives it.
    pub connectivity: usize,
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

impl Default for ShapesOptions {
    fn default() -> Self {
        ShapesOptions {
            metric: ShapesMetric::default(),
            quantization: DType::F32,
            points: 0,
            connectivity: 0,
            values_per_key: 0,
            shard_capacity: 0,
            cpu_class_ceiling: None,
            gpu_class_ceiling: None,
        }
    }
}

/// The kind and geometry a checkpoint froze - everything a reader learns without opening it.
#[repr(C)]
#[derive(Clone, Copy, PartialEq, Eq, Debug, Hash)]
#[non_exhaustive]
pub struct ShapesMetadata {
    /// The kind the checkpoint scores with.
    pub metric: ShapesMetric,
    /// The dtype its points are stored in.
    pub quantization: DType,
    /// The frozen point count; zero admits any.
    pub points: usize,
    /// Connections per node the graph was built with.
    pub connectivity: usize,
}

impl Default for ShapesMetadata {
    fn default() -> Self {
        ShapesMetadata { metric: ShapesMetric::default(), quantization: DType::F32, points: 0, connectivity: 0 }
    }
}

/// A live index's frozen metadata and current counters, each read once, so under concurrent
/// insertions they may come from slightly different moments.
#[repr(C)]
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default, Hash)]
#[non_exhaustive]
pub struct ShapesIndexDescription {
    /// The frozen metric, quantization, point count and connectivity, as a checkpoint reports them.
    pub metadata: ShapesMetadata,
    /// Stored entries.
    pub size: usize,
    /// Entries hosted without growing again.
    pub capacity: usize,
    /// Points across every stored entry.
    pub total_points: usize,
    /// Bytes the handle holds, payload storage included; traversal scratch is the executor's.
    pub memory_usage: usize,
    /// The CPU class dispatch picked, read by [`ShapesIndexDescription::cpu_class`].
    cpu_class: usearch_cpu_class_t,
    /// The GPU class dispatch picked, read by [`ShapesIndexDescription::gpu_class`].
    gpu_class: usearch_gpu_class_t,
    /// Live shards.
    pub shards_count: usize,
    /// How the last load read the parts, spelled by [`ShapesIndexDescription::load_path`].
    load_path: usearch_load_path_t,
}

impl ShapesIndexDescription {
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

/// What one key holds: its entries, and their point counts in total and at most.
#[repr(C)]
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default, Hash)]
#[non_exhaustive]
pub struct ShapesKeyStats {
    /// Entries stored under the key; zero means the index holds none.
    pub entries: usize,
    /// Points across those entries.
    pub total_points: usize,
    /// Points of the largest of them.
    pub largest_points: usize,
}

// endregion: Geometry

// region: Configs

/// A checkpoint path and how it is copied into a new index in host memory; see
/// [`ShapesIndex::load_ram`].
pub struct ShapesLoadRAMConfig<'config> {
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
    /// Reports the shards placed and stops wherever it says to; a stopped load creates no index.
    pub progress: Option<Progress<'config>>,
    /// Reports the call makes at most, the last at completion; zero derives to ten.
    pub progress_steps: usize,
}

impl<'config, Location: AsRef<Path> + ?Sized> From<&'config Location> for ShapesLoadRAMConfig<'config> {
    fn from(path: &'config Location) -> Self {
        ShapesLoadRAMConfig {
            path: path.as_ref(),
            executor: None,
            memory_domains: &[],
            cpu_class_ceiling: None,
            values_per_key: 0,
            shard_capacity: 0,
            connectivity: 0,
            progress: None,
            progress_steps: 0,
        }
    }
}

/// A checkpoint path and how it is uploaded into a new index on devices; see
/// [`ShapesIndex::load_vram`].
pub struct ShapesLoadVRAMConfig<'config> {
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
    /// Reports the shards placed and stops wherever it says to; a stopped load creates no index.
    pub progress: Option<Progress<'config>>,
    /// Reports the call makes at most, the last at completion; zero derives to ten.
    pub progress_steps: usize,
}

impl<'config, Location: AsRef<Path> + ?Sized> From<&'config Location> for ShapesLoadVRAMConfig<'config> {
    fn from(path: &'config Location) -> Self {
        ShapesLoadVRAMConfig {
            path: path.as_ref(),
            executor: None,
            gpu_class_ceiling: None,
            values_per_key: 0,
            shard_capacity: 0,
            connectivity: 0,
            progress: None,
            progress_steps: 0,
        }
    }
}

/// A serialized monolith and how it is copied into a new index in host memory; see
/// [`ShapesIndex::load_ram_buffer`].
pub struct ShapesLoadRAMBufferConfig<'config> {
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
    /// Reports the shards placed and stops wherever it says to; a stopped load creates no index.
    pub progress: Option<Progress<'config>>,
    /// Reports the call makes at most, the last at completion; zero derives to ten.
    pub progress_steps: usize,
}

impl<'config> From<&'config [u8]> for ShapesLoadRAMBufferConfig<'config> {
    fn from(buffer: &'config [u8]) -> Self {
        ShapesLoadRAMBufferConfig {
            buffer,
            executor: None,
            memory_domains: &[],
            cpu_class_ceiling: None,
            values_per_key: 0,
            shard_capacity: 0,
            connectivity: 0,
            progress: None,
            progress_steps: 0,
        }
    }
}

impl<'config, Bytes: Deref<Target = [u8]>> From<&'config Bytes> for ShapesLoadRAMBufferConfig<'config> {
    fn from(bytes: &'config Bytes) -> Self {
        ShapesLoadRAMBufferConfig::from(&**bytes)
    }
}

/// A serialized monolith and how it is uploaded into a new index on devices; see
/// [`ShapesIndex::load_vram_buffer`].
pub struct ShapesLoadVRAMBufferConfig<'config> {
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
    /// Reports the shards placed and stops wherever it says to; a stopped load creates no index.
    pub progress: Option<Progress<'config>>,
    /// Reports the call makes at most, the last at completion; zero derives to ten.
    pub progress_steps: usize,
}

impl<'config> From<&'config [u8]> for ShapesLoadVRAMBufferConfig<'config> {
    fn from(buffer: &'config [u8]) -> Self {
        ShapesLoadVRAMBufferConfig {
            buffer,
            executor: None,
            gpu_class_ceiling: None,
            values_per_key: 0,
            shard_capacity: 0,
            connectivity: 0,
            progress: None,
            progress_steps: 0,
        }
    }
}

impl<'config, Bytes: Deref<Target = [u8]>> From<&'config Bytes> for ShapesLoadVRAMBufferConfig<'config> {
    fn from(bytes: &'config Bytes) -> Self {
        ShapesLoadVRAMBufferConfig::from(&**bytes)
    }
}

/// A checkpoint path and the drives it is served from in place; see [`ShapesIndex::view_nvme`].
pub struct ShapesViewNVMEConfig<'config> {
    /// A `.safegraphs` monolith or a `.safegraphs.json` manifest.
    pub path: &'config Path,
    /// The executor the open fans out over; `None` opens on the calling thread.
    pub executor: Option<&'config Executor>,
    /// Devices or directories to serve the parts from; empty serves each where its manifest points.
    pub paths: &'config [&'config Path],
    /// The newest class dispatch may pick, intersected with what the machine runs, so a class the
    /// machine lacks narrows rather than refuses; `None` means no ceiling.
    pub cpu_class_ceiling: Option<CPUClass>,
    /// Bytes of a key table held on the executor's memory domain, which `count`, `get`, `sample`
    /// and cursors from start keys read; zero holds none.
    pub key_table_limit: usize,
}

impl<'config, Location: AsRef<Path> + ?Sized> From<&'config Location> for ShapesViewNVMEConfig<'config> {
    fn from(path: &'config Location) -> Self {
        ShapesViewNVMEConfig {
            path: path.as_ref(),
            executor: None,
            paths: &[],
            cpu_class_ceiling: None,
            key_table_limit: 0,
        }
    }
}

/// The shapes an insertion adds and the knobs of its walks; see [`ShapesVerbs::insert`].
pub struct ShapesInsertConfig<'config, Value: Clone, Offset: Clone = u64, Stats = &'config mut DenseTraversalStats> {
    /// One entry per key, its points end to end, converted on the way in where `Value` differs
    /// from the stored quantization.
    pub shapes: TapeView<'config, [Value; 3], Offset>,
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

impl<'config, Value: Clone, Offset: Clone, Stats> From<TapeView<'config, [Value; 3], Offset>>
    for ShapesInsertConfig<'config, Value, Offset, Stats>
{
    fn from(shapes: TapeView<'config, [Value; 3], Offset>) -> Self {
        ShapesInsertConfig { shapes, expansion_factor: 0, progress: None, progress_steps: 0, stats: None }
    }
}

/// The matches a search keeps and the knobs of its walk; see [`ShapesVerbs::search`].
pub struct ShapesSearchConfig<'config, Stats = &'config mut DenseTraversalStats> {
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

impl<Stats> From<usize> for ShapesSearchConfig<'_, Stats> {
    fn from(wanted: usize) -> Self {
        ShapesSearchConfig {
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

/// How [`ShapesVerbs::refine`] runs; a blocking call takes its plan and reports by reference, a
/// deferred one owns them.
pub struct ShapesRefineConfig<
    'config,
    Plan = &'config mut ShapesRefinePlan<'config>,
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

impl<Plan, Stats, Phase> Default for ShapesRefineConfig<'_, Plan, Stats, Phase> {
    fn default() -> Self {
        ShapesRefineConfig::with_plan(None)
    }
}

impl<'index, Stats, Phase> From<ShapesRefinePlan<'index>>
    for ShapesRefineConfig<'_, ShapesRefinePlan<'index>, Stats, Phase>
{
    /// A deferred call owning `plan`, with every other knob derived.
    fn from(plan: ShapesRefinePlan<'index>) -> Self {
        ShapesRefineConfig::with_plan(Some(plan))
    }
}

impl<Plan, Stats, Phase> ShapesRefineConfig<'_, Plan, Stats, Phase> {
    fn with_plan(plan: Option<Plan>) -> Self {
        ShapesRefineConfig {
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

/// The handles a reshard moves between and its knobs; see [`ShapesVerbs::reshard`].
pub struct ShapesReshardConfig<
    'config,
    Plan = &'config mut ShapesReshardPlan<'config>,
    Stats = &'config mut DenseTraversalStats,
    Phase = &'config mut PhaseProgress,
> {
    /// The handles whose entries move, each named once; a call holding a plan moves the plan's.
    pub sources: &'config [&'config ShapesIndex],
    /// The handles the entries move into, each a source itself or empty; a plan names its own.
    pub targets: &'config [&'config ShapesIndex],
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

impl<Plan, Stats, Phase> Default for ShapesReshardConfig<'_, Plan, Stats, Phase> {
    fn default() -> Self {
        ShapesReshardConfig::with_plan(None)
    }
}

impl<'indexes, Stats, Phase> From<ShapesReshardPlan<'indexes>>
    for ShapesReshardConfig<'_, ShapesReshardPlan<'indexes>, Stats, Phase>
{
    /// A deferred call owning `plan`, naming no handle, since the plan holds its own.
    fn from(plan: ShapesReshardPlan<'indexes>) -> Self {
        ShapesReshardConfig::with_plan(Some(plan))
    }
}

impl<Plan, Stats, Phase> ShapesReshardConfig<'_, Plan, Stats, Phase> {
    fn with_plan(plan: Option<Plan>) -> Self {
        ShapesReshardConfig {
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

/// A refine between calls, which [`ShapesVerbs::refine_plan_finish`] closes and its
/// drop frees, finished or not.
#[derive(Debug)]
pub struct ShapesRefinePlan<'index> {
    handle: usearch_shapes_refine_plan_t,
    opened_over: PhantomData<(&'index ShapesIndex, &'index Executor)>,
}

/// A reshard between calls, which [`ShapesVerbs::reshard_plan_finish`] closes and its
/// drop frees, finished or not.
#[derive(Debug)]
pub struct ShapesReshardPlan<'indexes> {
    handle: usearch_shapes_reshard_plan_t,
    sources: Vec<usearch_shapes_index_t>,
    targets: Vec<usearch_shapes_index_t>,
    opened_over: PhantomData<(&'indexes ShapesIndex, &'indexes Executor)>,
}

impl<'indexes> ShapesReshardPlan<'indexes> {
    /// Makes a fresh plan moving the entries of `sources` into `targets`, which the first call
    /// holding it opens on its executor; every call holding it moves these handles rather than its
    /// config's.
    pub fn over(sources: &[&'indexes ShapesIndex], targets: &[&'indexes ShapesIndex]) -> Self {
        ShapesReshardPlan {
            handle: ptr::null_mut(),
            sources: sources.iter().map(|named| named.handle).collect(),
            targets: targets.iter().map(|named| named.handle).collect(),
            opened_over: PhantomData,
        }
    }
}

// Safety: a plan is driven by one call at a time, which the `&mut` holding it enforces.
unsafe impl Send for ShapesRefinePlan<'_> {}
unsafe impl Send for ShapesReshardPlan<'_> {}

impl Drop for ShapesRefinePlan<'_> {
    fn drop(&mut self) {
        unsafe { usearch_shapes_refine_plan_free(self.handle) }
    }
}

impl Drop for ShapesReshardPlan<'_> {
    fn drop(&mut self) {
        unsafe { usearch_shapes_reshard_plan_free(self.handle) }
    }
}

impl<Value: Clone + 'static, Offset: Clone + 'static>
    Accepts<ShapesInsertConfig<'static, Value, Offset, DenseTraversalStats>> for Deferring
{
}
impl Accepts<ShapesSearchConfig<'static, DenseTraversalStats>> for Deferring {}
impl Accepts<ShapesRefineConfig<'static, ShapesRefinePlan<'_>, DenseTraversalStats, PhaseProgress>> for Deferring {}
impl Accepts<ShapesReshardConfig<'static, ShapesReshardPlan<'_>, DenseTraversalStats, PhaseProgress>> for Deferring {}

// endregion: Configs

// region: Shapes Index

/// Shape Search Index over 3D point clouds, whose verbs come from [`ShapesVerbs`].
/// [`ShapesIndex::clear`] alone takes `&mut self`.
///
/// ```no_run
/// use usearch::*;
///
/// let index = ShapesIndex::init_ram(&ShapesOptions::default(), &[])?;
/// let pair: [[f32; 3]; 2] = [[0.0, 0.0, 0.0], [1.1, 0.0, 0.0]];
/// let triple: [[f32; 3]; 3] = [[0.0, 0.0, 0.0], [1.5, 0.0, 0.0], [0.0, 1.5, 0.0]];
/// index.insert([Key::from(1u64), Key::from(2u64)], TapeView::of([&pair[..], &triple[..]]))?;
/// let mut arena = Arena::new()?;
/// let matches = index.search(TapeView::of([&triple[..]]), 1, &mut arena)?;
/// assert_eq!(matches.query(0)?.keys, [Key::from(2u64)]);
/// # Ok::<(), usearch::Error>(())
/// ```
///
/// Dropping it waits for every deferred call naming the index, then frees it.
#[derive(Debug)]
pub struct ShapesIndex {
    handle: usearch_shapes_index_t,
}

// Safety: the library documents a handle as shareable across threads.
unsafe impl Send for ShapesIndex {}
unsafe impl Sync for ShapesIndex {}

impl Drop for ShapesIndex {
    fn drop(&mut self) {
        unsafe { usearch_shapes_free(self.handle) };
    }
}

impl ShapesIndex {
    /// An index whose handle a constructor is about to fill.
    fn null() -> Self {
        ShapesIndex { handle: ptr::null_mut() }
    }

    /// The receiver whose verbs block on `executor`, contended while another call holds it.
    ///
    /// Rust-only.
    pub fn on<'index>(&'index self, executor: &'index Executor) -> On<'index, ShapesIndex> {
        On { index: self, executor, completion: PhantomData }
    }

    /// The receiver whose verbs submit their calls to `executor`, answering a
    /// [`Deferred`](crate::Deferred) from the same verbs given owned arguments.
    ///
    /// Rust-only.
    pub fn deferred<'index>(&'index self, executor: &'index Executor) -> On<'index, ShapesIndex, Deferring> {
        On { index: self, executor, completion: PhantomData }
    }

    /// Makes a fresh refine plan for this index, opened by the first call given it on its executor.
    pub fn refine_plan(&self) -> ShapesRefinePlan<'_> {
        ShapesRefinePlan { handle: ptr::null_mut(), opened_over: PhantomData }
    }

    /// Erases all entries on the calling thread, keeping the reserved capacity and frozen geometry.
    pub fn clear(&mut self) -> Result<()> {
        let mut outcome = usearch_outcome_t::default();
        unsafe {
            usearch_shapes_clear(&mut usearch_shapes_clear_t {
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
    pub fn init_ram(options: &ShapesOptions, memory_domains: &[i32]) -> Result<Self> {
        let mut index = ShapesIndex::null();
        let mut outcome = usearch_outcome_t::default();
        unsafe {
            usearch_shapes_init_ram(&mut usearch_shapes_init_ram_t {
                index: &mut index.handle,
                outcome: &mut outcome,
                metric: options.metric as usearch_shapes_metric_t,
                quantization: options.quantization as usearch_dtype_t,
                points: options.points,
                connectivity: options.connectivity,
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
    pub fn init_vram(options: &ShapesOptions, devices: &[i32]) -> Result<Self> {
        let mut index = ShapesIndex::null();
        let mut outcome = usearch_outcome_t::default();
        unsafe {
            usearch_shapes_init_vram(&mut usearch_shapes_init_vram_t {
                index: &mut index.handle,
                outcome: &mut outcome,
                metric: options.metric as usearch_shapes_metric_t,
                quantization: options.quantization as usearch_dtype_t,
                points: options.points,
                connectivity: options.connectivity,
                values_per_key: options.values_per_key,
                vram: vram_options(devices),
                gpu_class_ceiling: options.gpu_class_ceiling.map_or(0, |class| class as _),
                shard_capacity: options.shard_capacity,
            })
        };
        check(outcome).map(|()| index)
    }

    /// Copies a checkpoint into a new, mutable index in host memory, shard by shard.
    pub fn load_ram<'config>(config: impl Into<ShapesLoadRAMConfig<'config>>) -> Result<Self> {
        let config = config.into();
        let mut index = ShapesIndex::null();
        let mut outcome = usearch_outcome_t::default();
        let progress = lower_progress(&config.progress, config.progress_steps);
        unsafe {
            usearch_shapes_load_ram(&mut usearch_shapes_load_ram_t {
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
                values_per_key: config.values_per_key,
                progress,
            })
        };
        check(outcome).map(|()| index)
    }

    /// Uploads a checkpoint into a new, mutable index in device memory, part `p` loading whole onto
    /// device `p` modulo the count of `devices`; naming none fails with
    /// [`Status::InvalidArgument`].
    pub fn load_vram<'config>(config: impl Into<ShapesLoadVRAMConfig<'config>>, devices: &[i32]) -> Result<Self> {
        let config = config.into();
        let mut index = ShapesIndex::null();
        let mut outcome = usearch_outcome_t::default();
        let progress = lower_progress(&config.progress, config.progress_steps);
        unsafe {
            usearch_shapes_load_vram(&mut usearch_shapes_load_vram_t {
                index: &mut index.handle,
                executor: config.executor.map_or(ptr::null_mut(), |executor| executor.handle),
                outcome: &mut outcome,
                completion: usearch_completion_blocking_k,
                path: path_view(config.path)?,
                vram: vram_options(devices),
                gpu_class_ceiling: config.gpu_class_ceiling.map_or(0, |class| class as _),
                shard_capacity: config.shard_capacity,
                connectivity: config.connectivity,
                values_per_key: config.values_per_key,
                progress,
            })
        };
        check(outcome).map(|()| index)
    }

    /// Copies a serialized monolith into a new, mutable index in host memory.
    pub fn load_ram_buffer<'config>(config: impl Into<ShapesLoadRAMBufferConfig<'config>>) -> Result<Self> {
        let config = config.into();
        let mut index = ShapesIndex::null();
        let mut outcome = usearch_outcome_t::default();
        let progress = lower_progress(&config.progress, config.progress_steps);
        unsafe {
            usearch_shapes_load_ram_buffer(&mut usearch_shapes_load_ram_buffer_t {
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
                values_per_key: config.values_per_key,
                progress,
            })
        };
        check(outcome).map(|()| index)
    }

    /// Uploads a monolith from a buffer into a new, mutable index in device memory, whole onto the
    /// first of `devices`; naming none fails with [`Status::InvalidArgument`].
    pub fn load_vram_buffer<'config>(
        config: impl Into<ShapesLoadVRAMBufferConfig<'config>>,
        devices: &[i32],
    ) -> Result<Self> {
        let config = config.into();
        let mut index = ShapesIndex::null();
        let mut outcome = usearch_outcome_t::default();
        let progress = lower_progress(&config.progress, config.progress_steps);
        unsafe {
            usearch_shapes_load_vram_buffer(&mut usearch_shapes_load_vram_buffer_t {
                index: &mut index.handle,
                executor: config.executor.map_or(ptr::null_mut(), |executor| executor.handle),
                outcome: &mut outcome,
                completion: usearch_completion_blocking_k,
                buffer: config.buffer.into(),
                vram: vram_options(devices),
                gpu_class_ceiling: config.gpu_class_ceiling.map_or(0, |class| class as _),
                shard_capacity: config.shard_capacity,
                connectivity: config.connectivity,
                values_per_key: config.values_per_key,
                progress,
            })
        };
        check(outcome).map(|()| index)
    }

    /// Serves a checkpoint in place through a memory mapping, read-only; the files must stay
    /// unmodified while it lives.
    pub fn view_ram(path: impl AsRef<Path>) -> Result<Self> {
        let mut index = ShapesIndex::null();
        let mut outcome = usearch_outcome_t::default();
        unsafe {
            usearch_shapes_view_ram(&mut usearch_shapes_view_ram_t {
                index: &mut index.handle,
                outcome: &mut outcome,
                path: path_view(path.as_ref())?,
                cpu_class_ceiling: 0,
            })
        };
        check(outcome).map(|()| index)
    }

    /// Serves a checkpoint in place from NVMe drives, read-only and sized past RAM.
    pub fn view_nvme<'config>(config: impl Into<ShapesViewNVMEConfig<'config>>) -> Result<Self> {
        let config = config.into();
        let views = path_views(config.paths)?;
        let mut index = ShapesIndex::null();
        let mut outcome = usearch_outcome_t::default();
        unsafe {
            usearch_shapes_view_nvme(&mut usearch_shapes_view_nvme_t {
                index: &mut index.handle,
                executor: config.executor.map_or(ptr::null_mut(), |executor| executor.handle),
                outcome: &mut outcome,
                completion: usearch_completion_blocking_k,
                path: path_view(config.path)?,
                nvme: nvme_options(&views),
                cpu_class_ceiling: config.cpu_class_ceiling.map_or(0, |class| class as _),
                key_table_limit: config.key_table_limit,
            })
        };
        check(outcome).map(|()| index)
    }

    /// Reads a checkpoint's kind and geometry without loading it.
    pub fn metadata(path: impl AsRef<Path>) -> Result<ShapesMetadata> {
        let path = path_view(path.as_ref())?;
        let mut metadata = ShapesMetadata::default();
        let mut outcome = usearch_outcome_t::default();
        unsafe {
            usearch_shapes_metadata_read(&mut usearch_shapes_metadata_read_t {
                executor: ptr::null_mut(),
                outcome: &mut outcome,
                completion: usearch_completion_blocking_k,
                path,
                metadata: &mut metadata,
            })
        };
        check(outcome).map(|()| metadata)
    }

    /// Reads a checkpoint's kind and geometry out of a serialized monolith buffer.
    pub fn metadata_buffer(buffer: &[u8]) -> Result<ShapesMetadata> {
        let mut metadata = ShapesMetadata::default();
        let mut outcome = usearch_outcome_t::default();
        unsafe {
            usearch_shapes_metadata_read_buffer(&mut usearch_shapes_metadata_read_buffer_t {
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
    Result<<<Receiver as ShapesVerbs<'index>>::Completion as Completion>::Deferrable<'index, Verb>>;

/// How a verb takes a plan or a report through `Receiver`: by `&mut`, or owned until the call
/// hands it back.
type Held<'index, 'held, Receiver, Value> =
    <<Receiver as ShapesVerbs<'index>>::Completion as Completion>::Held<'held, Value>;
type HeldRefinePlan<'index, 'plan, Receiver> = Held<'index, 'plan, Receiver, ShapesRefinePlan<'index>>;
type HeldReshardPlan<'index, 'plan, Receiver> = Held<'index, 'plan, Receiver, ShapesReshardPlan<'index>>;
type HeldStats<'index, 'config, Receiver> = Held<'index, 'config, Receiver, DenseTraversalStats>;
type HeldPhase<'index, 'config, Receiver> = Held<'index, 'config, Receiver, PhaseProgress>;

/// What `refine` and `reshard` take and run through `Receiver`.
type HeldRefineConfig<'index, 'config, 'plan, Receiver> = ShapesRefineConfig<
    'config,
    HeldRefinePlan<'index, 'plan, Receiver>,
    HeldStats<'index, 'config, Receiver>,
    HeldPhase<'index, 'config, Receiver>,
>;
type HeldRefine<'index, 'config, 'plan, Receiver> = ShapesRefine<
    'config,
    HeldRefinePlan<'index, 'plan, Receiver>,
    HeldStats<'index, 'config, Receiver>,
    HeldPhase<'index, 'config, Receiver>,
>;
type HeldReshardConfig<'index, 'config, 'plan, Receiver> = ShapesReshardConfig<
    'config,
    HeldReshardPlan<'index, 'plan, Receiver>,
    HeldStats<'index, 'config, Receiver>,
    HeldPhase<'index, 'config, Receiver>,
>;
type HeldReshard<'index, 'config, 'plan, Receiver> = ShapesReshard<
    'config,
    HeldReshardPlan<'index, 'plan, Receiver>,
    HeldStats<'index, 'config, Receiver>,
    HeldPhase<'index, 'config, Receiver>,
>;

/// Every shapes verb, written once for every receiver: `&ShapesIndex` blocks on the calling
/// thread, and the [`On`] that [`ShapesIndex::on`] or [`ShapesIndex::deferred`] makes runs on
/// an executor.
///
/// Rust-only.
pub trait ShapesVerbs<'index>: Copy {
    /// [`Blocking`] or [`Deferring`].
    type Completion: Completion;

    /// The index this receiver reaches and the executor its calls run on.
    #[doc(hidden)]
    fn handles(&self) -> (usearch_shapes_index_t, usearch_executor_t);

    /// Reserves room for `entries` entries and `points` points across them, a hint, since
    /// insertions grow the index on demand.
    fn reserve(self, entries: usize, points: usize) -> Deferrable<'index, Self, ShapesReserve> {
        let (index, executor) = self.handles();
        Self::Completion::answer(ShapesReserve { handles: Handles::of(index, executor), entries, points })
    }

    /// Reports the frozen metadata and the current counters in one call.
    fn describe(self) -> Deferrable<'index, Self, ShapesDescribe> {
        let (index, executor) = self.handles();
        Self::Completion::answer(ShapesDescribe {
            handles: Handles::of(index, executor),
            description: ShapesIndexDescription::default(),
        })
    }

    /// The entries stored under `key`, with their total and largest point counts.
    fn count(self, key: Key) -> Deferrable<'index, Self, ShapesCount> {
        let (index, executor) = self.handles();
        Self::Completion::answer(ShapesCount {
            handles: Handles::of(index, executor),
            key,
            key_stats: ShapesKeyStats::default(),
        })
    }

    /// Whether the index holds at least one entry under `key`.
    ///
    /// Rust-only.
    fn contains(self, key: Key) -> Result<bool>
    where
        Self: ShapesVerbs<'index, Completion = Blocking>,
    {
        Ok(self.count(key)?.entries != 0)
    }

    /// Retrieves every shape stored under `key` into `arena` as `Value` points, each in its
    /// inserted pose, which the result points into; an absent key yields none.
    fn get<'arena, Value: Element>(
        self,
        key: Key,
        arena: &'arena mut Arena<'_>,
    ) -> Deferrable<'index, Self, ShapesGet<'arena, Value>> {
        let (index, executor) = self.handles();
        let arena = arena.serving(executor)?;
        Self::Completion::answer(ShapesGet {
            handles: Handles::of(index, executor),
            key,
            arena,
            shapes: Tape::new(arena),
        })
    }

    /// Adds a tape of shapes under their keys, all-or-nothing and visible at once; the points'
    /// dtype is the call's own, converted to the stored quantization on the way in.
    fn insert<'config, Keys: AsRef<[Key]>, Value: Element, Offset: TapeOffset>(
        self,
        keys: Keys,
        config: impl Into<ShapesInsertConfig<'config, Value, Offset, HeldStats<'index, 'config, Self>>>,
    ) -> Deferrable<'index, Self, ShapesInsert<'config, Keys, Value, Offset, HeldStats<'index, 'config, Self>>>
    where
        Self::Completion:
            Accepts<Keys> + Accepts<ShapesInsertConfig<'config, Value, Offset, HeldStats<'index, 'config, Self>>>,
    {
        let (index, executor) = self.handles();
        let config = config.into();
        // The keys view holds no count, so only this side can see the two disagree.
        if config.shapes.count() != keys.as_ref().len() {
            return Err(fail(Status::ShapeMismatch, "the key count does not match the tape's entries"));
        }
        Self::Completion::answer(ShapesInsert { handles: Handles::of(index, executor), keys, config })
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
        Self::Completion::answer(ShapesRefine {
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
    ) -> Deferrable<'index, Self, ShapesRefinePlanFinish<HeldRefinePlan<'index, 'plan, Self>>>
    where
        'index: 'plan,
    {
        let (index, executor) = self.handles();
        Self::Completion::answer(ShapesRefinePlanFinish {
            handles: Handles::of(index, executor),
            plan,
            report: RefineReport::default(),
        })
    }

    /// Measures how much of the graph a search reaches from the root.
    fn health(self) -> Deferrable<'index, Self, ShapesHealth> {
        let (index, executor) = self.handles();
        Self::Completion::answer(ShapesHealth {
            handles: Handles::of(index, executor),
            reachability: DenseReachability::default(),
        })
    }

    /// Resolves a tape of query shapes into up to `wanted` nearest matches apiece, writing them
    /// into `arena` as [`Matches`].
    fn search<'config, 'arena, Value: Element, Offset: TapeOffset>(
        self,
        queries: TapeView<'config, [Value; 3], Offset>,
        config: impl Into<ShapesSearchConfig<'config, HeldStats<'index, 'config, Self>>>,
        arena: &'arena mut Arena<'_>,
    ) -> Deferrable<'index, Self, ShapesSearch<'config, 'arena, Value, Offset, HeldStats<'index, 'config, Self>>>
    where
        Self::Completion: Accepts<TapeView<'config, [Value; 3], Offset>>
            + Accepts<ShapesSearchConfig<'config, HeldStats<'index, 'config, Self>>>,
    {
        let (index, executor) = self.handles();
        let arena = arena.serving(executor)?;
        let mut matches = Matches::new(arena);
        matches.queries = queries.count();
        Self::Completion::answer(ShapesSearch {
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
        let handles = |named: &[&ShapesIndex]| named.iter().map(|named| named.handle).collect();
        let (sources, targets) = match &config.plan {
            Some(plan) => {
                let plan: &ShapesReshardPlan = plan.borrow();
                (plan.sources.clone(), plan.targets.clone())
            }
            None => (handles(config.sources), handles(config.targets)),
        };
        let lists = ReshardHandles { sources, targets };
        Self::Completion::answer(ShapesReshard {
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
    ) -> Deferrable<'index, Self, ShapesReshardPlanFinish<HeldReshardPlan<'index, 'plan, Self>>>
    where
        'index: 'plan,
    {
        let (_, executor) = self.handles();
        Self::Completion::answer(ShapesReshardPlanFinish {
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
    ) -> Deferrable<'index, Self, ShapesSample<'config, 'arena, HeldStats<'index, 'config, Self>>>
    where
        Self::Completion: Accepts<DenseSampleConfig<'config, HeldStats<'index, 'config, Self>>>,
    {
        // Two slices name the shown keys and their places, so only this side sees them disagree.
        if config.shown.len() != config.shown_coordinates.len() {
            return Err(fail(Status::InvalidArgument, "every shown key needs its coordinates"));
        }
        let (index, executor) = self.handles();
        let arena = arena.serving(executor)?;
        Self::Completion::answer(ShapesSample {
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
    ) -> Deferrable<'index, Self, ShapesSave<'config, Location>>
    where
        Self::Completion: Accepts<DenseSaveConfig<'config, Location>>,
    {
        let (index, executor) = self.handles();
        let config = config.into();
        path_view(config.path.as_ref())?;
        Self::Completion::answer(ShapesSave { handles: Handles::of(index, executor), config })
    }

    /// Saves the index as one monolith into the arena its config holds.
    fn save_buffer<'config, 'arena, 'executor>(
        self,
        config: impl Into<DenseSaveBufferConfig<'config, 'arena, 'executor>>,
    ) -> Deferrable<'index, Self, ShapesSaveBuffer<'config, 'arena>>
    where
        'executor: 'arena,
        Self::Completion: Accepts<DenseSaveBufferConfig<'config, 'arena, 'executor>>,
    {
        let (index, executor) = self.handles();
        let DenseSaveBufferConfig { arena, progress, progress_steps } = config.into();
        let arena = arena.serving(executor)?;
        Self::Completion::answer(ShapesSaveBuffer {
            handles: Handles::of(index, executor),
            progress,
            progress_steps,
            monolith: Monolith::new(arena),
        })
    }
}

impl<'index> ShapesVerbs<'index> for &'index ShapesIndex {
    type Completion = Blocking;

    fn handles(&self) -> (usearch_shapes_index_t, usearch_executor_t) {
        (self.handle, ptr::null_mut())
    }
}

impl<'index, Completion: crate::types::Completion> ShapesVerbs<'index> for On<'index, ShapesIndex, Completion> {
    type Completion = Completion;

    fn handles(&self) -> (usearch_shapes_index_t, usearch_executor_t) {
        (self.index.handle, self.executor.handle)
    }
}

impl ShapesIndex {
    /// Opens a walk over the current contents: without `starts` every entry as stored, with them
    /// the start keys' entries first, then the entries those link to breadth-first.
    pub fn cursor(&self, starts: &[Key]) -> Result<ShapesCursor<'_>> {
        let mut cursor = ShapesCursor { handle: ptr::null_mut(), index: self.handle, owner: PhantomData };
        let mut outcome = usearch_outcome_t::default();
        unsafe {
            usearch_shapes_cursor_init(&mut usearch_shapes_cursor_init_t {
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

/// A walk over the index contents; see [`ShapesIndex::cursor`].
///
/// Its pulls run on the calling thread, or blocking on the executor [`ShapesCursor::on`] names for
/// them; the cursor keeps none.
///
/// Dropping it waits for every deferred call naming the cursor, then releases it.
#[derive(Debug)]
pub struct ShapesCursor<'index> {
    handle: usearch_shapes_cursor_t,
    index: usearch_shapes_index_t,
    owner: PhantomData<&'index ShapesIndex>,
}

impl<'index> ShapesCursor<'index> {
    /// The receiver whose pulls block on `executor`, contended while another call holds it.
    ///
    /// Rust-only.
    pub fn on<'cursor>(&'cursor mut self, executor: &'cursor Executor) -> On<'cursor, ShapesCursor<'index>> {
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
            usearch_shapes_cursor_next(&mut usearch_shapes_cursor_next_t {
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

impl On<'_, ShapesCursor<'_>> {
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

impl Drop for ShapesCursor<'_> {
    fn drop(&mut self) {
        unsafe { usearch_shapes_cursor_free(self.handle) }
    }
}

// endregion: Shapes Index

// region: Calls

/// What [`ShapesVerbs::reserve`] runs.
pub struct ShapesReserve {
    handles: Handles,
    entries: usize,
    points: usize,
}

impl Calling for ShapesReserve {
    type Arguments = usearch_shapes_reserve_t;
    type Output = ();
    type Inputs = ();

    fn arguments(&mut self, outcome: *mut usearch_outcome_t, completion: usearch_completion_t) -> Self::Arguments {
        let Handles { handle: index, executor } = self.handles;
        usearch_shapes_reserve_t { index, executor, outcome, completion, entries: self.entries, points: self.points }
    }

    unsafe fn call(arguments: *mut Self::Arguments) {
        unsafe { usearch_shapes_reserve(arguments) }
    }

    fn finish(self, status: Result<()>) -> (Result<()>, ()) {
        (status, ())
    }
}

/// What [`ShapesVerbs::describe`] runs, and the description it fills.
pub struct ShapesDescribe {
    handles: Handles,
    description: ShapesIndexDescription,
}

impl Calling for ShapesDescribe {
    type Arguments = usearch_shapes_describe_t;
    type Output = ShapesIndexDescription;
    type Inputs = ();

    fn arguments(&mut self, outcome: *mut usearch_outcome_t, completion: usearch_completion_t) -> Self::Arguments {
        let Handles { handle: index, executor } = self.handles;
        usearch_shapes_describe_t { index, executor, outcome, completion, description: &mut self.description }
    }

    unsafe fn call(arguments: *mut Self::Arguments) {
        unsafe { usearch_shapes_describe(arguments) }
    }

    fn finish(self, status: Result<()>) -> (Result<ShapesIndexDescription>, ()) {
        (status.map(|()| self.description), ())
    }
}

/// What [`ShapesVerbs::count`] runs, and the key's stats it fills.
pub struct ShapesCount {
    handles: Handles,
    key: Key,
    key_stats: ShapesKeyStats,
}

impl Calling for ShapesCount {
    type Arguments = usearch_shapes_count_t;
    type Output = ShapesKeyStats;
    type Inputs = ();

    fn arguments(&mut self, outcome: *mut usearch_outcome_t, completion: usearch_completion_t) -> Self::Arguments {
        let Handles { handle: index, executor } = self.handles;
        usearch_shapes_count_t { index, executor, outcome, completion, key: self.key, key_stats: &mut self.key_stats }
    }

    unsafe fn call(arguments: *mut Self::Arguments) {
        unsafe { usearch_shapes_count(arguments) }
    }

    fn finish(self, status: Result<()>) -> (Result<ShapesKeyStats>, ()) {
        (status.map(|()| self.key_stats), ())
    }
}

/// What [`ShapesVerbs::get`] runs, and the tape it exports.
pub struct ShapesGet<'arena, Value> {
    handles: Handles,
    key: Key,
    arena: &'arena Arena<'arena>,
    shapes: Tape<'arena, [Value; 3]>,
}

impl<'arena, Value: Element> Calling for ShapesGet<'arena, Value> {
    type Arguments = usearch_shapes_get_t;
    type Output = Tape<'arena, [Value; 3]>;
    type Inputs = ();

    fn arguments(&mut self, outcome: *mut usearch_outcome_t, completion: usearch_completion_t) -> Self::Arguments {
        let Handles { handle: index, executor } = self.handles;
        usearch_shapes_get_t {
            index,
            executor,
            outcome,
            completion,
            key: self.key,
            shapes: &mut self.shapes.view,
            written: &mut self.shapes.written,
            arena: self.arena.handle,
            outputs_dtype: Value::DTYPE as usearch_dtype_t,
        }
    }

    unsafe fn call(arguments: *mut Self::Arguments) {
        unsafe { usearch_shapes_get(arguments) }
    }

    fn finish(self, status: Result<()>) -> (Result<Tape<'arena, [Value; 3]>>, ()) {
        (status.map(|()| self.shapes), ())
    }
}

/// What [`ShapesVerbs::insert`] runs: the keys and the config holding their tape.
pub struct ShapesInsert<'config, Keys, Value: Clone, Offset: Clone, Stats> {
    handles: Handles,
    keys: Keys,
    config: ShapesInsertConfig<'config, Value, Offset, Stats>,
}

impl<'config, Keys: AsRef<[Key]>, Value: Element, Offset: TapeOffset, Stats: BorrowMut<DenseTraversalStats>> Calling
    for ShapesInsert<'config, Keys, Value, Offset, Stats>
{
    type Arguments = usearch_shapes_insert_t;
    type Output = ();
    type Inputs = (Keys, ShapesInsertConfig<'config, Value, Offset, Stats>);

    fn arguments(&mut self, outcome: *mut usearch_outcome_t, completion: usearch_completion_t) -> Self::Arguments {
        let Handles { handle: index, executor } = self.handles;
        let config = &mut self.config;
        let count = config.shapes.count();
        usearch_shapes_insert_t {
            index,
            executor,
            outcome,
            completion,
            count,
            keys: usearch_keys_view_t::first(self.keys.as_ref(), count),
            shapes: config.shapes.view(Value::DTYPE),
            expansion_factor: config.expansion_factor,
            progress: lower_progress(&config.progress, config.progress_steps),
            stats: output_slot(&mut config.stats),
        }
    }

    unsafe fn call(arguments: *mut Self::Arguments) {
        unsafe { usearch_shapes_insert(arguments) }
    }

    fn finish(self, status: Result<()>) -> (Result<()>, Self::Inputs) {
        (status, (self.keys, self.config))
    }
}

/// What [`ShapesVerbs::refine`] runs: its config, plan included, and the report it fills.
pub struct ShapesRefine<'config, Plan, Stats, Phase> {
    handles: Handles,
    config: ShapesRefineConfig<'config, Plan, Stats, Phase>,
    report: RefineReport,
}

impl<
    'config,
    'plan,
    Plan: BorrowMut<ShapesRefinePlan<'plan>>,
    Stats: BorrowMut<DenseTraversalStats>,
    Phase: BorrowMut<PhaseProgress>,
> Calling for ShapesRefine<'config, Plan, Stats, Phase>
{
    type Arguments = usearch_shapes_refine_t;
    type Output = RefineReport;
    type Inputs = ShapesRefineConfig<'config, Plan, Stats, Phase>;

    fn arguments(&mut self, outcome: *mut usearch_outcome_t, completion: usearch_completion_t) -> Self::Arguments {
        let Handles { handle: index, executor } = self.handles;
        let config = &mut self.config;
        usearch_shapes_refine_t {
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
        unsafe { usearch_shapes_refine(arguments) }
    }

    fn finish(self, status: Result<()>) -> (Result<RefineReport>, Self::Inputs) {
        (status.map(|()| self.report), self.config)
    }
}

/// What [`ShapesVerbs::refine_plan_finish`] runs: the plan it closes and the report it fills.
pub struct ShapesRefinePlanFinish<Plan> {
    handles: Handles,
    plan: Plan,
    report: RefineReport,
}

impl<'plan, Plan: BorrowMut<ShapesRefinePlan<'plan>>> Calling for ShapesRefinePlanFinish<Plan> {
    type Arguments = usearch_shapes_refine_plan_finish_t;
    type Output = RefineReport;
    type Inputs = Plan;

    fn arguments(&mut self, outcome: *mut usearch_outcome_t, completion: usearch_completion_t) -> Self::Arguments {
        let Handles { handle: index, executor } = self.handles;
        usearch_shapes_refine_plan_finish_t {
            index,
            executor,
            outcome,
            completion,
            plan: self.plan.borrow_mut().handle,
            report: &mut self.report,
        }
    }

    unsafe fn call(arguments: *mut Self::Arguments) {
        unsafe { usearch_shapes_refine_plan_finish(arguments) }
    }

    fn finish(self, status: Result<()>) -> (Result<RefineReport>, Plan) {
        (status.map(|()| self.report), self.plan)
    }
}

/// What [`ShapesVerbs::health`] runs, and the reachability it fills.
pub struct ShapesHealth {
    handles: Handles,
    reachability: DenseReachability,
}

impl Calling for ShapesHealth {
    type Arguments = usearch_shapes_health_t;
    type Output = DenseReachability;
    type Inputs = ();

    fn arguments(&mut self, outcome: *mut usearch_outcome_t, completion: usearch_completion_t) -> Self::Arguments {
        let Handles { handle: index, executor } = self.handles;
        usearch_shapes_health_t { index, executor, outcome, completion, reachability: &mut self.reachability }
    }

    unsafe fn call(arguments: *mut Self::Arguments) {
        unsafe { usearch_shapes_health(arguments) }
    }

    fn finish(self, status: Result<()>) -> (Result<DenseReachability>, ()) {
        (status.map(|()| self.reachability), ())
    }
}

/// What [`ShapesVerbs::search`] runs: its query tape and config, and the matches it writes.
pub struct ShapesSearch<'config, 'arena, Value: Clone, Offset: Clone, Stats> {
    handles: Handles,
    queries: TapeView<'config, [Value; 3], Offset>,
    config: ShapesSearchConfig<'config, Stats>,
    matches: Matches<'arena>,
}

impl<'config, 'arena, Value: Element, Offset: TapeOffset, Stats: BorrowMut<DenseTraversalStats>> Calling
    for ShapesSearch<'config, 'arena, Value, Offset, Stats>
{
    type Arguments = usearch_shapes_search_t;
    type Output = Matches<'arena>;
    type Inputs = (TapeView<'config, [Value; 3], Offset>, ShapesSearchConfig<'config, Stats>);

    fn arguments(&mut self, outcome: *mut usearch_outcome_t, completion: usearch_completion_t) -> Self::Arguments {
        let Handles { handle: index, executor } = self.handles;
        let config = &mut self.config;
        usearch_shapes_search_t {
            index,
            executor,
            outcome,
            completion,
            count: self.queries.count(),
            queries: self.queries.view(Value::DTYPE),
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
        unsafe { usearch_shapes_search(arguments) }
    }

    fn finish(self, status: Result<()>) -> (Result<Matches<'arena>>, Self::Inputs) {
        (status.map(|()| self.matches), (self.queries, self.config))
    }
}

/// What [`ShapesVerbs::reshard`] runs: its config, plan included, the handles it passes and the
/// report it fills.
pub struct ShapesReshard<'config, Plan, Stats, Phase> {
    handles: Handles,
    config: ShapesReshardConfig<'config, Plan, Stats, Phase>,
    lists: ReshardHandles,
    report: RefineReport,
}

impl<
    'config,
    'indexes,
    Plan: BorrowMut<ShapesReshardPlan<'indexes>>,
    Stats: BorrowMut<DenseTraversalStats>,
    Phase: BorrowMut<PhaseProgress>,
> Calling for ShapesReshard<'config, Plan, Stats, Phase>
{
    type Arguments = usearch_shapes_reshard_t;
    type Output = RefineReport;
    type Inputs = ShapesReshardConfig<'config, Plan, Stats, Phase>;

    fn arguments(&mut self, outcome: *mut usearch_outcome_t, completion: usearch_completion_t) -> Self::Arguments {
        let (config, lists) = (&mut self.config, &self.lists);
        usearch_shapes_reshard_t {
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
        unsafe { usearch_shapes_reshard(arguments) }
    }

    fn finish(self, status: Result<()>) -> (Result<RefineReport>, Self::Inputs) {
        (status.map(|()| self.report), self.config)
    }
}

/// What [`ShapesVerbs::reshard_plan_finish`] runs: the plan it closes and the report it fills.
pub struct ShapesReshardPlanFinish<Plan> {
    handles: Handles,
    plan: Plan,
    report: RefineReport,
}

impl<'indexes, Plan: BorrowMut<ShapesReshardPlan<'indexes>>> Calling for ShapesReshardPlanFinish<Plan> {
    type Arguments = usearch_shapes_reshard_plan_finish_t;
    type Output = RefineReport;
    type Inputs = Plan;

    fn arguments(&mut self, outcome: *mut usearch_outcome_t, completion: usearch_completion_t) -> Self::Arguments {
        usearch_shapes_reshard_plan_finish_t {
            executor: self.handles.executor,
            outcome,
            completion,
            plan: self.plan.borrow_mut().handle,
            report: &mut self.report,
        }
    }

    unsafe fn call(arguments: *mut Self::Arguments) {
        unsafe { usearch_shapes_reshard_plan_finish(arguments) }
    }

    fn finish(self, status: Result<()>) -> (Result<RefineReport>, Plan) {
        (status.map(|()| self.report), self.plan)
    }
}

/// What [`ShapesVerbs::sample`] runs: its config and the draws it writes.
pub struct ShapesSample<'config, 'arena, Stats> {
    handles: Handles,
    wanted: usize,
    config: DenseSampleConfig<'config, Stats>,
    sample: Sample<'arena>,
}

impl<'config, 'arena, Stats: BorrowMut<DenseTraversalStats>> Calling for ShapesSample<'config, 'arena, Stats> {
    type Arguments = usearch_shapes_sample_t;
    type Output = Sample<'arena>;
    type Inputs = DenseSampleConfig<'config, Stats>;

    fn arguments(&mut self, outcome: *mut usearch_outcome_t, completion: usearch_completion_t) -> Self::Arguments {
        let Handles { handle: index, executor } = self.handles;
        let (config, sample) = (&mut self.config, &mut self.sample);
        usearch_shapes_sample_t {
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
        unsafe { usearch_shapes_sample(arguments) }
    }

    fn finish(self, status: Result<()>) -> (Result<Sample<'arena>>, Self::Inputs) {
        (status.map(|()| self.sample), self.config)
    }
}

/// What [`ShapesVerbs::save`] runs: its config.
pub struct ShapesSave<'config, Location> {
    handles: Handles,
    config: DenseSaveConfig<'config, Location>,
}

impl<'config, Location: AsRef<Path>> Calling for ShapesSave<'config, Location> {
    type Arguments = usearch_shapes_save_t;
    type Output = ();
    type Inputs = DenseSaveConfig<'config, Location>;

    fn arguments(&mut self, outcome: *mut usearch_outcome_t, completion: usearch_completion_t) -> Self::Arguments {
        let Handles { handle: index, executor } = self.handles;
        usearch_shapes_save_t {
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
        unsafe { usearch_shapes_save(arguments) }
    }

    fn finish(self, status: Result<()>) -> (Result<()>, Self::Inputs) {
        (status, self.config)
    }
}

/// What [`ShapesVerbs::save_buffer`] runs: its progress and the monolith it writes.
pub struct ShapesSaveBuffer<'config, 'arena> {
    handles: Handles,
    progress: Option<Progress<'config>>,
    progress_steps: usize,
    monolith: Monolith<'arena>,
}

impl<'config, 'arena> Calling for ShapesSaveBuffer<'config, 'arena> {
    type Arguments = usearch_shapes_save_buffer_t;
    type Output = Monolith<'arena>;
    type Inputs = Option<Progress<'config>>;

    fn arguments(&mut self, outcome: *mut usearch_outcome_t, completion: usearch_completion_t) -> Self::Arguments {
        let Handles { handle: index, executor } = self.handles;
        usearch_shapes_save_buffer_t {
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
        unsafe { usearch_shapes_save_buffer(arguments) }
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
    use crate::testing::{ScratchDirectory, assert_close_rows, case_stream_key, executor, keys, refused, skipped};
    use crate::types::{Phase, shapes_metrics_compiled};

    // region: Helpers

    /// Random clouds of the given point counts inside the unit cube, the same for the same seed.
    fn clouds(points: impl IntoIterator<Item = usize>, seed: u64) -> Vec<Vec<[f32; 3]>> {
        let mut generator = rand_chacha::ChaCha8Rng::seed_from_u64(seed);
        let mut coordinate = move || generator.random_range(0.0f32..1.0);
        points
            .into_iter()
            .map(|count| (0..count).map(|_| [coordinate(), coordinate(), coordinate()]).collect())
            .collect()
    }

    /// Random clouds of 4 to 12 points, the same for the same seed.
    fn random_clouds(count: usize, seed: u64) -> Vec<Vec<[f32; 3]>> {
        let mut generator = rand_chacha::ChaCha8Rng::seed_from_u64(seed);
        let points: Vec<usize> = (0..count).map(|_| generator.random_range(4..13)).collect();
        clouds(points, generator.random())
    }

    /// A host index holding `count` random clouds under consecutive keys from `first`.
    fn populated_index(count: usize, first: u64, seed: u64) -> Result<ShapesIndex> {
        let index = ShapesIndex::init_ram(&ShapesOptions::default(), &[])?;
        if count != 0 {
            index.on(&executor()).insert(keys(first, count), TapeView::of(random_clouds(count, seed)))?;
        }
        Ok(index)
    }

    /// Whether this build holds `metric`, announcing the skip when it does not.
    fn built_with(metric: ShapesMetric) -> bool {
        let held = (shapes_metrics_compiled() >> metric as u32) & 1 != 0;
        if !held {
            skipped(&format!("built without {metric} in USEARCH_SHAPES_METRICS"));
        }
        held
    }

    fn size(index: &ShapesIndex) -> Result<usize> {
        Ok(index.describe()?.size)
    }

    // endregion: Helpers

    // region: Construction

    #[test]
    fn init_ram_starts_empty_and_keeps_the_metric() {
        if !built_with(ShapesMetric::Hausdorff) {
            return;
        }
        let options = ShapesOptions { metric: ShapesMetric::Hausdorff, ..ShapesOptions::default() };
        let described = ShapesIndex::init_ram(&options, &[]).unwrap().describe().unwrap();
        assert_eq!((described.size, described.total_points), (0, 0));
        assert_eq!(described.metadata.metric, ShapesMetric::Hausdorff);
        assert_eq!(described.metadata.quantization, DType::F32);
        assert_eq!(described.gpu_class(), None, "a host index names no GPU class");
    }

    #[test]
    fn spells_every_metric_back() {
        for metric in [
            ShapesMetric::Chamfer,
            ShapesMetric::Hausdorff,
            ShapesMetric::GromovWasserstein,
            ShapesMetric::WassersteinProcrustes,
            ShapesMetric::WarpingProcrustes,
            ShapesMetric::ProteinSuperposition,
            ShapesMetric::RNASuperposition,
        ] {
            assert_eq!(metric.to_string().parse(), Ok(metric), "the library spells it back");
        }
        assert_eq!(ShapesMetric::GromovWasserstein.to_string(), "gromov-wasserstein");
        assert!("gromov_wasserstein".parse::<ShapesMetric>().is_err());
        assert!("frechet".parse::<ShapesMetric>().is_err());
    }

    /// A build leaving out the default metric refuses a bare `init_ram` as unsupported, never as an
    /// unknown kind.
    #[test]
    fn init_ram_without_the_default_member_is_unsupported() {
        if (shapes_metrics_compiled() >> ShapesMetric::default() as u32) & 1 != 0 {
            return skipped("built with the default member");
        }
        assert!(refused(ShapesIndex::init_ram(&ShapesOptions::default(), &[]), Status::Unsupported));
    }

    /// A VRAM index either opens on a GPU or answers the library's own refusal.
    #[test]
    fn init_vram_surfaces_the_library_status() {
        match ShapesIndex::init_vram(&ShapesOptions::default(), &[0]) {
            Ok(index) => assert_ne!(index.describe().unwrap().gpu_class(), None),
            Err(error) => assert_ne!(error.status, Status::Deferred, "a refusal is final"),
        }
    }

    // endregion: Construction

    // region: Ingest and Retrieval

    /// Mirrors the Shape Indexes snippet of rust/README.md line by line; only the function
    /// around it, the build gate and its closing `Ok(())` differ.
    #[test]
    fn readme_quickstart() -> Result<()> {
        if !built_with(ShapesMetric::default()) {
            return Ok(());
        }
        let index = ShapesIndex::init_ram(&ShapesOptions::default(), &[])?; // Chamfer over f32 points
        let pair: [[f32; 3]; 2] = [[0.0, 0.0, 0.0], [1.1, 0.0, 0.0]];
        let triple: [[f32; 3]; 3] = [[0.0, 0.0, 0.0], [1.5, 0.0, 0.0], [0.0, 1.5, 0.0]];
        index.insert([Key::from(1u64), Key::from(2u64)], TapeView::of([&pair[..], &triple[..]]))?;

        let probe: [[f32; 3]; 2] = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]];
        let mut arena = Arena::new()?;
        let matches = index.search(TapeView::of([&probe[..]]), 1, &mut arena)?;
        assert_eq!(matches.query(0)?.keys, [Key::from(1u64)]);
        Ok(())
    }

    /// Shapes of different point counts share one batch, and each finds itself first.
    #[test]
    fn finds_the_inserted_entry() {
        if !built_with(ShapesMetric::default()) {
            return;
        }
        let shapes = clouds([5, 9, 13], case_stream_key(0));
        let index = ShapesIndex::init_ram(&ShapesOptions::default(), &[]).unwrap();
        index.insert(keys(1, 3), TapeView::of(&shapes)).unwrap();
        let described = index.describe().unwrap();
        assert_eq!((described.size, described.total_points), (3, 27));

        let mut arena = Arena::new().unwrap();
        let matches = index.search(TapeView::of([&shapes[2]]), 1, &mut arena).unwrap();
        assert_eq!(matches.query(0).unwrap().keys, [Key::from(3u64)]);
    }

    #[test]
    fn gets_and_counts_every_entry_under_a_key() {
        if !built_with(ShapesMetric::default()) {
            return;
        }
        let shapes = clouds([5, 9], case_stream_key(0));
        let index = ShapesIndex::init_ram(&ShapesOptions::default(), &[]).unwrap();
        let shared = Key::from(7u64);
        index.insert([shared, shared], TapeView::of(&shapes)).unwrap();

        let stats = index.count(shared).unwrap();
        assert_eq!((stats.entries, stats.total_points, stats.largest_points), (2, 14, 9));
        assert!(index.contains(shared).unwrap() && !index.contains(Key::from(8u64)).unwrap());

        let mut arena = Arena::new().unwrap();
        let stored = index.get::<f32>(shared, &mut arena).unwrap();
        assert_eq!(stored.written(), 2);
        for (restored, inserted) in stored.iter().unwrap().zip(&shapes) {
            assert_eq!(restored.len(), inserted.len());
            let flat = |cloud: &[[f32; 3]]| cloud.iter().flatten().copied().collect::<Vec<f32>>();
            assert_close_rows(&flat(restored), &flat(inserted), 1e-4);
        }
        assert_eq!(index.get::<f32>(Key::from(8u64), &mut arena).unwrap().written(), 0, "an absent key yields none");
    }

    #[test]
    fn rejects_mismatched_key_and_entry_counts() {
        if !built_with(ShapesMetric::default()) {
            return;
        }
        let index = ShapesIndex::init_ram(&ShapesOptions::default(), &[]).unwrap();
        assert!(refused(
            index.insert(keys(0, 3), TapeView::of(clouds([5], case_stream_key(0)))),
            Status::ShapeMismatch
        ));
        assert_eq!(size(&index).unwrap(), 0);
    }

    // endregion: Ingest and Retrieval

    // region: Serialization

    #[test]
    fn saves_and_loads_a_file() {
        if !built_with(ShapesMetric::default()) {
            return;
        }
        let scratch = ScratchDirectory::new("usearch-shapes-saves_and_loads_a_file");
        let path = scratch.path().join("index.safegraphs");
        let index = populated_index(32, 0, case_stream_key(0)).unwrap();
        index.on(&executor()).save(&path).unwrap();

        assert_eq!(ShapesIndex::metadata(&path).unwrap().metric, ShapesMetric::Chamfer);
        let restored = ShapesIndex::load_ram(&path).unwrap();
        assert_eq!(size(&restored).unwrap(), 32);
        assert!(restored.contains(Key::from(17u64)).unwrap());

        // A view serves the checkpoint in place and refuses changes, where RAM serves views at all.
        match ShapesIndex::view_ram(&path) {
            Ok(viewed) => {
                assert_eq!(size(&viewed).unwrap(), 32);
                assert!(refused(viewed.reserve(64, 0), Status::ReadOnly));
            }
            Err(error) => assert_eq!(error.status, Status::Unsupported),
        }
    }

    #[test]
    fn saves_and_loads_a_buffer() {
        if !built_with(ShapesMetric::default()) {
            return;
        }
        let index = populated_index(32, 0, case_stream_key(0)).unwrap();
        let mut arena = Arena::new().unwrap();
        let saved = index.save_buffer(&mut arena).unwrap();
        let monolith = saved.view().unwrap();
        assert!(!monolith.is_empty());

        assert_eq!(ShapesIndex::metadata_buffer(monolith).unwrap().metric, ShapesMetric::Chamfer);
        assert_eq!(size(&ShapesIndex::load_ram_buffer(monolith).unwrap()).unwrap(), 32);
        assert!(
            ShapesIndex::load_ram_buffer(&monolith[..monolith.len() - 1]).is_err(),
            "a short buffer must not be read"
        );
    }

    // endregion: Serialization

    // region: Refinement

    /// A round reports what it did, its closing audit judging every entry, and leaves each entry
    /// findable.
    #[test]
    fn refine_reports_a_round_over_every_entry() {
        if !built_with(ShapesMetric::default()) {
            return;
        }
        let index = populated_index(64, 0, case_stream_key(0)).unwrap();
        let report = index.on(&executor()).refine(ShapesRefineConfig::default()).unwrap();
        assert!(report.changed <= report.reselected);
        assert_eq!(report.reachability.audited, 64);
        assert!(index.contains(Key::from(17u64)).unwrap());
    }

    /// A plan keeps a stopped round live for the next call, and its finish reports the whole plan.
    #[test]
    fn a_refine_plan_resumes_and_finishes() {
        if !built_with(ShapesMetric::default()) {
            return;
        }
        let index = populated_index(64, 0, case_stream_key(0)).unwrap();
        let executor = executor();
        let (mut plan, mut phase) = (index.refine_plan(), PhaseProgress::default());
        let stopped = index.on(&executor).refine(ShapesRefineConfig {
            progress: Some(Progress::new(&mut |_, _| ControlFlow::Break(()))),
            plan: Some(&mut plan),
            phase: Some(&mut phase),
            ..ShapesRefineConfig::default()
        });
        if let Err(failure) = stopped {
            assert_eq!(failure.status, Status::Cancelled);
            assert!(phase.phase != Phase::Done && phase.completed <= phase.total);
            index
                .on(&executor)
                .refine(ShapesRefineConfig {
                    plan: Some(&mut plan),
                    phase: Some(&mut phase),
                    ..ShapesRefineConfig::default()
                })
                .unwrap();
        }
        assert_eq!(phase.phase, Phase::Done);
        assert_eq!(index.on(&executor).refine_plan_finish(&mut plan).unwrap().reachability.audited, 64);
    }

    /// A plan lives across calls on one executor, so a call on the calling thread cannot open one.
    #[test]
    fn a_refine_plan_needs_an_executor() {
        if !built_with(ShapesMetric::default()) {
            return;
        }
        let index = populated_index(0, 0, case_stream_key(0)).unwrap();
        let mut plan = index.refine_plan();
        let refined = index.refine(ShapesRefineConfig { plan: Some(&mut plan), ..ShapesRefineConfig::default() });
        assert!(refused(refined, Status::InvalidArgument));
    }

    // endregion: Refinement

    // region: Resharding

    /// Several sources into one target gather every entry there, and the other sources end empty
    /// and live.
    #[test]
    fn gathers_several_sources_into_one_target() {
        if !built_with(ShapesMetric::default()) {
            return;
        }
        let first = populated_index(32, 0, case_stream_key(0)).unwrap();
        let (second, third) = (
            populated_index(32, 32, case_stream_key(1)).unwrap(),
            populated_index(32, 64, case_stream_key(2)).unwrap(),
        );
        first
            .on(&executor())
            .reshard(ShapesReshardConfig {
                sources: &[&first, &second, &third],
                targets: &[&first],
                ..ShapesReshardConfig::default()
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
        if !built_with(ShapesMetric::default()) {
            return;
        }
        let first = populated_index(16, 0, case_stream_key(0)).unwrap();
        let second = populated_index(16, 16, case_stream_key(1)).unwrap();
        let executor = executor();
        let (mut plan, mut phase) = (ShapesReshardPlan::over(&[&first, &second], &[&first]), PhaseProgress::default());
        let stopped = first.on(&executor).reshard(ShapesReshardConfig {
            progress: Some(Progress::new(&mut |_, _| ControlFlow::Break(()))),
            plan: Some(&mut plan),
            phase: Some(&mut phase),
            ..ShapesReshardConfig::default()
        });
        if let Err(failure) = stopped {
            assert_eq!(failure.status, Status::Cancelled);
            assert_ne!(phase.phase, Phase::Done, "a stop names the phase it stopped in");
        }
        assert_eq!(size(&first).unwrap(), 32);

        // A deferred call owns the plan it continues and hands it back once final.
        let continued = first.deferred(&executor).reshard(ShapesReshardConfig::from(plan)).unwrap();
        let (finished, config) = continued.with_inputs().wait();
        finished.unwrap();
        let plan = config.plan.expect("the call hands its plan back");
        let report = first.deferred(&executor).reshard_plan_finish(plan).unwrap().wait().unwrap();
        assert!(report.changed <= report.reselected);
    }

    /// One source into several targets cuts it between them, and the source stays live but empty.
    #[test]
    fn reshards_one_source_into_several_targets() {
        if !built_with(ShapesMetric::default()) {
            return;
        }
        let source = populated_index(64, 0, case_stream_key(0)).unwrap();
        let targets =
            [populated_index(0, 0, case_stream_key(0)).unwrap(), populated_index(0, 0, case_stream_key(0)).unwrap()];
        let report = source
            .on(&executor())
            .reshard(ShapesReshardConfig {
                sources: &[&source],
                targets: &[&targets[0], &targets[1]],
                seed: case_stream_key(1),
                ..ShapesReshardConfig::default()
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
        if !built_with(ShapesMetric::default()) {
            return;
        }
        let source = populated_index(64, 0, case_stream_key(0)).unwrap();
        let targets =
            [populated_index(0, 0, case_stream_key(0)).unwrap(), populated_index(0, 0, case_stream_key(0)).unwrap()];
        let executor = executor();
        let (mut plan, mut phase) =
            (ShapesReshardPlan::over(&[&source], &[&targets[0], &targets[1]]), PhaseProgress::default());
        let stopped = source.on(&executor).reshard(ShapesReshardConfig {
            progress: Some(Progress::new(&mut |_, _| ControlFlow::Break(()))),
            plan: Some(&mut plan),
            phase: Some(&mut phase),
            ..ShapesReshardConfig::default()
        });
        assert_eq!(size(&targets[0]).unwrap() + size(&targets[1]).unwrap(), 64);
        if stopped.is_err() {
            source
                .on(&executor)
                .reshard(ShapesReshardConfig {
                    plan: Some(&mut plan),
                    phase: Some(&mut phase),
                    ..ShapesReshardConfig::default()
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
        if !built_with(ShapesMetric::default()) {
            return;
        }
        let index = populated_index(16, 0, case_stream_key(0)).unwrap();
        let recut = index.on(&executor()).reshard(ShapesReshardConfig {
            sources: &[&index],
            targets: &[&index],
            ..ShapesReshardConfig::default()
        });
        assert!(refused(recut, Status::Unsupported));
        assert_eq!(size(&index).unwrap(), 16);
    }

    /// Empty or repeated lists are malformed and a target holding foreign entries mismatches;
    /// every refusal leaves the entries where they were.
    #[test]
    fn refuses_malformed_lists_and_moves_nothing() {
        if !built_with(ShapesMetric::default()) {
            return;
        }
        let (first, second) =
            (populated_index(8, 0, case_stream_key(0)).unwrap(), populated_index(8, 8, case_stream_key(1)).unwrap());
        let executor = executor();
        let reshard = |sources: &[&ShapesIndex], targets: &[&ShapesIndex]| {
            first.on(&executor).reshard(ShapesReshardConfig { sources, targets, ..ShapesReshardConfig::default() })
        };
        assert!(refused(reshard(&[], &[&first]), Status::InvalidArgument));
        assert!(refused(reshard(&[&first, &first], &[&first]), Status::InvalidArgument));
        assert!(refused(reshard(&[&first], &[&second]), Status::ConfigMismatch));
        assert_eq!((size(&first).unwrap(), size(&second).unwrap()), (8, 8));
    }

    // endregion: Resharding
}

// endregion: Tests
