/**
 *  @file javascript/usearch.ts
 *  @author Ash Vardanian
 *  @date March 30, 2024
 *  @brief One Proximity Graph for Search & Sparse Products across RAM, VRAM & NVMe,
 *      for Node.
 *
 *  The package entry point: one module per modality underneath, re-exported here so a caller
 *  imports `usearch` and nothing deeper.
 */
export {
  Arena,
  Deferred,
  Executor,
  GpuVendor,
  HostAccess,
  Matches,
  QueryMatches,
  Monolith,
  Mood,
  Residency,
  RowsView,
  Scalar,
  Status,
  Tape,
  Traversal,
  formatKey,
  integerFromKey,
  keyAt,
  keyBytes,
  keyFromInteger,
  parseKey,
} from "./types";
export type {
  ArenaConstructor,
  ArenaDescription,
  ExecutorConstructor,
  ExecutorForNvmeConfig,
  ExecutorForRamConfig,
  ExecutorForVramConfig,
  GpuDevice,
  Key,
  KeyLike,
  KeysLike,
  USearchError,
  Vector,
} from "./types";

export {
  DenseCursor,
  DenseCursorBatch,
  DenseCursorLinks,
  DenseCursorOn,
  DenseDraws,
  DenseIndex,
  DenseIndexDeferredOn,
  DenseIndexOn,
  DenseMetric,
  DenseProducts,
  DenseRefinePlan,
  DenseReshardPlan,
  DenseSearchStream,
  DenseTraversalStats,
  DenseVectors,
} from "./dense_index";
export type {
  DenseCursorNextConfig,
  DenseGetConfig,
  DenseIndexDescription,
  DenseInsertConfig,
  DenseLoadRamBufferConfig,
  DenseLoadRamConfig,
  DenseLoadVramBufferConfig,
  DenseLoadVramConfig,
  DenseMaxsimConfig,
  DenseMetadata,
  DenseMetadataReadBufferConfig,
  DenseMetadataReadConfig,
  DenseMultiplyConfig,
  DenseOptions,
  DensePhaseProgress,
  DenseReachability,
  DenseRefineConfig,
  DenseRefineReport,
  DenseReshardConfig,
  DenseSampleConfig,
  DenseSearchConfig,
  DenseSearchStreamInitConfig,
  DenseViewNvmeConfig,
  RefineVerdict,
} from "./dense_index";

export {
  SequenceIndex,
  SequenceIndexDeferredOn,
  SequenceIndexOn,
  SequenceMetric,
  SequenceRefinePlan,
  SequenceReshardPlan,
} from "./sequence_index";
export type {
  SequenceCosts,
  SequenceIndexDescription,
  SequenceKeyStats,
  SequenceLoadConfig,
  SequenceMetadata,
  SequenceOptions,
  SequencePhaseProgress,
  SequenceRefineConfig,
  SequenceReshardConfig,
  SequenceViewNvmeConfig,
  SequencesLike,
} from "./sequence_index";

export {
  ShapesIndex,
  ShapesIndexDeferredOn,
  ShapesIndexOn,
  ShapesMetric,
  ShapesRefinePlan,
  ShapesReshardPlan,
} from "./shapes_index";
export type {
  ShapesGetConfig,
  ShapesIndexDescription,
  ShapesKeyStats,
  ShapesLike,
  ShapesLoadConfig,
  ShapesMetadata,
  ShapesOptions,
  ShapesPhaseProgress,
  ShapesRefineConfig,
  ShapesReshardConfig,
  ShapesViewNvmeConfig,
} from "./shapes_index";

export {
  GeospatialIndex,
  GeospatialIndexDeferredOn,
  GeospatialIndexOn,
  GeospatialRefinePlan,
  GeospatialRelation,
  GeospatialReshardPlan,
  observationsOf,
} from "./geospatial_index";
export type {
  GeospatialIndexDescription,
  GeospatialKeyStats,
  GeospatialLoadConfig,
  GeospatialMetadata,
  GeospatialObservation,
  GeospatialOptions,
  GeospatialPhaseProgress,
  GeospatialRefineConfig,
  GeospatialReshardConfig,
  GeospatialSearchConfig,
  GeospatialViewNvmeConfig,
  GeospatialWithinConfig,
} from "./geospatial_index";

import { compiled } from "./library";
import type { GpuDevice } from "./types";
import {
  Arena,
  Deferred,
  Executor,
  GpuVendor,
  HostAccess,
  Matches,
  QueryMatches,
  Monolith,
  Mood,
  Residency,
  RowsView,
  Scalar,
  Status,
  Tape,
  Traversal,
  formatKey,
  integerFromKey,
  keyAt,
  keyBytes,
  keyFromInteger,
  parseKey,
} from "./types";
import {
  DenseCursor,
  DenseCursorBatch,
  DenseCursorLinks,
  DenseCursorOn,
  DenseDraws,
  DenseIndex,
  DenseIndexDeferredOn,
  DenseIndexOn,
  DenseMetric,
  DenseProducts,
  DenseRefinePlan,
  DenseReshardPlan,
  DenseSearchStream,
  DenseTraversalStats,
  DenseVectors,
} from "./dense_index";
import {
  SequenceIndex,
  SequenceIndexDeferredOn,
  SequenceIndexOn,
  SequenceMetric,
  SequenceRefinePlan,
  SequenceReshardPlan,
} from "./sequence_index";
import {
  ShapesIndex,
  ShapesIndexDeferredOn,
  ShapesIndexOn,
  ShapesMetric,
  ShapesRefinePlan,
  ShapesReshardPlan,
} from "./shapes_index";
import {
  GeospatialIndex,
  GeospatialIndexDeferredOn,
  GeospatialIndexOn,
  GeospatialRefinePlan,
  GeospatialRelation,
  GeospatialReshardPlan,
  observationsOf,
} from "./geospatial_index";

/** The library's version, as the release tooling stamped it. */
export const version: string = compiled.version();

/** The hardware capabilities this binary was compiled with, comma-separated. */
export const capabilitiesCompiled: string = compiled.capabilitiesCompiled();

/** The position in `usearch.gpuDevices` of the GPU its vendor's runtime calls `cuda:N`, `rocm:N` or
 *  `metal:N`. Another spelling throws {@link Status.InvalidArgument}, and a GPU this process cannot
 *  drive {@link Status.Device}. */
export function deviceFromName(name: string): number {
  return compiled.deviceFromName(name);
}

/** The scalar types a dense index can store in this build, bit `n` set for scalar value `n`. */
export const denseDTypesCompiled: bigint = compiled.denseDTypesCompiled();

/** The shapes metrics this build holds, bit `n` set for metric value `n`, zero without any. */
export const shapesMetricsCompiled: bigint = compiled.shapesMetricsCompiled();

/** The scalars a shapes index stores in this build, bit `n` for scalar `n`, zero with no metric. */
export const shapesDTypesCompiled: bigint = compiled.shapesDTypesCompiled();

/** The sequence metrics this build holds, bit `n` set for metric value `n`, zero without any. */
export const sequenceMetricsCompiled: bigint = compiled.sequenceMetricsCompiled();

/** The geospatial relations this build holds, bit `n` for relation value `n`, zero without any. */
export const geospatialRelationsCompiled: bigint = compiled.geospatialRelationsCompiled();

const usearch = {
  Arena,
  Deferred,
  DenseCursor,
  DenseCursorBatch,
  DenseCursorLinks,
  DenseCursorOn,
  DenseDraws,
  DenseIndex,
  DenseIndexDeferredOn,
  DenseIndexOn,
  DenseMetric,
  DenseProducts,
  DenseRefinePlan,
  DenseReshardPlan,
  DenseSearchStream,
  DenseTraversalStats,
  DenseVectors,
  Executor,
  GeospatialIndex,
  GeospatialIndexDeferredOn,
  GeospatialIndexOn,
  GeospatialRefinePlan,
  GeospatialRelation,
  GeospatialReshardPlan,
  GpuVendor,
  HostAccess,
  Matches,
  Monolith,
  Mood,
  QueryMatches,
  Residency,
  RowsView,
  Scalar,
  SequenceIndex,
  SequenceIndexDeferredOn,
  SequenceIndexOn,
  SequenceMetric,
  SequenceRefinePlan,
  SequenceReshardPlan,
  ShapesIndex,
  ShapesIndexDeferredOn,
  ShapesIndexOn,
  ShapesMetric,
  ShapesRefinePlan,
  ShapesReshardPlan,
  Status,
  Tape,
  Traversal,
  capabilitiesCompiled,
  denseDTypesCompiled,
  deviceFromName,
  formatKey,
  geospatialRelationsCompiled,
  integerFromKey,
  keyAt,
  keyBytes,
  keyFromInteger,
  observationsOf,
  parseKey,
  sequenceMetricsCompiled,
  shapesDTypesCompiled,
  shapesMetricsCompiled,
  version,

  /** The hardware capabilities the current machine offers, comma-separated, read on each access,
   *  which asks Linux for the AMX tiles dispatch may use. */
  get capabilitiesAvailable(): string {
    return compiled.capabilitiesAvailable();
  },

  /** Every GPU this process can drive, NVIDIA devices first, then AMD, then Apple; empty without
   *  GPUs. Each access opens every GPU it lists, and throws if a vendor's runtime refuses. */
  get gpuDevices(): GpuDevice[] {
    return compiled.gpuDevices();
  },
};
export default usearch;
