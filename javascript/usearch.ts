/**
 *  @file javascript/usearch.ts
 *  @author Ash Vardanian
 *  @date March 30, 2024
 *  @brief One Proximity Graph for Search, Sparse Products & Attention across RAM, VRAM & NVMe,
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
} from "./types.js";
export type {
  ArenaConstructor,
  ArenaDescription,
  ExecutorConstructor,
  ExecutorForNvmeConfig,
  ExecutorForRamConfig,
  ExecutorForVramConfig,
  Key,
  KeyLike,
  KeysLike,
  USearchError,
  Vector,
} from "./types.js";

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
} from "./dense_index.js";
export type {
  DenseAttendConfig,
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
  ValueRowOf,
} from "./dense_index.js";

export {
  SequenceIndex,
  SequenceIndexDeferredOn,
  SequenceIndexOn,
  SequenceMetric,
  SequenceRefinePlan,
  SequenceReshardPlan,
} from "./sequence_index.js";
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
} from "./sequence_index.js";

export {
  ShapesIndex,
  ShapesIndexDeferredOn,
  ShapesIndexOn,
  ShapesMetric,
  ShapesRefinePlan,
  ShapesReshardPlan,
} from "./shapes_index.js";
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
} from "./shapes_index.js";

export {
  GeospatialIndex,
  GeospatialIndexDeferredOn,
  GeospatialIndexOn,
  GeospatialRefinePlan,
  GeospatialRelation,
  GeospatialReshardPlan,
  observationsOf,
} from "./geospatial_index.js";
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
} from "./geospatial_index.js";

import { compiled } from "./library.js";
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
} from "./types.js";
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
} from "./dense_index.js";
import {
  SequenceIndex,
  SequenceIndexDeferredOn,
  SequenceIndexOn,
  SequenceMetric,
  SequenceRefinePlan,
  SequenceReshardPlan,
} from "./sequence_index.js";
import {
  ShapesIndex,
  ShapesIndexDeferredOn,
  ShapesIndexOn,
  ShapesMetric,
  ShapesRefinePlan,
  ShapesReshardPlan,
} from "./shapes_index.js";
import {
  GeospatialIndex,
  GeospatialIndexDeferredOn,
  GeospatialIndexOn,
  GeospatialRefinePlan,
  GeospatialRelation,
  GeospatialReshardPlan,
  observationsOf,
} from "./geospatial_index.js";

/** The library's version, as the release tooling stamped it. */
export function version(): string {
  return compiled.version();
}

/** The hardware capabilities this binary was compiled with, comma-separated. */
export function capabilitiesCompiled(): string {
  return compiled.capabilitiesCompiled();
}

/** The hardware capabilities the current machine offers at runtime, comma-separated. */
export function capabilitiesAvailable(): string {
  return compiled.capabilitiesAvailable();
}

/** The scalar types a dense index can store in this build, bit `n` set for scalar value `n`. */
export function denseDTypesCompiled(): bigint {
  return compiled.denseDTypesCompiled();
}

/** The shapes metrics this build holds, bit `n` set for metric value `n`, zero without any. */
export function shapesMetricsCompiled(): bigint {
  return compiled.shapesMetricsCompiled();
}

/** The scalars a shapes index stores in this build, bit `n` for scalar `n`, zero with no metric. */
export function shapesDTypesCompiled(): bigint {
  return compiled.shapesDTypesCompiled();
}

/** The sequence metrics this build holds, bit `n` set for metric value `n`, zero without any. */
export function sequenceMetricsCompiled(): bigint {
  return compiled.sequenceMetricsCompiled();
}

/** The geospatial relations this build holds, bit `n` for relation value `n`, zero without any. */
export function geospatialRelationsCompiled(): bigint {
  return compiled.geospatialRelationsCompiled();
}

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
  capabilitiesAvailable,
  capabilitiesCompiled,
  denseDTypesCompiled,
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
};
export default usearch;
