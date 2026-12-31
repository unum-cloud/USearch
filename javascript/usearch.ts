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
  GPUVendor,
  Library,
  Matches,
  QueryMatches,
  Monolith,
  Mood,
  Residency,
  RowsView,
  DType,
  Status,
  Tape,
  Traversal,
  deviceFromName,
  formatKey,
  integerFromKey,
  keyAt,
  keyBytes,
  keyFromInteger,
  parseKey,
} from "./types.js";
export type {
  ArenaConstructor,
  ExecutorConstructor,
  ExecutorForNVMEConfig,
  ExecutorForRAMConfig,
  ExecutorForVRAMConfig,
  GPUDevice,
  Key,
  KeyLike,
  KeysLike,
  StatusError,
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
  DenseCursorNextConfig,
  DenseGetConfig,
  DenseIndexDescription,
  DenseInsertConfig,
  DenseLoadRAMBufferConfig,
  DenseLoadRAMConfig,
  DenseLoadVRAMBufferConfig,
  DenseLoadVRAMConfig,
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
  DenseViewNVMEConfig,
  RefineVerdict,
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
  SequenceLoadRAMConfig,
  SequenceLoadVRAMConfig,
  SequenceMetadata,
  SequenceOptions,
  SequencePhaseProgress,
  SequenceRefineConfig,
  SequenceReshardConfig,
  SequenceViewNVMEConfig,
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
  ShapesLoadRAMConfig,
  ShapesLoadVRAMConfig,
  ShapesMetadata,
  ShapesOptions,
  ShapesPhaseProgress,
  ShapesRefineConfig,
  ShapesReshardConfig,
  ShapesViewNVMEConfig,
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
  GeospatialLoadRAMConfig,
  GeospatialLoadVRAMConfig,
  GeospatialMetadata,
  GeospatialObservation,
  GeospatialOptions,
  GeospatialPhaseProgress,
  GeospatialRefineConfig,
  GeospatialReshardConfig,
  GeospatialSearchConfig,
  GeospatialViewNVMEConfig,
  GeospatialWithinConfig,
} from "./geospatial_index.js";
