/**
 *  @file c/usearch/shapes_index.h
 *  @author Ash Vardanian
 *  @date August 15, 2026
 *  @brief The shapes-modality C interface: similarity search over 3D point clouds of any size -
 *      molecules, conformers, protein backbones - under distances that need no correspondence.
 *
 *  One entry is a shape: a cloud of 3D points whose count varies per entry. A small molecule is
 *  a few dozen atom positions, a protein backbone a few thousand. Neither the two sides of a
 *  comparison nor two entries of the index need agree on their point count - a 20-atom molecule
 *  scores against a 60-atom molecule, without padding, truncation, or resampling anywhere in the
 *  interface.
 *
 *  Chamfer, Hausdorff and both transports treat points as unordered: each finds its own matching,
 *  invariant to rotation, reflection and translation, so enantiomers compare as equals.
 *  Warping-Procrustes compares ordered chains, such as curves, rigs and poses: point @c i may only
 *  match a point at or after its predecessor's match, both ends stay anchored, and the fit is a
 *  proper rotation, which preserves handedness. Sets of embeddings scored by late interaction
 *  belong to the dense modality's @c usearch_dense_maxsim.
 *
 *  Handles are created by a lifecycle verb naming both an action and a residency, each spelled
 *  @c usearch_shapes_ and the suffix below:
 *
 *      Action                           RAM          VRAM         NVMe
 *      init: start empty, mutable       init_ram     init_vram    none
 *      load: copy a checkpoint in       load_ram     load_vram    none
 *      view: serve one in place         view_ram     none         view_nvme
 *      save: write a checkpoint         save         save         none
 *
 *  A viewed handle is read-only, refusing every mutating verb with @c usearch_status_read_only_k.
 *  An NVMe handle answers every read verb as a RAM handle does, its entries read through the
 *  executor's engines, and saving answers @c usearch_status_unsupported_k, since a view already is
 *  its checkpoint.
 *
 *  @section shapes_index_tape Batch Shape
 *
 *  Variable point counts cannot ride a run of equal rows, so every batch input is a @b tape:
 *  every entry's points end to end, and @c count + 1 Apache Arrow offsets counting points around
 *  them. Entry @c i holds <tt>(offsets[i+1] - offsets[i]) * 3</tt> scalars, @c x, @c y and @c z
 *  interleaved and tightly packed. Keys need not be unique - three conformers of one molecule
 *  share its key, and the modality reports how many entries a key holds.
 *
 *  @section shapes_index_scoring Scoring Kinds
 *
 *  Each shape is centred on its centroid and turned onto its principal axes once, when it is
 *  stored. Chamfer and Hausdorff then compare points to points under the eight sign flips of those
 *  axes and keep the best flip: each point of one side finds its nearest point on the other, and
 *  the two kinds differ only in how those distances are aggregated. Chamfer averages them, so one
 *  stray point is diluted, and Hausdorff takes the worst, so one stray point decides.
 *
 *  Wasserstein-Procrustes is Kabsch without a known correspondence. An exact transport plan
 *  pairs the points, the rotation or reflection that best superposes the plan follows from it,
 *  and the two alternate from each of the eight flips until the cost stops falling. Every point
 *  is accounted for rather than one point absorbing many partners, which is what lets it rank
 *  conformers markedly better than Chamfer.
 *
 *  Gromov-Wasserstein compares each side's @b internal geometry - the distances between its own
 *  points - and never the coordinates, so it needs no superposition at all. It starts from the
 *  best Wasserstein-Procrustes plans and ranks shapes best of the four, at the highest cost.
 *
 *  Warping-Procrustes keeps the order: dynamic time warping pairs the points monotonically with both
 *  ends anchored, the proper rotation that best superposes those pairs follows from them, and the
 *  two alternate from each of the four proper flips. It suits CAD curves and rigs in any pose.
 *
 *  Every kind is symmetric bit for bit within a backend, which is what lets it weigh a graph edge;
 *  the ordered kind canonicalizes the pair, by point count then pack order, before aligning.
 *
 *  @section shapes_index_determinism Determinism
 *
 *  The transport and ordered kinds iterate, so the modality pins every source of variation a graph
 *  index cannot tolerate: fixed starts from the eight flips, a Wasserstein-Procrustes descent that
 *  stops only when its cost stops falling, a fixed Gromov-Wasserstein step budget rather than a
 *  convergence-tolerance early exit, three Warping-Procrustes rounds from each of its four proper
 *  flips, and a canonical ordering of each unordered pair before it is solved. Without that last
 *  step a solver can settle in two different local optima depending on argument order, and the
 *  graph would disagree with itself about an edge it had already inserted.
 *
 *  A checkpoint keeps every shape in the pose it was inserted in, and loading turns it onto its
 *  principal axes again, so distances after a reload agree with those before it to the precision
 *  of the stored dtype rather than bit for bit.
 *
 *  @section shapes_index_concurrency Concurrency & Thread Safety
 *
 *  A handle may be shared across threads. On a RAM handle, insertions and searches overlap
 *  freely: searches read only entries published behind the visibility watermark and never
 *  write to the graph, while insertions synchronize through per-node locks and publish in
 *  order. A VRAM handle is driven through the streams of its executor. A viewed handle admits
 *  arbitrarily many concurrent searches, having nothing to mutate. Serialization is the one
 *  exception: saving demands a mutation-free window, though concurrent readers keep searching
 *  throughout. Per-call outputs - counts and the outcome - belong to their call and must not
 *  be shared between calls that are not final.
 *
 *  An insertion on a RAM handle is all-or-nothing per call, and its entries become visible at
 *  once, so a concurrent search sees every entry of the call or none of them.
 *
 *  Entries are permanent. No verb removes one, so an index only ever grows until it is
 *  cleared wholesale, and a key's entries accumulate up to the @c values_per_key bound its
 *  creation froze.
 *
 *  The executor, not the handle, is what serializes: a handle admits any number of concurrent
 *  callers, while an executor runs one call at a time, and a call submitted meanwhile finishes
 *  @c usearch_status_contended_k without running. The host reads every input, so none may lie in
 *  device memory, as the staging rules beside @c usearch_executor_t describe.
 */
#ifndef UNUM_USEARCH_SHAPES_INDEX_H
#define UNUM_USEARCH_SHAPES_INDEX_H

#include "usearch/types.h" // `usearch_outcome_t`, `usearch_executor_t` - what every modality shares

#ifdef __cplusplus
extern "C" {
#endif

/**
 *  @brief Similarity Search Index over 3D point clouds of varying size.
 *
 *  @sa usearch_shapes_init_ram
 *  @sa usearch_shapes_insert
 *  @sa usearch_shapes_search
 */
typedef struct usearch_shapes_index_handle_t* usearch_shapes_index_t;

/** A consistent snapshot cursor over the graph. Captures the publication watermark at creation,
 *  so concurrent inserts never appear mid-iteration, and yields each entry's key with the keys it
 *  links to - every entry as stored, or breadth-first from start keys - which export, migration,
 *  and visualization feed off. Each pull names the index again; an overlapping pull reports
 *  @c usearch_status_contended_k. */
typedef struct usearch_shapes_cursor_handle_t* usearch_shapes_cursor_t;

/**
 *  @brief One refine in flight: the round in hand, and the root every round's health checks share.
 *
 *  A @c usearch_shapes_refine holding it continues the round a cancel stopped, or starts the next
 *  round from the same root once the last one ended. @c usearch_shapes_refine_plan_finish closes
 *  the round in hand, and @c usearch_shapes_refine_plan_free frees the plan, finished or not. The
 *  index admits no insertion and no save until either, and each call names the index and the
 *  executor the plan was opened with, both of which must outlive the plan's free.
 */
typedef struct usearch_shapes_refine_plan_handle_t* usearch_shapes_refine_plan_t;

/**
 *  @brief One reshard in flight: its own lists of sources and targets, the entries still to move,
 *      then the rounds of every target that took entries.
 *
 *  A @c usearch_shapes_reshard holding it moves what is still pending and continues the rounds
 *  where a cancel stopped them. @c usearch_shapes_reshard_plan_finish closes them, and
 *  @c usearch_shapes_reshard_plan_free frees the plan, finished or not. No handle it names admits
 *  an insertion or a save until either, and each call names the executor the plan was opened with.
 *  That executor and every handle a call or the plan names must outlive the plan's free.
 */
typedef struct usearch_shapes_reshard_plan_handle_t* usearch_shapes_reshard_plan_t;

/**
 *  @brief How two shapes compare, with no given correspondence between their points.
 *
 *  Writes @c d for the distance between two points, @c S for one of the eight sign flips
 *  @b diag(±1,±1,±1), and @c P for a transport plan: a non-negative @b [|A|,|B|] matrix whose
 *  rows sum to @c 1/|A| and columns to @c 1/|B|. Both shapes are taken as already centred and
 *  turned onto their principal axes, as the index stores them.
 *  @ref shapes_index_scoring
 */
typedef enum usearch_shapes_metric_t {

    /** No kind named - an unset field, refused by every constructor. */
    usearch_shapes_metric_unknown_k = 0,

    /**
     *  @brief Mean distance to each point's nearest partner, both directions, halved.
     *
     *  Every point is charged the distance to the nearest point of the other shape, and those
     *  charges are averaged, so a single unpartnered point is diluted rather than decisive. The
     *  cheapest kind: eight passes over the @b [|A|,|B|] pairs.
     *
     *  CD(A,B) = min_S ½ ( mean_i min_j d(aᵢ, S·bⱼ) + mean_j min_i d(aᵢ, S·bⱼ) )
     *
     *  @code{.py}
     *  flips = [diag(s) for s in product((1, -1), repeat=3)]
     *  distances = [cdist(A, B @ S) for S in flips] # [|A|,|B|] per flip
     *  chamfer = min((D.min(axis=1).mean() + D.min(axis=0).mean()) / 2 for D in distances)
     *  @endcode
     */
    usearch_shapes_metric_chamfer_k = 1,

    /**
     *  @brief The worst of all nearest-partner distances, both directions.
     *
     *  Unforgiving where Chamfer is lenient: one point whose nearest point on the other shape is
     *  far away sets the entire score. Costs what Chamfer costs, off the same eight passes.
     *
     *  H(A,B) = min_S max( max_i min_j d(aᵢ, S·bⱼ), max_j min_i d(aᵢ, S·bⱼ) )
     *
     *  @code{.py}
     *  hausdorff = min(max(D.min(axis=1).max(), D.min(axis=0).max()) for D in distances)
     *  @endcode
     */
    usearch_shapes_metric_hausdorff_k = 2,

    /**
     *  @brief Transport over each side's internal geometry - the best ranker, and the costliest.
     *
     *  Compares how each shape's own points sit relative to one another and never their
     *  coordinates. It starts from the best proper and the best mirrored Wasserstein-Procrustes
     *  plans and from the uniform plan, then takes a fixed budget of Frank-Wolfe steps, each
     *  solving an exact transport plan over a cubic gradient - a molecule-scale kind, too slow for
     *  thousands of points.
     *
     *  GW(A,B) = min_P ½ √( Σ_{i,k,j,l} (d(aᵢ,aₖ) − d(bⱼ,bₗ))² · P[i,j] · P[k,l] )
     *
     *  @code{.py}
     *  DA, DB = cdist(A, A), cdist(B, B)                      # [|A|,|A|] and [|B|,|B|]; never A vs B
     *  L = (DA[:, None, :, None] - DB[None, :, None, :]) ** 2 # [|A|,|B|,|A|,|B|]
     *  gromov = min(sqrt(einsum("ijkl,ij,kl->", L, P, P)) / 2 for P in plans)
     *  @endcode
     */
    usearch_shapes_metric_gromov_wasserstein_k = 3,

    /**
     *  @brief Residual after the best rigid motion and the best matching - Wasserstein-Procrustes.
     *
     *  Kabsch without a known correspondence: an exact transport plan pairs the points, and the
     *  rotation or reflection that best superposes the plan comes out of its @b [3,3] covariance.
     *  The two alternate from each of the eight flips until the cost stops falling. On equal
     *  counts it never exceeds the Kabsch RMSD of a known atom order, and equals it where that
     *  order is an optimal matching.
     *
     *  WP(A,B) = min_{R ∈ O(3)} min_P √( Σ_{i,j} P[i,j] · ‖aᵢ − R·bⱼ‖² )
     *
     *  @code{.py}
     *  for S in flips:                                   # each start descends on its own
     *      R = S
     *      while cost falls:
     *          P = transport(cdist(A, B @ R.T) ** 2)     # exact plan between uniform weights
     *          U, _, Vt = svd(A.T @ P @ B)               # [3,3] covariance of the plan
     *          R = U @ diag([1, 1, det(U @ Vt) * det(S)]) @ Vt
     *  @endcode
     */
    usearch_shapes_metric_wasserstein_procrustes_k = 4,

    /**
     *  @brief The least residual found by alternating an anchored monotone path with a proper
     *      rigid fit - Warping-Procrustes, for CAD curves, rigs and poses.
     *
     *  Point order holds meaning: dynamic time warping pairs the points with both ends anchored, so
     *  point @c i may only match a point at or after its predecessor's match, and the proper
     *  rotation that best superposes those pairs comes out of their @b [3,3] covariance. The two
     *  alternate three times from each of the four proper flips, and the distance is the least
     *  residual among those twelve fits - a fixed schedule, not a global optimum over every
     *  rotation and path. The fit preserves handedness and anchors both ends. Two empty chains
     *  score zero, an empty chain against any other positive infinity, and a NaN or infinite
     *  coordinate on either side NaN. Twelve passes over the @b [|A|,|B|] pairs, unordered pairs
     *  canonicalized first.
     *
     *  DP(A,B) = min over the 4 flips × 3 rounds of √( Σ_{(i,j) ∈ W} ‖aᵢ − R × bⱼ − t‖² )
     *
     *  @code{.py}
     *  for S in proper_flips:                            # the four flips of determinant +1
     *      R, t = S, 0
     *      for _ in range(3):
     *          W = dtw(cdist(A, B @ R.T + t) ** 2)       # monotone path, both ends anchored
     *          R, t = kabsch(A[W.rows], B[W.columns])    # proper rotation over the path's pairs
     *          best = min(best, ((A[W.rows] - B[W.columns] @ R.T - t) ** 2).sum())
     *  warping_procrustes = sqrt(best)
     *  @endcode
     */
    usearch_shapes_metric_warping_procrustes_k = 5,

    /**
     *  @brief Ordered superposition of protein Cα backbones, with no knobs to tune.
     *
     *  Pairs residue @c i of one chain with at most one residue of the other, keeping their order,
     *  and fits the proper rotation that best superposes the pairs; the saturating score forgives
     *  the loops that differ between relatives. A mirror image or a reversed chain is another
     *  shape. Alignment and fit alternate on a pyramid of segment centroids, from the 4 proper
     *  flips and a path of local features, banded ±32 at each finer level and polished at full
     *  resolution. It scores f32 and f16 on CPUs and GPUs, with TM-score's d₀ at the mean length L
     *  of both chains.
     *
     *  PS(A,B) = 1 − Σ_{(i,j) ∈ path} 1 / (1 + ‖R × bⱼ + t − aᵢ‖² / d₀²) / L, for the best path,
     *  rotation R and translation t the schedule's alignments and fits reach, not a global optimum.
     *
     *  @code{.py}
     *  L = (A.shape[0] + B.shape[0]) / 2
     *  d0 = max(0.5, 1.24 * cbrt(L - 15) - 1.8)                # Å
     *  best = 0
     *  for R, t in seeds:                                       # 4 proper flips, local features
     *      for round in rounds:
     *          S = 1 / (1 + (cdist(A, B @ R.T + t) / d0) ** 2)  # [|A|,|B|]
     *          path = align(S, gap=0.6)                         # order-keeping, free ends
     *          best = max(best, S[path].sum())
     *          R, t = kabsch(B[path.j], A[path.i])               # proper rotation
     *  superposition = 1 - best / L
     *  @endcode
     */
    usearch_shapes_metric_protein_superposition_k = 6,

    /**
     *  @brief Ordered superposition of RNA C3′ traces, at US-align's RNA distance scale.
     *
     *  The alignment, fit and schedule of the protein kind, on CPUs and GPUs alike, where only d₀
     *  changes: from 0.3 Å for the shortest traces to 0.6 × √(L − 0.5) − 2.5 from 30 nucleotides
     *  up, in f32 and f16 both.
     *
     *  @code{.py}
     *  d0 = 0.3 if L <= 11 else 0.4 if L <= 15 else 0.5 if L <= 19 else 0.6 if L <= 23 \
     *      else 0.7 if L < 30 else 0.6 * sqrt(L - 0.5) - 2.5
     *  @endcode
     */
    usearch_shapes_metric_rna_superposition_k = 7,
} usearch_shapes_metric_t;

/** The spelling a checkpoint records for a kind, as @c usearch_shapes_metric_chamfer_k spells
 *  "chamfer"; "unknown" for a value outside the set. */
USEARCH_EXPORT char const* usearch_shapes_metric_name(usearch_shapes_metric_t metric);

/** Reads a kind back into @p metric, or fails with @c usearch_status_invalid_argument_k. */
USEARCH_EXPORT usearch_status_t usearch_shapes_metric_from_name(usearch_bytes_view_t name,
                                                                usearch_shapes_metric_t* metric);

/** The arguments of @c usearch_shapes_init_ram - the geometry and metric an empty index freezes,
 *  and where its shards live. */
typedef struct usearch_shapes_init_ram_t {

    /** Output for the new index. */
    usearch_shapes_index_t* index;

    /** Output for the outcome, final once its status leaves @c usearch_status_deferred_k. */
    usearch_outcome_t* outcome;

    /** The kind comparing two shapes - @c usearch_shapes_metric_wasserstein_procrustes_k for
     *  conformers and pockets, @c usearch_shapes_metric_chamfer_k where speed comes first. */
    usearch_shapes_metric_t metric;

    /** The dtype points are stored in: @c f16 or @c f32, any other refused with
     *  @c usearch_status_unsupported_k. */
    usearch_dtype_t quantization;

    /** The frozen point count, when every entry has one - a fixed-length backbone, a landmark
     *  set. Zero is the default and admits any count; a non-zero value rejects insertions of any
     *  other. */
    size_t points;

    /** The @b optional connections-per-node bound; zero derives. */
    size_t connectivity;

    /** Upper bound on entries sharing one key; zero is unbounded. */
    size_t values_per_key;

    /** The memory domains to place one shard on apiece. */
    usearch_ram_options_t ram;

    /** The newest class dispatch may pick, intersected with what the CPU runs, so a class the CPU
     *  lacks narrows the pick rather than refusing it; @c usearch_cpu_class_unknown_k sets none. */
    usearch_cpu_class_t cpu_class_ceiling;

    /** Entries one shard may hold before the index opens another shard generation on the same
     *  domains; zero, or anything past the 32-bit ID space, means 2^32 - 2. */
    size_t shard_capacity;

    /** The @b optional ceiling on the bytes the index holds in host memory; zero sets none. */
    size_t memory_limit;
} usearch_shapes_init_ram_t;

/**
 *  @brief Creates an empty, mutable shape index in host memory.
 *
 *  @par Statuses:
 *  - @c usearch_status_invalid_argument_k A @c cpu_class_ceiling no class takes.
 *  - @c usearch_status_unknown_kind_k An unknown @c metric.
 *  - @c usearch_status_unsupported_k A @c quantization other than an @c f16 or @c f32 the build
 *    keeps, or a @c cpu_class_ceiling below every compiled class this CPU runs.
 */
USEARCH_EXPORT void usearch_shapes_init_ram(usearch_shapes_init_ram_t* arguments);

/** The arguments of @c usearch_shapes_init_vram, which match @c usearch_shapes_init_ram_t but
 *  for the placement. */
typedef struct usearch_shapes_init_vram_t {

    /** Output for the new index. */
    usearch_shapes_index_t* index;

    /** Output for the outcome, final once its status leaves @c usearch_status_deferred_k. */
    usearch_outcome_t* outcome;

    /** The kind comparing two shapes. */
    usearch_shapes_metric_t metric;

    /** The dtype points are stored in: @c f16 or @c f32. */
    usearch_dtype_t quantization;

    /** The frozen point count, when every entry has one; zero admits any count. */
    size_t points;

    /** The @b optional connections-per-node bound; zero derives. */
    size_t connectivity;

    /** Upper bound on entries sharing one key; zero is unbounded. */
    size_t values_per_key;

    /** The devices to place one shard on apiece. */
    usearch_vram_options_t vram;

    /** The newest class dispatch may pick, capping the best class every named device loads, so a
     *  ceiling no named device loads is refused; @c usearch_gpu_class_unknown_k sets none. */
    usearch_gpu_class_t gpu_class_ceiling;

    /** Entries one shard may hold before the index opens another shard generation on the same
     *  devices, while their memory lasts; zero, or anything past the 32-bit ID space, means
     *  2^32 - 2. */
    size_t shard_capacity;
} usearch_shapes_init_vram_t;

/**
 *  @brief Creates an empty, mutable shape index in device memory.
 *
 *  @par Statuses:
 *  - @c usearch_status_invalid_argument_k A @c vram naming no device, or a @c gpu_class_ceiling
 *    no class takes.
 *  - @c usearch_status_unknown_kind_k An unknown @c metric.
 *  - @c usearch_status_unsupported_k A build without GPU kernels or with none for the devices, or
 *    devices that load no class under @c gpu_class_ceiling.
 *  - @c usearch_status_unsupported_k A @c quantization other than an @c f16 or @c f32 the build
 *    keeps, a @c values_per_key bound, or @c f32 on Apple GPUs, short of the f32 contract.
 *  - @c usearch_status_config_mismatch_k Devices of two classes.
 *  - @c usearch_status_device_k A device past the listing.
 */
USEARCH_EXPORT void usearch_shapes_init_vram(usearch_shapes_init_vram_t* arguments);

/** The arguments of @c usearch_shapes_load_ram. */
typedef struct usearch_shapes_load_ram_t {

    /** Output for the new index, written by the time the call is final. */
    usearch_shapes_index_t* index;

    /** Scheduled: the executor the read fans out over, one shard per thread. */
    usearch_executor_t executor;

    /** Output for the outcome, final once its status leaves @c usearch_status_deferred_k. */
    usearch_outcome_t* outcome;

    /** Blocking, the default, or deferred. */
    usearch_completion_t completion;

    /** Checkpoint path - a monolith, or a manifest naming many. */
    usearch_bytes_view_t path;

    /** The memory domains to place the parts on. */
    usearch_ram_options_t ram;

    /** The newest class dispatch may pick, intersected with what the CPU runs, so a class the CPU
     *  lacks narrows the pick rather than refusing it; @c usearch_cpu_class_unknown_k sets none. */
    usearch_cpu_class_t cpu_class_ceiling;

    /** Entries one shard may hold before the index opens another shard generation on the same
     *  domains; zero, or anything past the 32-bit ID space, means 2^32 - 2. */
    size_t shard_capacity;

    /** The @b optional ceiling on the bytes the index holds in host memory; zero sets none. */
    size_t memory_limit;

    /** Neighbor IDs per node, at least the checkpoint's, whose wider rows keep the stored neighbors
     *  and leave the rest empty for a refine to fill; zero keeps the checkpoint's. */
    size_t connectivity;

    /** Upper bound on entries sharing one key, which no checkpoint records; zero is unbounded. */
    size_t values_per_key;

    /** The @b optional handler, called with shards placed. */
    usearch_progress_t progress;
} usearch_shapes_load_ram_t;

/**
 *  @brief Copies a checkpoint into a new, mutable index in host memory, its geometry read from
 *      the checkpoint's own headers.
 *
 *  Where the parts end up is the call's own memory domains, never the manifest's: part @c p is
 *  written whole on shard @c p, beside any placed shards the parts leave empty, and the shards past
 *  the placed ones open over those domains in turn.
 *
 *  @par Statuses:
 *  - @c usearch_status_invalid_argument_k An empty @c path, a checkpoint or part path that does not
 *    parse, or a @c cpu_class_ceiling no class takes.
 *  - @c usearch_status_malformed_k The checkpoint lists no part, or a part, its header, columns or
 *    sums do not parse.
 *  - @c usearch_status_unknown_kind_k A checkpoint of an unknown metric.
 *  - @c usearch_status_unsupported_k A checkpoint storing points other than @c f16 or @c f32, or a
 *    @c cpu_class_ceiling below every compiled class this CPU runs.
 *  - @c usearch_status_uninitialized_k The executor holds no pool workers.
 *  - @c usearch_status_config_mismatch_k A @c connectivity narrower than the checkpoint's, or the
 *    checkpoint's columns differing from the shards' in dtype, shape or key width.
 *  - @c usearch_status_device_k The executor is not a RAM executor.
 *  - @c usearch_status_contended_k Another call holds the executor, or its pool runs another
 *    dispatch.
 *  - @c usearch_status_overflow_k A part passes a shard's bound or its key multimap.
 */
USEARCH_EXPORT void usearch_shapes_load_ram(usearch_shapes_load_ram_t* arguments);

/** The arguments of @c usearch_shapes_load_ram_buffer. */
typedef struct usearch_shapes_load_ram_buffer_t {

    /** Output for the new index, written by the time the call is final. */
    usearch_shapes_index_t* index;

    /** Scheduled: the executor the read fans out over, one shard per thread. */
    usearch_executor_t executor;

    /** Output for the outcome, final once its status leaves @c usearch_status_deferred_k. */
    usearch_outcome_t* outcome;

    /** Blocking, the default, or deferred. */
    usearch_completion_t completion;

    /** Source holding one serialized monolith, or the manifest of several parts leading them. */
    usearch_bytes_view_t buffer;

    /** The memory domains to place the parts on. */
    usearch_ram_options_t ram;

    /** The newest class dispatch may pick, intersected with what the CPU runs, so a class the CPU
     *  lacks narrows the pick rather than refusing it; @c usearch_cpu_class_unknown_k sets none. */
    usearch_cpu_class_t cpu_class_ceiling;

    /** Entries one shard may hold before the index opens another shard generation on the same
     *  domains; zero, or anything past the 32-bit ID space, means 2^32 - 2. */
    size_t shard_capacity;

    /** The @b optional ceiling on the bytes the index holds in host memory; zero sets none. */
    size_t memory_limit;

    /** Neighbor IDs per node, at least the checkpoint's, as @c usearch_shapes_load_ram takes it. */
    size_t connectivity;

    /** Upper bound on entries sharing one key, which no checkpoint records; zero is unbounded. */
    size_t values_per_key;

    /** The @b optional handler, called with shards placed. */
    usearch_progress_t progress;
} usearch_shapes_load_ram_buffer_t;

/**
 *  @brief Copies a checkpoint from a memory buffer into a new, mutable index in host memory.
 *
 *  This places, reports and cancels like @c usearch_shapes_load_ram, which reaches the same
 *  bytes through a mapping, so @c buffer needs no file behind it, and a mapped file no copy.
 *
 *  @par Statuses:
 *  - @c usearch_status_invalid_argument_k An empty @c buffer, or a @c cpu_class_ceiling
 *    no class takes.
 *  - @c usearch_status_malformed_k The manifest lists no part, or a part, its header, columns or
 *    sums do not parse.
 *  - @c usearch_status_unknown_kind_k A checkpoint of an unknown metric.
 *  - @c usearch_status_unsupported_k A checkpoint storing points other than @c f16 or @c f32, or a
 *    @c cpu_class_ceiling below every compiled class this CPU runs.
 *  - @c usearch_status_uninitialized_k The executor holds no pool workers.
 *  - @c usearch_status_config_mismatch_k A @c connectivity narrower than the checkpoint's, or the
 *    checkpoint's columns differing from the shards' in dtype, shape or key width.
 *  - @c usearch_status_device_k The executor is not a RAM executor.
 *  - @c usearch_status_contended_k Another call holds the executor, or its pool runs another
 *    dispatch.
 *  - @c usearch_status_overflow_k A part passes a shard's bound or its key multimap.
 */
USEARCH_EXPORT void usearch_shapes_load_ram_buffer(usearch_shapes_load_ram_buffer_t* arguments);

/** The arguments of @c usearch_shapes_load_vram. */
typedef struct usearch_shapes_load_vram_t {

    /** Output for the new index, written by the time the call is final. */
    usearch_shapes_index_t* index;

    /** Scheduled: the executor the upload runs on, one stream per device. */
    usearch_executor_t executor;

    /** Output for the outcome, final once its status leaves @c usearch_status_deferred_k. */
    usearch_outcome_t* outcome;

    /** Blocking, the default, or deferred. */
    usearch_completion_t completion;

    /** Checkpoint path - a monolith, or a manifest naming many. */
    usearch_bytes_view_t path;

    /** The devices to place the parts on. */
    usearch_vram_options_t vram;

    /** The newest class dispatch may pick, capping the best class every named device loads, so a
     *  ceiling no named device loads is refused; @c usearch_gpu_class_unknown_k sets none. */
    usearch_gpu_class_t gpu_class_ceiling;

    /** Entries one shard may hold before the index opens another shard generation on the same
     *  devices, while their memory lasts; zero, or anything past the 32-bit ID space, means
     *  2^32 - 2. */
    size_t shard_capacity;

    /** Neighbor IDs per node, at least the checkpoint's, whose wider rows keep the stored neighbors
     *  and leave the rest empty for a refine to fill; zero keeps the checkpoint's. */
    size_t connectivity;

    /** Upper bound on entries sharing one key, which no checkpoint records; zero is unbounded. */
    size_t values_per_key;

    /** The @b optional handler, called with shards placed. */
    usearch_progress_t progress;
} usearch_shapes_load_vram_t;

/**
 *  @brief Copies a checkpoint into a new, mutable index in device memory, with the placement rules
 *      of @c usearch_shapes_load_ram.
 *
 *  @par Statuses:
 *  - @c usearch_status_invalid_argument_k An empty @c path, a checkpoint or part path that does not
 *    parse, a @c vram naming no device, or a @c gpu_class_ceiling no class takes.
 *  - @c usearch_status_malformed_k The checkpoint lists no part, or a part, its header, columns or
 *    sums do not parse.
 *  - @c usearch_status_unknown_kind_k A checkpoint of an unknown metric.
 *  - @c usearch_status_unsupported_k A build without GPU kernels or with none for the devices, or
 *    devices that load no class under @c gpu_class_ceiling.
 *  - @c usearch_status_unsupported_k A checkpoint storing points other than @c f16 or @c f32, a
 *    @c values_per_key bound, or @c f32 points on Apple GPUs, short of the f32 contract.
 *  - @c usearch_status_config_mismatch_k Devices of two classes, a @c connectivity narrower than
 *    the checkpoint's or not a power of two, the executor driving no stream on some shard's
 *    device, or the checkpoint's columns differing from the shards' in dtype, shape or key width.
 *  - @c usearch_status_device_k A position past the listing, or an executor that is not a VRAM
 *    executor.
 *  - @c usearch_status_contended_k Another call holds the executor.
 *  - @c usearch_status_overflow_k A part passes a shard's bound or its key multimap.
 */
USEARCH_EXPORT void usearch_shapes_load_vram(usearch_shapes_load_vram_t* arguments);

/** The arguments of @c usearch_shapes_load_vram_buffer. */
typedef struct usearch_shapes_load_vram_buffer_t {

    /** Output for the new index, written by the time the call is final. */
    usearch_shapes_index_t* index;

    /** Scheduled: the executor the upload runs on, one stream per device. */
    usearch_executor_t executor;

    /** Output for the outcome, final once its status leaves @c usearch_status_deferred_k. */
    usearch_outcome_t* outcome;

    /** Blocking, the default, or deferred. */
    usearch_completion_t completion;

    /** Source holding one serialized monolith, or the manifest of several parts leading them, in
     *  host memory. */
    usearch_bytes_view_t buffer;

    /** The devices to place the parts on. */
    usearch_vram_options_t vram;

    /** The newest class dispatch may pick, capping the best class every named device loads, so a
     *  ceiling no named device loads is refused; @c usearch_gpu_class_unknown_k sets none. */
    usearch_gpu_class_t gpu_class_ceiling;

    /** Entries one shard may hold before the index opens another shard generation on the same
     *  devices, while their memory lasts; zero, or anything past the 32-bit ID space, means
     *  2^32 - 2. */
    size_t shard_capacity;

    /** Neighbor IDs per node, at least the checkpoint's, as @c usearch_shapes_load_ram takes it. */
    size_t connectivity;

    /** Upper bound on entries sharing one key, which no checkpoint records; zero is unbounded. */
    size_t values_per_key;

    /** The @b optional handler, called with shards placed. */
    usearch_progress_t progress;
} usearch_shapes_load_vram_buffer_t;

/**
 *  @brief Copies a checkpoint from a memory buffer into a new, mutable index in device memory,
 *      reporting and cancelling like @c usearch_shapes_load_vram.
 *
 *  @par Statuses:
 *  - @c usearch_status_invalid_argument_k An empty @c buffer, a @c vram naming no device, or a
 *    @c gpu_class_ceiling no class takes.
 *  - @c usearch_status_malformed_k The manifest lists no part, or a part, its header, columns or
 *    sums do not parse.
 *  - @c usearch_status_unknown_kind_k A checkpoint of an unknown metric.
 *  - @c usearch_status_unsupported_k A build without GPU kernels or with none for the devices, or
 *    devices that load no class under @c gpu_class_ceiling.
 *  - @c usearch_status_unsupported_k A @c buffer in device memory, a checkpoint storing points
 *    other than @c f16 or @c f32, a @c values_per_key bound, or @c f32 points on Apple GPUs.
 *  - @c usearch_status_config_mismatch_k Devices of two classes, a @c connectivity narrower than
 *    the checkpoint's or not a power of two, the executor driving no stream on some shard's
 *    device, or the checkpoint's columns differing from the shards' in dtype, shape or key width.
 *  - @c usearch_status_device_k A position past the listing, or an executor that is not a VRAM
 *    executor.
 *  - @c usearch_status_contended_k Another call holds the executor.
 *  - @c usearch_status_overflow_k A part passes a shard's bound or its key multimap.
 */
USEARCH_EXPORT void usearch_shapes_load_vram_buffer(usearch_shapes_load_vram_buffer_t* arguments);

/** The arguments of @c usearch_shapes_view_ram. */
typedef struct usearch_shapes_view_ram_t {

    /** Output for the new, read-only index. */
    usearch_shapes_index_t* index;

    /** Output for the outcome, final once its status leaves @c usearch_status_deferred_k. */
    usearch_outcome_t* outcome;

    /** Checkpoint path - a monolith, or a manifest naming many. */
    usearch_bytes_view_t path;

    /** The newest class dispatch may pick; a view reads its shards from the checkpoint. */
    usearch_cpu_class_t cpu_class_ceiling;
} usearch_shapes_view_ram_t;

/**
 *  @brief Serves a checkpoint in place through a memory mapping, as a read-only index whose
 *      mutating verbs report @c usearch_status_read_only_k.
 *
 *  @par Statuses:
 *  - @c usearch_status_invalid_argument_k An empty @c path, a checkpoint or part path that does not
 *    parse, or a @c cpu_class_ceiling no class takes.
 *  - @c usearch_status_malformed_k The checkpoint lists no part, or a part or its header does not
 *    parse.
 *  - @c usearch_status_unknown_kind_k A checkpoint of an unknown metric.
 *  - @c usearch_status_unsupported_k Every other checkpoint.
 */
USEARCH_EXPORT void usearch_shapes_view_ram(usearch_shapes_view_ram_t* arguments);

/** The arguments of @c usearch_shapes_view_nvme. */
typedef struct usearch_shapes_view_nvme_t {

    /** Output for the new, read-only index, written by the time the call is final. */
    usearch_shapes_index_t* index;

    /** Scheduled: the NVMe executor the call is ordered on; the headers come through blocking
     *  reads. */
    usearch_executor_t executor;

    /** Output for the outcome, final once its status leaves @c usearch_status_deferred_k. */
    usearch_outcome_t* outcome;

    /** Blocking, the default, or deferred. */
    usearch_completion_t completion;

    /** Checkpoint path - a monolith, or a manifest naming many. */
    usearch_bytes_view_t path;

    /** The devices the parts are served from; naming none serves each where its manifest points. */
    usearch_nvme_options_t nvme;

    /** The newest class dispatch may pick, intersected with what the CPU runs, so a class the CPU
     *  lacks narrows the pick rather than refusing it; @c usearch_cpu_class_unknown_k sets none. */
    usearch_cpu_class_t cpu_class_ceiling;

    /** The @b optional bytes of a key table the view holds on the memory domain of @c executor 's
     *  threads; zero holds nothing per entry, so key lookups refuse. */
    size_t key_table_limit;
} usearch_shapes_view_nvme_t;

/**
 *  @brief Serves a checkpoint in place from NVMe drives as a read-only index, every later call
 *      reading it through its executor's engines.
 *
 *  Opening reads the headers, and with a @c key_table_limit every part's key column once, on
 *  @c executor's engines, into a key table of about 11 bytes per entry. Every mutating verb reports
 *  @c usearch_status_read_only_k, and the parts must stay unmodified until the handle is freed.
 *
 *  Without a key table, @c usearch_shapes_count, @c usearch_shapes_get and @c usearch_shapes_sample
 *  refuse with @c usearch_status_unsupported_k rather than scan every part's key column.
 *
 *  @par Statuses:
 *  - @c usearch_status_device_k @c executor is not an NVMe executor.
 *  - @c usearch_status_out_of_memory_k The key table passes @c key_table_limit.
 *  - @c usearch_status_invalid_argument_k An empty @c path, @c NULL paths for a nonzero count, a
 *    path that does not parse or names a base off its medium's block, or a @c cpu_class_ceiling
 *    no class takes.
 *  - @c usearch_status_malformed_k The manifest names no part, or a manifest, header or row
 *    directory does not parse.
 *  - @c usearch_status_unknown_kind_k A checkpoint of an unknown metric.
 *  - @c usearch_status_config_mismatch_k Parts disagreeing with this index's values, keys, node
 *    IDs or metric, or with @c nvme.
 *  - @c usearch_status_unsupported_k A checkpoint storing points other than @c f16 or @c f32, or a
 *    @c cpu_class_ceiling below every compiled class this CPU runs.
 *  - @c usearch_status_uninitialized_k The executor holds no threads or pool workers.
 *  - @c usearch_status_contended_k Another call holds the executor, or its pool runs another
 *    dispatch.
 */
USEARCH_EXPORT void usearch_shapes_view_nvme(usearch_shapes_view_nvme_t* arguments);

/** The arguments of @c usearch_shapes_close. */
typedef struct usearch_shapes_close_t {

    /** The handle to be closed; @c NULL and one already closed succeed. */
    usearch_shapes_index_t index;

    /** Output for the outcome, final on return. */
    usearch_outcome_t* outcome;
} usearch_shapes_close_t;

/**
 *  @brief Closes @c index: every later call on it, or on a cursor, plan or stream made from it,
 *      answers @c usearch_status_uninitialized_k, and everything it holds is released, leaving a
 *      small shell; @c NULL and a second close do nothing.
 *
 *  Waits until the outcome of every call on the handle is final, or, for a reshard and for a call
 *  that failed to open a plan, until it let the handle go just before its outcome is final. Then it
 *  releases its vectors, graph, keys, mapped or viewed files, device memory, the NVMe queues it
 *  owns and its scratch at once, or, while a plan opened on the index is open, once that plan is
 *  finished or freed. Never call it from a callback of a call naming the index, which it would wait
 *  on. Close exists for languages that share references, where the last owner is unknown; C, C++
 *  and Rust may call @ref usearch_shapes_free alone, which closes first when no close ran.
 *
 *  @par Statuses:
 *  - @c usearch_status_device_k A GPU did not finish an earlier change, health check or save of the
 *    index, whatever that call answered. The index is closed all the same. A release left to a plan
 *    reports nothing here.
 */
USEARCH_EXPORT void usearch_shapes_close(usearch_shapes_close_t* arguments);

/** Frees the resources associated with the index; @c NULL is safe, and it cannot fail, so takes no
 *  outcome. Does the work of @ref usearch_shapes_close first unless a close ran, then deletes the
 *  shell once every executor call naming the handle ran out; never call it from their callbacks.
 *  Free every cursor and plan made from the index first. */
USEARCH_EXPORT void usearch_shapes_free(usearch_shapes_index_t index);

/** The arguments of @c usearch_shapes_reserve. */
typedef struct usearch_shapes_reserve_t {

    /** The handle to be resized. */
    usearch_shapes_index_t index;

    /** Scheduled: the executor the growth runs on. */
    usearch_executor_t executor;

    /** Output for the outcome, final once its status leaves @c usearch_status_deferred_k. */
    usearch_outcome_t* outcome;

    /** Blocking, the default, or deferred. */
    usearch_completion_t completion;

    /** The desired total entry capacity, including the current size. */
    size_t entries;

    /** Expected total point volume across all entries; zero grows lazily. */
    size_t points;
} usearch_shapes_reserve_t;

/**
 *  @brief Grows the shards ahead of incoming entries - a capacity hint, since insertions grow
 *      them on demand.
 *
 *  @par Statuses:
 *  - @c usearch_status_read_only_k The handle is an NVMe view.
 *  - @c usearch_status_overflow_k @c entries passes a shard's ceiling, its ID space or its key
 *    column.
 *  - @c usearch_status_contended_k On VRAM, a batch or a load is in flight on a shard.
 */
USEARCH_EXPORT void usearch_shapes_reserve(usearch_shapes_reserve_t* arguments);

/** The arguments of @c usearch_shapes_clear. */
typedef struct usearch_shapes_clear_t {

    /** The handle to be cleared. */
    usearch_shapes_index_t index;

    /** Scheduled: the executor the erasure runs on. */
    usearch_executor_t executor;

    /** Output for the outcome, final once its status leaves @c usearch_status_deferred_k. */
    usearch_outcome_t* outcome;

    /** Blocking, the default, or deferred. */
    usearch_completion_t completion;
} usearch_shapes_clear_t;

/**
 *  Erases all entries, keeping the reserved capacity and frozen geometry.
 *
 *  @par Statuses:
 *  - @c usearch_status_read_only_k The handle is an NVMe view.
 *  - @c usearch_status_contended_k A call in flight, a batch or load holding claims, or a plan
 *    holding the handle closed.
 */
USEARCH_EXPORT void usearch_shapes_clear(usearch_shapes_clear_t* arguments);

/** The arguments of @c usearch_shapes_insert. */
typedef struct usearch_shapes_insert_t {

    /** The handle to be populated. */
    usearch_shapes_index_t index;

    /** Scheduled: the executor to fan out over; its kind must match the residency. */
    usearch_executor_t executor;

    /** Output for the outcome, final once its status leaves @c usearch_status_deferred_k. */
    usearch_outcome_t* outcome;

    /** Blocking, the default, or deferred. */
    usearch_completion_t completion;

    /** Shapes to admit - the batch axis of @c keys and @c shapes. */
    size_t count;

    /** The identities to admit the shapes under, one per entry and not necessarily unique. */
    usearch_keys_view_t keys;

    /** The shapes, points end to end around @c count + 1 point offsets. @ref shapes_index_tape */
    usearch_tape_view_t shapes;

    /** The @b optional breadth of the candidates the build walk explores; zero derives. */
    size_t expansion_factor;

    /** The @b optional handler, called with entries admitted and the batch length. */
    usearch_progress_t progress;

    /** The @b optional traversal telemetry; @c NULL skips reporting. */
    usearch_traversal_stats_t* stats;
} usearch_shapes_insert_t;

/**
 *  @brief Adds a tape of shapes under their keys - the native batch operation; a single shape is
 *      a tape of one. Point counts may differ freely between entries. Overlaps safely with
 *      concurrent searches on the same handle. @ref shapes_index_concurrency
 *
 *  The handler reports progress but cannot cancel: a returned @c usearch_cancel_k is ignored. On a
 *  RAM handle every fallible step runs before the first entry identity is claimed, so a rejected
 *  call publishes nothing, and the entries of an accepted one become visible at once.
 *  On a VRAM handle a failure on a later shard can leave earlier shards' entries and keys visible.
 *  With a handler, a successful nonempty VRAM insert reports once after publication, with both
 *  counts equal to the batch length regardless of @c steps.
 *
 *  A key already holding @c values_per_key entries rejects the whole call, since a smaller retry
 *  cannot help.
 *
 *  @par Statuses:
 *  - @c usearch_status_read_only_k The handle is a view.
 *  - @c usearch_status_shape_mismatch_k An entry's point count differs from a frozen @c points.
 *  - @c usearch_status_overflow_k The @c expansion_factor passes 32 bits.
 */
USEARCH_EXPORT void usearch_shapes_insert(usearch_shapes_insert_t* arguments);

/** The arguments of @c usearch_shapes_refine. */
typedef struct usearch_shapes_refine_t {

    /** The handle to be refined. */
    usearch_shapes_index_t index;

    /** Scheduled: the executor to fan out over; its kind must match the residency. */
    usearch_executor_t executor;

    /** Output for the outcome, final once its status leaves @c usearch_status_deferred_k. */
    usearch_outcome_t* outcome;

    /** Blocking, the default, or deferred. */
    usearch_completion_t completion;

    /** The @b optional output for what the call did to the graph, as @c usearch_refine_report_t
     *  counts it; @c NULL skips reporting. */
    usearch_refine_report_t* report;

    /** The @b optional breadth and bytes of the re-selection pass. */
    usearch_refine_options_t refine;

    /** The @b optional handler, called with entries re-selected; a cancel stops the re-selection,
     *  still heals, and answers @c usearch_status_cancelled_k. */
    usearch_progress_t progress;

    /** The @b optional traversal telemetry; @c NULL skips reporting. */
    usearch_traversal_stats_t* stats;

    /** The @b optional plan: @c NULL runs one round to its end, and a cancel closes it as
     *  @c usearch_shapes_refine_plan_finish does; a @c NULL pointee opens one that a cancel leaves
     *  live; a live one continues its round where it stopped, or starts the next. */
    usearch_shapes_refine_plan_t* plan;

    /** The @b optional output for where this call stopped, @c usearch_phase_done_k once its round
     *  ended. */
    usearch_phase_progress_t* phase;
} usearch_shapes_refine_t;

/**
 *  @brief Re-selects the neighbors of every stored entry against the finished graph, improving
 *      neighbors chosen when the graph around them was still incomplete.
 *
 *  This is a build step rather than a repair. A cheap insertion pass followed by one refinement
 *  reaches a better graph, in less total time, than a single expensive insertion pass - so a wide
 *  @c refine.expansion_factor belongs here rather than in @c usearch_shapes_insert. It pays most in
 *  this modality, where one comparison scores a whole shape against another.
 *
 *  Cancelling is safe, which is what makes a whole-graph sweep affordable. Re-selecting an entry's
 *  neighbors is idempotent and claims no identity, so a stopped pass leaves the graph correct and
 *  merely less improved: nothing unwinds, and the call answers @c usearch_status_cancelled_k. The
 *  index keeps nothing of a stopped pass without a @c plan, so the next call starts again; with
 *  one, a cancel leaves the plan live, the next call naming it continues where the cancel came, and
 *  @c usearch_shapes_refine_plan_finish closes it.
 *
 *  Re-selection alone can leave an island, an entry no search reaches, so every call closes by
 *  re-linking them: unreachable entries re-select from scratch, and whatever the selection still
 *  drops is reconnected to a reachable one. A cancelled call skips the rest of the re-selection but
 *  still re-links, so it never leaves entries unreachable.
 *
 *  Searches may run throughout: re-selection rewrites one entry at a time and never removes one,
 *  so a concurrent walk sees either the old neighbors or the new ones. Insertions never overlap:
 *  one in flight refuses the call with @c usearch_status_contended_k, and one arriving meanwhile
 *  is refused the same way, as is a save.
 *
 *  @par Statuses:
 *  - @c usearch_status_invalid_argument_k A @c plan without an executor, a finished one, or one
 *    opened on another index or executor.
 *  - @c usearch_status_read_only_k The handle is an NVMe view.
 *  - @c usearch_status_contended_k An insertion or another refinement holds the handle.
 *  - @c usearch_status_overflow_k The @c refine.expansion_factor passes 32 bits.
 */
USEARCH_EXPORT void usearch_shapes_refine(usearch_shapes_refine_t* arguments);

/** The arguments of @c usearch_shapes_refine_plan_finish. */
typedef struct usearch_shapes_refine_plan_finish_t {

    /** The handle the plan was opened on. */
    usearch_shapes_index_t index;

    /** Scheduled: the executor the plan was opened with. */
    usearch_executor_t executor;

    /** Output for the outcome, final once its status leaves @c usearch_status_deferred_k. */
    usearch_outcome_t* outcome;

    /** Blocking, the default, or deferred. */
    usearch_completion_t completion;

    /** The plan to close, which only @c usearch_shapes_refine_plan_free frees. */
    usearch_shapes_refine_plan_t plan;

    /** The @b optional output for what the whole plan did to the graph. */
    usearch_refine_report_t* report;
} usearch_shapes_refine_plan_finish_t;

/**
 *  @brief Closes the round of @c plan, reports what the whole plan did and reopens the index.
 *
 *  A refused call leaves the plan live for another try, as while another call holds the executor.
 *  One that ran, whatever it answers, leaves a shell that refuses every later call and that
 *  @c usearch_shapes_refine_plan_free frees.
 *
 *  A round a cancel stopped closes as a stop at that barrier would, as @c usearch_shapes_refine
 *  describes, its verdict reading stopped; a round that ended reports again.
 *
 *  @par Statuses:
 *  - @c usearch_status_invalid_argument_k A finished plan, or one opened on another index or
 *    executor.
 *  - @c usearch_status_uninitialized_k A @c NULL plan, or one with a closed index.
 *  - @c usearch_status_contended_k Another call holds the executor.
 */
USEARCH_EXPORT void usearch_shapes_refine_plan_finish(usearch_shapes_refine_plan_finish_t* arguments);

/** Frees @c plan, finished or not, and reopens the index if no finish did: what is left of the
 *  round never runs, and what it wrote stands. @c NULL is safe. Waits out the calls naming the
 *  plan, so never call it from a callback of one. */
USEARCH_EXPORT void usearch_shapes_refine_plan_free(usearch_shapes_refine_plan_t plan);

/** The arguments of @c usearch_shapes_health. */
typedef struct usearch_shapes_health_t {

    /** The handle to be audited. */
    usearch_shapes_index_t index;

    /** Scheduled: the executor to fan out over; its kind must match the residency. */
    usearch_executor_t executor;

    /** Output for the outcome, final once its status leaves @c usearch_status_deferred_k. */
    usearch_outcome_t* outcome;

    /** Blocking, the default, or deferred. */
    usearch_completion_t completion;

    /** Output for the audit; zeroed on failure. */
    usearch_reachability_t* reachability;
} usearch_shapes_health_t;

/**
 *  @brief Audits how much of the graph a search can reach: every shard swept level by level from
 *      its first entry, forward and back. Read-only, so concurrent insertions merely leave fresh
 *      entries out of the audit.
 *
 *  An NVMe view sweeps forward alone, from entries spaced through each part, so its
 *  @c depth_to_root stays zero.
 *
 *  @par Statuses:
 *  - @c usearch_status_device_k The executor's kind does not match the residency.
 *  - @c usearch_status_uninitialized_k No shard is placed, or the executor holds no pool workers
 *    or streams.
 *  - @c usearch_status_contended_k Another call holds the executor or its pool, or a destructive
 *    window overlapped the audit twice.
 *  - @c usearch_status_config_mismatch_k The executor drives no stream on some VRAM shard's
 *    device, or an NVMe medium the engines cannot read.
 *  - @c usearch_status_io_k A read from an NVMe view's drives failed.
 */
USEARCH_EXPORT void usearch_shapes_health(usearch_shapes_health_t* arguments);

/** The arguments of @c usearch_shapes_search. */
typedef struct usearch_shapes_search_t {

    /** The handle to be queried. */
    usearch_shapes_index_t index;

    /** Scheduled: the executor to fan out over; its kind must match the residency. */
    usearch_executor_t executor;

    /** Output for the outcome, final once its status leaves @c usearch_status_deferred_k. */
    usearch_outcome_t* outcome;

    /** Blocking, the default, or deferred. */
    usearch_completion_t completion;

    /** Query shapes to resolve; the outputs have @c count rows of @c wanted entries. */
    size_t count;

    /** The query shapes, as points end to end around @c count + 1 point offsets. */
    usearch_tape_view_t queries;

    /** Output for the run, inside @c arena. */
    usearch_matches_view_t* matches;

    /** Memory for @c matches, rewound by the call. */
    usearch_arena_t arena;

    /** Columns per row, and the upper bound on matches - the "k" in "kANN". */
    size_t wanted;

    /** The @b optional breadth of the candidates a walk explores; zero derives, a scan ignores
     *  it. */
    size_t expansion_factor;

    /** How entries are reached: a walk, the default, or an exact scan of every entry. */
    usearch_traversal_t traversal;

    /** The @b optional predicate, asked about a batch of candidates at a time. */
    usearch_predicate_t predicate;

    /** The @b optional keys each query's walk starts from ahead of its random landmarks, one row of
     *  @c counts[query] keys per query, as a search writes its matches, at most one per landmark a
     *  walk draws, a neighbor list's worth; scores are not read, a scan ignores them, and keys no
     *  entry holds are skipped and counted in @c stats. RAM walks alone take them, and other
     *  residencies answer @c usearch_status_unsupported_k. */
    usearch_matches_view_t const* hints;

    /** The @b optional handler, called with queries resolved and their count. */
    usearch_progress_t progress;

    /** The @b optional traversal telemetry; @c NULL skips reporting. */
    usearch_traversal_stats_t* stats;
} usearch_shapes_search_t;

/**
 *  @brief Performs k-Nearest Neighbors Search for a tape of query shapes, approximate by walking
 *      the graph or exact by scanning every entry; one query is a tape of one.
 *
 *  The native batch operation, parallelized internally. Query point counts are unconstrained and
 *  need not match any indexed entry. Never writes to the graph, so any number may overlap with
 *  concurrent insertions.
 *  @ref shapes_index_concurrency
 *
 *  A @c predicate narrows the matches to the entries it admits. Non-matching entries still route
 *  the traversal, so recall does not collapse at low selectivity. @c hints hand each query's walk
 *  landmarks the caller already trusts, such as the matches of the same keys in a cheaper index.
 *
 *  A cancelled search reports @c usearch_status_cancelled_k and leaves @c matches @c NULL.
 *
 *  @par Statuses:
 *  - @c usearch_status_unsupported_k A @c predicate on a VRAM handle, or @c hints on any handle but
 *    a RAM one.
 *  - @c usearch_status_invalid_argument_k @c hints naming no counts, or columns but no keys.
 *  - @c usearch_status_shape_mismatch_k A hinted query counts more keys than the hints' columns.
 *  - @c usearch_status_overflow_k A walk's @c expansion_factor passes 32 bits.
 */
USEARCH_EXPORT void usearch_shapes_search(usearch_shapes_search_t* arguments);

/** What one key holds, enough to size a buffer before retrieving any of it. */
typedef struct usearch_shapes_key_stats_t {

    /** Entries sharing the key; keys need not be unique. */
    size_t entries;

    /** Points summed across those entries. */
    size_t total_points;

    /** Points of the largest single entry. */
    size_t largest_points;
} usearch_shapes_key_stats_t;

/** The arguments of @c usearch_shapes_count. */
typedef struct usearch_shapes_count_t {

    /** The handle to be queried. */
    usearch_shapes_index_t index;

    /** Scheduled: the executor the lookup runs on. */
    usearch_executor_t executor;

    /** Output for the outcome, final once its status leaves @c usearch_status_deferred_k. */
    usearch_outcome_t* outcome;

    /** Blocking, the default, or deferred. */
    usearch_completion_t completion;

    /** The key whose entries are counted. */
    usearch_key_t key;

    /** Output for what @c key holds; zero @c entries means the index holds none. */
    usearch_shapes_key_stats_t* key_stats;
} usearch_shapes_count_t;

/**
 *  @brief Counts the entries stored under one key, with the extent of their points.
 *
 *  A GPU handle counts the entries alone and leaves the extents zero, because its payloads stay on
 *  the devices themselves.
 *
 *  @par Statuses:
 *  - @c usearch_status_device_k An NVMe view's executor is not an NVMe executor.
 *  - @c usearch_status_uninitialized_k An NVMe view's executor holds no pool workers.
 *  - @c usearch_status_contended_k Another call holds an NVMe view's executor, or its pool runs
 *    another dispatch.
 *  - @c usearch_status_config_mismatch_k An NVMe medium the engines cannot read.
 */
USEARCH_EXPORT void usearch_shapes_count(usearch_shapes_count_t* arguments);

/** The arguments of @c usearch_shapes_get. */
typedef struct usearch_shapes_get_t {

    /** The handle to be queried. */
    usearch_shapes_index_t index;

    /** Scheduled: the executor whose stream or thread copies the points; its kind must match the
     *  residency. */
    usearch_executor_t executor;

    /** Output for the outcome, final once its status leaves @c usearch_status_deferred_k. */
    usearch_outcome_t* outcome;

    /** Blocking, the default, or deferred. */
    usearch_completion_t completion;

    /** The key whose entries are exported. */
    usearch_key_t key;

    /** Output for the tape inside @c arena: every entry's points end to end, @c x, @c y and @c z
     *  interleaved in @c outputs_dtype, around @c written + 1 point offsets. */
    usearch_tape_view_t* shapes;

    /** The @b optional output for the entries written; zero when the key is absent. */
    size_t* written;

    /** Memory for @c shapes, rewound by the call. */
    usearch_arena_t arena;

    /** The dtype to export as, converted from storage where it differs. */
    usearch_dtype_t outputs_dtype;
} usearch_shapes_get_t;

/**
 *  @brief Retrieves every shape stored under one key as an Apache Arrow tape, in insertion order -
 *      one call, however many and however large they turn out to be.
 *
 *  Each shape comes back in the pose it was inserted in, to the precision of the stored dtype.
 *
 *  An absent key leaves the tape's pointers @c NULL.
 *
 *  @par Statuses:
 *  - @c usearch_status_device_k An arena or an executor on another residency or device.
 *  - @c usearch_status_contended_k The arena serves another call, or another call holds an NVMe
 *    view's executor or its pool.
 *  - @c usearch_status_unsupported_k An @c outputs_dtype that is not a whole-byte dtype, or a
 *    handle living on a GPU, whose index exports nothing yet.
 *  - @c usearch_status_uninitialized_k An NVMe view's executor holds no pool workers.
 *  - @c usearch_status_config_mismatch_k An NVMe medium the engines cannot read.
 */
USEARCH_EXPORT void usearch_shapes_get(usearch_shapes_get_t* arguments);

/** The arguments of @c usearch_shapes_reshard. Every handle @c sources and @c targets name must
 *  outlive the call and, with a @c plan, that plan's free. */
typedef struct usearch_shapes_reshard_t {

    /** Source handles whose entries move, each named once. */
    size_t sources_count;

    /** Array of @c sources_count handles; a source the targets do not name ends empty and live. */
    usearch_shapes_index_t const* sources;

    /** Target handles the entries move into, each named once. */
    size_t targets_count;

    /** Array of @c targets_count handles of the sources' residency, class, dtype, kind and
     *  geometry, each a source itself or empty. */
    usearch_shapes_index_t const* targets;

    /** Scheduled: the executor every move and the closing rounds fan out over. */
    usearch_executor_t executor;

    /** Output for the outcome, final once its status leaves @c usearch_status_deferred_k. */
    usearch_outcome_t* outcome;

    /** Blocking, the default, or deferred. */
    usearch_completion_t completion;

    /** The @b optional output for what the call did to the graph, as @c usearch_refine_report_t
     *  counts it; @c NULL skips reporting. */
    usearch_refine_report_t* report;

    /** The @b optional spending of the closing rounds, as @c usearch_refine_options_t names it. */
    usearch_refine_options_t refine;

    /** Picks the part roots of a cut: equal seeds over an unchanged source cut it equally. */
    uint64_t seed;

    /** The @b optional handler, called at every barrier of the closing rounds' phases with that
     *  phase's units; a cancel stops them as it stops @c usearch_shapes_refine, never a move. */
    usearch_progress_t progress;

    /** The @b optional traversal telemetry; @c NULL skips reporting. */
    usearch_traversal_stats_t* stats;

    /** The @b optional plan: @c NULL moves and runs to the end, a @c NULL pointee opens one that a
     *  cancel leaves live, a live one continues where it stopped. */
    usearch_shapes_reshard_plan_t* plan;

    /** The @b optional output for where this call stopped, @c usearch_phase_done_k once its rounds
     *  ended. */
    usearch_phase_progress_t* phase;
} usearch_shapes_reshard_t;

/**
 *  @brief Moves the entries of @c sources into @c targets, keeping their links rather than
 *      re-inserting their shapes, then runs a round on every target that took entries.
 *
 *  Gathering names several sources and one target, itself a source or empty. Each other source
 *  lands all-or-nothing, its entries appending to the target with their edges rebased, so at most
 *  one source's entries are ever held twice.
 *
 *  Cutting names one source and several targets, one graph-local part each. The part roots are
 *  drawn from @c seed without a scan, each part grows breadth-first over the links from its root,
 *  capped at an equal share of the entries, and entries no root reaches enter the smallest part.
 *  Each part enters its target with its edges into other parts dropped and the entries that lost
 *  one placed first.
 *
 *  Gathering then cutting names several sources and several targets, none of them a source: every
 *  other source gathers into the first as a gather would, with no round, and the first is then
 *  cut into the targets, every source ending empty and live.
 *
 *  No walk links a moved entry in: each target then runs a round, as @c usearch_shapes_refine does,
 *  healing what arrived as an island and re-stitching the neighborhoods it shares with the entries
 *  already there. Every handle is checked and held before the first entry moves, so a refusal moves
 *  nothing, and every handle stays the caller's: a source the targets do not name ends empty and
 *  live, and @c usearch_shapes_free frees it as any other. Readers of a target may keep searching
 *  throughout, since unpublished entries hide behind the watermark, and insertions into any handle
 *  named arriving meanwhile are refused with @c usearch_status_contended_k.
 *
 *  The handler reports and cancels the closing rounds alone, exactly as in
 *  @c usearch_shapes_refine, and answers @c usearch_status_cancelled_k with every entry moved. A
 *  caller wanting to continue later passes a @c plan: a cancel then leaves it live, the next call
 *  naming it moves what is still pending and continues, and @c usearch_shapes_reshard_plan_finish
 *  closes it. A live plan reads its own sources and targets, never the call's.
 *
 *  @par Statuses:
 *  - @c usearch_status_invalid_argument_k No sources or no targets, a @c NULL list or slot, a
 *    handle named twice among the sources or among the targets, a @c plan without an executor, a
 *    finished one, or one opened with another executor.
 *  - @c usearch_status_read_only_k A handle is an NVMe view.
 *  - @c usearch_status_config_mismatch_k A handle of another residency, class, dtype, kind or
 *    geometry than the first source, a target neither a source nor empty, or a source cut into
 *    targets that include it.
 *  - @c usearch_status_unsupported_k One handle as its only source and target.
 *  - @c usearch_status_contended_k An insertion or refinement in flight on a handle named; nothing
 *    moves.
 *  - @c usearch_status_overflow_k A part passes a target shard's ceiling.
 *  - @c usearch_status_overflow_k The @c refine.expansion_factor passes 32 bits.
 */
USEARCH_EXPORT void usearch_shapes_reshard(usearch_shapes_reshard_t* arguments);

/** The arguments of @c usearch_shapes_reshard_plan_finish. */
typedef struct usearch_shapes_reshard_plan_finish_t {

    /** Scheduled: the executor the plan was opened with. */
    usearch_executor_t executor;

    /** Output for the outcome, final once its status leaves @c usearch_status_deferred_k. */
    usearch_outcome_t* outcome;

    /** Blocking, the default, or deferred. */
    usearch_completion_t completion;

    /** The plan to close, which only @c usearch_shapes_reshard_plan_free frees. */
    usearch_shapes_reshard_plan_t plan;

    /** The @b optional output for what the whole plan did to the graph. */
    usearch_refine_report_t* report;
} usearch_shapes_reshard_plan_finish_t;

/**
 *  @brief Closes the rounds of @c plan, reports what the whole plan did and reopens its indexes.
 *
 *  A refused call leaves the plan live for another try, as while another call holds the executor.
 *  One that ran, whatever it answers, leaves a shell that refuses every later call and that
 *  @c usearch_shapes_reshard_plan_free frees.
 *
 *  The rounds a cancel stopped close as a stop at that barrier would, their verdict reading
 *  stopped; a plan whose entries have not all moved runs no round and reports zeros, every handle
 *  holding what it held when the plan stopped.
 *
 *  @par Statuses:
 *  - @c usearch_status_invalid_argument_k A finished plan, or one opened with another executor.
 *  - @c usearch_status_uninitialized_k A @c NULL plan, or one with a closed source or target.
 *  - @c usearch_status_contended_k Another call holds the executor.
 */
USEARCH_EXPORT void usearch_shapes_reshard_plan_finish(usearch_shapes_reshard_plan_finish_t* arguments);

/** Frees @c plan, finished or not, and reopens every handle it names if no finish did: what is left
 *  of its moves and rounds never runs, and what it wrote stands. @c NULL is safe. Waits out the
 *  calls naming the plan, so never call it from a callback of one. */
USEARCH_EXPORT void usearch_shapes_reshard_plan_free(usearch_shapes_reshard_plan_t plan);

/** The arguments of @c usearch_shapes_cursor_init. */
typedef struct usearch_shapes_cursor_init_t {

    /** Output for the new cursor; @c NULL on failure. */
    usearch_shapes_cursor_t* cursor;

    /** Output for the outcome, final once its status leaves @c usearch_status_deferred_k. */
    usearch_outcome_t* outcome;

    /** The handle to be scanned. */
    usearch_shapes_index_t index;

    /** Placement only: the @b optional executor, busy or not, whose first thread's memory domain
     *  holds the cursor's state; @c NULL keeps it on no domain. */
    usearch_executor_t executor;

    /** The @b optional count of @c starts; zero walks every entry as stored. */
    size_t starts_count;

    /** The keys to walk from, in the order the walk begins with them. */
    usearch_key_t const* starts;
} usearch_shapes_cursor_init_t;

/**
 *  @brief Opens a snapshot cursor over the current contents; see @c usearch_shapes_cursor_t.
 *
 *  Without @c starts the cursor yields every entry as stored. With them it yields the start keys'
 *  own entries first, in the order given, then the entries those link to, breadth-first, each
 *  entry once, so a caller wanting only the starts' immediate links reads the links of the first
 *  pulled entries. A key the index lacks starts nothing, and a key several entries share starts
 *  from the first stored.
 *
 *  @par Statuses:
 *  - @c usearch_status_uninitialized_k A closed @c executor.
 *  - @c usearch_status_invalid_argument_k @c NULL @c starts for a nonzero @c starts_count.
 */
USEARCH_EXPORT void usearch_shapes_cursor_init(usearch_shapes_cursor_init_t* arguments);

/** The arguments of @c usearch_shapes_cursor_next. */
typedef struct usearch_shapes_cursor_next_t {

    /** The cursor to advance. */
    usearch_shapes_cursor_t cursor;

    /** Output for the outcome, final once its status leaves @c usearch_status_deferred_k. */
    usearch_outcome_t* outcome;

    /** The handle the cursor was opened on. */
    usearch_shapes_index_t index;

    /** Scheduled: the executor the pull runs on. */
    usearch_executor_t executor;

    /** Blocking, the default, or deferred. */
    usearch_completion_t completion;

    /** Output for the identities, inside @c arena. */
    usearch_keys_view_t* keys;

    /** The @b optional output for each entry's links, the keys of the entries it links to in the
     *  graph, entry @c i spanning @c offsets[i] up to @c offsets[i+1], inside @c arena; @c NULL
     *  skips them. */
    usearch_keys_tape_view_t* links;

    /** Output for the entries written; zero when the snapshot is exhausted. */
    size_t* written;

    /** Memory for @c keys and @c links, rewound by the call. */
    usearch_arena_t arena;

    /** The upper bound on entries this pull writes. */
    size_t wanted;
} usearch_shapes_cursor_next_t;

/**
 *  @brief Copies the next batch of entries out of the cursor into @c arena, each with the keys it
 *      links to, in the order @c usearch_shapes_cursor_init describes; the shapes themselves come
 *      from @c usearch_shapes_get.
 *
 *  Links name only entries the snapshot holds, as the graph stored them when the pull ran. The keys
 *  are copied rather than read in place from the index, so the batch stays valid until the next
 *  call given the same arena, however the cursor moves meanwhile.
 *
 *  @par Statuses:
 *  - @c usearch_status_io_k A read from an NVMe view's drives failed.
 *  - @c usearch_status_invalid_argument_k An @c index not the handle the cursor was opened on.
 *  - @c usearch_status_uninitialized_k A @c NULL @c cursor.
 *  - @c usearch_status_contended_k Another pull still runs on the cursor, or a call like
 *    @c usearch_shapes_clear moved the entries it walks.
 */
USEARCH_EXPORT void usearch_shapes_cursor_next(usearch_shapes_cursor_next_t* arguments);

/** Releases the cursor; @c NULL is safe.
 *  Waits out every executor call naming the handle; never call it from their callbacks. */
USEARCH_EXPORT void usearch_shapes_cursor_free(usearch_shapes_cursor_t cursor);

/** The arguments of @c usearch_shapes_sample. */
typedef struct usearch_shapes_sample_t {

    /* Call */
    /** The handle to be sampled. */
    usearch_shapes_index_t index;

    /** Scheduled: the executor the draws run on; its kind must match the handle's residency. */
    usearch_executor_t executor;

    /** Output for the outcome, final once its status leaves @c usearch_status_deferred_k. */
    usearch_outcome_t* outcome;

    /** Blocking, the default, or deferred. */
    usearch_completion_t completion;

    /* Inputs */

    /** The @b optional count of @c shown; zero shows nothing yet. */
    size_t shown_count;

    /** The keys already shown: never drawn again, and the paths reach toward them. */
    usearch_keys_view_t shown;

    /** Where the @c shown keys sit, @c shown_count rows of three @c usearch_dtype_f32_k values,
     *  the points later draws are placed against. */
    usearch_rows_view_t shown_coordinates;

    /** The @b optional count of @c focus; zero looks around the whole index. */
    size_t focus_count;

    /** The keys to look around, the roots the draws grow from. */
    usearch_keys_view_t focus;

    /* Outputs */

    /** Output for the keys drawn, inside @c arena. */
    usearch_keys_view_t* keys;

    /** Output for which of its key's entries each draw is, in the order @c usearch_shapes_get
     *  writes them, inside @c arena. */
    size_t const** entry_ordinals;

    /** Output for the one shown or earlier draw each draw hangs from and its distance, one column,
     *  a draw with none counting zero, inside @c arena. */
    usearch_matches_view_t* parents;

    /** Output for where each draw is placed, @c written rows of three @c usearch_dtype_f32_k
     *  values, inside @c arena. */
    usearch_rows_view_t* coordinates;

    /** Output for the draws written; fewer than @c wanted only once the region is exhausted. */
    size_t* written;

    /** Memory for every output, rewound by the call. */
    usearch_arena_t arena;

    /* Knobs */
    /** The upper bound on draws this call writes. */
    size_t wanted;

    /** The draw: equal seeds, shown keys and focus over an unchanged index draw equally, and a
     *  larger @c wanted draws a superset. */
    uint64_t seed;

    /** The @b optional breadth of the candidates of the walks behind the draws; zero derives. */
    size_t expansion_factor;

    /* Observers */
    /** The @b optional handler, called with draws written and @c wanted. */
    usearch_progress_t progress;

    /** The @b optional traversal telemetry; @c NULL skips reporting. */
    usearch_traversal_stats_t* stats;
} usearch_shapes_sample_t;

/**
 *  @brief Draws keys around @c focus, or across the whole index, each hanging from a shown or
 *      earlier draw and placed in three dimensions beside the shown ones - so a view grows one
 *      connected sample as it zooms, never scanning the index.
 *
 *  The draws follow the graph: along paths joining the focus to each other and toward the nearest
 *  shown key, then around each focus key as far as its nearest neighbor on those paths, ranked by
 *  @c seed so a closer view draws a superset of a farther one. A key holding several entries draws
 *  each as its own, named by its entry ordinal. Each draw is placed by its distances to its nearest
 *  shown keys, the shown keys keeping their coordinates; with nothing shown, the draws are scaled
 *  against one another.
 *
 *  @par Statuses:
 *  - @c usearch_status_invalid_argument_k @c NULL @c shown or @c focus for a nonzero count, or
 *    @c shown_coordinates not three @c usearch_dtype_f32_k columns.
 *  - @c usearch_status_unsupported_k The handle lives on a GPU.
 *  - @c usearch_status_io_k A read from an NVMe view's drives failed.
 */
USEARCH_EXPORT void usearch_shapes_sample(usearch_shapes_sample_t* arguments);

/** The arguments of @c usearch_shapes_save. */
typedef struct usearch_shapes_save_t {

    /** The handle to be written. */
    usearch_shapes_index_t index;

    /** Scheduled: the executor the write fans out over, one shard per thread or stream. */
    usearch_executor_t executor;

    /** Output for the outcome, final once its status leaves @c usearch_status_deferred_k. */
    usearch_outcome_t* outcome;

    /** Blocking, the default, or deferred. */
    usearch_completion_t completion;

    /** Destination path: the monolith of a lone shard, or the manifest beside the parts of many. */
    usearch_bytes_view_t path;

    /** The @b optional handler, called with shards written. */
    usearch_progress_t progress;
} usearch_shapes_save_t;

/**
 *  @brief Saves a mutable index under @c path. Demands a mutation-free window; concurrent readers
 *      keep searching throughout.
 *
 *  The shard count picks the layout: one shard writes one monolith at @c path, and several write
 *  the manifest at @c path beside one part per shard, each with its shard's own node IDs.
 *  A cancelled save leaves the parts it already wrote and no manifest referencing them, so the
 *  checkpoint reads as absent rather than half-valid. Those leftovers are the caller's to remove.
 *
 *  @par Statuses:
 *  - @c usearch_status_invalid_argument_k An empty @c path, or a part or manifest path that does
 *    not parse.
 *  - @c usearch_status_device_k The executor's kind does not match the residency.
 *  - @c usearch_status_unsupported_k The handle is an NVMe view.
 *  - @c usearch_status_contended_k Another call holds the executor or its pool, a dispensed batch
 *    has yet to publish, or a call, batch, load or plan holds the handle.
 *  - @c usearch_status_uninitialized_k The executor holds no pool workers.
 *  - @c usearch_status_config_mismatch_k The executor drives no stream on some VRAM shard's
 *    device.
 *  - @c usearch_status_overflow_k @c path names a device that ends before a part or the manifest.
 */
USEARCH_EXPORT void usearch_shapes_save(usearch_shapes_save_t* arguments);

/** The arguments of @c usearch_shapes_save_buffer. */
typedef struct usearch_shapes_save_buffer_t {

    /** The handle to be written. */
    usearch_shapes_index_t index;

    /** Scheduled: the executor to fan out over; its kind must match the residency. */
    usearch_executor_t executor;

    /** Output for the outcome, final once its status leaves @c usearch_status_deferred_k. */
    usearch_outcome_t* outcome;

    /** Blocking, the default, or deferred. */
    usearch_completion_t completion;

    /** Output for the checkpoint's bytes and length, inside @c arena. */
    usearch_bytes_view_t* monolith;

    /** Memory for @c monolith, rewound by the call. */
    usearch_arena_t arena;

    /** The @b optional handler, called with shards written. */
    usearch_progress_t progress;
} usearch_shapes_save_buffer_t;

/**
 *  @brief Saves a mutable index into @c arena: one monolith for a handle of one shard, or a
 *      manifest leading one part per shard. Demands a mutation-free window; concurrent readers
 *      keep searching throughout.
 *
 *  A lone shard's monolith is the same bytes @c usearch_shapes_save writes. Several shards write
 *  the manifest first, listing each part by its offset inside the buffer, then every part on the
 *  header's alignment, each with its shard's own node IDs, so a load opens one shard per part
 *  again. A cancelled call leaves @c monolith->data @c NULL.
 *
 *  @par Statuses:
 *  - @c usearch_status_device_k An arena or an executor on another residency or device.
 *  - @c usearch_status_contended_k The arena serves another call, another call holds the
 *    executor or its pool, a dispensed batch has yet to publish, or a call, batch, load or plan
 *    holds the handle.
 *  - @c usearch_status_unsupported_k The handle is an NVMe view, or lives on a GPU.
 *  - @c usearch_status_uninitialized_k No shard is live, or the executor holds no pool workers.
 *  - @c usearch_status_config_mismatch_k A stored value disagrees with the shape its column
 *    records.
 *  - @c usearch_status_out_of_memory_k The arena cannot grow to the checkpoint's length.
 */
USEARCH_EXPORT void usearch_shapes_save_buffer(usearch_shapes_save_buffer_t* arguments);

/** The geometry and metric a checkpoint froze - everything a reader learns without opening it. */
typedef struct usearch_shapes_metadata_t {

    /** The kind the checkpoint compares shapes with. */
    usearch_shapes_metric_t metric;

    /** The dtype its points are stored in. */
    usearch_dtype_t quantization;

    /** The frozen point count, or zero for any count. */
    size_t points;

    /** Connections per node the graph was built with. */
    size_t connectivity;
} usearch_shapes_metadata_t;

/** The arguments of @c usearch_shapes_metadata_read. */
typedef struct usearch_shapes_metadata_read_t {

    /** Scheduled: the executor the read runs on. */
    usearch_executor_t executor;

    /** Output for the outcome, final once its status leaves @c usearch_status_deferred_k. */
    usearch_outcome_t* outcome;

    /** Blocking, the default, or deferred. */
    usearch_completion_t completion;

    /** Checkpoint path - a monolith, or a manifest naming many. */
    usearch_bytes_view_t path;

    /** Output for every field the checkpoint froze. */
    usearch_shapes_metadata_t* metadata;
} usearch_shapes_metadata_read_t;

/**
 *  Reads a checkpoint's geometry & metric without loading it.
 *
 *  @par Statuses:
 *  - @c usearch_status_invalid_argument_k The checkpoint or a part path does not parse.
 *  - @c usearch_status_malformed_k The checkpoint or a part is empty, its manifest lists no part,
 *    or a header does not parse or spans more bytes than its part.
 */
USEARCH_EXPORT void usearch_shapes_metadata_read(usearch_shapes_metadata_read_t* arguments);

/** The arguments of @c usearch_shapes_metadata_read_buffer. */
typedef struct usearch_shapes_metadata_read_buffer_t {

    /** Scheduled: the executor the read runs on. */
    usearch_executor_t executor;

    /** Output for the outcome, final once its status leaves @c usearch_status_deferred_k. */
    usearch_outcome_t* outcome;

    /** Blocking, the default, or deferred. */
    usearch_completion_t completion;

    /** Source holding one serialized monolith, or the manifest of several parts leading them. */
    usearch_bytes_view_t buffer;

    /** Output for every field the checkpoint froze. */
    usearch_shapes_metadata_t* metadata;
} usearch_shapes_metadata_read_buffer_t;

/**
 *  @brief Reads the fields a checkpoint in a memory buffer froze without loading it, as
 *      @c usearch_shapes_metadata_read reads them from a path.
 *
 *  @par Statuses:
 *  - @c usearch_status_invalid_argument_k An empty @c buffer.
 *  - @c usearch_status_malformed_k The manifest lists no part, or a header does not parse or
 *    spans more bytes than its part.
 */
USEARCH_EXPORT void usearch_shapes_metadata_read_buffer(usearch_shapes_metadata_read_buffer_t* arguments);

/** A live index's state. Each counter is read once, so under concurrent insertions they may come
 *  from slightly different moments. */
typedef struct usearch_shapes_index_description_t {

    /** The frozen metric, quantization, points and connectivity, as a checkpoint reports them. */
    usearch_shapes_metadata_t metadata;

    /** Stored entries. */
    size_t size;

    /** Entries hosted without growing again. */
    size_t capacity;

    /** Points summed across every stored entry. */
    size_t total_points;

    /** Bytes the handle holds, point storage included; traversal scratch is the executor's. */
    size_t memory_usage;

    /** The CPU class whose kits the index dispatched to on RAM and NVMe;
     *  @c usearch_cpu_class_unknown_k on VRAM. */
    usearch_cpu_class_t cpu_class;

    /** The GPU class whose kernels the index dispatched to on VRAM; @c usearch_gpu_class_unknown_k
     *  on RAM and NVMe. */
    usearch_gpu_class_t gpu_class;

    /** Live shards, each a graph of its own; a fresh index has one per memory domain or device it
     *  was placed on. */
    size_t shards_count;

    /** How the last load from a path read the parts onto the devices. */
    usearch_load_path_t load_path;
} usearch_shapes_index_description_t;

/** The arguments of @c usearch_shapes_describe. */
typedef struct usearch_shapes_describe_t {

    /** The handle to be described. */
    usearch_shapes_index_t index;

    /** Scheduled: the executor the report runs on. */
    usearch_executor_t executor;

    /** Output for the outcome, final once its status leaves @c usearch_status_deferred_k. */
    usearch_outcome_t* outcome;

    /** Blocking, the default, or deferred. */
    usearch_completion_t completion;

    /** Output, filled whole. */
    usearch_shapes_index_description_t* description;
} usearch_shapes_describe_t;

/** Reports a live index's frozen metadata and current counters in one call. */
USEARCH_EXPORT void usearch_shapes_describe(usearch_shapes_describe_t* arguments);

#ifdef __cplusplus
}
#endif

#endif // UNUM_USEARCH_SHAPES_INDEX_H
