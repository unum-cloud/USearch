# Shapes Headers

Similarity search over 3D point clouds of any size: molecules, conformers, binding pockets, protein backbones, scans.
Two entries never need the same point count, and no kind needs a correspondence between points, so a 20-atom ligand scores against a 60-atom one without padding, truncation or an atom mapping.
Every kind is invariant to rotation and translation and symmetric bit for bit within a backend, which is what lets one distance weigh a graph edge, and the unordered kinds are invariant to reflection and point order as well.

## Files

Each residency pairs an index face with its kits, all over the `basic/` graph with each node owning one packed cloud.

- `ram_metric.hpp`: the CPU kits, NumKong shape kernels per capability tier from serial through NEON, Haswell, Skylake, RVV, Power VSX and WASM.
- `ram_index.hpp`: the in-memory index over `basic::ram_index`.
- `vram_nvidia_index.hpp` and `vram_nvidia_metric.cuh`: the NVIDIA index for all seven kinds, a block walking each query and a warp scoring each candidate.
- `vram_amd_index.hpp` and `vram_amd_metric.hip`: the AMD index for all seven kinds, over the kits `shapes_ladder` picks for each CDNA class.
- `vram_superposition.cuh`: protein and RNA superposition on one CUDA warp or HIP wavefront, shared by both vendors.
- `vram_apple_index.hpp` and `vram_apple_metric.metal`: the Apple index for all seven kinds over `f16` packs, its kits compiled at the first `reserve`.

On NVMe, `usearch_shapes_view_nvme` serves a saved checkpoint in place through `basic/nvme_indexes.hpp`, answering every read verb a RAM handle does.
Checkpoints are SafeGraphs monoliths keeping each cloud in its inserted pose, so distances after a reload agree with those before it to the storage precision.

## Scoring Kinds

Each shape is centered and turned onto its principal axes once, when stored; every unordered kind then starts from the eight sign flips of those axes.

- `chamfer`: the mean distance from each point to its nearest partner, both directions; the cheapest, and lenient to a stray point.
- `hausdorff`: the worst such distance; the same cost, and one stray point decides.
- `wasserstein-procrustes`: Kabsch without a known correspondence, alternating an exact transport plan with the best rotation or reflection; the default for conformers and pockets.
- `gromov-wasserstein`: compares each side's internal distances and never the coordinates; the best ranker and the costliest, sized for molecules rather than thousands of points.
- `warping-procrustes`: for ordered chains, like CAD curves and rigs in any pose, alternating a monotone dynamic-time-warping path with the best proper rotation from the four proper flips; the fit preserves handedness and anchors both ends.
- `protein-superposition` and `rna-superposition`: one minus a TM-score of ordered Cα backbones or RNA C3′ traces over the mean of both lengths, telling mirror images and reversed chains apart.

Store points as `f16` to halve memory, or `f32` for clouds spanning hundreds of ångströms, where `f16` steps grow past a tenth of one.
Set `points` only when every entry has one count, like a fixed-length backbone or a landmark set.

## Construction & Search

Every batch is a tape: all clouds' `x, y, z` triples end to end, and `count + 1` offsets counting points around them.
Keys need not be unique, so the conformers of one molecule share its key under a `values_per_key` bound, and refinement spends its breadth where one comparison scores a whole shape.
The [C guide](../../../c/README.md#shape-indexes) builds, refines and searches such an index through the C ABI.

## Moving From Other Tools

Overlay screeners like ROCS and FastROCS score Gaussian volume overlap after a rigid alignment and report a shape Tanimoto, often combined with a color Tanimoto over pharmacophore features.
Moving such a workflow over changes four things:

- __Conformers.__
  Keep the multi-conformer generator you have, whether OMEGA, RDKit ETKDG or CREST, and insert every conformer under its molecule's key; `usearch_shapes_count` reports how many a key holds.
  Pick heavy atoms only or all atoms once, and use the same choice for queries and database.
- __Scores.__
  Results are distances, lower is better and zero is identical, not similarities in $[0, 1]$.
  Re-derive score cutoffs on a validation set instead of translating Tanimoto thresholds.
- __Chemistry.__
  Points hold no atom types or radii, so there is no color term; geometry alone ranks.
  Keep the color or pharmacophore score as a re-ranking step over the top hits.
- __Poses and mirror images.__
  Search returns keys and distances, not superposed poses; re-align the few hits you inspect with your existing overlay tool.
  Reflection invariance means enantiomers score as equals under the four unordered kinds, unlike rotation-only overlays, so filter stereochemistry after the search when it matters; the ordered kinds fit proper rotations and tell them apart.

Descriptor methods like USR and USRCAT reduce a conformer to 12 or 60 moment statistics before comparing.
Those fixed-length vectors belong to the dense modality, while this one keeps every point and compares the clouds themselves.

RMSD after Kabsch alignment, as in RDKit's `GetBestRMS` or PyMOL's `align`, needs an atom mapping and equal counts.
`wasserstein-procrustes` needs neither, never exceeds the Kabsch RMSD of a known atom order on equal counts, and equals it where that order is an optimal matching, so it can stand in as an index-friendly RMSD.

## Limits

The shapes tier trades a few common conveniences for distances a graph can trust.

- __Apple stores `f16` alone.__
  NumKong ships no `f32` Metal body meeting the `f32` numerics contract, so an `f32` index refuses its first `reserve` with `unsupported_k`.
- __NVMe is read-only.__
  A view answers every read verb and refuses every mutation, refinement and reshard included.
- __Distances, not poses.__
  Search returns keys and distances, never the superposed pose or the matched atoms.
