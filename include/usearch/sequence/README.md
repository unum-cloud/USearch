# Sequence Headers

Similarity search over variable-length byte sequences, proteins, DNA reads and text, through StringZilla's kernels.
Each metric names what the sequences are and how two of them compare, and every residency instantiates the [`basic/`](../basic/README.md) graph over it.

## Files

The RAM index and its kits lead, and each GPU vendor pairs a plain C++ face with its device kits.

- `alphabet.hpp`: the byte alphabet sequences are spelled over, and the default costs of the protein and DNA metrics.
- `ram_metric.hpp`: the batched CPU kits, the sketches, and the ladders that pick a kit per capability tier at compile time.
- `ram_index.hpp`: the in-memory index over `basic::ram_index`, every value a StringZilla string its node record owns.
- `vram_nvidia_index.hpp` and `vram_nvidia_metric.cuh`: the NVIDIA index and its kits, which need nothing past the `ampere` floor.
- `vram_amd_index.hpp` and `vram_amd_metric.hip`: the AMD index and its kits, on 64-lane CDNA3 and 32-lane CDNA5 wavefronts.
- `vram_apple_index.hpp` and `vram_apple_metric.metal`: the Apple index, its kits compiled from StringZilla's Metal sources at the first `reserve`.

## Metrics

Every metric stores its sequence folded, and a get returns the stored form rather than the bytes an insertion passed.

- __Protein alignment.__
  A global alignment with one linear gap cost, by default BLOSUM62 with a gap of 7 over the 20 amino acids, B, Z, X and the stop.
  Bytes fold into at most 32 classes of 5 bits each, and a score is quadratic in the two lengths.
- __DNA overlap.__
  The cost of aligning two reads where one slides over the other, at the shift most of their 12- and 19-symbol windows vote for, inside a band around that diagonal.
  The query also scores as its reverse complement, and the lower distance counts, so a read matches on either strand.
- __UTF-8 containment.__
  The share of the query's distinct windows the candidate lacks, over case-folded UTF-8, so a text holding most of a query's windows ranks first in any case.

An index may name its own costs, a 256 by 256 table of `int8` similarities between bytes plus a gap cost, which the library folds into classes of bytes sharing their rows and columns.
Containment refuses costs, and both containment and overlap report distances from zero to one.

## Sketches

Protein alignment and containment keep a fixed-size sketch in front of every sequence, 512 bytes unless the index names another multiple of four.
An alignment sketch is smooth, a spectrum of the sequence's windows compared by squared Euclidean distance, while a containment sketch keeps the least hash of the text's windows in each of its slots, compared by the slots that differ.
Builds link the graph by the sketches, and every search walks twice: first by the sketches, then by the exact score from the nearest nodes that walk found, as many as a neighbor list holds.
DNA overlap keeps no sketch, so its index builds by the exact score.
A checkpoint holds the sequences alone, so a load derives every sketch again, on the device for a GPU index.

## Limits

Sequence search pays off where edit operations and local matches hold more meaning than a dense embedding's geometry, and its limits follow from exact scores.

- __Quadratic alignments.__
  A protein alignment scores in time quadratic in the two lengths, which the sketches keep off the build's hot path.
- __NVMe is read-only.__
  A view answers every read verb and refuses every mutation, refinement and reshard included.
- __Off by default.__
  The default packages compile no sequence metric, and `USEARCH_SEQUENCE_METRICS` in the [build controls](../../../cmake/README.md#library-contents) names the ones a build keeps.
