/**
 *  @file src/sequence/vram_variants_apple_metal7.cpp
 *  @author Ash Vardanian
 *  @date November 16, 2026
 *  @brief The Apple unit of the sequence kits: alignment with costs, banded overlap and
 *      containment need nothing past the Apple7 floor, so one unit serves every Apple class,
 *      compiling each kit's library from its embedded MSL at its first @c reserve call.
 *
 *  Its tables instantiate the faces of the kept metrics the sequence variants over Apple GPUs name.
 */
#include "sequence_specializations.cuh"

template struct basic_class_tables<sequence_traits_t, vendored_residency_t::vram_apple_k, gpu_class_t::apple_metal7_k>;
