/**
 *  @file src/dense/nvme_variants_loongson_3a6000.cpp
 *  @author Ash Vardanian
 *  @date December 20, 2026
 *  @brief The loongson_3a6000 NVMe unit with LASX tiles for exact scans.
 */

#include "dense_specializations.cuh"

template struct dense_class_tables<vendored_residency_t::nvme_k, cpu_class_t::loongson_3a6000_k>;
