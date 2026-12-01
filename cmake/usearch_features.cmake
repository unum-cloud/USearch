# The members a build may compile, one table per selection: each member's CLI name, the C enum value its mask bit sits
# at, if it has one yet, and its family, and each family's GPU kernel units. `usearch_members_option` turns a
# selection's cache list into the kept members, their mask and their families' units, which `usearch_features.h.in` and
# `src/CMakeLists.txt` read.

# Declares @p name_ a member of @p selection_, at bit `VALUE` of its mask, compiled by the units of its `FAMILY`. A
# member declared before its walks omits `VALUE`: a list may name it, and it sets no bit.
function (usearch_member selection_ name_)
    cmake_parse_arguments(PARSE_ARGV 2 arg "" "VALUE;FAMILY" "")
    set(usearch_${selection_}_members_
        ${usearch_${selection_}_members_} ${name_}
        PARENT_SCOPE
    )
    set(usearch_${selection_}_${name_}_value_
        ${arg_VALUE}
        PARENT_SCOPE
    )
    set(usearch_${selection_}_${name_}_family_
        ${arg_FAMILY}
        PARENT_SCOPE
    )
endfunction ()

# Declares @p family_ of @p selection_ and its GPU kernel units: one `BUNDLE` every stored scalar shares, or one per
# scalar under `F16` and `F32`. A CPU-only family names none.
function (usearch_family selection_ family_)
    cmake_parse_arguments(PARSE_ARGV 2 arg "" "" "BUNDLE;F16;F32")
    set(usearch_${selection_}_families_
        ${usearch_${selection_}_families_} ${family_}
        PARENT_SCOPE
    )
    set(usearch_${selection_}_${family_}_bundles_
        ${arg_BUNDLE} ${arg_F16} ${arg_F32}
        PARENT_SCOPE
    )
    set(usearch_${selection_}_${family_}_f16_bundles_
        ${arg_F16}
        PARENT_SCOPE
    )
    set(usearch_${selection_}_${family_}_f32_bundles_
        ${arg_F32}
        PARENT_SCOPE
    )
endfunction ()

# Declares the cache list `USEARCH_<SELECTION>` of the members of @p selection_ to compile, seeded from the environment
# at the first configure, else @p default_; an empty list is a real choice. A count, a comma, or an unknown or repeated
# name stops configure. Leaves the kept members in table order in `usearch_<SELECTION>_kept_`, their mask in
# `usearch_<SELECTION>_mask_`, and their families' units in table order in `usearch_<SELECTION>_bundles_`, with the f16
# and f32 ones alone in `usearch_<SELECTION>_f16_bundles_` and `usearch_<SELECTION>_f32_bundles_`.
function (usearch_members_option selection_ default_ description_)
    if (DEFINED ENV{USEARCH_${selection_}})
        set(default_ "$ENV{USEARCH_${selection_}}")
    endif ()
    set(USEARCH_${selection_}
        "${default_}"
        CACHE STRING "${description_}"
    )
    set(members_ ${usearch_${selection_}_members_})
    if (USEARCH_${selection_} MATCHES "^[0-9]+$")
        message(
            FATAL_ERROR
                "USEARCH_${selection_} lists members, not a count, found \"${USEARCH_${selection_}}\"; choose from: ${members_}"
        )
    endif ()
    if (USEARCH_${selection_} MATCHES ",")
        message(
            FATAL_ERROR
                "USEARCH_${selection_} separates members with semicolons, not commas, found \"${USEARCH_${selection_}}\""
        )
    endif ()
    set(seen_)
    foreach (name_ IN LISTS USEARCH_${selection_})
        if (NOT name_ IN_LIST members_)
            message(FATAL_ERROR "USEARCH_${selection_} names no member \"${name_}\"; choose from: ${members_}")
        endif ()
        if (name_ IN_LIST seen_)
            message(FATAL_ERROR "USEARCH_${selection_} names \"${name_}\" twice")
        endif ()
        list(APPEND seen_ ${name_})
    endforeach ()
    set(kept_)
    set(kept_families_)
    set(mask_ 0)
    foreach (name_ IN LISTS members_)
        if (name_ IN_LIST USEARCH_${selection_})
            list(APPEND kept_ ${name_})
            list(APPEND kept_families_ ${usearch_${selection_}_${name_}_family_})
            if (DEFINED usearch_${selection_}_${name_}_value_)
                math(EXPR mask_ "${mask_} | (1 << ${usearch_${selection_}_${name_}_value_})" OUTPUT_FORMAT HEXADECIMAL)
            endif ()
        endif ()
    endforeach ()
    set(bundles_)
    set(f16_bundles_)
    set(f32_bundles_)
    foreach (family_ IN LISTS usearch_${selection_}_families_)
        if (family_ IN_LIST kept_families_)
            list(APPEND bundles_ ${usearch_${selection_}_${family_}_bundles_})
            list(APPEND f16_bundles_ ${usearch_${selection_}_${family_}_f16_bundles_})
            list(APPEND f32_bundles_ ${usearch_${selection_}_${family_}_f32_bundles_})
        endif ()
    endforeach ()
    set(usearch_${selection_}_kept_
        ${kept_}
        PARENT_SCOPE
    )
    set(usearch_${selection_}_mask_
        ${mask_}
        PARENT_SCOPE
    )
    set(usearch_${selection_}_bundles_
        ${bundles_}
        PARENT_SCOPE
    )
    set(usearch_${selection_}_f16_bundles_
        ${f16_bundles_}
        PARENT_SCOPE
    )
    set(usearch_${selection_}_f32_bundles_
        ${f32_bundles_}
        PARENT_SCOPE
    )
endfunction ()

# Dense storage dtypes, at their `usearch_scalar_t` values, each compiled by its own kernel unit.
usearch_member(DENSE_DTYPES bf16 VALUE 3 FAMILY bf16)
usearch_member(DENSE_DTYPES u1x8 VALUE 22 FAMILY u1)
usearch_member(DENSE_DTYPES i8 VALUE 10 FAMILY i8)
usearch_member(DENSE_DTYPES e4m3 VALUE 6 FAMILY e4m3)
usearch_member(DENSE_DTYPES f16 VALUE 4 FAMILY f16)
usearch_member(DENSE_DTYPES u8 VALUE 20 FAMILY u8)
usearch_member(DENSE_DTYPES e5m2 VALUE 5 FAMILY e5m2)
usearch_member(DENSE_DTYPES i4x2 VALUE 11 FAMILY i4)
usearch_member(DENSE_DTYPES u4x2 VALUE 21 FAMILY u4)
usearch_member(DENSE_DTYPES e3m2 VALUE 7 FAMILY e3m2)
usearch_member(DENSE_DTYPES e2m3 VALUE 8 FAMILY e2m3)
usearch_family(DENSE_DTYPES bf16 BUNDLE bf16)
usearch_family(DENSE_DTYPES u1 BUNDLE u1)
usearch_family(DENSE_DTYPES i8 BUNDLE i8)
usearch_family(DENSE_DTYPES e4m3 BUNDLE e4m3)
usearch_family(DENSE_DTYPES f16 BUNDLE f16)
usearch_family(DENSE_DTYPES u8 BUNDLE u8)
usearch_family(DENSE_DTYPES e5m2 BUNDLE e5m2)
usearch_family(DENSE_DTYPES i4 BUNDLE i4)
usearch_family(DENSE_DTYPES u4 BUNDLE u4)
usearch_family(DENSE_DTYPES e3m2 BUNDLE e3m2)
usearch_family(DENSE_DTYPES e2m3 BUNDLE e2m3)

# Shapes metrics, at their `usearch_shapes_metric_t` values, by walk family; only `nearest` has device units yet, and
# the last three have C values but no walks yet, so they set no bit.
usearch_member(SHAPES_METRICS chamfer VALUE 1 FAMILY nearest)
usearch_member(SHAPES_METRICS hausdorff VALUE 2 FAMILY nearest)
usearch_member(SHAPES_METRICS gromov-wasserstein VALUE 3 FAMILY gromov_wasserstein)
usearch_member(SHAPES_METRICS wasserstein-procrustes VALUE 4 FAMILY wasserstein_procrustes)
usearch_member(SHAPES_METRICS warping-procrustes FAMILY warping_procrustes)
usearch_member(SHAPES_METRICS protein-superposition FAMILY superposition)
usearch_member(SHAPES_METRICS rna-superposition FAMILY superposition)
usearch_family(SHAPES_METRICS nearest F16 f16 F32 f32)
usearch_family(SHAPES_METRICS gromov_wasserstein)
usearch_family(SHAPES_METRICS wasserstein_procrustes)
usearch_family(SHAPES_METRICS warping_procrustes)
usearch_family(SHAPES_METRICS superposition)

# Shapes storage widths, at their `usearch_scalar_t` values; a kept width keeps its own units of every kept walk family.
usearch_member(SHAPES_DTYPES f16 VALUE 4 FAMILY f16)
usearch_member(SHAPES_DTYPES f32 VALUE 2 FAMILY f32)
usearch_family(SHAPES_DTYPES f16)
usearch_family(SHAPES_DTYPES f32)

# Sequence metrics, at their `usearch_sequence_metric_t` values, each compiled by its own kernel unit.
usearch_member(SEQUENCE_METRICS protein-alignment VALUE 1 FAMILY protein_alignment)
usearch_member(SEQUENCE_METRICS dna-overlap VALUE 2 FAMILY dna_overlap)
usearch_member(SEQUENCE_METRICS utf8-containment VALUE 3 FAMILY utf8_containment)
usearch_family(SEQUENCE_METRICS protein_alignment BUNDLE protein_alignment)
usearch_family(SEQUENCE_METRICS dna_overlap BUNDLE dna_overlap)
usearch_family(SEQUENCE_METRICS utf8_containment BUNDLE utf8_containment)

# Geospatial relations, at their `usearch_geospatial_relation_t` values, all served by one kit, so any kept relation
# compiles the whole modality.
usearch_member(GEOSPATIAL_RELATIONS near VALUE 1 FAMILY geospatial)
usearch_member(GEOSPATIAL_RELATIONS visible VALUE 2 FAMILY geospatial)
usearch_member(GEOSPATIAL_RELATIONS sees VALUE 3 FAMILY geospatial)
usearch_member(GEOSPATIAL_RELATIONS seen VALUE 4 FAMILY geospatial)
usearch_family(GEOSPATIAL_RELATIONS geospatial)
