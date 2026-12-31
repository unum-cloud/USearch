/**
 *  @file include/usearch/dense/vram_apple_metric.metal
 *  @author Ash Vardanian
 *  @date October 11, 2026
 *  @brief Metal metric kits for the dense Apple index - the MSL twin of @c vram_nvidia_metric.cuh.
 *
 *  A kit binds one storage dtype to one Apple family, named like the CPU and CUDA kits -
 *  @b dtype_metal_quads_kit_t, where @c metal is NumKong's capability of the Apple7 floor. It
 *  accumulates the dot of two 16-byte fragments and a fragment's {sum, sum of squares} norms, and
 *  finalizes a distance "through the dot" exactly as the CUDA kits do, so a graph saved on one GPU
 *  reads back on another with the same norms. Each kit states the capability it runs under,
 *  @c capability_k, and @c quads_ladder picks one per dtype through @c highest_kit, leaving room
 *  for Apple9 and Apple10 rungs above the floor. No Apple GPU this runtime reaches has fp8 or fp6
 *  arithmetic, so the minifloats widen to @c half per byte, as NumKong's @c apple10.metal does.
 *
 *  The host compiles one library per dtype and Apple class from @c vram_apple_shared.hpp, a prelude
 *  spelling NumKong's dtypes and capabilities with the @c metal_dtype_k and @c metal_capability_k
 *  of that library, this file, then @c vram_apple_index.metal.
 */
#include <metal_stdlib>
using namespace metal;

namespace unum::usearch::dense {

/**
 *  @brief Picks the first of @p kits_ this library compiled and @p caps_ runs, else @p floor_ - a
 *      ladder's one closing @c ::type, the host's @c highest_kit with a typed capability set.
 *
 *  Every kit states @c capability_k, the capability it runs under; the library compiles every kit
 *  from source on the device, so none is a stub.
 */
template <nk_capability_t caps_, typename floor_, typename... kits_>
struct highest_kit {
    using type = floor_;
};

template <nk_capability_t caps_, typename floor_, typename head_, typename... tail_>
struct highest_kit<caps_, floor_, head_, tail_...> {
    using type =
        conditional_t<(caps_ & head_::capability_k) != 0, head_, typename highest_kit<caps_, floor_, tail_...>::type>;
};

/** Names @c void for any well-formed @p type_, to detect a kit's members. */
template <typename type_>
struct metal_void {
    using type = void;
};

/** What a lane dots of a row and against a walk's query: the 16-byte fragment for every kit, or,
 *  for a kit that declares @c step_vec_t, its own step, loaded beside a fragment from more of its
 *  row, and its own query step, widened once per walk. */
template <typename kit_, typename = void>
struct metal_steps {
    using step_vec_t = uint4;
    using query_step_vec_t = uint4;
    template <typename row_type_>
    static uint4 load_step(row_type_ row, uint, uint index) {
        return row[index];
    }
    static uint4 widen_query_step(uint4 operand) { return operand; }
};

template <typename kit_>
struct metal_steps<kit_, typename metal_void<typename kit_::step_vec_t>::type> {
    using step_vec_t = typename kit_::step_vec_t;
    using query_step_vec_t = typename kit_::query_step_vec_t;
    template <typename row_type_>
    static step_vec_t load_step(row_type_ row, uint scales_offset, uint index) {
        return kit_::load_step(row, scales_offset, index);
    }
    static query_step_vec_t widen_query_step(step_vec_t operand) { return kit_::widen_query_step(operand); }
};

/** The four bytes of @p word as the codes a minifloat widening takes. */
inline ushort4 metal_bytes(uint word) {
    return ushort4(word & 0xFFu, (word >> 8) & 0xFFu, (word >> 16) & 0xFFu, word >> 24);
}

/** A stored vector's sum and sum of squares, laid out as the host's @c vector_norms. */
template <typename scalar_type_>
struct metal_vector_norms {
    typename scalar_type_::dot_output_t sum;
    typename scalar_type_::squared_norm_t sumsq;
};

/** One less @p dot, rounded once, branch-free, as the host's @c inner_product_distance. */
template <typename dot_type_>
inline float metal_inner_product_distance(dot_type_ dot) {
    uint const above = dot > dot_type_(1), mask = above - 1u;
    uint const magnitude = ((uint(dot) - 1u) ^ mask) - mask;
    return as_type<float>(as_type<uint>(float(magnitude)) | above << 31);
}

inline float metal_inner_product_distance(float dot) { return 1.0f - dot; }

/** A numeric kit's distance "through the dot", the CUDA kits' formulas line for line. */
template <typename dot_type_, typename norms_type_>
inline float metal_distance(uint metric, dot_type_ dot, norms_type_ query, norms_type_ target) {
    if (metric == metal_dot_k) return metal_inner_product_distance(dot);
    float const dot_value = float(dot);
    if (metric == metal_angular_k) {
        float const query_sumsq = float(query.sumsq), target_sumsq = float(target.sumsq);
        float const ranked = 1.0f - dot_value * (rsqrt(query_sumsq) * rsqrt(target_sumsq));
        bool const positive = (query_sumsq > 0.0f) & (target_sumsq > 0.0f);
        // Any NaN input makes `ranked` NaN, so both outcomes are computed and one is selected.
        bool const unordered = (dot_value != dot_value) | (query_sumsq != query_sumsq) |
                               (target_sumsq != target_sumsq) | (positive & (ranked != ranked));
        float const angular = positive ? max(ranked, 0.0f) : (dot_value == 0.0f ? 0.0f : 1.0f);
        return unordered ? ranked : angular;
    }
    return float(query.sumsq) + float(target.sumsq) - 2.0f * dot_value;
}

/** The output-boundary finalize: identity unless a metric owes a monotone transform. */
inline float metal_convert_to_distance(uint metric, float ranked) {
    return metric == metal_euclidean_k && ranked == ranked ? metal::sqrt(max(ranked, 0.0f)) : ranked;
}

#pragma region Half Precision Floats

/** The two brain floats of @p word, the lower first, each the high half of a @c float. */
inline float2 metal_bf16x2_to_f32x2(uint word) {
    return float2(as_type<float>(word << 16), as_type<float>(word & 0xFFFF0000u));
}

/** The two IEEE halves of @p word, the lower first. */
inline float2 metal_f16x2_to_f32x2(uint word) { return float2(as_type<half2>(word)); }

/** Brain floats, two per word, widened to @c float by their bits. */
struct bf16_metal_quads_kit_t {
    static constexpr constant nk_capability_t capability_k = nk_cap_metal_k;
    using fragment_t = uint4;
    using dot_t = float;
    using norms_t = metal_vector_norms<nk::bf16_t>;
    using norms_accumulator_t = float2;

    static float accumulate_dot(uint4 a, uint4 b, float sum) {
        for (uint word = 0; word != 4; ++word)
            sum += metal::dot(metal_bf16x2_to_f32x2(a[word]), metal_bf16x2_to_f32x2(b[word]));
        return sum;
    }
    static float2 accumulate_norms(uint4 a, float2 moments) {
        for (uint word = 0; word != 4; ++word) {
            float2 const values = metal_bf16x2_to_f32x2(a[word]);
            moments += float2(values.x + values.y, metal::dot(values, values));
        }
        return moments;
    }
    static norms_t partials_to_norms(float2 moments) { return {moments.x, moments.y}; }
    static float distance(uint metric, float dot, norms_t query, norms_t target) {
        return metal_distance(metric, dot, query, target);
    }
    static float convert_to_distance(uint metric, float ranked) { return metal_convert_to_distance(metric, ranked); }
};

/** Brain floats on Apple9 and later, whose scanning steps multiply on @c bfloat simdgroup
 *  matrices; every other step is the floor kit's. */
struct bf16_apple9_quads_kit_t {
    static constexpr constant nk_capability_t capability_k = nk_cap_apple9_k;
    using fragment_t = uint4;
    using dot_t = float;
    using norms_t = metal_vector_norms<nk::bf16_t>;
    using norms_accumulator_t = float2;
    using matrix_scalar_t = bfloat;

    static float accumulate_dot(uint4 a, uint4 b, float sum) {
        return bf16_metal_quads_kit_t::accumulate_dot(a, b, sum);
    }
    static float2 accumulate_norms(uint4 a, float2 moments) {
        return bf16_metal_quads_kit_t::accumulate_norms(a, moments);
    }
    static norms_t partials_to_norms(float2 moments) { return {moments.x, moments.y}; }
    static float distance(uint metric, float dot, norms_t query, norms_t target) {
        return metal_distance(metric, dot, query, target);
    }
    static float convert_to_distance(uint metric, float ranked) { return metal_convert_to_distance(metric, ranked); }
};

/** IEEE halves, two per word, whose scanning steps multiply on @c half simdgroup matrices. */
struct f16_metal_quads_kit_t {
    static constexpr constant nk_capability_t capability_k = nk_cap_metal_k;
    using fragment_t = uint4;
    using dot_t = float;
    using norms_t = metal_vector_norms<nk::f16_t>;
    using norms_accumulator_t = float2;
    using matrix_scalar_t = half;

    static float accumulate_dot(uint4 a, uint4 b, float sum) {
        for (uint word = 0; word != 4; ++word)
            sum += metal::dot(metal_f16x2_to_f32x2(a[word]), metal_f16x2_to_f32x2(b[word]));
        return sum;
    }
    static float2 accumulate_norms(uint4 a, float2 moments) {
        for (uint word = 0; word != 4; ++word) {
            float2 const values = metal_f16x2_to_f32x2(a[word]);
            moments += float2(values.x + values.y, metal::dot(values, values));
        }
        return moments;
    }
    static norms_t partials_to_norms(float2 moments) { return {moments.x, moments.y}; }
    static float distance(uint metric, float dot, norms_t query, norms_t target) {
        return metal_distance(metric, dot, query, target);
    }
    static float convert_to_distance(uint metric, float ranked) { return metal_convert_to_distance(metric, ranked); }
};

#pragma endregion Half Precision Floats

#pragma region Byte Sized Integers

/** Signed bytes: integer products accumulate exactly. */
struct i8_metal_quads_kit_t {
    static constexpr constant nk_capability_t capability_k = nk_cap_metal_k;
    using fragment_t = uint4;
    using dot_t = int;
    using norms_t = metal_vector_norms<nk::i8_t>;
    using norms_accumulator_t = uint2;

    static int accumulate_dot(uint4 a, uint4 b, int sum) {
        for (uint word = 0; word != 4; ++word) {
            int4 const left = int4(as_type<char4>(a[word])), right = int4(as_type<char4>(b[word]));
            sum += left.x * right.x + left.y * right.y + left.z * right.z + left.w * right.w;
        }
        return sum;
    }
    static uint2 accumulate_norms(uint4 a, uint2 moments) {
        for (uint word = 0; word != 4; ++word) {
            int4 const values = int4(as_type<char4>(a[word]));
            moments += uint2(
                uint(values.x + values.y + values.z + values.w),
                uint(values.x * values.x + values.y * values.y + values.z * values.z + values.w * values.w));
        }
        return moments;
    }
    static norms_t partials_to_norms(uint2 moments) { return {int(moments.x), moments.y}; }
    static float distance(uint metric, int dot, norms_t query, norms_t target) {
        return metal_distance(metric, dot, query, target);
    }
    static float convert_to_distance(uint metric, float ranked) { return metal_convert_to_distance(metric, ranked); }
};

/** Unsigned bytes, accumulating in unsigned words with defined wrapping, as the CUDA kit does. */
struct u8_metal_quads_kit_t {
    static constexpr constant nk_capability_t capability_k = nk_cap_metal_k;
    using fragment_t = uint4;
    using dot_t = uint;
    using norms_t = metal_vector_norms<nk::u8_t>;
    using norms_accumulator_t = uint2;

    static uint accumulate_dot(uint4 a, uint4 b, uint sum) {
        for (uint word = 0; word != 4; ++word) {
            uint4 const left = uint4(as_type<uchar4>(a[word])), right = uint4(as_type<uchar4>(b[word]));
            sum += left.x * right.x + left.y * right.y + left.z * right.z + left.w * right.w;
        }
        return sum;
    }
    static uint2 accumulate_norms(uint4 a, uint2 moments) {
        for (uint word = 0; word != 4; ++word) {
            uint4 const values = uint4(as_type<uchar4>(a[word]));
            moments += uint2(values.x + values.y + values.z + values.w,
                             values.x * values.x + values.y * values.y + values.z * values.z + values.w * values.w);
        }
        return moments;
    }
    static norms_t partials_to_norms(uint2 moments) { return {moments.x, moments.y}; }
    static float distance(uint metric, uint dot, norms_t query, norms_t target) {
        return metal_distance(metric, dot, query, target);
    }
    static float convert_to_distance(uint metric, float ranked) { return metal_convert_to_distance(metric, ranked); }
};

#pragma endregion Byte Sized Integers

#pragma region Minifloats

/** E5M2 is the top byte of an IEEE half. */
inline float4 metal_e5m2x4_to_f32x4(uint word) { return float4(as_type<half4>(metal_bytes(word) << ushort(8))); }

/** E4M3FN: bias 7, the all-ones codes NaN. */
inline float4 metal_e4m3x4_to_f32x4(uint word) {
    ushort4 const codes = metal_bytes(word);
    ushort4 const bits = ((codes & ushort(0x7F)) << ushort(7)) | ((codes & ushort(0x80)) << ushort(8));
    return float4(select(as_type<half4>(bits) * half(256), half4(numeric_limits<half>::quiet_NaN()),
                         (codes & ushort(0x7F)) == ushort(0x7F)));
}

/** E3M2, OCP FP6 in the low six bits of a byte: bias 3. */
inline float4 metal_e3m2x4_to_f32x4(uint word) {
    ushort4 const codes = metal_bytes(word);
    ushort4 const bits = ((codes & ushort(0x1F)) << ushort(8)) | ((codes & ushort(0x20)) << ushort(10));
    return float4(as_type<half4>(bits) * half(4096));
}

/** E2M3, OCP FP6 in the low six bits of a byte: bias 1. */
inline float4 metal_e2m3x4_to_f32x4(uint word) {
    ushort4 const codes = metal_bytes(word);
    ushort4 const bits = ((codes & ushort(0x1F)) << ushort(7)) | ((codes & ushort(0x20)) << ushort(10));
    return float4(as_type<half4>(bits) * half(16384));
}

/** E5M2 bytes, four per word, widened through @c half. */
struct e5m2_metal_quads_kit_t {
    static constexpr constant nk_capability_t capability_k = nk_cap_metal_k;
    using fragment_t = uint4;
    using dot_t = float;
    using norms_t = metal_vector_norms<nk::e5m2_t>;
    using norms_accumulator_t = float2;

    static float accumulate_dot(uint4 a, uint4 b, float sum) {
        for (uint word = 0; word != 4; ++word)
            sum += metal::dot(metal_e5m2x4_to_f32x4(a[word]), metal_e5m2x4_to_f32x4(b[word]));
        return sum;
    }
    static float2 accumulate_norms(uint4 a, float2 moments) {
        for (uint word = 0; word != 4; ++word) {
            float4 const values = metal_e5m2x4_to_f32x4(a[word]);
            moments += float2(values.x + values.y + values.z + values.w, metal::dot(values, values));
        }
        return moments;
    }
    static norms_t partials_to_norms(float2 moments) { return {moments.x, moments.y}; }
    static float distance(uint metric, float dot, norms_t query, norms_t target) {
        return metal_distance(metric, dot, query, target);
    }
    static float convert_to_distance(uint metric, float ranked) { return metal_convert_to_distance(metric, ranked); }
};

/** E4M3FN bytes, four per word, widened through @c half. */
struct e4m3_metal_quads_kit_t {
    static constexpr constant nk_capability_t capability_k = nk_cap_metal_k;
    using fragment_t = uint4;
    using dot_t = float;
    using norms_t = metal_vector_norms<nk::e4m3_t>;
    using norms_accumulator_t = float2;

    static float accumulate_dot(uint4 a, uint4 b, float sum) {
        for (uint word = 0; word != 4; ++word)
            sum += metal::dot(metal_e4m3x4_to_f32x4(a[word]), metal_e4m3x4_to_f32x4(b[word]));
        return sum;
    }
    static float2 accumulate_norms(uint4 a, float2 moments) {
        for (uint word = 0; word != 4; ++word) {
            float4 const values = metal_e4m3x4_to_f32x4(a[word]);
            moments += float2(values.x + values.y + values.z + values.w, metal::dot(values, values));
        }
        return moments;
    }
    static norms_t partials_to_norms(float2 moments) { return {moments.x, moments.y}; }
    static float distance(uint metric, float dot, norms_t query, norms_t target) {
        return metal_distance(metric, dot, query, target);
    }
    static float convert_to_distance(uint metric, float ranked) { return metal_convert_to_distance(metric, ranked); }
};

/** E3M2 bytes, four per word, widened through @c half. */
struct e3m2_metal_quads_kit_t {
    static constexpr constant nk_capability_t capability_k = nk_cap_metal_k;
    using fragment_t = uint4;
    using dot_t = float;
    using norms_t = metal_vector_norms<nk::e3m2_t>;
    using norms_accumulator_t = float2;

    static float accumulate_dot(uint4 a, uint4 b, float sum) {
        for (uint word = 0; word != 4; ++word)
            sum += metal::dot(metal_e3m2x4_to_f32x4(a[word]), metal_e3m2x4_to_f32x4(b[word]));
        return sum;
    }
    static float2 accumulate_norms(uint4 a, float2 moments) {
        for (uint word = 0; word != 4; ++word) {
            float4 const values = metal_e3m2x4_to_f32x4(a[word]);
            moments += float2(values.x + values.y + values.z + values.w, metal::dot(values, values));
        }
        return moments;
    }
    static norms_t partials_to_norms(float2 moments) { return {moments.x, moments.y}; }
    static float distance(uint metric, float dot, norms_t query, norms_t target) {
        return metal_distance(metric, dot, query, target);
    }
    static float convert_to_distance(uint metric, float ranked) { return metal_convert_to_distance(metric, ranked); }
};

/** E2M3 bytes, four per word, widened through @c half. */
struct e2m3_metal_quads_kit_t {
    static constexpr constant nk_capability_t capability_k = nk_cap_metal_k;
    using fragment_t = uint4;
    using dot_t = float;
    using norms_t = metal_vector_norms<nk::e2m3_t>;
    using norms_accumulator_t = float2;

    static float accumulate_dot(uint4 a, uint4 b, float sum) {
        for (uint word = 0; word != 4; ++word)
            sum += metal::dot(metal_e2m3x4_to_f32x4(a[word]), metal_e2m3x4_to_f32x4(b[word]));
        return sum;
    }
    static float2 accumulate_norms(uint4 a, float2 moments) {
        for (uint word = 0; word != 4; ++word) {
            float4 const values = metal_e2m3x4_to_f32x4(a[word]);
            moments += float2(values.x + values.y + values.z + values.w, metal::dot(values, values));
        }
        return moments;
    }
    static norms_t partials_to_norms(float2 moments) { return {moments.x, moments.y}; }
    static float distance(uint metric, float dot, norms_t query, norms_t target) {
        return metal_distance(metric, dot, query, target);
    }
    static float convert_to_distance(uint metric, float ranked) { return metal_convert_to_distance(metric, ranked); }
};

#pragma endregion Minifloats

#pragma region Packed Nibbles and Bits

/** Signed nibbles, each sign-extended from four bits; the pairing within a byte is irrelevant
 *  to a dot. */
struct i4x2_metal_quads_kit_t {
    static constexpr constant nk_capability_t capability_k = nk_cap_metal_k;
    using fragment_t = uint4;
    using dot_t = int;
    using norms_t = metal_vector_norms<nk::i4x2_t>;
    using norms_accumulator_t = uint2;

    static int nibble(uint word, uint index) { return (int((word >> (4 * index)) & 15u) ^ 8) - 8; }
    static int accumulate_dot(uint4 a, uint4 b, int sum) {
        for (uint word = 0; word != 4; ++word)
            for (uint index = 0; index != 8; ++index) sum += nibble(a[word], index) * nibble(b[word], index);
        return sum;
    }
    static uint2 accumulate_norms(uint4 a, uint2 moments) {
        for (uint word = 0; word != 4; ++word)
            for (uint index = 0; index != 8; ++index) {
                int const value = nibble(a[word], index);
                moments += uint2(uint(value), uint(value * value));
            }
        return moments;
    }
    static norms_t partials_to_norms(uint2 moments) { return {int(moments.x), moments.y}; }
    static float distance(uint metric, int dot, norms_t query, norms_t target) {
        return metal_distance(metric, dot, query, target);
    }
    static float convert_to_distance(uint metric, float ranked) { return metal_convert_to_distance(metric, ranked); }
};

/** Unsigned nibbles. */
struct u4x2_metal_quads_kit_t {
    static constexpr constant nk_capability_t capability_k = nk_cap_metal_k;
    using fragment_t = uint4;
    using dot_t = uint;
    using norms_t = metal_vector_norms<nk::u4x2_t>;
    using norms_accumulator_t = uint2;

    static uint nibble(uint word, uint index) { return (word >> (4 * index)) & 15u; }
    static uint accumulate_dot(uint4 a, uint4 b, uint sum) {
        for (uint word = 0; word != 4; ++word)
            for (uint index = 0; index != 8; ++index) sum += nibble(a[word], index) * nibble(b[word], index);
        return sum;
    }
    static uint2 accumulate_norms(uint4 a, uint2 moments) {
        for (uint word = 0; word != 4; ++word)
            for (uint index = 0; index != 8; ++index) {
                uint const value = nibble(a[word], index);
                moments += uint2(value, value * value);
            }
        return moments;
    }
    static norms_t partials_to_norms(uint2 moments) { return {moments.x, moments.y}; }
    static float distance(uint metric, uint dot, norms_t query, norms_t target) {
        return metal_distance(metric, dot, query, target);
    }
    static float convert_to_distance(uint metric, float ranked) { return metal_convert_to_distance(metric, ranked); }
};

/** Packed bits: the "dot" is the intersection popcount, and the norms mirror each row's set-bit count into both
 *  fields, the currency of Jaccard's union. */
struct u1x8_metal_quads_kit_t {
    static constexpr constant nk_capability_t capability_k = nk_cap_metal_k;
    using fragment_t = uint4;
    using dot_t = uint;
    using norms_t = metal_vector_norms<nk::u1x8_t>;
    using norms_accumulator_t = uint2;

    static uint accumulate_dot(uint4 a, uint4 b, uint sum) {
        uint4 const both = popcount(a & b);
        return sum + both.x + both.y + both.z + both.w;
    }
    static uint2 accumulate_norms(uint4 a, uint2 moments) {
        uint4 const set = popcount(a);
        moments.x += set.x + set.y + set.z + set.w;
        return moments;
    }
    static norms_t partials_to_norms(uint2 moments) { return {moments.x, moments.x}; }
    static float distance(uint metric, uint dot, norms_t query, norms_t target) {
        if (metric == metal_dot_k) return metal_inner_product_distance(dot);
        if (metric == metal_hamming_k) return float(query.sum + target.sum - 2 * dot);
        uint const unions = query.sum + target.sum - dot;
        return unions ? 1.0f - float(dot) / float(unions) : 0.0f;
    }
    static float convert_to_distance(uint, float ranked) { return ranked; }
};

#pragma endregion Packed Nibbles and Bits

#pragma region Block Scaled

/** The four E2M1 codes of @p codes from dimension 4 × @p index, the lowest nibble first, through
 *  NumKong's decoders. */
inline float4 metal_e2m1x4_to_f32x4(uint4 codes, uint index) {
    return float4(nk_e2m1x4_to_f16x4_metal_(nk_b4x4_from_chunk_metal_(codes, index)));
}

/** Block @p block 's UE4M3 scale of @p scales as a float, through NumKong's decoder, as
 *  @c vram_ue4m3_to_f32 reads it on CUDA and HIP. */
inline float metal_ue4m3_to_f32(uint scales, uint block) {
    return as_type<float>(nk_ue4m3_to_f32_metal_(scales >> (8 * block)));
}

/** A lane's NVFP4 step: 32 codes, two per byte, and their two blocks' UE4M3 scales, the first
 *  block's in the low byte. */
struct nvfp4_step_vec_t {
    uint4 codes;
    uint scales;
};

/** NVFP4 kit: codes as halves by table, F32 sums per word, and each block's scale applied once to
 *  the word sums, with the query's scale folded into its widened halves. */
struct nvfp4_metal_quads_kit_t {
    static constexpr constant nk_capability_t capability_k = nk_cap_metal_k;
    using fragment_t = uint4;
    using step_vec_t = nvfp4_step_vec_t;

    /** A walk's NVFP4 query, widened once: its 32 values, each code times its block's scale, which
     *  needs at most six significant bits and so is exact in half. */
    struct query_step_vec_t {
        half4 values[8];
    };
    using dot_t = float;
    using norms_t = metal_vector_norms<nk::nvfp4_t>;
    using norms_accumulator_t = float2;

    /** Operand @p index of a planar row whose scales start @p scales_offset bytes in, read through
     *  whole fragments so that a row in any address space serves. A half fragment past the last
     *  whole pair of blocks would read scales as codes and a pad byte as a scale, both zeroed. */
    template <typename row_type_>
    static step_vec_t load_step(row_type_ row, uint scales_offset, uint index) {
        uint4 codes = row[index];
        bool const half_fragment = 16 * index + 8 == scales_offset;
        if (half_fragment) codes.zw = uint2(0);
        uint const byte = scales_offset + 2 * index;
        uint const scales = (row[byte / 16][(byte % 16) / 4] >> (8 * (byte % 4))) & (half_fragment ? 0xFFu : 0xFFFFu);
        return {codes, scales};
    }
    static query_step_vec_t widen_query_step(step_vec_t operand) {
        query_step_vec_t query;
        for (uint word = 0; word != 4; ++word) {
            float const scale = metal_ue4m3_to_f32(operand.scales, word / 2);
            query.values[word * 2] = half4(metal_e2m1x4_to_f32x4(operand.codes, 2 * word) * scale);
            query.values[word * 2 + 1] = half4(metal_e2m1x4_to_f32x4(operand.codes, 2 * word + 1) * scale);
        }
        return query;
    }
    static float accumulate_dot(step_vec_t row, query_step_vec_t query, float sum) {
        for (uint word = 0; word != 4; ++word) {
            float const word_sum =
                metal::dot(metal_e2m1x4_to_f32x4(row.codes, 2 * word), float4(query.values[word * 2])) +
                metal::dot(metal_e2m1x4_to_f32x4(row.codes, 2 * word + 1), float4(query.values[word * 2 + 1]));
            sum = metal::fma(word_sum, metal_ue4m3_to_f32(row.scales, word / 2), sum);
        }
        return sum;
    }
    static float accumulate_dot(step_vec_t first, step_vec_t second, float sum) {
        for (uint word = 0; word != 4; ++word) {
            float const word_sum = metal::dot(metal_e2m1x4_to_f32x4(first.codes, 2 * word),
                                              metal_e2m1x4_to_f32x4(second.codes, 2 * word)) +
                                   metal::dot(metal_e2m1x4_to_f32x4(first.codes, 2 * word + 1),
                                              metal_e2m1x4_to_f32x4(second.codes, 2 * word + 1));
            sum = metal::fma(word_sum,
                             metal_ue4m3_to_f32(first.scales, word / 2) * metal_ue4m3_to_f32(second.scales, word / 2),
                             sum);
        }
        return sum;
    }
    static float2 accumulate_norms(step_vec_t a, float2 moments) {
        for (uint word = 0; word != 4; ++word) {
            float4 const low = metal_e2m1x4_to_f32x4(a.codes, 2 * word);
            float4 const high = metal_e2m1x4_to_f32x4(a.codes, 2 * word + 1);
            float const scale = metal_ue4m3_to_f32(a.scales, word / 2);
            float const sum = low.x + low.y + low.z + low.w + high.x + high.y + high.z + high.w;
            moments += float2(sum * scale, (metal::dot(low, low) + metal::dot(high, high)) * scale * scale);
        }
        return moments;
    }
    static norms_t partials_to_norms(float2 moments) { return {moments.x, moments.y}; }
    static float distance(uint metric, float dot, norms_t query, norms_t target) {
        return metal_distance(metric, dot, query, target);
    }
    static float convert_to_distance(uint metric, float ranked) { return metal_convert_to_distance(metric, ranked); }
};

static_assert(sizeof(nvfp4_metal_quads_kit_t::query_step_vec_t) ==
                  metal_widened_step_fragments_k * metal_fragment_bytes_k,
              "The host sizes a walk's query span by the widened step's fragments");

#pragma endregion Block Scaled

#pragma region Scan Tiles

/** Which span of a row's fragments a tile step loads, the host's @c vram_span_t: a full one
 *  unconditionally, the one partial span testing each fragment against the row. */
enum metal_span_t : uint { metal_span_full_k, metal_span_partial_k };

/** Whether @p kit_ multiplies a scanning step on simdgroup matrices: one naming the
 *  @c matrix_scalar_t its rows' values load into them as. */
template <typename kit_, typename = void>
struct metal_scans_on_matrices {
    static constexpr constant bool value = false;
};
template <typename kit_>
struct metal_scans_on_matrices<kit_, typename metal_void<typename kit_::matrix_scalar_t>::type> {
    static constexpr constant bool value = true;
};

/** Adds into @p products the 8 by 8 tiles of the 32 @p queries by the 32 @p rows a simdgroup's
 *  slice stages, one 64-byte line of each. */
template <typename scalar_type_>
inline void metal_multiply_staged(threadgroup scalar_type_ const* queries, threadgroup scalar_type_ const* rows,
                                  thread simdgroup_float8x8 (&products)[4][4]) {
    constexpr uint line_values_k = 64 / sizeof(scalar_type_);
    for (uint depth = 0; depth != line_values_k; depth += 8) {
        simdgroup_matrix<scalar_type_, 8, 8> query_tiles[4], row_tiles[4];
        for (uint tile = 0; tile != 4; ++tile) {
            simdgroup_load(query_tiles[tile], queries + tile * 8 * line_values_k + depth, line_values_k);
            simdgroup_load(row_tiles[tile], rows + tile * 8 * line_values_k + depth, line_values_k, ulong2(0, 0), true);
        }
        for (uint query_tile = 0; query_tile != 4; ++query_tile)
            for (uint row_tile = 0; row_tile != 4; ++row_tile)
                simdgroup_multiply_accumulate(products[query_tile][row_tile], query_tiles[query_tile],
                                              row_tiles[row_tile], products[query_tile][row_tile]);
    }
}

/**
 *  @brief One simdgroup's products of a scanning step, the MSL twin of @c cuda_scan_tile: its 32
 *      queries by 32 rows, a lane holding queries @c group and eight past it of two query tiles
 *      against rows twice @c quarter and one past it of four row tiles, NVIDIA's map.
 *
 *  A kit with simdgroup matrices copies each 64 bytes of depth of its queries and rows into the
 *  simdgroup's slice of the staging, multiplies them as 8 by 8 tiles, and stores the sums back
 *  through the slice, for each lane to read its own. A plain kit loads one fragment of each of its
 *  queries and rows per 64 bytes and dots whole fragments gathered from the four lanes holding
 *  them, while a block-scaled kit, whose operands a fragment's words cannot carry, dots its own.
 */
template <typename kit_>
struct metal_scan_tile {
    using dot_t = typename kit_::dot_t;

    /** A lane's sums by query tile, row tile, then its query's eight and its row's column: of the
     *  queries @c octet * 8 + @c group, and of the rows @c slot / 2 * 8 + @c quarter * 2 +
     *  @c slot % 2. */
    using sums_t = dot_t[2][4][4];

    /** Adds the products of the queries @p query_at and the rows @p row_at hand out, by their
     *  positions in the simdgroup's tile, into @p sums; a kit with matrices stages them in the
     *  simdgroup's 4 KB @p slice of threadgroup memory, which the threadgroup may then reuse. */
    template <typename queries_type_, typename rows_type_>
    static void multiply(queries_type_ query_at, rows_type_ row_at, constant metal_arguments_t& arguments,
                         threadgroup uint4* slice, uint lane, thread sums_t& sums) {
        if constexpr (metal_scans_on_matrices<kit_>::value)
            multiply_matrices(query_at, row_at, arguments, slice, lane, sums);
        else if constexpr (is_same<typename metal_steps<kit_>::step_vec_t, uint4>::value)
            multiply_gathered(query_at, row_at, arguments, lane, sums);
        else multiply_widened(query_at, row_at, arguments, lane, sums);
    }

    /** The products on simdgroup matrices: each 64 bytes of depth staged in @p slice, multiplied as
     *  8 by 8 tiles, and the sums stored back through the slice for each lane to read its own. */
    template <typename queries_type_, typename rows_type_>
    static void multiply_matrices(queries_type_ query_at, rows_type_ row_at, constant metal_arguments_t& arguments,
                                  threadgroup uint4* slice, uint lane, thread sums_t& sums) {
        using scalar_t = typename kit_::matrix_scalar_t;
        constexpr uint line_fragments_k = 64 / metal_fragment_bytes_k;
        constexpr uint line_values_k = 64 / sizeof(scalar_t);
        uint const group = lane / 4, quarter = lane % 4, fragments_per_row = arguments.fragments_per_row;
        threadgroup scalar_t const* const queries = (threadgroup scalar_t const*)slice;
        threadgroup scalar_t const* const rows = queries + 32 * line_values_k;
        simdgroup_float8x8 products[4][4];
        for (uint octet = 0; octet != 4; ++octet)
            for (uint row_tile = 0; row_tile != 4; ++row_tile)
                products[octet][row_tile] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        uint const full_lines = fragments_per_row / line_fragments_k;
        for (uint first = 0; first != full_lines * line_fragments_k; first += line_fragments_k)
            multiply_line<metal_span_full_k>(query_at, row_at, first, fragments_per_row, slice, lane, queries, rows,
                                             products);
        if (fragments_per_row % line_fragments_k)
            multiply_line<metal_span_partial_k>(query_at, row_at, full_lines * line_fragments_k, fragments_per_row,
                                                slice, lane, queries, rows, products);
        threadgroup float* const spill = (threadgroup float*)slice;
        for (uint octet = 0; octet != 4; ++octet)
            for (uint row_tile = 0; row_tile != 4; ++row_tile)
                simdgroup_store(products[octet][row_tile], spill + (octet * 4 + row_tile) * 64, 8);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (uint octet = 0; octet != 4; ++octet)
            for (uint slot = 0; slot != 8; ++slot) {
                uint const cell = (octet * 4 + slot / 2) * 64 + group * 8 + quarter * 2 + slot % 2;
                sums[octet / 2][slot / 2][octet % 2 * 2 + slot % 2] += spill[cell];
            }
        // Every simdgroup reads its sums before any stages candidates over the slices.
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    /** Stages 64 bytes of depth from fragment @p first of every query and row in @p slice and adds
     *  their products: a full line unconditionally, the partial one testing each fragment. */
    template <metal_span_t span_, typename queries_type_, typename rows_type_, typename scalar_type_>
    static void multiply_line(queries_type_ query_at, rows_type_ row_at, uint first, uint fragments_per_row,
                              threadgroup uint4* slice, uint lane, threadgroup scalar_type_ const* queries,
                              threadgroup scalar_type_ const* rows, thread simdgroup_float8x8 (&products)[4][4]) {
        constexpr uint line_fragments_k = 64 / metal_fragment_bytes_k, lines_k = 64;
        for (uint piece = lane; piece < lines_k * line_fragments_k; piece += metal_warp_t::width_k) {
            uint const line = piece / line_fragments_k, operand = first + piece % line_fragments_k;
            device uint4 const* const source = line < 32 ? query_at(line) : row_at(line - 32);
            slice[piece] = span_ == metal_span_full_k || operand < fragments_per_row ? source[operand] : uint4(0);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        metal_multiply_staged(queries, rows, products);
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }

    /** The products of a plain kit: one fragment of each of a lane's queries and rows per 64
     *  bytes, dotted whole as the four lanes holding them hand it round. */
    template <typename queries_type_, typename rows_type_>
    static void multiply_gathered(queries_type_ query_at, rows_type_ row_at, constant metal_arguments_t& arguments,
                                  uint lane, thread sums_t& sums) {
        uint const group = lane / 4, quarter = lane % 4, fragments_per_row = arguments.fragments_per_row;
        device uint4 const* query_rows[4];
        device uint4 const* rows[4];
        for (uint octet = 0; octet != 4; ++octet) query_rows[octet] = query_at(octet * 8 + group);
        for (uint row_tile = 0; row_tile != 4; ++row_tile) rows[row_tile] = row_at(row_tile * 8 + group);
        uint const full_spans = fragments_per_row / 4;
        for (uint span = 0; span != full_spans; ++span)
            gathered_span<metal_span_full_k>(query_rows, rows, span * 4 + quarter, fragments_per_row, group, quarter,
                                             sums);
        if (fragments_per_row % 4)
            gathered_span<metal_span_partial_k>(query_rows, rows, full_spans * 4 + quarter, fragments_per_row, group,
                                                quarter, sums);
    }

    /** Loads a lane's @p operand of its queries and rows and dots them, the loads of a full span
     *  unconditional and those of the one partial span testing the operand against the row. */
    template <metal_span_t span_>
    static void gathered_span(device uint4 const* thread const* query_rows, device uint4 const* thread const* rows,
                              uint operand, uint fragments_per_row, uint group, uint quarter, thread sums_t& sums) {
        bool const in_row = span_ == metal_span_full_k || operand < fragments_per_row;
        uint4 query_pieces[4], pieces[4];
        for (uint octet = 0; octet != 4; ++octet) query_pieces[octet] = in_row ? query_rows[octet][operand] : uint4(0);
        for (uint row_tile = 0; row_tile != 4; ++row_tile)
            pieces[row_tile] = in_row ? rows[row_tile][operand] : uint4(0);
        for (uint holder = 0; holder != 4; ++holder)
            accumulate_held(query_pieces, pieces, group, quarter, holder, sums);
    }

    /** Dots into @p sums the @p query_pieces and row @p pieces that lane @p holder of every four
     *  loaded, shuffled to the lanes holding their sums. */
    static void accumulate_held(thread uint4 const* query_pieces, thread uint4 const* pieces, uint group, uint quarter,
                                uint holder, thread sums_t& sums) {
        uint4 held[4];
        for (uint octet = 0; octet != 4; ++octet)
            held[octet] = metal_warp_t::shuffle(query_pieces[octet], group * 4 + holder);
        for (uint slot = 0; slot != 8; ++slot) {
            uint4 const row = metal_warp_t::shuffle(pieces[slot / 2], (quarter * 2 + slot % 2) * 4 + holder);
            for (uint octet = 0; octet != 4; ++octet) {
                thread dot_t& dot = sums[octet / 2][slot / 2][octet % 2 * 2 + slot % 2];
                dot = kit_::accumulate_dot(held[octet], row, dot);
            }
        }
    }

    /** The products of a block-scaled kit, whose operands a fragment's words cannot carry: each row
     *  widens once per operand for the four queries it meets. */
    template <typename queries_type_, typename rows_type_>
    static void multiply_widened(queries_type_ query_at, rows_type_ row_at, constant metal_arguments_t& arguments,
                                 uint lane, thread sums_t& sums) {
        using steps_t = metal_steps<kit_>;
        uint const group = lane / 4, quarter = lane % 4;
        device uint4 const* query_rows[4];
        for (uint octet = 0; octet != 4; ++octet) query_rows[octet] = query_at(octet * 8 + group);
        for (uint slot = 0; slot != 8; ++slot) {
            device uint4 const* const row = row_at(slot / 2 * 8 + quarter * 2 + slot % 2);
            for (uint index = 0; index < arguments.code_fragments_per_row; ++index) {
                typename steps_t::query_step_vec_t const widened = steps_t::widen_query_step(
                    steps_t::load_step(row, arguments.scales_offset, index));
                for (uint octet = 0; octet != 4; ++octet) {
                    thread dot_t& dot = sums[octet / 2][slot / 2][octet % 2 * 2 + slot % 2];
                    dot = kit_::accumulate_dot(steps_t::load_step(query_rows[octet], arguments.scales_offset, index),
                                               widened, dot);
                }
            }
        }
    }

    /** Hands @p visit each of this lane's @p sums with its query and its row in the simdgroup's
     *  tile, leaving out the rows from @p rows on. */
    template <typename visit_type_>
    static void for_each_sum(thread sums_t const& sums, uint lane, uint rows, thread visit_type_& visit) {
        uint const group = lane / 4, quarter = lane % 4;
        for (uint octet = 0; octet != 4; ++octet)
            for (uint slot = 0; slot != 8; ++slot) {
                uint const row = slot / 2 * 8 + quarter * 2 + slot % 2;
                if (row < rows) visit(octet * 8 + group, row, sums[octet / 2][slot / 2][octet % 2 * 2 + slot % 2]);
            }
    }
};

#pragma endregion Scan Tiles

#pragma region Ladders

/** The kit @p caps_ runs for each stored dtype, keyed by the dtype the library compiles for. */
template <nk_dtype_t dtype_, nk_capability_t caps_>
struct quads_ladder;

template <nk_capability_t caps_>
struct quads_ladder<nk_bf16_k, caps_> {
    using kit_t = typename highest_kit<caps_, bf16_metal_quads_kit_t, bf16_apple9_quads_kit_t>::type;
};

template <nk_capability_t caps_>
struct quads_ladder<nk_f16_k, caps_> {
    using kit_t = typename highest_kit<caps_, f16_metal_quads_kit_t>::type;
};

template <nk_capability_t caps_>
struct quads_ladder<nk_e5m2_k, caps_> {
    using kit_t = typename highest_kit<caps_, e5m2_metal_quads_kit_t>::type;
};

template <nk_capability_t caps_>
struct quads_ladder<nk_e4m3_k, caps_> {
    using kit_t = typename highest_kit<caps_, e4m3_metal_quads_kit_t>::type;
};

template <nk_capability_t caps_>
struct quads_ladder<nk_e3m2_k, caps_> {
    using kit_t = typename highest_kit<caps_, e3m2_metal_quads_kit_t>::type;
};

template <nk_capability_t caps_>
struct quads_ladder<nk_e2m3_k, caps_> {
    using kit_t = typename highest_kit<caps_, e2m3_metal_quads_kit_t>::type;
};

template <nk_capability_t caps_>
struct quads_ladder<nk_i8_k, caps_> {
    using kit_t = typename highest_kit<caps_, i8_metal_quads_kit_t>::type;
};

template <nk_capability_t caps_>
struct quads_ladder<nk_i4_k, caps_> {
    using kit_t = typename highest_kit<caps_, i4x2_metal_quads_kit_t>::type;
};

template <nk_capability_t caps_>
struct quads_ladder<nk_u8_k, caps_> {
    using kit_t = typename highest_kit<caps_, u8_metal_quads_kit_t>::type;
};

template <nk_capability_t caps_>
struct quads_ladder<nk_u4_k, caps_> {
    using kit_t = typename highest_kit<caps_, u4x2_metal_quads_kit_t>::type;
};

template <nk_capability_t caps_>
struct quads_ladder<nk_u1_k, caps_> {
    using kit_t = typename highest_kit<caps_, u1x8_metal_quads_kit_t>::type;
};

template <nk_capability_t caps_>
struct quads_ladder<nk_nvfp4_k, caps_> {
    using kit_t = typename highest_kit<caps_, nvfp4_metal_quads_kit_t>::type;
};

#pragma endregion Ladders

} // namespace unum::usearch::dense
