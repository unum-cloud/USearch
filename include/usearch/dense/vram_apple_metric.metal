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

/** A numeric kit's distance "through the dot", the CUDA kits' formulas line for line. */
template <typename dot_type_, typename norms_type_>
inline float metal_distance(uint metric, dot_type_ dot, norms_type_ query, norms_type_ target) {
    float const dot_value = float(dot);
    if (metric == metal_dot_k) return 1.0f - dot_value;
    if (metric == metal_angular_k) {
        float const query_sumsq = float(query.y), target_sumsq = float(target.y);
        float const ranked = 1.0f - dot_value * (rsqrt(query_sumsq) * rsqrt(target_sumsq));
        bool const positive = (query_sumsq > 0.0f) & (target_sumsq > 0.0f);
        // Any NaN input makes `ranked` NaN, so both outcomes are computed and one is selected.
        bool const unordered = (dot_value != dot_value) | (query_sumsq != query_sumsq) |
                               (target_sumsq != target_sumsq) | (positive & (ranked != ranked));
        float const angular = positive ? max(ranked, 0.0f) : (dot_value == 0.0f ? 0.0f : 1.0f);
        return unordered ? ranked : angular;
    }
    return float(query.y) + float(target.y) - 2.0f * dot_value;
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
    using norms_t = float2;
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
    static float2 partials_to_norms(float2 moments) { return moments; }
    static float distance(uint metric, float dot, float2 query, float2 target) {
        return metal_distance(metric, dot, query, target);
    }
    static float convert_to_distance(uint metric, float ranked) { return metal_convert_to_distance(metric, ranked); }
};

/** IEEE halves, two per word. */
struct f16_metal_quads_kit_t {
    static constexpr constant nk_capability_t capability_k = nk_cap_metal_k;
    using fragment_t = uint4;
    using dot_t = float;
    using norms_t = float2;
    using norms_accumulator_t = float2;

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
    static float2 partials_to_norms(float2 moments) { return moments; }
    static float distance(uint metric, float dot, float2 query, float2 target) {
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
    using norms_t = int2;
    using norms_accumulator_t = int2;

    static int accumulate_dot(uint4 a, uint4 b, int sum) {
        for (uint word = 0; word != 4; ++word) {
            int4 const left = int4(as_type<char4>(a[word])), right = int4(as_type<char4>(b[word]));
            sum += left.x * right.x + left.y * right.y + left.z * right.z + left.w * right.w;
        }
        return sum;
    }
    static int2 accumulate_norms(uint4 a, int2 moments) {
        for (uint word = 0; word != 4; ++word) {
            int4 const values = int4(as_type<char4>(a[word]));
            moments += int2(values.x + values.y + values.z + values.w,
                            values.x * values.x + values.y * values.y + values.z * values.z + values.w * values.w);
        }
        return moments;
    }
    static int2 partials_to_norms(int2 moments) { return moments; }
    static float distance(uint metric, int dot, int2 query, int2 target) {
        return metal_distance(metric, dot, query, target);
    }
    static float convert_to_distance(uint metric, float ranked) { return metal_convert_to_distance(metric, ranked); }
};

/** Unsigned bytes, accumulating in unsigned words with defined wrapping, as the CUDA kit does. */
struct u8_metal_quads_kit_t {
    static constexpr constant nk_capability_t capability_k = nk_cap_metal_k;
    using fragment_t = uint4;
    using dot_t = uint;
    using norms_t = uint2;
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
    static uint2 partials_to_norms(uint2 moments) { return moments; }
    static float distance(uint metric, uint dot, uint2 query, uint2 target) {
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
    using norms_t = float2;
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
    static float2 partials_to_norms(float2 moments) { return moments; }
    static float distance(uint metric, float dot, float2 query, float2 target) {
        return metal_distance(metric, dot, query, target);
    }
    static float convert_to_distance(uint metric, float ranked) { return metal_convert_to_distance(metric, ranked); }
};

/** E4M3FN bytes, four per word, widened through @c half. */
struct e4m3_metal_quads_kit_t {
    static constexpr constant nk_capability_t capability_k = nk_cap_metal_k;
    using fragment_t = uint4;
    using dot_t = float;
    using norms_t = float2;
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
    static float2 partials_to_norms(float2 moments) { return moments; }
    static float distance(uint metric, float dot, float2 query, float2 target) {
        return metal_distance(metric, dot, query, target);
    }
    static float convert_to_distance(uint metric, float ranked) { return metal_convert_to_distance(metric, ranked); }
};

/** E3M2 bytes, four per word, widened through @c half. */
struct e3m2_metal_quads_kit_t {
    static constexpr constant nk_capability_t capability_k = nk_cap_metal_k;
    using fragment_t = uint4;
    using dot_t = float;
    using norms_t = float2;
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
    static float2 partials_to_norms(float2 moments) { return moments; }
    static float distance(uint metric, float dot, float2 query, float2 target) {
        return metal_distance(metric, dot, query, target);
    }
    static float convert_to_distance(uint metric, float ranked) { return metal_convert_to_distance(metric, ranked); }
};

/** E2M3 bytes, four per word, widened through @c half. */
struct e2m3_metal_quads_kit_t {
    static constexpr constant nk_capability_t capability_k = nk_cap_metal_k;
    using fragment_t = uint4;
    using dot_t = float;
    using norms_t = float2;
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
    static float2 partials_to_norms(float2 moments) { return moments; }
    static float distance(uint metric, float dot, float2 query, float2 target) {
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
    using norms_t = int2;
    using norms_accumulator_t = int2;

    static int nibble(uint word, uint index) { return (int((word >> (4 * index)) & 15u) ^ 8) - 8; }
    static int accumulate_dot(uint4 a, uint4 b, int sum) {
        for (uint word = 0; word != 4; ++word)
            for (uint index = 0; index != 8; ++index) sum += nibble(a[word], index) * nibble(b[word], index);
        return sum;
    }
    static int2 accumulate_norms(uint4 a, int2 moments) {
        for (uint word = 0; word != 4; ++word)
            for (uint index = 0; index != 8; ++index) {
                int const value = nibble(a[word], index);
                moments += int2(value, value * value);
            }
        return moments;
    }
    static int2 partials_to_norms(int2 moments) { return moments; }
    static float distance(uint metric, int dot, int2 query, int2 target) {
        return metal_distance(metric, dot, query, target);
    }
    static float convert_to_distance(uint metric, float ranked) { return metal_convert_to_distance(metric, ranked); }
};

/** Unsigned nibbles. */
struct u4x2_metal_quads_kit_t {
    static constexpr constant nk_capability_t capability_k = nk_cap_metal_k;
    using fragment_t = uint4;
    using dot_t = uint;
    using norms_t = uint2;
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
    static uint2 partials_to_norms(uint2 moments) { return moments; }
    static float distance(uint metric, uint dot, uint2 query, uint2 target) {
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
    using norms_t = uint2;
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
    static uint2 partials_to_norms(uint2 moments) { return uint2(moments.x, moments.x); }
    static float distance(uint metric, uint dot, uint2 query, uint2 target) {
        if (metric == metal_dot_k) return 1.0f - float(dot);
        if (metric == metal_hamming_k) return float(query.x + target.x - 2 * dot);
        uint const unions = query.x + target.x - dot;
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
    using norms_t = float2;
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
    static float2 partials_to_norms(float2 moments) { return moments; }
    static float distance(uint metric, float dot, float2 query, float2 target) {
        return metal_distance(metric, dot, query, target);
    }
    static float convert_to_distance(uint metric, float ranked) { return metal_convert_to_distance(metric, ranked); }
};

static_assert(sizeof(nvfp4_metal_quads_kit_t::query_step_vec_t) ==
                  metal_widened_step_fragments_k * metal_fragment_bytes_k,
              "The host sizes a walk's query span by the widened step's fragments");

#pragma endregion Block Scaled

#pragma region Ladders

/** The kit @p caps_ runs for each stored dtype, keyed by the dtype the library compiles for. */
template <nk_dtype_t dtype_, nk_capability_t caps_>
struct quads_ladder;

template <nk_capability_t caps_>
struct quads_ladder<nk_bf16_k, caps_> {
    using kit_t = typename highest_kit<caps_, bf16_metal_quads_kit_t>::type;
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
