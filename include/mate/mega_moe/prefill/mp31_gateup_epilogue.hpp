#pragma once

#include "mate/mega_moe/mp31_activation.hpp"
#include "mate/mega_moe/prefill/prefill_workspace.hpp"
#include "mate/mega_moe/utils.hpp"

namespace mega_moe::prefill {

struct GateUpEpilogueTile {
  uint32_t pool_block;
  uint32_t n_block;
  uint32_t row_offset;
  uint32_t valid_rows;
  bool     last_stripe;
  bool     is_down;
};

__device__ __forceinline__ uint2 pack_contiguous_fp8_octet(uint32_t lo, uint32_t hi, uint32_t lane);

inline constexpr uint32_t kGateUpMailboxSlots       = 2;
inline constexpr uint32_t kEpilogueTraceTilesPerCta = 64;
inline constexpr uint32_t kEpilogueTraceFields      = 5;

__device__ __forceinline__ uint64_t* gateup_epilogue_trace_record(uint64_t* trace, uint32_t index) {
  if (!trace || index >= kEpilogueTraceTilesPerCta) return nullptr;
  return trace + (blockIdx.x * kEpilogueTraceTilesPerCta + index) * kEpilogueTraceFields;
}

__device__ __forceinline__ void gateup_epilogue_trace_stamp(uint64_t* record, uint32_t field) {
  if (record) {
    asm volatile("" ::: "memory");
    record[field] = clock64();
    asm volatile("" ::: "memory");
  }
}

template <uint32_t kRows,
          uint32_t kIntermediateHidden,
          bool     kPreweightRouting,
          bool     kTrace,
          bool     kRegisterSwiGLU = false,
          bool     kOctetScales    = false,
          typename Workspace,
          typename Sync>
__device__ __forceinline__ void run_gateup_epilogue(const GateUpEpilogueTile tile,
                                                    const uint32_t           tid,
                                                    uint64_t*                accumulator,
                                                    float*                   amax,
                                                    mutlass::float_e4m3_t*   output,
                                                    float*                   output_scales,
                                                    const Workspace&         workspace,
                                                    const float              activation_clamp,
                                                    const Sync&              sync,
                                                    uint64_t*                trace) {
  using namespace mute;
  using BF16 = mutlass::bfloat16_t;
  static_assert(kRows == 32 || kRows == 64);
  constexpr uint32_t kRowGroups   = kRows / 16;
  constexpr uint32_t kThreads     = 256;
  const uint32_t     lane_col     = tid % 8;
  const uint32_t     lane         = tid % 32;
  const uint32_t     first_row    = (tid % 128) / 8;
  const uint32_t     output_group = tid / 128;
  uint64_t           swiglu_bf16[kRowGroups][2];

  // Each mailbox thread owns 8 gate and 8 up elements per row.
  // The rows in its SQMMA fragment are spaced 16 rows apart.
  MUTE_UNROLL
  for (uint32_t group = 0; group < kRowGroups; ++group) {
    const uint32_t row = first_row + group * 16;
    if (row >= tile.valid_rows) continue;
    float local_amax = 0.0f;
    MUTE_UNROLL
    for (uint32_t chunk = 0; chunk < 2; ++chunk) {
      const uint32_t i    = (group * 4 + chunk) * kThreads + tid;
      float4         gate = mp31::unpack_bf16x4(accumulator[i]);
      float4         up   = mp31::unpack_bf16x4(accumulator[i + 2 * kThreads]);
      if (activation_clamp >= 0.0f) {
        gate = make_float4(static_cast<float>(BF16(fminf(gate.x, activation_clamp))),
                           static_cast<float>(BF16(fminf(gate.y, activation_clamp))),
                           static_cast<float>(BF16(fminf(gate.z, activation_clamp))),
                           static_cast<float>(BF16(fminf(gate.w, activation_clamp))));
        up   = make_float4(fminf(fmaxf(up.x, -activation_clamp), activation_clamp),
                         fminf(fmaxf(up.y, -activation_clamp), activation_clamp),
                         fminf(fmaxf(up.z, -activation_clamp), activation_clamp),
                         fminf(fmaxf(up.w, -activation_clamp), activation_clamp));
      }
      float4 activated = mul(gate, mp31::activation_sigmoid_bst4(gate));
      activated.x      = static_cast<float>(BF16(activated.x));
      activated.y      = static_cast<float>(BF16(activated.y));
      activated.z      = static_cast<float>(BF16(activated.z));
      activated.w      = static_cast<float>(BF16(activated.w));
      const float4   y = mul(up, activated);
      const BF16     y0(y.x), y1(y.y), y2(y.z), y3(y.w);
      const uint64_t packed = mp31::pack_bf16x4(y0, y1, y2, y3);
      if constexpr (kRegisterSwiGLU) {
        swiglu_bf16[group][chunk] = packed;
      } else {
        accumulator[i] = packed;
      }
      local_amax = fmaxf(local_amax, fabsf(static_cast<float>(y0)));
      local_amax = fmaxf(local_amax, fabsf(static_cast<float>(y1)));
      local_amax = fmaxf(local_amax, fabsf(static_cast<float>(y2)));
      local_amax = fmaxf(local_amax, fabsf(static_cast<float>(y3)));
    }
    const float group_amax = octet_reduce_max(local_amax, lane);
    if (lane_col == 0) amax[output_group * kRows + row] = group_amax;
  }
  __threadfence_block();
  sync();

  const uint64_t base_row = static_cast<uint64_t>(tile.pool_block) * kBlockM + tile.row_offset;
  if constexpr (!kOctetScales) {
    if (tid < tile.valid_rows) {
      const float scale       = fmaxf(fmaxf(amax[tid], amax[kRows + tid]), kSGLangSwiGLUFP8AmaxFloor) / kFinfoAmaxE4M3;
      float       quant_param = scale;
      float       down_scale  = scale;
      if constexpr (kPreweightRouting) {
        const uint32_t  weight_bits    = workspace.get_token_src_metadata_ptr(base_row + tid)->preweight_bits();
        const float     weight_abs     = fabsf(__uint_as_float(weight_bits));
        constexpr float kMinDownScale  = 1.0e-16f;
        const float     weighted_scale = scale * weight_abs;
        down_scale                     = fmaxf(weighted_scale, kMinDownScale);
        quant_param = weighted_scale >= kMinDownScale ? __frcp_rn(scale) : weight_abs / kMinDownScale;
        atomicExch(reinterpret_cast<uint32_t*>(__musa_ptr_gen_to_shared(amax + kRows + tid)), weight_bits);
      }
      atomicExch(reinterpret_cast<uint32_t*>(__musa_ptr_gen_to_shared(amax + tid)), __float_as_uint(quant_param));
      output_scales[(base_row + tid) * (kIntermediateHidden / 128) + tile.n_block] = down_scale;
    }
    sync();
  }

  if constexpr (kTrace) {
    if (tid == 0) gateup_epilogue_trace_stamp(trace, 2);
  }
  MUTE_UNROLL
  for (uint32_t group = 0; group < kRowGroups; ++group) {
    const uint32_t row = first_row + group * 16;
    if (row >= tile.valid_rows) continue;
    float    reciprocal  = 0.0f;
    uint32_t weight_bits = 0;
    if constexpr (kOctetScales) {
      // One lane in each row octet reads the pair of maxima, then
      // broadcasts the FP8 reciprocal and route sign to its seven peers.
      if (lane_col == 0) {
        const float scale      = fmaxf(fmaxf(amax[row], amax[kRows + row]), kSGLangSwiGLUFP8AmaxFloor) / kFinfoAmaxE4M3;
        float       down_scale = scale;
        reciprocal             = __frcp_rn(scale);
        if constexpr (kPreweightRouting) {
          weight_bits                   = workspace.get_token_src_metadata_ptr(base_row + row)->preweight_bits();
          const float     weight_abs    = fabsf(__uint_as_float(weight_bits));
          constexpr float kMinDownScale = 1.0e-16f;
          const float     weighted      = scale * weight_abs;
          down_scale                    = fmaxf(weighted, kMinDownScale);
          reciprocal                    = weighted >= kMinDownScale ? reciprocal : weight_abs / kMinDownScale;
        }
        if (output_group == 0) {
          output_scales[(base_row + row) * (kIntermediateHidden / 128) + tile.n_block] = down_scale;
        }
      }
      const uint32_t active = __activemask();
      reciprocal            = __shfl_sync(active, reciprocal, 0, 8);
      if constexpr (kPreweightRouting) weight_bits = __shfl_sync(active, weight_bits, 0, 8);
    } else {
      const auto* scale_ptr = reinterpret_cast<const volatile float*>(__musa_ptr_gen_to_shared(amax + row));
      reciprocal            = kPreweightRouting ? *scale_ptr : __frcp_rn(*scale_ptr);
      if constexpr (kPreweightRouting) {
        const auto* sign_ptr = reinterpret_cast<const volatile uint32_t*>(__musa_ptr_gen_to_shared(amax + kRows + row));
        weight_bits          = *sign_ptr;
      }
    }
    uint32_t packed[2];
    MUTE_UNROLL
    for (uint32_t chunk = 0; chunk < 2; ++chunk) {
      const uint64_t bf16 =
          kRegisterSwiGLU ? swiglu_bf16[group][chunk] : accumulator[(group * 4 + chunk) * kThreads + tid];
      const float4 values     = mp31::unpack_bf16x4(bf16);
      const float4 normalized = mul(reciprocal, values);
      const float4 clamped    = make_float4(clamp_fp8_e4m3(normalized.x),
                                         clamp_fp8_e4m3(normalized.y),
                                         clamp_fp8_e4m3(normalized.z),
                                         clamp_fp8_e4m3(normalized.w));
      packed[chunk]           = __musa_cvt_float4_to_fp8x4(clamped, __MT_SATFINITE, __MT_E4M3);
    }
    const uint2 contiguous = pack_contiguous_fp8_octet(packed[0], packed[1], lane_col);
    uint64_t    encoded    = static_cast<uint64_t>(contiguous.x) | (static_cast<uint64_t>(contiguous.y) << 32);
    if constexpr (kPreweightRouting) {
      if (weight_bits & 0x80000000u) encoded ^= 0x8080808080808080ull;
    }
    const uint32_t column = tile.n_block * 128 + output_group * 64 + lane_col * 8;
    *reinterpret_cast<uint64_t*>(output + (base_row + row) * kIntermediateHidden + column) = encoded;
  }

  if (first_row < tile.valid_rows || tid < tile.valid_rows) __threadfence();
  sync();
  if constexpr (kTrace) {
    if (tid == 0) gateup_epilogue_trace_stamp(trace, 3);
  }
}

}  // namespace mega_moe::prefill
