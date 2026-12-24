// engine/src/glimmer/metal/tests/glimmer_metal_tests.mm
// Cleanroom Apple Silicon Metal GPU unit test suite for strata-glimmer:
// 1. Verifies ALL 25 GGUF quant decoders (decode_8_qt) bit-for-bit vs glimmer_host_dequant.hpp
// 2. Verifies k_gemv_quant (T=1, T=4), k_mm_quant_64x16 (T=8, T=16), k_mm_quant_64x32 (T=32) vs FP64 reference
// 3. Verifies mixed-type fused k_gemv_swiglu_pair (GSQ-RCO mixed pairs)
// 4. Verifies k_dflash_selector_chain15 vs cpu_dflash_selector_chain15 bit-for-bit
// 5. Verifies every load-time repack (k_repack_iq_to_rp) is lossless, through each decoder that reads the result
// 6. Verifies the T=1 field-denormal kernels: probe, k_gemv_fd per type and row count, k_gemv_swiglu_fd for all type pairs
// 7. Verifies decode attention (k_gqa_splitk_s1 + s2) vs FP64: FP16 and Q8_0 KV, ring wrap, 1..32 splits, both GQA ratios

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <MetalPerformanceShaders/MetalPerformanceShaders.h>

#include "glimmer_cpu_selector.hpp"
#include "glimmer_gguf.hpp"
#include "glimmer_host_dequant.hpp"
#include "glimmer_metal_ctx.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

using namespace strata::glimmer;
using namespace strata::glimmer::metal;

namespace {

struct MatArgs {
    uint32_t n_in, n_out, n_tok, row_bytes, x_stride, y_stride;
    float scale;
    uint32_t pad;
};

struct SwigluMatArgs {
    uint32_t n_in, n_out, n_tok, rb_gate, rb_up, x_stride, y_stride;
    float scale_gate, scale_up;
    uint32_t pad;
};

struct SelectorArgs {
    uint32_t rank, vocab, n_steps;
    int32_t anchor_id;
};

struct F32ToF16Args {
    uint32_t n_in, n_tok, n_tok_pad, x_stride;
};

struct DeqF16Args {
    uint32_t n_in, n_rows, row_offset, row_bytes;
    float scale;
    uint32_t pad;
};

struct AttnArgs {
    int32_t pos0;
    uint32_t T, n_head, n_kv, head_dim;
    int32_t sw_win, kv_cap;
    uint32_t causal;
    float scale;
    uint32_t kv_is_q8, n_splits, pad;
};

inline size_t tg_iq_bytes(int qt) noexcept {
    switch (qt) {
    case 16: return 2176u;
    case 17: return 4224u;
    case 18: return 1152u;
    case 21: return 2048u;
    default: return 16u;
    }
}

// Generate valid non-NaN packed quant bytes for any of the 25 supported GGUF qtypes.
void fill_valid_quant_bytes(int qt, uint8_t* dst, size_t n_rows, int n_in, std::mt19937& rng) {
    const size_t rb = qtype_row_bytes(qt, n_in);
    std::uniform_int_distribution<int> byte_dist(0, 255);
    std::uniform_real_distribution<float> fdist(-0.5f, 0.5f);

    // Helper: write a clean finite FP16 scale at ptr
    auto put_fp16 = [&](uint8_t* p, float val) {
        __fp16 h = static_cast<__fp16>(val);
        std::memcpy(p, &h, 2);
    };

    for (size_t r = 0; r < n_rows; ++r) {
        uint8_t* row = dst + r * rb;
        if (qt == 0) {
            float* fp = reinterpret_cast<float*>(row);
            for (int i = 0; i < n_in; ++i) fp[i] = fdist(rng);
        } else if (qt == 1) {
            for (int i = 0; i < n_in; ++i) put_fp16(row + i * 2, fdist(rng));
        } else if (qt == 30) {
            uint16_t* bp = reinterpret_cast<uint16_t*>(row);
            for (int i = 0; i < n_in; ++i) bp[i] = f32_to_bf16_rne(fdist(rng));
        } else {
            for (size_t i = 0; i < rb; ++i) row[i] = static_cast<uint8_t>(byte_dist(rng));
            // Sanitize fp16 / e8m0 / ue4m3 scale fields so no NaN/Inf scales are injected
            int blck = 0, bpb = 0;
            qtype_block_geometry(qt, blck, bpb);
            const int nb = n_in / blck;
            for (int b = 0; b < nb; ++b) {
                uint8_t* blk = row + static_cast<size_t>(b) * bpb;
                const float sc = 0.05f + 0.01f * static_cast<float>((b + static_cast<int>(r)) % 7);
                const float mn = 0.02f;
                switch (qt) {
                case 2: case 6: case 8: case 16: case 17: case 18: case 19:
                case 20: case 21: case 22: case 23: case 42:
                    put_fp16(blk, sc); break;
                case 3: case 7: case 12: case 13:
                    put_fp16(blk, sc); put_fp16(blk + 2, mn); break;
                case 10:
                    put_fp16(blk + 80, sc); put_fp16(blk + 82, mn); break;
                case 11:
                    put_fp16(blk + 108, sc); break;
                case 14:
                    put_fp16(blk + 208, sc); break;
                case 29: {
                    // IQ1_M packs fp16 d into top 4 bits of s0, s1, s2, s3 at blk+48..55
                    uint16_t db = 0;
                    __fp16 h = static_cast<__fp16>(sc);
                    std::memcpy(&db, &h, 2);
                    uint16_t s[4];
                    std::memcpy(s, blk + 48, 8);
                    s[0] = (s[0] & 0x0FFFu) | ((db & 0x000Fu) << 12);
                    s[1] = (s[1] & 0x0FFFu) | ((db & 0x00F0u) << 8);
                    s[2] = (s[2] & 0x0FFFu) | ((db & 0x0F00u) << 4);
                    s[3] = (s[3] & 0x0FFFu) | (db & 0xF000u);
                    std::memcpy(blk + 48, s, 8);
                    break;
                }
                case 39:
                    blk[0] = 126; break;
                case 40:
                    for (int k = 0; k < 4; ++k) blk[k] = static_cast<uint8_t>(0x30 + (k * 3));
                    break;
                default: break;
                }
            }
        }
    }
}

bool test_all_25_quants(MetalCtx& ctx) {
    static const int kAllQtypes[] = {
        0, 1, 2, 3, 6, 7, 8, 10, 11, 12, 13, 14,
        16, 17, 18, 19, 20, 21, 22, 23, 29, 30, 39, 40, 42
    };
    constexpr int kNIn = 512;
    constexpr int kNOut = 72; // non-multiple of 64 to exercise boundary clipping!
    std::mt19937 rng(12345);
    std::uniform_real_distribution<float> xdist(-1.0f, 1.0f);

    std::vector<float> h_x(32 * kNIn);
    for (float& v : h_x) v = xdist(rng);
    MetalBuf d_x = ctx.upload_shared(h_x.data(), h_x.size() * sizeof(float));
    MetalBuf d_x16 = ctx.alloc_shared(64 * kNIn * sizeof(uint16_t), true);
    MetalBuf d_w16 = ctx.alloc_shared(kNOut * kNIn * sizeof(uint16_t), true);
    MetalBuf d_y = ctx.alloc_shared(32 * kNOut * sizeof(float), true);
    MetalBuf d_deq = ctx.alloc_shared(kNIn * sizeof(float), true);

    bool all_ok = true;
    for (int qt : kAllQtypes) {
        const size_t rb = qtype_row_bytes(qt, kNIn);
        std::vector<uint8_t> h_w(kNOut * rb);
        fill_valid_quant_bytes(qt, h_w.data(), kNOut, kNIn, rng);
        MetalBuf d_w = ctx.upload_shared(h_w.data(), h_w.size());

        // 1. Dequant row 0 bit-exact check
        std::vector<float> ref_w0(kNIn);
        dequant_row(qt, h_w.data(), ref_w0.data(), kNIn);

        ctx.begin_cmd();
        {
            id<MTLComputeCommandEncoder> enc = ctx.encoder();
            id<MTLComputePipelineState> pso = MetalCtx::as_pso(ctx.get_pso_fc1("k_test_dequant_row", qt));
            uint32_t ne = kNIn;
            float sc = 1.0f;
            [enc setComputePipelineState:pso];
            [enc setBuffer:MetalCtx::as_buf(d_w) offset:0 atIndex:0];
            [enc setBuffer:MetalCtx::as_buf(d_deq) offset:0 atIndex:1];
            [enc setBytes:&ne length:sizeof(ne) atIndex:2];
            [enc setBytes:&sc length:sizeof(sc) atIndex:3];
            [enc setBuffer:MetalCtx::as_buf(ctx.iq_tables_buf()) offset:0 atIndex:4];
            [enc dispatchThreads:MTLSizeMake(kNIn / 8, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        }
        ctx.commit_and_wait();

        const float* gpu_w0 = static_cast<const float*>(d_deq.cpu_ptr);
        float max_deq_err = 0.0f;
        for (int i = 0; i < kNIn; ++i) {
            max_deq_err = std::max(max_deq_err, std::fabs(gpu_w0[i] - ref_w0[i]));
        }

        // Compute FP64 reference matmul + Cauchy-Schwarz L2 norms for exact FP32/FP16 tolerance
        std::vector<float> full_w(kNOut * kNIn);
        std::vector<double> w_norm(kNOut, 0.0);
        for (int r = 0; r < kNOut; ++r) {
            dequant_row(qt, h_w.data() + r * rb, full_w.data() + r * kNIn, kNIn);
            double s = 0.0;
            for (int k = 0; k < kNIn; ++k) s += static_cast<double>(full_w[r * kNIn + k]) * full_w[r * kNIn + k];
            w_norm[r] = std::sqrt(s);
        }
        std::vector<double> x_norm(32, 0.0);
        for (int t = 0; t < 32; ++t) {
            double s = 0.0;
            for (int k = 0; k < kNIn; ++k) s += static_cast<double>(h_x[t * kNIn + k]) * h_x[t * kNIn + k];
            x_norm[t] = std::sqrt(s);
        }
        auto ref_mm = [&](int T) {
            std::vector<float> out(T * kNOut, 0.0f);
            for (int t = 0; t < T; ++t) {
                for (int r = 0; r < kNOut; ++r) {
                    double acc = 0.0;
                    for (int k = 0; k < kNIn; ++k) {
                        acc += static_cast<double>(full_w[r * kNIn + k]) * static_cast<double>(h_x[t * kNIn + k]);
                    }
                    out[t * kNOut + r] = static_cast<float>(acc);
                }
            }
            return out;
        };

        auto eval_err = [&](int T) -> float {
            auto ref = ref_mm(T);
            const float* gy = static_cast<const float*>(d_y.cpu_ptr);
            float max_rel = 0.0f;
            for (int t = 0; t < T; ++t) {
                for (int r = 0; r < kNOut; ++r) {
                    const int i = t * kNOut + r;
                    if (!std::isfinite(gy[i])) return 1e9f;
                    const float diff = std::fabs(gy[i] - ref[i]);
                    const float denom = std::max(1.0f, static_cast<float>(w_norm[r] * x_norm[t]));
                    max_rel = std::max(max_rel, diff / denom);
                }
            }
            return max_rel;
        };

        auto check_gemv = [&](bool nr1, int T) -> float {
            std::memset(d_y.cpu_ptr, 0, T * kNOut * sizeof(float));
            MatArgs a{kNIn, kNOut, static_cast<uint32_t>(T), static_cast<uint32_t>(rb), kNIn, kNOut, 1.0f, 0};
            ctx.begin_cmd();
            id<MTLComputeCommandEncoder> enc = ctx.encoder();
            id<MTLComputePipelineState> pso = MetalCtx::as_pso(
                ctx.get_pso_fc3(nr1 ? "k_gemv_quant_nr1" : "k_gemv_quant", qt, 0, T));
            [enc setComputePipelineState:pso];
            [enc setBuffer:MetalCtx::as_buf(d_w) offset:0 atIndex:0];
            [enc setBuffer:MetalCtx::as_buf(d_x) offset:0 atIndex:1];
            [enc setBuffer:MetalCtx::as_buf(d_y) offset:0 atIndex:2];
            [enc setBytes:&a length:sizeof(a) atIndex:3];
            [enc setBuffer:MetalCtx::as_buf(ctx.iq_tables_buf()) offset:0 atIndex:4];
            [enc setThreadgroupMemoryLength:tg_iq_bytes(qt) atIndex:0];
            if (nr1) {
                [enc dispatchThreadgroups:MTLSizeMake((kNOut + 1) / 2, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
            } else {
                [enc dispatchThreadgroups:MTLSizeMake((kNOut + 7) / 8, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            }
            ctx.commit_and_wait();
            return eval_err(T);
        };

        auto check_mmsg = [&](int T, int bn, bool narrow) -> float {
            std::memset(d_y.cpu_ptr, 0, T * kNOut * sizeof(float));
            MatArgs a{kNIn, kNOut, static_cast<uint32_t>(T), static_cast<uint32_t>(rb), kNIn, kNOut, 1.0f, 0};
            const int T_pad = (T + 31) & ~31;
            F32ToF16Args fa{kNIn, static_cast<uint32_t>(T), static_cast<uint32_t>(T_pad), kNIn};
            ctx.begin_cmd();
            id<MTLComputeCommandEncoder> enc = ctx.encoder();
            [enc setComputePipelineState:MetalCtx::as_pso(ctx.get_pso("k_f32_to_f16"))];
            [enc setBuffer:MetalCtx::as_buf(d_x) offset:0 atIndex:0];
            [enc setBuffer:MetalCtx::as_buf(d_x16) offset:0 atIndex:1];
            [enc setBytes:&fa length:sizeof(fa) atIndex:2];
            [enc dispatchThreads:MTLSizeMake(static_cast<NSUInteger>(T_pad) * (kNIn >> 2), 1, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            const int bm = narrow ? 8 : 32;
            [enc setComputePipelineState:MetalCtx::as_pso(ctx.get_pso_fc2(narrow ? "k_mm_8xN_bs" : "k_mm_32xN_bs", qt, bn))];
            [enc setBuffer:MetalCtx::as_buf(d_w) offset:0 atIndex:0];
            [enc setBuffer:MetalCtx::as_buf(d_x16) offset:0 atIndex:1];
            [enc setBuffer:MetalCtx::as_buf(d_y) offset:0 atIndex:2];
            [enc setBytes:&a length:sizeof(a) atIndex:3];
            [enc setBuffer:MetalCtx::as_buf(ctx.iq_tables_buf()) offset:0 atIndex:4];
            [enc setThreadgroupMemoryLength:static_cast<NSUInteger>(bm + bn) * 72u * 2u atIndex:0];
            [enc dispatchThreadgroups:MTLSizeMake((kNOut + bm - 1) / bm, (T + bn - 1) / bn, 1)
                threadsPerThreadgroup:MTLSizeMake(narrow ? 32 : 128, 1, 1)];
            ctx.commit_and_wait();
            return eval_err(T);
        };

        auto check_mps = [&](int T) -> float {
            std::memset(d_y.cpu_ptr, 0, T * kNOut * sizeof(float));
            const int T_pad = (T + 31) & ~31;
            F32ToF16Args fa{kNIn, static_cast<uint32_t>(T), static_cast<uint32_t>(T_pad), kNIn};
            DeqF16Args da{kNIn, kNOut, 0u, static_cast<uint32_t>(rb), 1.0f, 0u};
            ctx.begin_cmd();
            id<MTLComputeCommandEncoder> enc = ctx.encoder();
            [enc setComputePipelineState:MetalCtx::as_pso(ctx.get_pso("k_f32_to_f16"))];
            [enc setBuffer:MetalCtx::as_buf(d_x) offset:0 atIndex:0];
            [enc setBuffer:MetalCtx::as_buf(d_x16) offset:0 atIndex:1];
            [enc setBytes:&fa length:sizeof(fa) atIndex:2];
            [enc dispatchThreads:MTLSizeMake(static_cast<NSUInteger>(T_pad) * (kNIn >> 2), 1, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            [enc setComputePipelineState:MetalCtx::as_pso(ctx.get_pso_fc1("k_dequant_to_f16", qt))];
            [enc setBuffer:MetalCtx::as_buf(d_w) offset:0 atIndex:0];
            [enc setBuffer:MetalCtx::as_buf(d_w16) offset:0 atIndex:1];
            [enc setBytes:&da length:sizeof(da) atIndex:2];
            [enc setBuffer:MetalCtx::as_buf(ctx.iq_tables_buf()) offset:0 atIndex:3];
            [enc setThreadgroupMemoryLength:tg_iq_bytes(qt) atIndex:0];
            [enc dispatchThreadgroups:MTLSizeMake((kNOut + 7) / 8, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            ctx.end_encoder();
            MPSMatrixDescriptor* dX = [MPSMatrixDescriptor matrixDescriptorWithRows:T columns:kNIn rowBytes:kNIn * 2 dataType:MPSDataTypeFloat16];
            MPSMatrixDescriptor* dW = [MPSMatrixDescriptor matrixDescriptorWithRows:kNOut columns:kNIn rowBytes:kNIn * 2 dataType:MPSDataTypeFloat16];
            MPSMatrixDescriptor* dY = [MPSMatrixDescriptor matrixDescriptorWithRows:T columns:kNOut rowBytes:kNOut * 4 dataType:MPSDataTypeFloat32];
            MPSMatrix* mX = [[MPSMatrix alloc] initWithBuffer:MetalCtx::as_buf(d_x16) offset:0 descriptor:dX];
            MPSMatrix* mW = [[MPSMatrix alloc] initWithBuffer:MetalCtx::as_buf(d_w16) offset:0 descriptor:dW];
            MPSMatrix* mY = [[MPSMatrix alloc] initWithBuffer:MetalCtx::as_buf(d_y) offset:0 descriptor:dY];
            MPSMatrixMultiplication* mm = [[MPSMatrixMultiplication alloc] initWithDevice:ctx.device()
                transposeLeft:NO transposeRight:YES resultRows:T resultColumns:kNOut interiorColumns:kNIn alpha:1.0 beta:0.0];
            [mm encodeToCommandBuffer:ctx.command_buffer() leftMatrix:mX rightMatrix:mW resultMatrix:mY];
            ctx.commit_and_wait();
            return eval_err(T);
        };

        auto check_sb256 = [&](int T, int bn) -> float {
            std::memset(d_y.cpu_ptr, 0, T * kNOut * sizeof(float));
            MatArgs a{kNIn, kNOut, static_cast<uint32_t>(T), static_cast<uint32_t>(rb), kNIn, kNOut, 1.0f, 0};
            const int T_pad = (T + 31) & ~31;
            F32ToF16Args fa{kNIn, static_cast<uint32_t>(T), static_cast<uint32_t>(T_pad), kNIn};
            ctx.begin_cmd();
            id<MTLComputeCommandEncoder> enc = ctx.encoder();
            [enc setComputePipelineState:MetalCtx::as_pso(ctx.get_pso("k_f32_to_f16"))];
            [enc setBuffer:MetalCtx::as_buf(d_x) offset:0 atIndex:0];
            [enc setBuffer:MetalCtx::as_buf(d_x16) offset:0 atIndex:1];
            [enc setBytes:&fa length:sizeof(fa) atIndex:2];
            [enc dispatchThreads:MTLSizeMake(static_cast<NSUInteger>(T_pad) * (kNIn >> 2), 1, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            constexpr int bm = 16;
            [enc setComputePipelineState:MetalCtx::as_pso(ctx.get_pso_fc2("k_mm_16xN_sb256", qt, bn))];
            [enc setBuffer:MetalCtx::as_buf(d_w) offset:0 atIndex:0];
            [enc setBuffer:MetalCtx::as_buf(d_x16) offset:0 atIndex:1];
            [enc setBuffer:MetalCtx::as_buf(d_y) offset:0 atIndex:2];
            [enc setBytes:&a length:sizeof(a) atIndex:3];
            [enc setBuffer:MetalCtx::as_buf(ctx.iq_tables_buf()) offset:0 atIndex:4];
            [enc setThreadgroupMemoryLength:static_cast<NSUInteger>(bm + bn) * 40u * 2u atIndex:0];
            [enc dispatchThreadgroups:MTLSizeMake((kNOut + bm - 1) / bm, (T + bn - 1) / bn, 1)
                threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            ctx.commit_and_wait();
            return eval_err(T);
        };

        const float e_t1   = check_gemv(false, 1);
        const float e_nr1  = check_gemv(true, 1);
        const float e_t8   = check_mmsg(8, 8, false);
        const float e_t16  = check_mmsg(16, 16, false);
        const float e_t32  = check_mmsg(32, 32, false);
        const float e_s8   = check_sb256(8, 8);
        const float e_s16  = check_sb256(16, 16);
        const float e_s32  = check_sb256(32, 32);
        const float e_n16  = check_mmsg(16, 16, true);
        const float e_mps  = check_mps(32);
        const bool ok = (max_deq_err <= 1e-6f && e_t1 < 1e-5f && e_nr1 < 1e-5f &&
                         e_t8 < 1e-3f && e_t16 < 1e-3f && e_t32 < 1e-3f &&
                         e_s8 < 1e-3f && e_s16 < 1e-3f && e_s32 < 1e-3f &&
                         e_n16 < 1e-3f && e_mps < 1e-3f);
        std::printf("[quant] qt=%2d %-8s deq=%.2e g1=%.2e m16=%.2e sb8=%.2e sb16=%.2e sb32=%.2e n16=%.2e mps=%.2e -> %s\n",
                    qt, qtype_name(qt), max_deq_err, e_t1, e_t16, e_s8, e_s16, e_s32, e_n16, e_mps, ok ? "PASS" : "FAIL");
        if (!ok) all_ok = false;
        ctx.free_buf(d_w);
    }

    ctx.free_buf(d_x);
    ctx.free_buf(d_x16);
    ctx.free_buf(d_w16);
    ctx.free_buf(d_y);
    ctx.free_buf(d_deq);
    return all_ok;
}

bool test_mixed_swiglu(MetalCtx& ctx) {
    constexpr int kNIn = 512, kNOut = 64, kT = 1;
    std::mt19937 rng(777);
    std::uniform_real_distribution<float> xdist(-0.5f, 0.5f);
    std::vector<float> h_x(kT * kNIn);
    for (float& v : h_x) v = xdist(rng);

    const std::pair<int, int> pairs[] = {{10, 29}, {17, 18}, {12, 12}, {42, 11}, {22, 21}};
    MetalBuf d_x = ctx.upload_shared(h_x.data(), h_x.size() * sizeof(float));
    MetalBuf d_y = ctx.alloc_shared(kT * kNOut * sizeof(float), true);
    bool all_ok = true;

    for (auto [q1, q2] : pairs) {
        const size_t rb1 = qtype_row_bytes(q1, kNIn);
        const size_t rb2 = qtype_row_bytes(q2, kNIn);
        std::vector<uint8_t> wg(kNOut * rb1), wu(kNOut * rb2);
        fill_valid_quant_bytes(q1, wg.data(), kNOut, kNIn, rng);
        fill_valid_quant_bytes(q2, wu.data(), kNOut, kNIn, rng);
        MetalBuf d_wg = ctx.upload_shared(wg.data(), wg.size());
        MetalBuf d_wu = ctx.upload_shared(wu.data(), wu.size());

        SwigluMatArgs a{kNIn, kNOut, kT, static_cast<uint32_t>(rb1), static_cast<uint32_t>(rb2), kNIn, kNOut, 1.0f, 1.0f, 0};
        ctx.begin_cmd();
        id<MTLComputeCommandEncoder> enc = ctx.encoder();
        id<MTLComputePipelineState> pso = MetalCtx::as_pso(ctx.get_pso_fc3("k_gemv_swiglu_pair", q1, q2, kT));
        [enc setComputePipelineState:pso];
        [enc setBuffer:MetalCtx::as_buf(d_wg) offset:0 atIndex:0];
        [enc setBuffer:MetalCtx::as_buf(d_wu) offset:0 atIndex:1];
        [enc setBuffer:MetalCtx::as_buf(d_x) offset:0 atIndex:2];
        [enc setBuffer:MetalCtx::as_buf(d_y) offset:0 atIndex:3];
        [enc setBytes:&a length:sizeof(a) atIndex:4];
        [enc setBuffer:MetalCtx::as_buf(ctx.iq_tables_buf()) offset:0 atIndex:5];
        [enc setThreadgroupMemoryLength:tg_iq_bytes(q1) atIndex:0];
        [enc dispatchThreadgroups:MTLSizeMake((kNOut + 3) / 4, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        ctx.commit_and_wait();

        float max_err = 0.0f;
        const float* gy = static_cast<const float*>(d_y.cpu_ptr);
        std::vector<float> fg(kNIn), fu(kNIn);
        for (int r = 0; r < kNOut; ++r) {
            dequant_row(q1, wg.data() + r * rb1, fg.data(), kNIn);
            dequant_row(q2, wu.data() + r * rb2, fu.data(), kNIn);
            double ag = 0.0, au = 0.0;
            for (int k = 0; k < kNIn; ++k) { ag += fg[k] * h_x[k]; au += fu[k] * h_x[k]; }
            const float ref = static_cast<float>((ag / (1.0 + std::exp(-ag))) * au);
            max_err = std::max(max_err, std::fabs(gy[r] - ref) / std::max(1.0f, std::fabs(ref)));
        }
        const bool ok = (max_err < 1e-4f);
        std::printf("[swiglu] %s + %s err=%.2e -> %s\n", qtype_name(q1), qtype_name(q2), max_err, ok ? "PASS" : "FAIL");
        if (!ok) all_ok = false;
        ctx.free_buf(d_wg);
        ctx.free_buf(d_wu);
    }
    ctx.free_buf(d_x);
    ctx.free_buf(d_y);
    return all_ok;
}

// ---- Load-time repacked formats and the T=1 field-denormal kernels ----

struct RpType { int src, dst; uint32_t sb_bytes; };
constexpr RpType kRpTypes[] = {{19, 50, 80}, {29, 50, 80}, {16, 51, 108}, {17, 51, 108}, {22, 51, 108},
                               {21, 52, 136}, {18, 53, 136}, {11, 55, 112}};
// Types k_gemv_fd reads: native ones (src == dst) and one source per repacked format.
constexpr RpType kFdTypes[] = {{10, 10, 84}, {12, 12, 144}, {23, 23, 136}, {29, 50, 80}, {22, 51, 108},
                               {21, 52, 136}, {18, 53, 136}, {11, 55, 112}};

struct TestMat {
    MetalBuf buf;
    uint32_t row_bytes = 0;
    std::vector<float> w; // host reference decode of the native bytes
};

// Random native rows, repacked on the GPU when src != dst.
TestMat make_test_mat(MetalCtx& ctx, const RpType& t, int n_in, int n_out, std::mt19937& rng) {
    const size_t rb = qtype_row_bytes(t.src, n_in);
    std::vector<uint8_t> raw(rb * n_out);
    fill_valid_quant_bytes(t.src, raw.data(), n_out, n_in, rng);
    TestMat m;
    m.w.resize(static_cast<size_t>(n_in) * n_out);
    for (int r = 0; r < n_out; ++r) dequant_row(t.src, raw.data() + r * rb, m.w.data() + static_cast<size_t>(r) * n_in, n_in);
    m.buf = ctx.upload_shared(raw.data(), raw.size());
    m.row_bytes = static_cast<uint32_t>(rb);
    if (t.src == t.dst) return m;
    const uint32_t nsb = static_cast<uint32_t>(n_out * (n_in / 256));
    MetalBuf dst = ctx.alloc_shared(static_cast<size_t>(nsb) * t.sb_bytes, true);
    ctx.begin_cmd();
    id<MTLComputeCommandEncoder> enc = ctx.encoder();
    [enc setComputePipelineState:MetalCtx::as_pso(ctx.get_pso_fc1("k_repack_iq_to_rp", t.src))];
    [enc setBuffer:MetalCtx::as_buf(m.buf) offset:0 atIndex:0];
    [enc setBuffer:MetalCtx::as_buf(dst) offset:0 atIndex:1];
    [enc setBytes:&nsb length:sizeof(nsb) atIndex:2];
    [enc setBuffer:MetalCtx::as_buf(ctx.iq_tables_buf()) offset:0 atIndex:3];
    [enc dispatchThreads:MTLSizeMake(nsb, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    ctx.commit_and_wait();
    ctx.free_buf(m.buf);
    m.buf = dst;
    m.row_bytes = static_cast<uint32_t>(n_in / 256) * t.sb_bytes;
    return m;
}

// Largest |y - Wx| / (|W_row| |x|) over T tokens, in FP64.
double rel_err(const TestMat& m, const float* y, const float* x, int n_in, int n_out, int T) {
    double worst = 0.0;
    for (int t = 0; t < T; ++t) {
        for (int r = 0; r < n_out; ++r) {
            double acc = 0.0, wn = 0.0, xn = 0.0;
            for (int k = 0; k < n_in; ++k) {
                const double w = m.w[static_cast<size_t>(r) * n_in + k], v = x[static_cast<size_t>(t) * n_in + k];
                acc += w * v; wn += w * w; xn += v * v;
            }
            const double got = y[static_cast<size_t>(t) * n_out + r];
            if (!std::isfinite(got)) return 1e9;
            worst = std::max(worst, std::fabs(got - acc) / std::max(1e-30, std::sqrt(wn * xn)));
        }
    }
    return worst;
}

bool test_repacked_formats(MetalCtx& ctx) {
    constexpr int kNIn = 768, kNOut = 48, kT = 16;
    std::mt19937 rng(4242);
    std::uniform_real_distribution<float> xdist(-1.0f, 1.0f);
    std::vector<float> h_x(kT * kNIn);
    for (float& v : h_x) v = xdist(rng);
    MetalBuf d_x = ctx.upload_shared(h_x.data(), h_x.size() * sizeof(float));
    MetalBuf d_x16 = ctx.alloc_shared(32 * kNIn * sizeof(uint16_t), true);
    MetalBuf d_y = ctx.alloc_shared(kT * kNOut * sizeof(float), true);
    MetalBuf d_deq = ctx.alloc_shared(static_cast<size_t>(kNIn) * kNOut * sizeof(float), true);
    bool all_ok = true;
    for (const RpType& t : kRpTypes) {
        TestMat m = make_test_mat(ctx, t, kNIn, kNOut, rng);
        const uint32_t ne = kNIn * kNOut;
        const float sc = 1.0f;
        MatArgs a{kNIn, kNOut, 1, m.row_bytes, kNIn, kNOut, 1.0f, 0};
        ctx.begin_cmd();
        id<MTLComputeCommandEncoder> enc = ctx.encoder();
        [enc setComputePipelineState:MetalCtx::as_pso(ctx.get_pso_fc1("k_test_dequant_row", t.dst))];
        [enc setBuffer:MetalCtx::as_buf(m.buf) offset:0 atIndex:0];
        [enc setBuffer:MetalCtx::as_buf(d_deq) offset:0 atIndex:1];
        [enc setBytes:&ne length:sizeof(ne) atIndex:2];
        [enc setBytes:&sc length:sizeof(sc) atIndex:3];
        [enc setBuffer:MetalCtx::as_buf(ctx.iq_tables_buf()) offset:0 atIndex:4];
        [enc dispatchThreads:MTLSizeMake(ne / 8, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        [enc setComputePipelineState:MetalCtx::as_pso(ctx.get_pso_fc3("k_gemv_quant", t.dst, 0, 1))];
        [enc setBuffer:MetalCtx::as_buf(d_x) offset:0 atIndex:1];
        [enc setBuffer:MetalCtx::as_buf(d_y) offset:0 atIndex:2];
        [enc setBytes:&a length:sizeof(a) atIndex:3];
        [enc setThreadgroupMemoryLength:16 atIndex:0];
        [enc dispatchThreadgroups:MTLSizeMake((kNOut + 7) / 8, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        ctx.commit_and_wait();
        int bad = 0;
        for (size_t i = 0; i < m.w.size(); ++i) bad += static_cast<const float*>(d_deq.cpu_ptr)[i] != m.w[i];
        const double e1 = rel_err(m, static_cast<const float*>(d_y.cpu_ptr), h_x.data(), kNIn, kNOut, 1);

        a.n_tok = kT;
        F32ToF16Args fa{kNIn, kT, 32, kNIn};
        ctx.begin_cmd();
        enc = ctx.encoder();
        [enc setComputePipelineState:MetalCtx::as_pso(ctx.get_pso("k_f32_to_f16"))];
        [enc setBuffer:MetalCtx::as_buf(d_x) offset:0 atIndex:0];
        [enc setBuffer:MetalCtx::as_buf(d_x16) offset:0 atIndex:1];
        [enc setBytes:&fa length:sizeof(fa) atIndex:2];
        [enc dispatchThreads:MTLSizeMake(32 * (kNIn >> 2), 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [enc setComputePipelineState:MetalCtx::as_pso(ctx.get_pso_fc2("k_mm_16xN_sb256", t.dst, 16))];
        [enc setBuffer:MetalCtx::as_buf(m.buf) offset:0 atIndex:0];
        [enc setBuffer:MetalCtx::as_buf(d_x16) offset:0 atIndex:1];
        [enc setBuffer:MetalCtx::as_buf(d_y) offset:0 atIndex:2];
        [enc setBytes:&a length:sizeof(a) atIndex:3];
        [enc setBuffer:MetalCtx::as_buf(ctx.iq_tables_buf()) offset:0 atIndex:4];
        [enc setThreadgroupMemoryLength:32u * 40u * 2u atIndex:0];
        [enc dispatchThreadgroups:MTLSizeMake(kNOut / 16, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        ctx.commit_and_wait();
        const double e16 = rel_err(m, static_cast<const float*>(d_y.cpu_ptr), h_x.data(), kNIn, kNOut, kT);
        const bool ok = bad == 0 && e1 < 1e-6 && e16 < 1e-3;
        std::printf("[repack] %-8s -> %d: decode mismatches=%d g1=%.2e sb16=%.2e -> %s\n",
                    qtype_name(t.src), t.dst, bad, e1, e16, ok ? "PASS" : "FAIL");
        all_ok &= ok;
        ctx.free_buf(m.buf);
    }
    ctx.free_buf(d_x); ctx.free_buf(d_x16); ctx.free_buf(d_y); ctx.free_buf(d_deq);
    return all_ok;
}

// The layout k_gemv_fd reads: within 128 values, the 4-value pieces of sub-blocks 0-3 alternate.
int lane_order(int i) { return (i & ~127) + ((i >> 2) & 7) * 16 + ((i >> 5) & 3) * 4 + (i & 3); }

std::vector<float> to_lane_order(const std::vector<float>& x) {
    std::vector<float> y(x.size());
    for (size_t i = 0; i < x.size(); ++i) y[static_cast<size_t>(lane_order(static_cast<int>(i)))] = x[i];
    return y;
}

bool test_fd_gemv(MetalCtx& ctx) {
    constexpr int kNIn = 6656, kNOut = 128;
    std::mt19937 rng(5150);
    std::normal_distribution<float> xdist(0.0f, 1.0f);
    std::vector<float> h_x(kNIn);
    for (float& v : h_x) v = xdist(rng);
    MetalBuf d_x = ctx.upload_shared(to_lane_order(h_x).data(), h_x.size() * sizeof(float));
    MetalBuf d_y = ctx.alloc_shared(1056 * sizeof(float), true);
    MetalBuf d_yl = ctx.alloc_shared(kNOut * sizeof(float), true);
    bool all_ok = true;

    { // probe: half denormals survive, fd_iq4 rounds
        static constexpr int8_t kIq4[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};
        std::vector<uint16_t> bits(1024);
        for (int i = 0; i < 1024; ++i) bits[i] = static_cast<uint16_t>(i);
        MetalBuf d_b = ctx.upload_shared(bits.data(), bits.size() * sizeof(uint16_t));
        ctx.begin_cmd();
        id<MTLComputeCommandEncoder> enc = ctx.encoder();
        [enc setComputePipelineState:MetalCtx::as_pso(ctx.get_pso("k_fd_probe"))];
        [enc setBuffer:MetalCtx::as_buf(d_b) offset:0 atIndex:0];
        [enc setBuffer:MetalCtx::as_buf(d_y) offset:0 atIndex:1];
        [enc dispatchThreads:MTLSizeMake(1056, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        ctx.commit_and_wait();
        const float* v = static_cast<const float*>(d_y.cpu_ptr);
        int bad = 0;
        for (int i = 0; i < 1024; ++i) bad += v[i] != static_cast<float>(i);
        for (int i = 0; i < 32; ++i) bad += v[1024 + i] != static_cast<float>(kIq4[i & 15]);
        std::printf("[fd] probe mismatches=%d -> %s\n", bad, bad ? "FAIL" : "PASS");
        all_ok &= bad == 0;
        ctx.free_buf(d_b);
    }

    std::vector<TestMat> mats;
    for (const RpType& t : kFdTypes) {
        mats.push_back(make_test_mat(ctx, t, kNIn, kNOut, rng));
        const TestMat& m = mats.back();
        double worst = 0.0;
        for (int rows : {2, 4, 8}) {
            for (int sgs : {2, 4}) {
                std::memset(d_y.cpu_ptr, 0, kNOut * sizeof(float));
                MatArgs a{kNIn, kNOut, 1, m.row_bytes, kNIn, kNOut, 1.0f, 0};
                ctx.begin_cmd();
                id<MTLComputeCommandEncoder> enc = ctx.encoder();
                [enc setComputePipelineState:MetalCtx::as_pso(ctx.get_pso_fc3("k_gemv_fd", t.dst, 0, rows))];
                [enc setBuffer:MetalCtx::as_buf(m.buf) offset:0 atIndex:0];
                [enc setBuffer:MetalCtx::as_buf(d_x) offset:0 atIndex:1];
                [enc setBuffer:MetalCtx::as_buf(d_y) offset:0 atIndex:2];
                [enc setBytes:&a length:sizeof(a) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake((kNOut + rows * sgs - 1) / (rows * sgs), 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(sgs * 32, 1, 1)];
                ctx.commit_and_wait();
                worst = std::max(worst, rel_err(m, static_cast<const float*>(d_y.cpu_ptr), h_x.data(), kNIn, kNOut, 1));
            }
        }
        const bool ok = worst < 1e-7;
        std::printf("[fd] gemv qt=%d err=%.2e -> %s\n", t.dst, worst, ok ? "PASS" : "FAIL");
        all_ok &= ok;
    }

    for (float& v : h_x) v *= 0.02f; // keep the gates out of saturation
    std::memcpy(d_x.cpu_ptr, to_lane_order(h_x).data(), h_x.size() * sizeof(float));
    double worst = 0.0;
    bool lanes_ok = true;
    for (size_t g = 0; g < mats.size(); ++g) {
        for (size_t u = 0; u < mats.size(); ++u) {
            const int rows = ((g + u) & 1u) ? 2 : 4;
            SwigluMatArgs a{kNIn, kNOut, 1, mats[g].row_bytes, mats[u].row_bytes, kNIn, kNOut, 1.0f, 1.0f, 0};
            ctx.begin_cmd();
            id<MTLComputeCommandEncoder> enc = ctx.encoder();
            [enc setComputePipelineState:MetalCtx::as_pso(ctx.get_pso_fc3("k_gemv_swiglu_fd", kFdTypes[g].dst, kFdTypes[u].dst, rows))];
            [enc setBuffer:MetalCtx::as_buf(mats[g].buf) offset:0 atIndex:0];
            [enc setBuffer:MetalCtx::as_buf(mats[u].buf) offset:0 atIndex:1];
            [enc setBuffer:MetalCtx::as_buf(d_x) offset:0 atIndex:2];
            [enc setBuffer:MetalCtx::as_buf(d_y) offset:0 atIndex:3];
            [enc setBytes:&a length:sizeof(a) atIndex:4];
            [enc setBuffer:MetalCtx::as_buf(d_yl) offset:0 atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake((kNOut + 2 * rows - 1) / (2 * rows), 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
            ctx.commit_and_wait();
            double err = 0.0, mag = 0.0;
            for (int r = 0; r < kNOut; ++r) {
                double ag = 0.0, au = 0.0;
                for (int k = 0; k < kNIn; ++k) {
                    ag += static_cast<double>(mats[g].w[static_cast<size_t>(r) * kNIn + k]) * h_x[k];
                    au += static_cast<double>(mats[u].w[static_cast<size_t>(r) * kNIn + k]) * h_x[k];
                }
                const double ref = ag / (1.0 + std::exp(-ag)) * au;
                err = std::max(err, std::fabs(ref - static_cast<const float*>(d_y.cpu_ptr)[r]));
                lanes_ok &= static_cast<const float*>(d_yl.cpu_ptr)[lane_order(r)] == static_cast<const float*>(d_y.cpu_ptr)[r];
                mag = std::max(mag, std::fabs(ref));
            }
            worst = std::max(worst, err / mag);
        }
    }
    const bool ok = worst < 1e-5 && lanes_ok;
    std::printf("[fd] swiglu, all %zu type pairs: worst err=%.2e, lane-order copy %s -> %s\n", mats.size() * mats.size(), worst,
                lanes_ok ? "equal" : "DIFFERS", ok ? "PASS" : "FAIL");
    all_ok &= ok;
    for (TestMat& m : mats) ctx.free_buf(m.buf);
    ctx.free_buf(d_x); ctx.free_buf(d_y); ctx.free_buf(d_yl);
    return all_ok;
}

// The other kernels that write a matrix input twice: both copies hold the same values, and the plain one is what the
// kernel computes without the second.
bool test_lane_copies(MetalCtx& ctx) {
    constexpr int kH = 6656, kQ = 4096;
    std::mt19937 rng(808);
    std::normal_distribution<float> dist(0.0f, 1.0f);
    auto rnd = [&](int n) {
        std::vector<float> v(static_cast<size_t>(n));
        for (float& x : v) x = dist(rng);
        return v;
    };
    bool all_ok = true;
    auto check = [&](const char* name, const std::vector<float>& want, const MetalBuf& plain, const MetalBuf& lanes) {
        int bad = 0;
        for (int i = 0; i < static_cast<int>(want.size()); ++i) {
            bad += static_cast<const float*>(plain.cpu_ptr)[i] != want[static_cast<size_t>(i)];
            bad += static_cast<const float*>(lanes.cpu_ptr)[lane_order(i)] != want[static_cast<size_t>(i)];
        }
        std::printf("[fd] %s: mismatches=%d -> %s\n", name, bad, bad ? "FAIL" : "PASS");
        all_ok &= bad == 0;
    };
    auto run = [&](const char* fn, const std::vector<const MetalBuf*>& bufs, const void* args, size_t args_len, int args_at, MTLSize threads) {
        ctx.begin_cmd();
        id<MTLComputeCommandEncoder> enc = ctx.encoder();
        [enc setComputePipelineState:MetalCtx::as_pso(ctx.get_pso(fn))];
        for (size_t i = 0; i < bufs.size(); ++i) if (bufs[i]) [enc setBuffer:MetalCtx::as_buf(*bufs[i]) offset:0 atIndex:i];
        if (args) [enc setBytes:args length:args_len atIndex:static_cast<NSUInteger>(args_at)];
        [enc dispatchThreads:threads threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        ctx.commit_and_wait();
    };
    MetalBuf out = ctx.alloc_shared(kH * sizeof(float), true), lanes = ctx.alloc_shared(kH * sizeof(float), true);

    const std::vector<float> x = rnd(kH);
    MetalBuf d_x = ctx.upload_shared(x.data(), kH * sizeof(float));
    run("k_lane_copy", {&d_x, &lanes}, nullptr, 0, 0, MTLSizeMake(kH / 4, 1, 1));
    check("k_lane_copy", x, d_x, lanes);

    const std::vector<float> att = rnd(kQ), gate = rnd(kQ);
    MetalBuf d_a = ctx.upload_shared(att.data(), kQ * sizeof(float)), d_b = ctx.upload_shared(att.data(), kQ * sizeof(float));
    MetalBuf d_g = ctx.upload_shared(gate.data(), kQ * sizeof(float));
    const uint32_t n4 = kQ / 4;
    run("k_attn_gate_mul", {&d_a, &d_g}, &n4, sizeof(n4), 2, MTLSizeMake(kQ / 4, 1, 1));
    run("k_attn_gate_mul_lanes", {&d_b, &d_g, &lanes}, nullptr, 0, 0, MTLSizeMake(kQ / 4, 1, 1));
    const float* pa = static_cast<const float*>(d_a.cpu_ptr);
    check("k_attn_gate_mul_lanes", std::vector<float>(pa, pa + kQ), d_b, lanes);

    const std::vector<float> branch = rnd(kH), w1 = rnd(kH), w2 = rnd(kH);
    MetalBuf d_r1 = ctx.upload_shared(x.data(), kH * sizeof(float)), d_r2 = ctx.upload_shared(x.data(), kH * sizeof(float));
    MetalBuf d_br = ctx.upload_shared(branch.data(), kH * sizeof(float));
    MetalBuf d_w1 = ctx.upload_shared(w1.data(), kH * sizeof(float)), d_w2 = ctx.upload_shared(w2.data(), kH * sizeof(float));
    MetalBuf ref = ctx.alloc_shared(kH * sizeof(float), true);
    struct { uint32_t n; float post_eps, pre_eps; uint32_t next; } ra{kH, 1e-8f, 1e-5f, 1u};
    run("k_residual_rmsnorm", {&d_r1, &d_br, &d_w1, &d_w2, &ref, nullptr, &ref}, &ra, sizeof(ra), 5, MTLSizeMake(256, 1, 1));
    ra.next = 3u;
    run("k_residual_rmsnorm", {&d_r2, &d_br, &d_w1, &d_w2, &out, nullptr, &lanes}, &ra, sizeof(ra), 5, MTLSizeMake(256, 1, 1));
    const float* pr = static_cast<const float*>(ref.cpu_ptr);
    check("k_residual_rmsnorm with lane copy", std::vector<float>(pr, pr + kH), out, lanes);

    for (MetalBuf* b : {&out, &lanes, &d_x, &d_a, &d_b, &d_g, &d_r1, &d_r2, &d_br, &d_w1, &d_w2, &ref}) ctx.free_buf(*b);
    return all_ok;
}

bool test_dflash_selector(MetalCtx& ctx) {
    constexpr int kVocab = 1024, kRank = 256, kSteps = 15;
    std::mt19937 rng(999);
    std::uniform_real_distribution<float> fdist(-1.0f, 1.0f);
    std::uniform_int_distribution<int> vdist(0, kVocab - 1);

    std::vector<uint16_t> pred(kVocab * kRank), succ(kVocab * kRank);
    for (auto& x : pred) x = f32_to_bf16_rne(fdist(rng));
    for (auto& x : succ) x = f32_to_bf16_rne(fdist(rng));

    std::vector<CpuDraftCand> cands(kSteps * 16);
    std::vector<uint8_t> cnt(kSteps, 16);
    std::vector<float> gate(kSteps * kRank);
    for (auto& c : cands) { c.score = fdist(rng) * 3.0f; c.id = vdist(rng); }
    for (auto& g : gate) g = fdist(rng);

    int32_t cpu_ids[16] = {};
    cpu_dflash_selector_chain15(pred.data(), succ.data(), cands.data(), gate.data(), cpu_ids, nullptr, 42, kRank, kVocab, cnt.data());

    MetalBuf d_pred = ctx.upload_shared(pred.data(), pred.size() * sizeof(uint16_t));
    MetalBuf d_succ = ctx.upload_shared(succ.data(), succ.size() * sizeof(uint16_t));
    MetalBuf d_cands = ctx.upload_shared(cands.data(), cands.size() * sizeof(CpuDraftCand));
    MetalBuf d_gate = ctx.upload_shared(gate.data(), gate.size() * sizeof(float));
    MetalBuf d_cnt = ctx.upload_shared(cnt.data(), cnt.size());
    MetalBuf d_out = ctx.alloc_shared(16 * sizeof(int32_t), true);

    SelectorArgs sa{kRank, kVocab, kSteps, 42};
    ctx.begin_cmd();
    id<MTLComputeCommandEncoder> enc = ctx.encoder();
    id<MTLComputePipelineState> pso = MetalCtx::as_pso(ctx.get_pso("k_dflash_selector_chain15"));
    [enc setComputePipelineState:pso];
    [enc setBuffer:MetalCtx::as_buf(d_pred) offset:0 atIndex:0];
    [enc setBuffer:MetalCtx::as_buf(d_succ) offset:0 atIndex:1];
    [enc setBuffer:MetalCtx::as_buf(d_cands) offset:0 atIndex:2];
    [enc setBuffer:MetalCtx::as_buf(d_gate) offset:0 atIndex:3];
    [enc setBuffer:MetalCtx::as_buf(d_cnt) offset:0 atIndex:4];
    [enc setBuffer:MetalCtx::as_buf(d_out) offset:0 atIndex:5];
    [enc setBytes:&sa length:sizeof(sa) atIndex:6];
    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(512, 1, 1)];
    ctx.commit_and_wait();

    const int32_t* gpu_ids = static_cast<const int32_t*>(d_out.cpu_ptr);
    bool match = true;
    for (int i = 0; i < 16; ++i) {
        if (cpu_ids[i] != gpu_ids[i]) match = false;
    }
    std::printf("[selector] GPU vs CPU chain15 bit-exact -> %s\n", match ? "PASS" : "FAIL");
    ctx.free_buf(d_pred); ctx.free_buf(d_succ); ctx.free_buf(d_cands);
    ctx.free_buf(d_gate); ctx.free_buf(d_cnt); ctx.free_buf(d_out);
    return match;
}

bool test_flash_attn_prefill_noncausal(MetalCtx& ctx) {
    constexpr int kT = 16, kH = 32, kKV = 8, kD = 128;
    constexpr int kSw = 2048, kCap = 2064, kPos0 = 5000;
    const float scale = 1.0f / std::sqrt(static_cast<float>(kD));

    std::mt19937 rng(2026);
    std::uniform_real_distribution<float> dist(-0.4f, 0.4f);

    std::vector<float> h_q(kT * kH * kD);
    for (float& v : h_q) v = dist(rng);

    const size_t kv_elems = static_cast<size_t>(kCap) * kKV * kD;
    std::vector<__fp16> h_k(kv_elems), h_v(kv_elems);
    for (size_t i = 0; i < kv_elems; ++i) {
        h_k[i] = static_cast<__fp16>(dist(rng));
        h_v[i] = static_cast<__fp16>(dist(rng));
    }

    MetalBuf d_q = ctx.upload_shared(h_q.data(), h_q.size() * sizeof(float));
    MetalBuf d_k = ctx.upload_shared(h_k.data(), h_k.size() * sizeof(__fp16));
    MetalBuf d_v = ctx.upload_shared(h_v.data(), h_v.size() * sizeof(__fp16));
    MetalBuf d_o = ctx.alloc_shared(h_q.size() * sizeof(float), true);

    AttnArgs a{kPos0, kT, kH, kKV, kD, kSw, kCap, 0u, scale, 0u, 1u, 0u};
    ctx.begin_cmd();
    {
        id<MTLComputeCommandEncoder> enc = ctx.encoder();
        id<MTLComputePipelineState> pso = MetalCtx::as_pso(ctx.get_pso("k_flash_attn_prefill"));
        [enc setComputePipelineState:pso];
        [enc setBuffer:MetalCtx::as_buf(d_q) offset:0 atIndex:0];
        [enc setBuffer:MetalCtx::as_buf(d_k) offset:0 atIndex:1];
        [enc setBuffer:MetalCtx::as_buf(d_v) offset:0 atIndex:2];
        [enc setBuffer:MetalCtx::as_buf(d_o) offset:0 atIndex:3];
        [enc setBytes:&a length:sizeof(a) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(kH / 4, (kT + 3) / 4, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }
    ctx.commit_and_wait();

    const float* go = static_cast<const float*>(d_o.cpu_ptr);
    const int k_beg = kPos0 - kSw;
    const int k_end = kPos0;
    float max_err = 0.0f;
    for (int row : {0, 4, 8, 12, 15}) {
        for (int h : {0, 15, 31}) {
            const int kvh = h / (kH / kKV);
            const float* qr = h_q.data() + (row * kH + h) * kD;
            double m = -1e300;
            std::vector<double> sc(kSw);
            for (int t = k_beg; t < k_end; ++t) {
                const int phys = t % kCap;
                const __fp16* kr = h_k.data() + (static_cast<size_t>(phys) * kKV + kvh) * kD;
                double dot = 0.0;
                for (int d = 0; d < kD; ++d) dot += static_cast<double>(qr[d]) * static_cast<double>(kr[d]);
                dot *= scale;
                sc[t - k_beg] = dot;
                if (dot > m) m = dot;
            }
            double l = 0.0;
            std::vector<double> o(kD, 0.0);
            for (int t = k_beg; t < k_end; ++t) {
                const double w = std::exp(sc[t - k_beg] - m);
                l += w;
                const int phys = t % kCap;
                const __fp16* vr = h_v.data() + (static_cast<size_t>(phys) * kKV + kvh) * kD;
                for (int d = 0; d < kD; ++d) o[d] += w * static_cast<double>(vr[d]);
            }
            const float* out_r = go + (row * kH + h) * kD;
            for (int d = 0; d < kD; ++d) {
                max_err = std::max(max_err, std::fabs(out_r[d] - static_cast<float>(o[d] / l)));
            }
        }
    }
    const bool ok = (max_err < 1e-4f);
    std::printf("[attn] k_flash_attn_prefill non-causal pos0=%d max_err=%.2e -> %s\n", kPos0, max_err, ok ? "PASS" : "FAIL");
    ctx.free_buf(d_q); ctx.free_buf(d_k); ctx.free_buf(d_v); ctx.free_buf(d_o);
    return ok;
}

bool test_splitk_attention(MetalCtx& ctx) {
    constexpr int kH = 32, kD = 128, kCap = 4096, kMaxT = 15, kMaxSplits = 32;
    const float scale = 1.0f / std::sqrt(static_cast<float>(kD));
    std::mt19937 rng(77);
    std::normal_distribution<float> dist(0.0f, 1.0f);
    std::vector<float> h_q(static_cast<size_t>(kMaxT) * kH * kD);
    for (float& v : h_q) v = dist(rng);
    // KV cells of the widest case (8 KV heads); each case reads its own n_kv out of the same bytes.
    const size_t kv_floats = static_cast<size_t>(kCap) * 8 * kD;
    std::vector<__fp16> h_kv16[2];
    std::vector<uint8_t> h_kv8[2];
    for (int i = 0; i < 2; ++i) {
        h_kv16[i].resize(kv_floats);
        for (auto& v : h_kv16[i]) v = static_cast<__fp16>(dist(rng));
        h_kv8[i].resize(static_cast<size_t>(kCap) * (2 * kD + 16));
        for (int t = 0; t < kCap; ++t) {
            uint8_t* cell = h_kv8[i].data() + static_cast<size_t>(t) * (2 * kD + 16);
            for (int d = 0; d < 2 * kD; ++d) cell[d] = static_cast<uint8_t>(static_cast<int8_t>(static_cast<int>(rng() % 255u) - 127));
            for (int g = 0; g < 8; ++g) reinterpret_cast<__fp16*>(cell + 2 * kD)[g] = static_cast<__fp16>(0.01f + 0.002f * g);
        }
    }
    MetalBuf d_q = ctx.upload_shared(h_q.data(), h_q.size() * sizeof(float));
    MetalBuf d_16[2], d_8[2];
    for (int i = 0; i < 2; ++i) {
        d_16[i] = ctx.upload_shared(h_kv16[i].data(), h_kv16[i].size() * sizeof(__fp16));
        d_8[i] = ctx.upload_shared(h_kv8[i].data(), h_kv8[i].size());
    }
    const size_t parts = static_cast<size_t>(kMaxT) * kH * kMaxSplits;
    MetalBuf d_po = ctx.alloc_shared(parts * kD * sizeof(float));
    MetalBuf d_pm = ctx.alloc_shared(parts * sizeof(float));
    MetalBuf d_pl = ctx.alloc_shared(parts * sizeof(float));
    MetalBuf d_o = ctx.alloc_shared(h_q.size() * sizeof(float), true);

    struct Case { int pos0, T, n_kv, sw_win, kv_cap; uint32_t causal, q8, n_splits; };
    const Case cases[] = {
        {0, 1, 2, 2048, kCap, 1, 0, 2},   {1, 1, 2, 0, 0, 1, 1, 32},       {99, 1, 2, 2048, kCap, 1, 0, 2},
        {6000, 1, 2, 2048, kCap, 1, 0, 16}, {3000, 1, 2, 0, 0, 1, 1, 16},  {700, 4, 2, 2048, kCap, 1, 0, 8},
        {1500, 15, 2, 0, 0, 1, 1, 8},     {5000, 15, 8, 2048, 2064, 0, 0, 8},
    };
    bool all_ok = true;
    for (const Case& c : cases) {
        AttnArgs a{c.pos0, static_cast<uint32_t>(c.T), kH, static_cast<uint32_t>(c.n_kv), kD, c.sw_win, c.kv_cap,
                   c.causal, scale, c.q8, c.n_splits, 0u};
        ctx.begin_cmd();
        id<MTLComputeCommandEncoder> enc = ctx.encoder();
        [enc setComputePipelineState:MetalCtx::as_pso(ctx.get_pso("k_gqa_splitk_s1"))];
        [enc setBuffer:MetalCtx::as_buf(d_q) offset:0 atIndex:0];
        [enc setBuffer:MetalCtx::as_buf(c.q8 ? d_8[0] : d_16[0]) offset:0 atIndex:1];
        [enc setBuffer:MetalCtx::as_buf(c.q8 ? d_8[1] : d_16[1]) offset:0 atIndex:2];
        [enc setBuffer:MetalCtx::as_buf(d_po) offset:0 atIndex:3];
        [enc setBuffer:MetalCtx::as_buf(d_pm) offset:0 atIndex:4];
        [enc setBuffer:MetalCtx::as_buf(d_pl) offset:0 atIndex:5];
        [enc setBytes:&a length:sizeof(a) atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake(kH / 4, c.T, c.n_splits) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        [enc setComputePipelineState:MetalCtx::as_pso(ctx.get_pso("k_gqa_splitk_s2"))];
        [enc setBuffer:MetalCtx::as_buf(d_po) offset:0 atIndex:0];
        [enc setBuffer:MetalCtx::as_buf(d_pm) offset:0 atIndex:1];
        [enc setBuffer:MetalCtx::as_buf(d_pl) offset:0 atIndex:2];
        [enc setBuffer:MetalCtx::as_buf(d_o) offset:0 atIndex:3];
        [enc setBytes:&a length:sizeof(a) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(kH, c.T, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        ctx.commit_and_wait();

        auto kv_at = [&](int which, int t, int kvh, int d) -> double {
            const size_t phys = static_cast<size_t>(c.kv_cap > 0 ? t % c.kv_cap : t);
            if (!c.q8) return h_kv16[which][(phys * c.n_kv + kvh) * kD + d];
            const uint8_t* cell = h_kv8[which].data() + phys * (2 * kD + 16);
            const int e = kvh * kD + d;
            return static_cast<double>(static_cast<int8_t>(cell[e])) * static_cast<double>(reinterpret_cast<const __fp16*>(cell + 2 * kD)[e / 32]);
        };
        double worst = 0.0;
        for (int row = 0; row < c.T; row += std::max(1, c.T - 1)) {
            const int k_end = c.causal ? c.pos0 + row + 1 : c.pos0;
            const int k_beg = (c.sw_win > 0 && k_end > c.sw_win) ? k_end - c.sw_win : 0;
            for (int h : {0, 5, 17, 31}) {
                const int kvh = h / (kH / c.n_kv);
                std::vector<double> sc(static_cast<size_t>(k_end - k_beg)), o(kD, 0.0);
                double m = -1e300, l = 0.0;
                for (int t = k_beg; t < k_end; ++t) {
                    double dot = 0.0;
                    for (int d = 0; d < kD; ++d) dot += static_cast<double>(h_q[(static_cast<size_t>(row) * kH + h) * kD + d]) * kv_at(0, t, kvh, d);
                    sc[static_cast<size_t>(t - k_beg)] = dot * scale;
                    m = std::max(m, dot * scale);
                }
                for (int t = k_beg; t < k_end; ++t) {
                    const double p = std::exp(sc[static_cast<size_t>(t - k_beg)] - m);
                    l += p;
                    for (int d = 0; d < kD; ++d) o[d] += p * kv_at(1, t, kvh, d);
                }
                const float* got = static_cast<const float*>(d_o.cpu_ptr) + (static_cast<size_t>(row) * kH + h) * kD;
                for (int d = 0; d < kD; ++d) {
                    const double e = std::fabs(o[d] / l - got[d]);
                    worst = std::isfinite(got[d]) ? std::max(worst, e) : 1e9;
                }
            }
        }
        const bool ok = worst < 2e-6;
        std::printf("[attn] splitk pos0=%d T=%d n_kv=%d win=%d causal=%u q8=%u splits=%u err=%.2e -> %s\n",
                    c.pos0, c.T, c.n_kv, c.sw_win, c.causal, c.q8, c.n_splits, worst, ok ? "PASS" : "FAIL");
        all_ok &= ok;
    }
    ctx.free_buf(d_q); ctx.free_buf(d_po); ctx.free_buf(d_pm); ctx.free_buf(d_pl); ctx.free_buf(d_o);
    for (int i = 0; i < 2; ++i) { ctx.free_buf(d_16[i]); ctx.free_buf(d_8[i]); }
    return all_ok;
}

} // namespace

int main() {
    MetalCtx ctx;
    bool ok = true;
    ok &= test_all_25_quants(ctx);
    ok &= test_mixed_swiglu(ctx);
    ok &= test_repacked_formats(ctx);
    ok &= test_fd_gemv(ctx);
    ok &= test_lane_copies(ctx);
    ok &= test_dflash_selector(ctx);
    ok &= test_flash_attn_prefill_noncausal(ctx);
    ok &= test_splitk_attention(ctx);
    std::printf("=== GLIMMER_METAL_TESTS: %s ===\n", ok ? "ALL PASS" : "FAILED");
    return ok ? 0 : 1;
}
