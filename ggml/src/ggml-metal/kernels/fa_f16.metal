#include "common.h"
#include "dequantize.h"
#include "fa_common.metal"

// TODO: this is quite ugly. in the future these types will be hardcoded in the kernel, but for now keep them as
//       template to be able to explore different combinations

#define FA_TYPES \
    half,  \
    half,  \
    half,  \
    float, \
    float, \
    float

#define FA_TYPES_BF \
    bfloat, \
    bfloat, \
    bfloat, \
    float,  \
    float,  \
    bfloat

typedef decltype(kernel_flash_attn_ext<FA_TYPES, half4x4, 1, dequantize_f16, half4x4, 1, dequantize_f16, 64, 64>) flash_attn_ext_t;

template [[host_name("kernel_flash_attn_ext_f16_dk32_dv32"  )]]  kernel flash_attn_ext_t kernel_flash_attn_ext<FA_TYPES,    half4x4,    1, dequantize_f16,  half4x4,    1, dequantize_f16,  32,  32>;
template [[host_name("kernel_flash_attn_ext_f16_dk40_dv40"  )]]  kernel flash_attn_ext_t kernel_flash_attn_ext<FA_TYPES,    half4x4,    1, dequantize_f16,  half4x4,    1, dequantize_f16,  40,  40>;
template [[host_name("kernel_flash_attn_ext_f16_dk48_dv48"  )]]  kernel flash_attn_ext_t kernel_flash_attn_ext<FA_TYPES,    half4x4,    1, dequantize_f16,  half4x4,    1, dequantize_f16,  48,  48>;
template [[host_name("kernel_flash_attn_ext_f16_dk64_dv64"  )]]  kernel flash_attn_ext_t kernel_flash_attn_ext<FA_TYPES,    half4x4,    1, dequantize_f16,  half4x4,    1, dequantize_f16,  64,  64>;
template [[host_name("kernel_flash_attn_ext_f16_dk72_dv72"  )]]  kernel flash_attn_ext_t kernel_flash_attn_ext<FA_TYPES,    half4x4,    1, dequantize_f16,  half4x4,    1, dequantize_f16,  72,  72>;
template [[host_name("kernel_flash_attn_ext_f16_dk80_dv80"  )]]  kernel flash_attn_ext_t kernel_flash_attn_ext<FA_TYPES,    half4x4,    1, dequantize_f16,  half4x4,    1, dequantize_f16,  80,  80>;
template [[host_name("kernel_flash_attn_ext_f16_dk96_dv96"  )]]  kernel flash_attn_ext_t kernel_flash_attn_ext<FA_TYPES,    half4x4,    1, dequantize_f16,  half4x4,    1, dequantize_f16,  96,  96>;
template [[host_name("kernel_flash_attn_ext_f16_dk96_dv64"  )]]  kernel flash_attn_ext_t kernel_flash_attn_ext<FA_TYPES,    half4x4,    1, dequantize_f16,  half4x4,    1, dequantize_f16,  96,  64>;
template [[host_name("kernel_flash_attn_ext_f16_dk112_dv112")]]  kernel flash_attn_ext_t kernel_flash_attn_ext<FA_TYPES,    half4x4,    1, dequantize_f16,  half4x4,    1, dequantize_f16,  112, 112>;
template [[host_name("kernel_flash_attn_ext_f16_dk128_dv128")]]  kernel flash_attn_ext_t kernel_flash_attn_ext<FA_TYPES,    half4x4,    1, dequantize_f16,  half4x4,    1, dequantize_f16,  128, 128>;
template [[host_name("kernel_flash_attn_ext_f16_dk128_dv96" )]]  kernel flash_attn_ext_t kernel_flash_attn_ext<FA_TYPES,    half4x4,    1, dequantize_f16,  half4x4,    1, dequantize_f16,  128, 96>;
template [[host_name("kernel_flash_attn_ext_f16_dk192_dv192")]]  kernel flash_attn_ext_t kernel_flash_attn_ext<FA_TYPES,    half4x4,    1, dequantize_f16,  half4x4,    1, dequantize_f16,  192, 192>;
template [[host_name("kernel_flash_attn_ext_f16_dk192_dv128")]]  kernel flash_attn_ext_t kernel_flash_attn_ext<FA_TYPES,    half4x4,    1, dequantize_f16,  half4x4,    1, dequantize_f16,  192, 128>;
template [[host_name("kernel_flash_attn_ext_f16_dk256_dv256")]]  kernel flash_attn_ext_t kernel_flash_attn_ext<FA_TYPES,    half4x4,    1, dequantize_f16,  half4x4,    1, dequantize_f16,  256, 256>;
template [[host_name("kernel_flash_attn_ext_f16_dk320_dv256")]]  kernel flash_attn_ext_t kernel_flash_attn_ext<FA_TYPES,    half4x4,    1, dequantize_f16,  half4x4,    1, dequantize_f16,  320, 256>;
template [[host_name("kernel_flash_attn_ext_f16_dk512_dv512")]]  kernel flash_attn_ext_t kernel_flash_attn_ext<FA_TYPES,    half4x4,    1, dequantize_f16,  half4x4,    1, dequantize_f16,  512, 512>;
template [[host_name("kernel_flash_attn_ext_f16_dk576_dv512")]]  kernel flash_attn_ext_t kernel_flash_attn_ext<FA_TYPES,    half4x4,    1, dequantize_f16,  half4x4,    1, dequantize_f16,  576, 512>;

#if defined(GGML_METAL_HAS_BF16)
template [[host_name("kernel_flash_attn_ext_bf16_dk32_dv32"  )]] kernel flash_attn_ext_t kernel_flash_attn_ext<FA_TYPES_BF, bfloat4x4,  1, dequantize_bf16, bfloat4x4,  1, dequantize_bf16, 32,  32>;
template [[host_name("kernel_flash_attn_ext_bf16_dk40_dv40"  )]] kernel flash_attn_ext_t kernel_flash_attn_ext<FA_TYPES_BF, bfloat4x4,  1, dequantize_bf16, bfloat4x4,  1, dequantize_bf16, 40,  40>;
template [[host_name("kernel_flash_attn_ext_bf16_dk48_dv48"  )]] kernel flash_attn_ext_t kernel_flash_attn_ext<FA_TYPES_BF, bfloat4x4,  1, dequantize_bf16, bfloat4x4,  1, dequantize_bf16, 48,  48>;
template [[host_name("kernel_flash_attn_ext_bf16_dk64_dv64"  )]] kernel flash_attn_ext_t kernel_flash_attn_ext<FA_TYPES_BF, bfloat4x4,  1, dequantize_bf16, bfloat4x4,  1, dequantize_bf16, 64,  64>;
template [[host_name("kernel_flash_attn_ext_bf16_dk72_dv72"  )]] kernel flash_attn_ext_t kernel_flash_attn_ext<FA_TYPES_BF, bfloat4x4,  1, dequantize_bf16, bfloat4x4,  1, dequantize_bf16, 72,  72>;
template [[host_name("kernel_flash_attn_ext_bf16_dk80_dv80"  )]] kernel flash_attn_ext_t kernel_flash_attn_ext<FA_TYPES_BF, bfloat4x4,  1, dequantize_bf16, bfloat4x4,  1, dequantize_bf16, 80,  80>;
template [[host_name("kernel_flash_attn_ext_bf16_dk96_dv96"  )]] kernel flash_attn_ext_t kernel_flash_attn_ext<FA_TYPES_BF, bfloat4x4,  1, dequantize_bf16, bfloat4x4,  1, dequantize_bf16, 96,  96>;
template [[host_name("kernel_flash_attn_ext_bf16_dk96_dv64"  )]] kernel flash_attn_ext_t kernel_flash_attn_ext<FA_TYPES_BF, bfloat4x4,  1, dequantize_bf16, bfloat4x4,  1, dequantize_bf16, 96,  64>;
template [[host_name("kernel_flash_attn_ext_bf16_dk112_dv112")]] kernel flash_attn_ext_t kernel_flash_attn_ext<FA_TYPES_BF, bfloat4x4,  1, dequantize_bf16, bfloat4x4,  1, dequantize_bf16, 112, 112>;
template [[host_name("kernel_flash_attn_ext_bf16_dk128_dv128")]] kernel flash_attn_ext_t kernel_flash_attn_ext<FA_TYPES_BF, bfloat4x4,  1, dequantize_bf16, bfloat4x4,  1, dequantize_bf16, 128, 128>;
template [[host_name("kernel_flash_attn_ext_bf16_dk128_dv96" )]] kernel flash_attn_ext_t kernel_flash_attn_ext<FA_TYPES_BF, bfloat4x4,  1, dequantize_bf16, bfloat4x4,  1, dequantize_bf16, 128, 96>;
template [[host_name("kernel_flash_attn_ext_bf16_dk192_dv192")]] kernel flash_attn_ext_t kernel_flash_attn_ext<FA_TYPES_BF, bfloat4x4,  1, dequantize_bf16, bfloat4x4,  1, dequantize_bf16, 192, 192>;
template [[host_name("kernel_flash_attn_ext_bf16_dk192_dv128")]] kernel flash_attn_ext_t kernel_flash_attn_ext<FA_TYPES_BF, bfloat4x4,  1, dequantize_bf16, bfloat4x4,  1, dequantize_bf16, 192, 128>;
template [[host_name("kernel_flash_attn_ext_bf16_dk256_dv256")]] kernel flash_attn_ext_t kernel_flash_attn_ext<FA_TYPES_BF, bfloat4x4,  1, dequantize_bf16, bfloat4x4,  1, dequantize_bf16, 256, 256>;
template [[host_name("kernel_flash_attn_ext_bf16_dk320_dv256")]] kernel flash_attn_ext_t kernel_flash_attn_ext<FA_TYPES_BF, bfloat4x4,  1, dequantize_bf16, bfloat4x4,  1, dequantize_bf16, 320, 256>;
template [[host_name("kernel_flash_attn_ext_bf16_dk512_dv512")]] kernel flash_attn_ext_t kernel_flash_attn_ext<FA_TYPES_BF, bfloat4x4,  1, dequantize_bf16, bfloat4x4,  1, dequantize_bf16, 512, 512>;
template [[host_name("kernel_flash_attn_ext_bf16_dk576_dv512")]] kernel flash_attn_ext_t kernel_flash_attn_ext<FA_TYPES_BF, bfloat4x4,  1, dequantize_bf16, bfloat4x4,  1, dequantize_bf16, 576, 512>;
#endif

#undef FA_TYPES
#undef FA_TYPES_BF

// compact sparse flash attention for GQA-8: one threadgroup per token and KV head, the 8 query heads are the MMA rows and share one K/V gather
// sinks are not handled here; the host keeps those ops on the vec kernel

static inline void flash_attn_ext_sparse_mma_gather(
        device const char * src,
        uint64_t nb11,
        threadgroup half * skv,
        threadgroup const int * sidx,
        ushort tiisg,
        ushort sgitg) {
    // one simdgroup per row: 32 lanes x 16 bytes cover one 256 half row, padding rows are zero
    FOR_UNROLL (short i = 0; i < 8; ++i) {
        const short row = i*4 + sgitg;
        const int   id  = sidx[row];

        threadgroup uint4 * dst = (threadgroup uint4 *) (skv + row*256);

        dst[tiisg] = id >= 0 ? ((device const uint4 *) (src + (uint64_t) id*nb11))[tiisg] : uint4(0);
    }
}

kernel void kernel_flash_attn_ext_sparse_mma_f16_dk256_dv256(
        constant ggml_metal_kargs_flash_attn_ext_vec & args,
        device const char * q,
        device const char * k,
        device const char * v,
        device       char * dst,
        device const char * idx,
        threadgroup  half * shmem [[threadgroup(0)]],
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort  tiisg[[thread_index_in_simdgroup]],
        ushort  sgitg[[simdgroup_index_in_threadgroup]]) {
    constexpr short DK = 256;
    constexpr short DV = 256;
    constexpr short NK = 32; // selected rows per tile

    // head-major grid: tokens of one KV head are adjacent threadgroups
    const int iq1  = tgpig[0] % args.ne01;
    const int ikv2 = (tgpig[0]/args.ne01) % args.ne_12_2;
    const int iq3  = tgpig[0]/(args.ne01*args.ne_12_2);
    const int iq2  = ikv2*8;
    const int ikv3 = iq3/(args.ne03/args.ne_12_3);

    threadgroup half  * sq    = shmem;                                        // 8 x DK half
    threadgroup half  * skv   = sq + 8*DK;                                    // NK x DK half, K then V
    threadgroup float * ss    = (threadgroup float *) (skv + NK*DK);          // 8 x NK float, scores then P
    threadgroup int   * sidx  = (threadgroup int *)   (ss + 8*NK);            // NK int
    threadgroup float * sms   = (threadgroup float *) (sidx + NK);            // 8 float
    threadgroup float * ssum  = sms + 8;                                      // 8 float

    q += iq1*args.nb01 + iq2*args.nb02 + iq3*args.nb03;
    k += ikv2*args.nb12 + ikv3*args.nb13;
    v += ikv2*args.nb22 + ikv3*args.nb23;

    // compact indices are contiguous; nb3x are not set for src[8]
    device const int * pidx = (device const int *) idx +
        ((int64_t) (iq3%args.ne33)*args.ne32 + (iq2%args.ne32))*args.ne31*args.n_kv_max_padded + (int64_t) (iq1%args.ne31)*args.n_kv_max_padded;

    // Q to shared memory as half, as in the dense and vec kernels
    FOR_UNROLL (short i = 0; i < 2; ++i) {
        const short h = i*4 + sgitg;

        device const float4 * q4  = (device const float4 *) (q + h*args.nb02);
        threadgroup  half4  * sq4 = (threadgroup half4 *) (sq + h*DK);

        sq4[tiisg]      = (half4) q4[tiisg];
        sq4[32 + tiisg] = (half4) q4[32 + tiisg];
    }

    simdgroup_float8x8 lo[8];

    FOR_UNROLL (short i = 0; i < 8; ++i) {
        lo[i] = make_filled_simdgroup_matrix<float, 8>(0.0f);
    }

    float M[2] = { -FLT_MAX/2, -FLT_MAX/2 };
    float S[2] = { 0.0f, 0.0f };

    for (int ic = 0; ic < args.n_kv_max_padded; ic += NK) {
        // the list is an ascending prefix followed by -1 padding
        if (pidx[ic] < 0) {
            break;
        }

        if (sgitg == 0) {
            sidx[tiisg] = pidx[ic + tiisg];
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        flash_attn_ext_sparse_mma_gather(k, args.nb11, skv, sidx, tiisg, sgitg);

        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Q*K^T: each simdgroup takes 8 selected rows
        {
            simdgroup_float8x8 mqk = make_filled_simdgroup_matrix<float, 8>(0.0f);

            threadgroup const half * pk = skv + sgitg*8*DK;

            FOR_UNROLL (short i = 0; i < DK/16; ++i) {
                simdgroup_half8x8 mq[2];
                simdgroup_half8x8 mk[2];

                simdgroup_barrier(mem_flags::mem_none);

                simdgroup_load(mq[0], sq + 16*i + 0, DK);
                simdgroup_load(mq[1], sq + 16*i + 8, DK);
                simdgroup_load(mk[0], pk + 16*i + 0, DK, 0, true);
                simdgroup_load(mk[1], pk + 16*i + 8, DK, 0, true);

                simdgroup_barrier(mem_flags::mem_none);

                simdgroup_multiply_accumulate(mqk, mq[0], mk[0], mqk);
                simdgroup_multiply_accumulate(mqk, mq[1], mk[1], mqk);
            }

            simdgroup_store(mqk, ss + sgitg*8, NK, 0, false);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        flash_attn_ext_sparse_mma_gather(v, args.nb21, skv, sidx, tiisg, sgitg);

        // online softmax in float: each simdgroup takes 2 heads, one lane per selected row
        FOR_UNROLL (short jj = 0; jj < 2; ++jj) {
            const short h = 2*sgitg + jj;

            float s = ss[h*NK + tiisg];

            if (sidx[tiisg] < 0) {
                s = -FLT_MAX/2;
            } else {
                s *= args.scale;

                if (args.logit_softcap != 0.0f) {
                    s = args.logit_softcap*precise::tanh(s);
                }
            }

            const float m = M[jj];

            M[jj] = simd_max(max(M[jj], s));

            const float ms = exp(m - M[jj]);
            const float p  = exp(s - M[jj]);

            S[jj] = S[jj]*ms + simd_sum(p);

            ss[h*NK + tiisg] = p;

            if (tiisg == 0) {
                sms[h] = ms;
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        // rescale the output fragments by the row each lane holds
        {
            const float ms = sms[simdgroup_matrix_lane_row(tiisg)];

            FOR_UNROLL (short i = 0; i < 8; ++i) {
                lo[i].thread_elements()[0] *= ms;
                lo[i].thread_elements()[1] *= ms;
            }
        }

        // O = O + P*V with float P: each simdgroup takes 64 of the DV columns
        FOR_UNROLL (short cc = 0; cc < NK/8; ++cc) {
            simdgroup_float8x8 mp;

            simdgroup_load(mp, ss + cc*8, NK, 0, false);

            FOR_UNROLL (short i = 0; i < 8; ++i) {
                simdgroup_half8x8 mv;

                simdgroup_load(mv, skv + cc*8*DV + i*32 + sgitg*8, DV, 0, false);
                simdgroup_multiply_accumulate(lo[i], mp, mv, lo[i]);
            }
        }
    }

    if (tiisg == 0) {
        ssum[2*sgitg + 0] = S[0];
        ssum[2*sgitg + 1] = S[1];
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    {
        const float sum   = ssum[simdgroup_matrix_lane_row(tiisg)];
        const float scale = sum == 0.0f ? 0.0f : 1.0f/sum;

        FOR_UNROLL (short i = 0; i < 8; ++i) {
            lo[i].thread_elements()[0] *= scale;
            lo[i].thread_elements()[1] *= scale;
        }
    }

    // dst is contiguous [DV, n_head, n_batch, n_stream]
    device float * pdst = (device float *) dst + ((uint64_t) iq3*args.ne2*args.ne1 + (uint64_t) iq1*args.ne1 + iq2)*DV;

    FOR_UNROLL (short i = 0; i < 8; ++i) {
        simdgroup_store(lo[i], pdst + i*32 + sgitg*8, DV, 0, false);
    }
}
