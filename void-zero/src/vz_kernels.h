/*
 * VOID ZERO — prototype compute kernels (VOID MATRIX ENGINE, v0).
 *
 * Two kernels operate on EXACTLY the same low-bit weights (same bytes per weight):
 *
 *   1. vz_mac_*  : conventional multiply-accumulate path. Each weight bit-plane is
 *                  expanded to bytes and multiplied against int8 activations with
 *                  AVX-512 VNNI (vpdpbusd). This is the "CPU does arithmetic" baseline.
 *
 *   2. vz_lut_*  : memory-lookup path ("compute by table lookup"). For every group of
 *                  4 activations, all 16 possible partial sums are precomputed once into
 *                  a table; the weights are then used only as ADDRESSES into those tables
 *                  (vpermb), so no weight x activation multiplication is ever performed.
 *                  Idea family: LUT-GEMM (Park et al. 2022), T-MAC (Wei et al. 2024).
 *                  The layout and kernel here are our own implementation.
 *
 * Weight quantisation (both kernels):  w = (q - c) * s_row,   q in [0, 2^nb - 1],
 * c = (2^nb - 1) / 2, so  y_r = s_r * ( sum_k q_rk x_k  -  c * sum_k x_k ).
 * sum_k q_rk x_k = sum_b 2^b * sum_k bit_b(q_rk) x_k   (bit-plane decomposition).
 */
#ifndef VZ_KERNELS_H
#define VZ_KERNELS_H
#include <stddef.h>
#include <stdint.h>

#define VZ_MAX_BITS 4

typedef struct {
    int M, K, nb;           /* rows, cols (K % 64 == 0, M % 16 == 0), bits per weight */
    float *scale;           /* [M] per-row scale */
    /* MAC layout: planes[r][b][K/64] as uint64 bitmaps */
    uint64_t *mac_bits;
    /* LUT layout: for row-tile t (16 rows), quad-group g (16 cols), plane b: 32 bytes of nibbles */
    uint8_t *lut_idx;
} vz_matrix;

/* bytes of weight payload per layout (identical for both): M*K*nb/8 */
size_t vz_weight_bytes(int M, int K, int nb);

/* build both layouts from integer codes q[M*K] (values 0..2^nb-1) */
void vz_matrix_init(vz_matrix *A, int M, int K, int nb, const uint8_t *q, const float *scale);
void vz_matrix_free(vz_matrix *A);

/* LUT layout can also wrap an externally owned buffer (e.g. streamed from storage) */
void vz_lut_pack(const uint8_t *q, int M, int K, int nb, uint8_t *out);

/* Y[B][M] = W * X[B][K] */
void vz_mac_gemm(const vz_matrix *A, const float *X, float *Y, int B);
void vz_lut_gemm_raw(const uint8_t *lut_idx, const float *scale, int M, int K, int nb,
                     const float *X, float *Y, int B);
static inline void vz_lut_gemm(const vz_matrix *A, const float *X, float *Y, int B) {
    vz_lut_gemm_raw(A->lut_idx, A->scale, A->M, A->K, A->nb, X, Y, B);
}

/* Strongest conventional 4-bit baseline: packed nibbles (cols 0..31 low, 32..63 high per
 * 32-byte chunk) unpacked to u8 and fed straight to vpdpbusd. Only for nb == 4. */
void vz_mac4n_pack(const uint8_t *q, int M, int K, uint8_t *out);
void vz_mac4n_gemm(const uint8_t *packed, const float *scale, int M, int K,
                   const float *X, float *Y, int B);

/* FP32 dense reference/baseline: W dequantised to float [M*K] */
void vz_f32_gemm(const float *W, int M, int K, const float *X, float *Y, int B);

#endif
