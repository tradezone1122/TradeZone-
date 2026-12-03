/* VOID ZERO — S4 reference kernels (see vz_ops2.c). Return 0, -1 bad arguments, -2 out of memory, -3 non-finite state. */
#ifndef VZ_OPS2_H
#define VZ_OPS2_H
#include <stdint.h>
int vz_linattn(int H, int dk, int dv, int mode, float *S, const float *q, const float *k, const float *v,
               const float *g, const float *beta, int T, float *o);
int vz_mla(int H, int dn, int dr, int dv, int r, const float *q, const float *c, const float *kr, const float *Wuk,
           const float *Wuv, int pos, int T, float scale, float *out);
int vz_dsa_select(int HI, int dI, const float *qI, const float *wI, const float *kI, int pos, int T, int topk,
                  int32_t *sel, int32_t *nsel);
int vz_sparse_attend(int nh, int nkv, int hd, const float *q, const float *K, const float *V, const int32_t *sel,
                     const int32_t *nsel, int topk, int T, float *out);
int vz_route_sigmoid(int T, int E, int k, const float *logits, const float *bias, int n_group, int topk_group, int norm,
                     float scale, int32_t *ids, float *w);
#endif
