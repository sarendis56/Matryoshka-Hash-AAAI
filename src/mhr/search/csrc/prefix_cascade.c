// Nested-prefix cascade (single thread, AVX-512), query-blocked prefix scan.
// Layout of the one stored 32-byte code: first W 8-byte words as bit-planes (W x N uint64),
// remaining R = 32 - 8W bytes row-major (N x R). Same 32 B/doc.
#include <immintrin.h>
#include <stdint.h>
#include <stdlib.h>

static inline void heap_push(float *hs, int64_t *hi, int *n, int K, float s, int64_t id) {
  if (*n < K) { int i = (*n)++;
    while (i > 0) { int p = (i - 1) / 2; if (hs[p] <= s) break; hs[i] = hs[p]; hi[i] = hi[p]; i = p; }
    hs[i] = s; hi[i] = id; return; }
  if (s <= hs[0]) return;
  int i = 0;
  for (;;) { int l = 2*i+1, r = l+1, m = i; float ms = s;
    if (l < K && hs[l] < ms) { m = l; ms = hs[l]; } if (r < K && hs[r] < ms) m = r;
    if (m == i) break; hs[i] = hs[m]; hi[i] = hi[m]; i = m; }
  hs[i] = s; hi[i] = id;
}

static inline int64_t count_le(const uint8_t *dist, int64_t N, int t) {
  int64_t N64 = N / 64 * 64, c = 0; __m512i th = _mm512_set1_epi8((char)(t + 1));
  for (int64_t i = 0; i < N64; i += 64) c += __builtin_popcountll(_mm512_cmplt_epu8_mask(_mm512_loadu_si512(dist + i), th));
  for (int64_t i = N64; i < N; i++) c += dist[i] <= t;
  return c;
}

void cascade2(const uint64_t *planes, const uint8_t *rest, int64_t N, int W, const float *q, const uint64_t *qpre,
              int Q, int Kp, int K, int64_t *out_i, float *out_s) {
  const int R = 32 - 8 * W;
  enum { QB = 16, CH = 16384 };
  int64_t Np = (N + 63) / 64 * 64;
  uint8_t *distb = aligned_alloc(64, Np * QB);
  int64_t *cand = malloc(sizeof(int64_t) * (Kp + 64));
  float *lut = aligned_alloc(64, 32 * 256 * sizeof(float));
  float *hs = malloc(sizeof(float) * K); int64_t *hi = malloc(sizeof(int64_t) * K);
  int64_t Nv = N / 8 * 8, N64 = N / 64 * 64;
  const int S = 4096; int64_t step = N > S ? N / S : 1;
  int maxd = 64 * W;
  for (int qi = 0; qi < Q; qi++) {
    if (qi % QB == 0) {  // query-blocked scan: QB queries share each CH-document chunk of the prefix planes
      int nb = Q - qi < QB ? Q - qi : QB;
      for (int64_t c0 = 0; c0 < Nv; c0 += CH) {
        int64_t c1 = c0 + CH < Nv ? c0 + CH : Nv;
        for (int b = 0; b < nb; b++) {
          __m512i q0 = _mm512_set1_epi64(qpre[(qi + b) * W]);
          __m512i q1 = W > 1 ? _mm512_set1_epi64(qpre[(qi + b) * W + 1]) : _mm512_setzero_si512();
          uint8_t *db = distb + (int64_t)b * Np;
          for (int64_t i = c0; i < c1; i += 8) {
            __m512i d = _mm512_popcnt_epi64(_mm512_xor_si512(_mm512_loadu_si512(planes + i), q0));
            if (W > 1) d = _mm512_add_epi64(d, _mm512_popcnt_epi64(_mm512_xor_si512(_mm512_loadu_si512(planes + N + i), q1)));
            _mm_storel_epi64((__m128i *)(db + i), _mm512_cvtepi64_epi8(d));
          }
        }
      }
      for (int b = 0; b < nb; b++) for (int64_t i = Nv; i < N; i++) {
        int d = __builtin_popcountll(planes[i] ^ qpre[(qi + b) * W]);
        if (W > 1) d += __builtin_popcountll(planes[N + i] ^ qpre[(qi + b) * W + 1]);
        distb[(int64_t)b * Np + i] = (uint8_t)d;
      }
    }
    uint8_t *dist = distb + (int64_t)(qi % QB) * Np;
    // threshold: guess from a strided-sample histogram, then fix with exact counting passes
    int hist[129] = {0}; int64_t ns = 0;
    for (int64_t i = 0; i < N; i += step) { hist[dist[i]]++; ns++; }
    double want = (double)Kp / N * ns; int t = 0; double cum = 0;
    for (; t < maxd; t++) { cum += hist[t]; if (cum >= want) break; }
    if (count_le(dist, N, t) >= Kp) { while (t > 0 && count_le(dist, N, t - 1) >= Kp) t--; }
    else { do t++; while (t < maxd && count_le(dist, N, t) < Kp); }
    int nc = 0; __m512i tv = _mm512_set1_epi8((char)t);
    for (int64_t i = 0; i < N64; i += 64) {
      uint64_t m = _mm512_cmplt_epu8_mask(_mm512_loadu_si512(dist + i), tv);
      while (m) { cand[nc++] = i + __builtin_ctzll(m); m &= m - 1; }
    }
    for (int64_t i = N64; i < N; i++) if (dist[i] < t) cand[nc++] = i;
    for (int64_t i = 0; i < N64 && nc < Kp; i += 64) {
      uint64_t m = _mm512_cmpeq_epu8_mask(_mm512_loadu_si512(dist + i), tv);
      while (m && nc < Kp) { cand[nc++] = i + __builtin_ctzll(m); m &= m - 1; }
    }
    for (int64_t i = N64; i < N && nc < Kp; i++) if (dist[i] == t) cand[nc++] = i;
    // byte LUT from two 16-entry nibble tables: L[j][16h+l] = Hi[h] + Lo[l] (vectorized)
    const float *qq = q + (int64_t)qi * 256;
    for (int j = 0; j < 32; j++) {
      float hiT[16], loT[16]; const float *g = qq + 8 * j;
      for (int v = 0; v < 16; v++) {  // MSB-first: high nibble bit 3 -> g[0], low nibble bit 3 -> g[4]
        hiT[v] = ((v >> 3) & 1) * g[0] + ((v >> 2) & 1) * g[1] + ((v >> 1) & 1) * g[2] + (v & 1) * g[3];
        loT[v] = ((v >> 3) & 1) * g[4] + ((v >> 2) & 1) * g[5] + ((v >> 1) & 1) * g[6] + (v & 1) * g[7];
      }
      __m512 lo = _mm512_loadu_ps(loT); float *L = lut + j * 256;
      for (int h = 0; h < 16; h++) _mm512_store_ps(L + 16 * h, _mm512_add_ps(lo, _mm512_set1_ps(hiT[h])));
    }
    int hn = 0;
    for (int c = 0; c < nc; c++) {
      if (c + 8 < nc) {
        int64_t pid = cand[c + 8];
        for (int p = 0; p < W; p++) _mm_prefetch((const char *)(planes + p * N + pid), _MM_HINT_T0);
        _mm_prefetch((const char *)(rest + pid * R), _MM_HINT_T0);
      }
      int64_t id = cand[c]; float s = 0.f;
      for (int p = 0; p < W; p++) { uint64_t w = planes[p * N + id];
        for (int b = 0; b < 8; b++) s += lut[(8 * p + b) * 256 + ((w >> (8 * b)) & 255)]; }
      const uint8_t *r = rest + id * R;
      for (int b = 0; b < R; b++) s += lut[(8 * W + b) * 256 + r[b]];
      heap_push(hs, hi, &hn, K, s, id);
    }
    for (int rr = hn - 1; rr >= 0; rr--) {
      out_s[(int64_t)qi * K + rr] = hs[0]; out_i[(int64_t)qi * K + rr] = hi[0];
      float ls = hs[--hn]; int64_t li = hi[hn]; int i = 0;
      for (;;) { int l = 2*i+1, r2 = l+1, m = i; float mv = ls;
        if (l < hn && hs[l] < mv) { m = l; mv = hs[l]; } if (r2 < hn && hs[r2] < mv) m = r2;
        if (m == i) break; hs[i] = hs[m]; hi[i] = hi[m]; i = m; }
      if (hn) { hs[i] = ls; hi[i] = li; }
    }
    for (int r3 = nc < K ? nc : K; r3 < K; r3++) { out_s[(int64_t)qi * K + r3] = -1e30f; out_i[(int64_t)qi * K + r3] = -1; }
  }
  free(distb); free(cand); free(lut); free(hs); free(hi);
}
