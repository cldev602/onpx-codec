// SPDX-License-Identifier: BSD-3-Clause
#pragma once
#include "gpu_graphics.cuh"
namespace resident {
constexpr int AlphaKeys = 10 * 19 * 4 * 256;
__device__ int colourGap(const B *a, const B *b) {
    return mx(mag(a[0] - b[0]), mx(mag(a[1] - b[1]), mag(a[2] - b[2])));
}
__global__ void alphaFeatures(const B *rgb, const B *alpha, int n, int w, int begin, U *codes) {
    int k = blockIdx.x * blockDim.x + threadIdx.x, i = begin + k;
    if (i >= n)
        return;
    int x = i % w, l = x ? alpha[i - 1] : 0, u = i >= w ? alpha[i - w] : 0;
    int d = x && i >= w ? alpha[i - w - 1] : 0, r = x + 1 < w && i >= w ? alpha[i - w + 1] : u;
    int p = med(l, u, d);
    int grad = mx(mag(l - u), mx(mag(d - l), mag(u - r)));
    int texture = grad <= 2 ? grad : 32 - __clz(grad + 1);
    int level = p < 8 ? p : p < 64 ? 8 : p < 192 ? 9 : p < 248 ? 10 : 11 + p - 248;
    int ctx = texture * 19 + level;
    codes[k] = U(ctx << 8) | fold(B(alpha[i] - p));
    const B *here = rgb + 3 * i;
    int dl = x ? colourGap(here, here - 3) : 255, du = i >= w ? colourGap(here, here - 3 * w) : 255;
    int category = !rgbAt(here) ? 0 : mn(dl, du) < 7 ? 1 : mn(dl, du) < 32 ? 2 : 3;
    ctx = ctx * 4 + category;
    if (mn(dl, du) <= 2 && mx(dl, du) > 16 && mag(l - u) > 8)
        p = dl < du ? l : u;
    codes[Tile + k] = U(ctx << 8) | fold(B(alpha[i] - p));
}
__global__ void alphaStream(const U *codes, int n, int begin, U *tables, State *states, B *output,
                            Payload *parts) {
    int k = blockIdx.x, cap = n + 16 + 8 * ((n + 16383) / 16384);
    __shared__ Cache<760> cache;
    auto base = tables + 2 * AlphaKeys + k * 760;
    cache.load(base, !begin);
    int len = mn(n - begin, Tile);
    if (!threadIdx.x) {
        Binary c(output + k * cap, cap, cache.values);
        if (begin)
            c.resume(states[k]);
        for (int j = 0; j < len && c.out.pos < cap; j++) {
            U x = codes[k * Tile + j];
            int key = x & ~255u;
            c.bit(key >> 8, B(x) != 0);
            if (B(x)) {
                c.counts = tables + k * AlphaKeys;
                c.tree(key, B(x));
                c.counts = cache.values;
            }
        }
        states[k] = c.save();
        if (begin + len == n)
            parts[k ? Guided : Alpha] = {c.out.dst, c.finish(), k ? 5 : 1};
    }
    if (begin + len != n)
        cache.store(base);
}
inline void alphaSearch(Pool &pool, const B *a, int w, int h, Payload *parts) {
    int n = w * h;
    auto codes = pool.alloc<U>(2 * Tile);
    auto states = pool.alloc<State>(2);
    auto tables = pool.alloc<U>(2 * (AlphaKeys + 760), true);
    auto output = pool.alloc<B>(2 * (n + 16 + 8 * ((n + 16383) / 16384)));
    for (int i = 0; i < n; i += Tile) {
        alphaFeatures<<<Tile / 128, 128, 0, pool.stream>>>(dev.rgb.ptr, a, n, w, i, codes);
        alphaStream<<<2, 128, 0, pool.stream>>>(codes, n, i, tables, states, output, parts);
    }
    GPU(cudaGetLastError());
}
} // namespace resident
