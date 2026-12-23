// SPDX-License-Identifier: BSD-3-Clause
#pragma once
#include "gpu_deflate.cuh"
namespace resident {
struct Relation {
    int depth[3], bias[3], score;
};
struct Layout {
    int dx, dy, shift, kind;
    Relation x, y;
    int size;
};
struct Pair {
    int r, g, bias;
};
struct Search {
    Relation horizontal[65], vertical[2048];
    Layout plan[3];
    Pair pairs[16], next[64];
    int count;
};
__device__ int freeBits(const Relation &r) { return 24 - r.depth[0] - r.depth[1] - r.depth[2]; }
// Compare low bits against a fixed first difference. A whole block may
// retire as soon as the low bit has failed in all three channels.
template <int Kind> __global__ void relations(const B *a, int w, int h, Search *s) {
    int t = threadIdx.x, k = blockIdx.x;
    int dx = Kind == 0 ? k + 1 : Kind == 1 ? s->plan[0].dx : 1;
    int dy = Kind == 0 ? 0 : Kind == 1 ? k / 32 + 1 : 1;
    int shift = Kind == 1 ? k % 32 : 0;
    if (dx + shift > w || dy >= h || (Kind == 1 && dx > 255))
        return;
    int cols = Kind == 1 ? dx : w - dx;
    if (cols <= 0)
        return;
    auto diff = [&](int i) {
        int p = 3 * ((i / cols + dy) * w + i % cols + (Kind == 1 ? 0 : dx));
        U v = 0;
        for (int c = 0; c < 3; c++) {
            int x = a[p + c];
            if (Kind == 0)
                x -= a[p + c - 3 * dx];
            else if (Kind == 1)
                x -= a[p + c - 3 * (dy * w - shift)];
            else
                x += a[p + c - 3 * w - 3] - a[p + c - 3 * w] - a[p + c - 3];
            v |= U(B(x)) << (8 * c);
        }
        return v;
    };
    __shared__ U mask;
    if (!t)
        mask = 0;
    __syncthreads();
    U ref = diff(0), local = 0;
    int n = cols * (h - dy);
    for (int j = t; j < n; j += blockDim.x) {
        local |= diff(j) ^ ref;
        if ((local & 0x010101) == 0x010101)
            break;
    }
    atomicOr(&mask, local);
    __syncthreads();
    if (t)
        return;
    Relation r{};
    for (int c = 0; c < 3; c++) {
        r.bias[c] = B(ref >> (8 * c));
        r.depth[c] = __ffs((mask >> (8 * c)) | 256) - 1;
        r.score += r.depth[c] * (Kind == 1 ? h - dy : cols);
    }
    if (Kind == 0)
        s->horizontal[k] = r;
    else if (Kind == 1)
        s->vertical[k] = r;
    else if (r.score)
        s->plan[1] = Layout{1, 1, 0, 1, r, {}, 0};
}
__global__ void chooseX(Search *s, int w) {
    Layout &l = s->plan[0];
    l.dx = w;
    l.dy = 1;
    for (int k = 0; k < 64; k++)
        if (s->horizontal[k].score > l.x.score) {
            l.dx = k + 1;
            l.x = s->horizontal[k];
        }
    s->count = 1;
}
__global__ void chooseY(Search *s) {
    Layout &l = s->plan[0];
    for (int k = 0; k < 2048; k++)
        if (s->vertical[k].score > l.y.score) {
            l.dy = k / 32 + 1;
            l.shift = k % 32;
            l.y = s->vertical[k];
        }
    if (l.dx > 255 || (!l.x.score && !l.y.score))
        l.dx = 0;
}
__global__ void liftPairs(const B *rgb, int n, int bit, Search *s) {
    int j = blockIdx.x, t = threadIdx.x;
    if (j >= s->count * 4)
        return;
    Pair p = s->pairs[j / 4];
    if (j & 2)
        p.r += bit;
    if (j & 1)
        p.g += bit;
    p.bias = B(rgb[2] - p.r * rgb[0] - p.g * rgb[1]);
    bool valid = true;
    for (int i = t; i < n; i += blockDim.x) {
        const B *v = rgb + 3 * i;
        if ((v[2] - v[0] * p.r - v[1] * p.g - p.bias) & (2 * bit - 1)) {
            valid = false;
            break;
        }
    }
    bool ok = __syncthreads_and(valid);
    if (!t)
        s->next[j] = ok ? p : Pair{-1, 0, 0};
}
__global__ void keepPairs(Search *s, int depth) {
    int kept = 0;
    for (int k = 0; k < 4 * s->count && kept < 16; k++)
        if (s->next[k].r >= 0)
            s->pairs[kept++] = s->next[k];
    s->count = kept;
    if (!kept)
        return;
    Pair p = s->pairs[0];
    Relation r{{0, 0, depth}, {p.r, p.g, p.bias}, 0};
    s->plan[2] = Layout{1, 1, 0, 2, r, {}, 0};
}
// Position after y complete rows and x columns, in bits. The first dx
// columns are direct samples or vertical predictions. The rest use x.
__device__ int bitPosition(const Layout &l, int w, int x, int y) {
    int f = freeBits(l.x), v = freeBits(l.y);
    if (l.kind == 2)
        return (y * w + x) * f;
    if (l.kind == 1)
        return (y * w + x) * 24 - (mx(0, y - 1) * (w - 1) + (y ? mx(0, x - 1) : 0)) * (24 - f);
    int rows = mn(y, l.dy) * 24 + mx(0, y - l.dy) * v;
    return rows * l.dx + y * (w - l.dx) * f + mn(x, l.dx) * (y < l.dy ? 24 : v) + mx(0, x - l.dx) * f;
}
__global__ void spatialBits(const B *a, int w, int h, Layout *layout, U *out) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= w * h || !layout->dx)
        return;
    Layout l = *layout;
    if (!i)
        layout->size = (bitPosition(l, w, 0, h) + 7) / 8;
    int x = i % w, y = i / w;
    bool horizontal = l.kind == 2 || (l.kind == 1 ? (x && y) : x >= l.dx);
    bool vertical = l.kind == 0 && !horizontal && y >= l.dy;
    U value = 0;
    int width = 0;
    for (int c = 0; c < 3; c++) {
        int depth = horizontal ? l.x.depth[c] : vertical ? l.y.depth[c] : 0;
        value |= U(a[3 * i + c] >> depth) << width;
        width += 8 - depth;
    }
    if (value) {
        int pos = bitPosition(l, w, x, y), shift = pos % 32;
        atomicOr(out + pos / 32, value << shift);
        if (width + shift > 32)
            atomicOr(out + pos / 32 + 1, value >> (32 - shift));
    }
}
__global__ void spatialBody(const Layout *l, const B *data, Blob z, B *body, Payload *parts) {
    if (!l->dx)
        return;
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    bool zipped = *z.bytes < l->size;
    int len = zipped ? *z.bytes : l->size;
    if (!i) {
        Writer out{body, 18, 0};
        out.byte(30);
        out.byte(l->dx);
        out.byte(l->dy);
        out.byte(l->shift);
        out.byte(l->kind);
        for (int c = 0; c < 3; c++)
            out.byte(l->x.depth[c]);
        for (int c = 0; c < 3; c++)
            out.byte(l->y.depth[c]);
        for (int c = 0; c < 3; c++)
            out.byte(l->x.bias[c]);
        for (int c = 0; c < 3; c++)
            out.byte(l->y.bias[c]);
        out.byte(zipped);
        parts[Grid + l->kind] = {body, 18 + len, 0};
    }
    if (i < len)
        body[18 + i] = zipped ? z.data[i] : data[i];
}
inline void spatialSearch(Pool &pool, int w, int h, Payload *parts) {
    int n = w * h;
    auto s = pool.alloc<Search>(1, true);
    const B *a = dev.rgb.ptr;
    relations<0><<<64, 256, 0, pool.stream>>>(a, w, h, s);
    relations<2><<<1, 256, 0, pool.stream>>>(a, w, h, s);
    chooseX<<<1, 1, 0, pool.stream>>>(s, w);
    relations<1><<<2048, 256, 0, pool.stream>>>(a, w, h, s);
    chooseY<<<1, 1, 0, pool.stream>>>(s);
    for (int bit = 0; bit < 8; ++bit) {
        liftPairs<<<64, 256, 0, pool.stream>>>(a, n, 1 << bit, s);
        keepPairs<<<1, 1, 0, pool.stream>>>(s, bit + 1);
    }
    auto raw = pool.alloc<U>((3 * n + 3) / 4);
    for (int kind = 0; kind < 3; ++kind) {
        auto l = s->plan + kind;
        GPU(cudaMemsetAsync(raw, 0, (3 * n + 3) / 4 * 4, pool.stream));
        spatialBits<<<(n + 255) / 256, 256, 0, pool.stream>>>(a, w, h, l, raw);
        const B *data = reinterpret_cast<B *>(raw);
        Blob z = compressBytes(pool, data, 3 * n, &l->size);
        B *body = pool.alloc<B>(3 * n + 18);
        spatialBody<<<(3 * n + 255) / 256, 256, 0, pool.stream>>>(l, data, z, body, parts);
    }
    GPU(cudaGetLastError());
}
} // namespace resident
