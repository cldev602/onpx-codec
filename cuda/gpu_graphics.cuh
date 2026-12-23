// SPDX-License-Identifier: BSD-3-Clause
#pragma once
#include "gpu_binary.cuh"
namespace resident {
constexpr int BucketCount = 32768, Tile = 32768, Limit = 4096;
struct Entry {
    U key, count, first, rank[3];
};
struct Graphic {
    Entry table[BucketCount];
    int list[BucketCount], used, runs, singles, enabled[3];
    B palette[256 * 3];
};
__device__ U rgbAt(const B *p) { return U(p[0]) << 16 | U(p[1]) << 8 | p[2]; }
// Count colours and runs. The inverse position lets atomicMax choose the first
// appearance independent of the order of block execution.
__global__ void histogram(const B *rgb, int n, int w, Graphic *g, int *slots) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n || atomicAdd(&g->used, 0) > 4 * Limit)
        return;
    U key = rgbAt(rgb + 3 * i) + 1;
    U group = __match_any_sync(__activemask(), key);
    int leader = __ffs(group) - 1;
    int lane = threadIdx.x & 31;
    int found = 0;
    if (lane == leader) {
        int slot = scramble(key) & (BucketCount - 1);
        for (int probe = 0; probe < BucketCount; probe++, slot = (slot + 1) & (BucketCount - 1)) {
            Entry &e = g->table[slot];
            U old = atomicCAS(&e.key, 0u, key);
            if (old && old != key)
                continue;
            if (!old)
                g->list[atomicAdd(&g->used, 1)] = slot;
            atomicAdd(&e.count, U(__popc(group)));
            atomicMax(&e.first, ~U(i));
            found = slot;
            break;
        }
    }
    slots[i] = __shfl_sync(group, found, leader);
    if (i % w == 0 || key != rgbAt(rgb + 3 * i - 3) + 1)
        atomicAdd(&g->runs, 1);
}
__global__ void countSingles(Graphic *g) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < g->used && g->table[g->list[i]].count == 1)
        atomicAdd(&g->singles, 1);
}
__global__ void planGraphics(Graphic *g, int n) {
    int k = g->used;
    bool flat = k > 1 && g->runs * 2 <= n && k <= 4 * Limit;
    g->enabled[0] = k <= 256;
    g->enabled[1] = flat && k <= Limit;
    g->enabled[2] = flat && k > 256 && g->singles > 0 && k - g->singles <= Limit;
}
__global__ void rankColours(Graphic *g) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= g->used || (!g->enabled[0] && !g->enabled[1] && !g->enabled[2]))
        return;
    Entry &a = g->table[g->list[i]];
    if (!g->enabled[1] && !g->enabled[0] && a.count == 1)
        return;
    int legacy = 0, full = 1, partial = 1;
    for (int j = 0; j < g->used; ++j) {
        const Entry &b = g->table[g->list[j]];
        if (g->enabled[0] && (b.count > a.count || (b.count == a.count && b.key < a.key)))
            ++legacy;
        if (b.first > a.first) {
            ++full;
            partial += b.count > 1;
        }
    }
    a.rank[0] = legacy;
    a.rank[1] = full;
    a.rank[2] = a.count == 1 ? 0 : partial;
    if (g->enabled[0])
        for (int c = 0; c < 3; c++)
            g->palette[legacy * 3 + c] = B((a.key - 1) >> (16 - 8 * c));
}
struct History {
    int previous[3], recent[8], after[Limit + 1][2], used;
    __device__ void literal(Binary &c, const B *p) {
        int v[3] = {p[1], B(p[0] - p[1]), B(p[2] - p[1])};
        for (int j = 0; j < 3; j++) {
            c.tree(1024 + j * 256, fold(B(v[j] - previous[j])));
            previous[j] = v[j];
        }
    }
    __device__ void update(int l, int u, int id) {
        if (!id || (id == l && id == u))
            return;
        for (int j = 0; j < 2; j++) {
            int prev = j ? u : l;
            if (id != prev && after[prev][0] != id) {
                after[prev][1] = after[prev][0];
                after[prev][0] = id;
            }
        }
        if (id != recent[0]) {
            int v = id;
            for (int j = 0; j < 8; j++) {
                int x = recent[j];
                recent[j] = v;
                v = x;
                if (x == id)
                    break;
            }
        }
    }
    __device__ void symbol(Binary &c, int ctx, int l, int u, int r, int d, int id) {
        if (l) {
            c.bit(ctx, l == id);
            if (l == id)
                return;
        }
        int choices[] = {l, u, r, d, after[l][0], after[u][0], after[l][1], after[u][1], 1};
        for (int j = 1; j < 9; j++) {
            int x = choices[j];
            if (!x || x > used)
                continue;
            bool seen = false;
            for (int i = 0; i < j; i++)
                seen |= choices[i] == x;
            if (!seen) {
                c.bit(j * 32 + ctx, x == id);
                if (x == id)
                    return;
            }
        }
        c.bit(300 + ctx, id == 0);
        if (!id)
            return;
        for (int j = 0; j < 8; j++) {
            int x = recent[j];
            if (!x)
                continue;
            bool seen = false;
            for (int i = 0; i < 9; i++)
                seen |= choices[i] == x;
            if (!seen) {
                c.bit(352 + j, x == id);
                if (x == id)
                    return;
            }
        }
        int prefix = 0;
        for (int bit = 11; bit >= 0; bit--) {
            int mid = prefix | (1 << bit);
            int node = (4096 + prefix) >> (bit + 1);
            if (mid < used) {
                c.bit(4096 + node, id > mid);
                if (id > mid)
                    prefix = mid;
            }
        }
    }
};
__device__ void oldColour(Binary &c, int ctx, int l, int u, int d, int r, int id, int count) {
    int choices[] = {l, u, d, r, 0};
    for (int j = 0; j < 5; j++) {
        int x = choices[j];
        bool seen = false;
        for (int k = 0; k < j; k++)
            seen |= choices[k] == x;
        if (!seen) {
            c.bit(j * 16 + ctx, x == id);
            if (x == id)
                return;
        }
    }
    int lo = 0, hi = count, node = 1;
    while (hi - lo > 1) {
        int mid = (lo + hi) / 2;
        c.bit(128 + node, id >= mid);
        node = node * 2 + (id >= mid);
        if (id >= mid)
            lo = mid;
        else
            hi = mid;
    }
}
struct Neighbours {
    uint16_t id, l, u, d, r, ll;
};
__global__ void neighbours(const Graphic *g, const int *slots, int w, int n, int begin,
                           Neighbours *buf) {
    int k = blockIdx.y, j = blockIdx.x * blockDim.x + threadIdx.x, i = j + begin;
    if (!g->enabled[k] || i >= n)
        return;
    auto at = [&](int p) { return uint16_t(g->table[slots[p]].rank[k]); };
    int x = i % w;
    Neighbours v{};
    v.id = at(i);
    if (x)
        v.l = at(i - 1);
    if (x > 1)
        v.ll = at(i - 2);
    if (i >= w) {
        v.u = at(i - w);
        if (x)
            v.d = at(i - w - 1);
        if (x + 1 < w)
            v.r = at(i - w + 1);
    }
    buf[k * Tile + j] = v;
}
__global__ void graphics(const Graphic *g, const B *rgb, const Neighbours *buf, int n, int begin,
                         B *output, U *tables, History *cache, State *states, Payload *parts) {
    int k = blockIdx.x;
    if (!g->enabled[k])
        return;
    const int cap = 3 * n + 1;
    int end = mn(n, begin + Tile);
    __shared__ Cache<8192> cacheKeys;
    cacheKeys.load(tables + k * 8192, !begin);
    if (!threadIdx.x) {
        Binary c(output + size_t(k) * cap, cap, cacheKeys.values);
        if (begin)
            c.resume(states[k]);
        else if (!k) {
            c.out.byte(31);
            c.out.byte(g->used - 1);
            for (int i = 0; i < 3 * g->used; i++)
                c.out.byte(g->palette[i]);
        } else {
            c.out.byte(27);
            c.out.byte(k - 1);
        }
        History &hist = cache[k];
        for (int i = begin; i < end && c.out.pos < cap; i++) {
            auto v = buf[k * Tile + i - begin];
            int l = v.l, u = v.u, r = v.r, d = v.d, id = v.id;
            int ctx = (l == u) + 2 * (l == d) + 4 * (u == d) + 8 * (u == r);
            if (!k) {
                oldColour(c, ctx, l, u, d, r, id, g->used);
                continue;
            }
            bool literal = !id || id > hist.used;
            hist.symbol(c, ctx + 16 * (l == v.ll), l, u, r, d, literal ? 0 : id);
            if (literal) {
                if (k == 2)
                    c.bit(360, id != 0);
                hist.literal(c, rgb + 3 * i);
                if (id)
                    ++hist.used;
            }
            hist.update(l, u, id);
        }
        states[k] = c.save();
        if (end == n)
            parts[k == 0 ? Palette : k == 1 ? Full : Partial] = {c.out.dst, c.finish(), 0};
    }
    if (end != n)
        cacheKeys.store(tables + k * 8192);
}
inline void colourSearch(Pool &pool, int w, int h, Payload *parts) {
    int n = w * h;
    auto g = pool.alloc<Graphic>(1, true);
    int *slots = pool.alloc<int>(n);
    auto buf = pool.alloc<Neighbours>(3 * Tile);
    auto output = pool.alloc<B>(3 * (3 * n + 1));
    auto tables = pool.alloc<U>(3 * 8192, true);
    auto cache = pool.alloc<History>(3, true);
    auto states = pool.alloc<State>(3);
    histogram<<<(n + 255) / 256, 256, 0, pool.stream>>>(dev.rgb.ptr, n, w, g, slots);
    countSingles<<<BucketCount / 128, 128, 0, pool.stream>>>(g);
    planGraphics<<<1, 1, 0, pool.stream>>>(g, n);
    rankColours<<<BucketCount / 128, 128, 0, pool.stream>>>(g);
    for (int i = 0; i < n; i += Tile) {
        neighbours<<<dim3(Tile / 128, 3), 128, 0, pool.stream>>>(g, slots, w, n, i, buf);
        graphics<<<3, 128, 0, pool.stream>>>(g, dev.rgb.ptr, buf, n, i, output, tables, cache, states,
                                             parts);
    }
    GPU(cudaGetLastError());
}
} // namespace resident
