// SPDX-License-Identifier: BSD-3-Clause
#pragma once
// Shared bounded output and adaptive binary encoder. Each arithmetic chain
// has its own state. Splitting launches never resets the probability counts.
namespace resident {
struct Pool {
    std::vector<void *> allocations;
    cudaStream_t stream = nullptr;
    bool async = false;
    explicit Pool(bool background = false) {
        int supported = 0;
        GPU(cudaDeviceGetAttribute(&supported, cudaDevAttrMemoryPoolsSupported, 0));
        async = supported != 0;
        if (background)
            GPU(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    }
    Pool(const Pool &) = delete;
    Pool &operator=(const Pool &) = delete;
    template <class T> T *alloc(size_t n, bool clear = false) {
        T *p = nullptr;
        if (async)
            GPU(cudaMallocAsync(&p, n * sizeof(T), stream));
        else
            GPU(cudaMalloc(&p, n * sizeof(T)));
        allocations.push_back(p);
        if (clear)
            GPU(cudaMemsetAsync(p, 0, n * sizeof(T), stream));
        return p;
    }
    ~Pool() {
        cudaStreamSynchronize(stream);
        for (auto p : allocations)
            cudaFree(p);
        if (stream)
            cudaStreamDestroy(stream);
    }
};
struct Payload {
    B *data;
    int size, tag;
};
enum SlotId {
    Neural,
    Raw,
    Palette,
    Grid,
    Mixed,
    Cross,
    Full,
    Partial,
    Extra,
    Alpha,
    Guided,
    Metadata,
    Slots
};
struct Writer {
    B *dst;
    int cap, pos;
    __device__ void byte(U v) {
        if (pos < cap)
            dst[pos] = B(v);
        ++pos;
    }
    __device__ void word(U v) {
        for (int i = 0; i < 4; i++)
            byte(v >> (8 * i));
    }
    __device__ void var(U v) {
        while (v >= 128) {
            byte(v | 128);
            v >>= 7;
        }
        byte(v);
    }
};
__device__ B fold(B x) { return B((x << 1) ^ -(x >> 7)); }
struct State {
    U lo, hi;
    int pos;
};
// A reciprocal rounded upward keeps an integral split from rounding down.
// The worst upward error is < 2^-18, below 1/4096 (the smallest possible
// separation of a nonintegral split from the next integer).
__constant__ double reciprocal[4097];
__global__ void initRatios(double *inv) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i <= 4096)
        inv[i] = i ? __drcp_ru(double(i)) : 0;
}
template <int Size> struct Cache {
    U values[Size];
    __device__ void load(U *src, bool reset) {
        for (int i = threadIdx.x; i < Size; i += blockDim.x)
            values[i] = reset ? 0 : src[i];
        __syncthreads();
    }
    __device__ void store(U *dst) {
        __syncthreads();
        for (int i = threadIdx.x; i < Size; i += blockDim.x)
            dst[i] = values[i];
    }
};
struct Binary {
    U lo, hi;
    Writer out;
    U *counts;
    __device__ Binary(B *dst, int cap, U *table) : lo(0), hi(~0u), out{dst, cap, 0}, counts(table) {}
    __device__ void resume(State s) {
        lo = s.lo;
        hi = s.hi;
        out.pos = s.pos;
    }
    __device__ State save() const { return {lo, hi, out.pos}; }
    __device__ __forceinline__ void bit(int key, bool b) {
        U pair = counts[key];
        U x = (pair & 65535) + 1, y = (pair >> 16) + 1;
        // x+y <= 4096. The numerator is exactly representable and the
        // nearest non-integral quotient is farther than half a double ulp.
        U cut = lo + __double2uint_rz(__dmul_ru(double(hi - lo) * x, reciprocal[x + y]));
        if (b) {
            lo = cut + 1;
            y += 2;
        } else {
            hi = cut;
            x += 2;
        }
        if (x + y > 4096) {
            x = (x + 1) >> 1;
            y = (y + 1) >> 1;
        }
        counts[key] = (x - 1) | ((y - 1) << 16);
        while ((lo ^ hi) < (1u << 24)) {
            out.byte(lo >> 24);
            lo <<= 8;
            hi = (hi << 8) | 255;
        }
    }
    __device__ void tree(int base, B x) {
        int node = 1;
        for (int j = 7; j >= 0; j--) {
            int b = (x >> j) & 1;
            bit(base + node, b);
            node = node * 2 + b;
        }
    }
    __device__ int finish() {
        for (int j = 3; j >= 0; j--)
            out.byte(lo >> (j * 8));
        return out.pos <= out.cap ? out.pos : 0;
    }
};
constexpr int ModelCap = 450000;
// One task per candidate and block. The source order of the eight columns
// and the constant pivot are the wire order used by the Rust decoder.
struct PlaneRule {
    uint16_t mask[8];
};
__global__ void factor(const B *data, const int *length, PlaneRule *rules) {
    int mode = blockIdx.y;
    int width = mode == 3 ? 64 : (mode >= 4 ? 32 : 16);
    int start = (blockIdx.x * blockDim.x + threadIdx.x) * width;
    if (start >= *length)
        return;
    int size = mn(width, *length - start);
    Large basis[9];
    int pivots[9], tags[9], used = 1;
    basis[0] = ~0ULL >> (64 - size);
    pivots[0] = 0;
    tags[0] = 256;
    PlaneRule &rule = rules[mode * ((ModelCap + 15) / 16) + start / width];
    for (int j = 7; j >= 0; --j) {
        Large col = 0;
        for (int i = 0; i < size; ++i)
            col |= Large((fold(data[start + i]) >> j) & 1) << i;
        int mask = 0;
        if (mode == 0 || mode == 1 || mode == 4) {
            rule.mask[j] = (!mode || col) ? 65535 : 0;
            continue;
        }
        while (col) {
            int pivot = __ffsll(col) - 1, k = 0;
            while (k < used && pivots[k] != pivot)
                ++k;
            if (k == used) {
                pivots[k] = pivot;
                basis[k] = col;
                tags[k] = mask | (1 << j);
                ++used;
                break;
            }
            col ^= basis[k];
            mask ^= tags[k];
        }
        rule.mask[j] = col ? 65535 : mask;
    }
}
__global__ void packModels(const B *data, const int *length, const PlaneRule *rules, B *output,
                           int *sizes, U *tables, State *states, int begin) {
    int mode = blockIdx.x, end = mn(*length, begin + 16384);
    if (begin >= end)
        return;
    int width = mode == 3 ? 64 : (mode >= 4 ? 32 : 16);
    __shared__ Cache<6144> cache;
    cache.load(tables + mode * 6144, !begin);
    if (!threadIdx.x) {
        Binary c(output + mode * ModelCap, *length, cache.values);
        if (begin)
            c.resume(states[mode]);
        int prev = begin ? fold(data[begin - 1]) : 0;
        for (int i = begin; i < end && c.out.pos < c.out.cap; i += width) {
            int kind = i >= 3456, rank = 0;
            PlaneRule rule = rules[mode * ((ModelCap + 15) / 16) + i / width];
            for (int j = 7; mode && j >= 0; --j) {
                int v = rule.mask[j];
                c.bit(4096 + kind * 128 + j * 9 + rank, v != 65535);
                if (v == 65535) {
                    ++rank;
                    continue;
                }
                if (mode == 2 || mode == 3 || mode == 5) {
                    c.bit(4400 + kind * 8 + j, v != 0);
                    if (v)
                        for (int r = j + 1; r <= 8; r++)
                            c.bit(4500 + j * 9 + r, (v >> r) & 1);
                }
            }
            for (int k = i; k < mn(i + width, end); k++) {
                int x = fold(data[k]), level = prev == 0 ? 0 : prev < 8 ? 1 : prev < 32 ? 2 : 3;
                for (int j = 7; j >= 0; --j)
                    if (rule.mask[j] == 65535) {
                        int prefix = (256 + x) >> (j + 1);
                        int ctx = mode >= 4 && prefix == 1
                                      ? 5000 + (kind * 4 + level) * 80 + rank * 8 + j
                                      : (kind * 4 + level) * 256 + prefix;
                        c.bit(ctx, (x >> j) & 1);
                    }
                prev = x;
            }
        }
        states[mode] = c.save();
        if (end == *length)
            sizes[mode] = c.finish();
    }
    if (end != *length)
        cache.store(tables + mode * 6144);
}
} // namespace resident
