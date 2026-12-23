// SPDX-License-Identifier: BSD-3-Clause
#pragma once
#include "gpu_binary.cuh"
// Independent RFC 1951 fixed-code or stored blocks, byte-aligned at each
// join. The zlib envelope has a single Adler-32 over the uncompressed bytes.
namespace resident {
constexpr int Chunk = 16384, Reserve = Chunk + 16;
struct Bits {
    Writer out;
    U acc;
    int bits;
    __device__ void put(U value, int n) {
        acc |= value << bits;
        bits += n;
        while (bits >= 8) {
            out.byte(acc);
            acc >>= 8;
            bits -= 8;
        }
    }
    __device__ void align() {
        if (bits)
            put(0, 8 - bits);
    }
    __device__ void code(U x, int n) { put(__brev(x) >> (32 - n), n); }
    __device__ void symbol(int s) {
        if (s < 144)
            code(s + 48, 8);
        else if (s < 256)
            code(s - 144 + 400, 9);
        else if (s < 280)
            code(s - 256, 7);
        else
            code(s - 280 + 192, 8);
    }
    __device__ void match(int len, int dist) {
        if (len == 258)
            symbol(285);
        else if (len <= 10)
            symbol(257 + len - 3);
        else {
            int x = len - 3, e = 29 - __clz(x);
            symbol(261 + 4 * e + ((x >> e) - 4));
            put(x & ((1 << e) - 1), e);
        }
        int y = dist - 1;
        if (y < 4)
            code(y, 5);
        else {
            int e = 30 - __clz(y);
            code(2 * e + (y >> e), 5);
            put(y & ((1 << e) - 1), e);
        }
    }
};
struct Block {
    U a, b;
    int size, offset;
    bool uniform;
};
__global__ void deflateBlocks(const B *src, int limit, const int *length, B *chunks, Block *stats) {
    int n = length ? *length : limit;
    int begin = blockIdx.x * Chunk;
    if (begin >= n)
        return;
    __shared__ uint16_t table[8192];
    __shared__ U sum[2];
    int t = threadIdx.x, len = mn(n - begin, Chunk);
    const B *data = src + begin;
    B *dst = chunks + Reserve * blockIdx.x;
    if (!t)
        sum[0] = sum[1] = 0;
    for (int i = t; i < 8192; i += blockDim.x)
        table[i] = 0;
    __syncthreads();
    U a = 0, b = 0;
    bool same = true;
    for (int i = t; i < len; i += blockDim.x) {
        a += data[i];
        b += (len - i) * data[i];
        same &= data[i] == src[0];
    }
    bool uniform = __syncthreads_and(same);
    atomicAdd(sum, a);
    atomicAdd(sum + 1, b % 65521);
    __syncthreads();
    if (t)
        return;
    bool final = begin + len == n;
    Bits z{{dst, Reserve, 0}, 0, 0};
    z.put(2 + int(final), 3);
    for (int i = 0; i < len && z.out.pos < len; i++) {
        int match = 0, back = 0;
        if (i + 2 < len) {
            U key = (U(data[i]) << 16) | (U(data[i + 1]) << 8) | data[i + 2];
            U slot = (key * 2654435761u) >> 19;
            int j = int(table[slot]) - 1;
            if (i > 0 && data[i - 1] == data[i] && data[i] == data[i + 1] && data[i] == data[i + 2])
                j = i - 1;
            table[slot] = i + 1;
            if (j >= 0) {
                int maxlen = mn(258, len - i);
                while (match < maxlen && data[j + match] == data[i + match])
                    ++match;
                back = i - j;
            }
        }
        if (match >= 3) {
            z.match(match, back);
            i += match - 1;
        } else
            z.symbol(data[i]);
    }
    z.symbol(256);
    if (!final) {
        z.put(0, 3);
        z.align();
        z.put(0, 16);
        z.put(65535, 16);
    } else
        z.align();
    int size = z.out.pos;
    if (size >= len) {
        dst[0] = B(final);
        dst[1] = B(len);
        dst[2] = B(len >> 8);
        dst[3] = B(~len);
        dst[4] = B((~len) >> 8);
        for (int j = 0; j < len; j++)
            dst[5 + j] = data[j];
        size = len + 5;
    }
    stats[blockIdx.x] = {sum[0] % 65521, sum[1] % 65521, size, 0, uniform};
}
// A uniform plane needs only one literal and distance-one runs. Represent
// them with a single dynamic tree across the whole stream, avoiding a new
// code table and end marker for every block.
__device__ void zeros(Bits &z, int n) {
    while (n >= 11) {
        int k = mn(n, 138);
        z.code(7, 3);
        z.put(k - 11, 7);
        n -= k;
    }
    for (int i = 0; i < n; i++)
        z.code(0, 2);
}
__device__ int uniformPlane(B *out, int n, B value) {
    Bits z{{out, n, 0}, 0, 0};
    z.put(5, 3);
    z.put(29, 5);
    z.put(0, 5);
    z.put(14, 4);
    const int sizes[] = {0, 0, 3, 2, 0, 0, 0, 0, 0, 0, 0, 0, 0, 3, 0, 2, 0, 2};
    for (int v : sizes)
        z.put(v, 3);
    int left = (n - 1) % 258, x = mx(0, left - 3);
    int e = x < 8 ? 0 : 29 - __clz(x);
    int tail = x < 8 ? 257 + x : 261 + 4 * e + ((x >> e) - 4);
    zeros(z, value);
    z.code(2, 2);
    zeros(z, 255 - value);
    z.code(6, 3);
    zeros(z, tail - 257);
    z.code(6, 3);
    zeros(z, 284 - tail);
    z.code(1, 2);
    z.code(1, 2);
    z.code(2, 2);
    int runBits = 2 * ((n - 1) / 258);
    while (runBits >= 16) {
        z.put(0, 16);
        runBits -= 16;
    }
    z.put(0, runBits);
    if (left >= 3) {
        z.code(7, 3);
        z.put(x & ((1 << e) - 1), e);
        z.put(0, 1);
    } else
        for (int i = 0; i < left; i++)
            z.code(2, 2);
    z.code(6, 3);
    z.align();
    return z.out.pos;
}
__global__ void wrapBlocks(const B *src, int limit, const int *length, Block *blocks, B *output,
                           int *bytes) {
    int n = length ? *length : limit;
    if (!n) {
        *bytes = 0;
        return;
    }
    int pos = 2;
    U a = 1, b = 0;
    output[0] = 0x78;
    output[1] = 1;
    bool uniform = n >= 1024;
    for (int i = 0; i * Chunk < n; i++) {
        Block &block = blocks[i];
        block.offset = pos;
        pos += block.size;
        uniform &= block.uniform;
        b = (b + block.b + mn(n - i * Chunk, Chunk) * a) % 65521;
        a = (a + block.a) % 65521;
    }
    if (uniform) {
        pos = 2 + uniformPlane(output + 2, n, src[0]);
        for (int i = 0; i * Chunk < n; i++)
            blocks[i].size = 0;
    }
    output[pos] = B(b >> 8);
    output[pos + 1] = B(b);
    output[pos + 2] = B(a >> 8);
    output[pos + 3] = B(a);
    *bytes = pos + 4;
}
__global__ void joinBlocks(int limit, const int *length, const B *chunks, const Block *blocks,
                           B *output) {
    int i = blockIdx.x;
    if (i * Chunk >= (length ? *length : limit))
        return;
    Block blk = blocks[i];
    for (int k = threadIdx.x; k < blk.size; k += blockDim.x)
        output[blk.offset + k] = chunks[Reserve * i + k];
}
struct Blob {
    B *data;
    int *bytes;
};
inline Blob compressBytes(Pool &pool, const B *src, int limit, const int *length = nullptr) {
    int count = (limit + Chunk - 1) / Chunk;
    B *chunks = pool.alloc<B>(count * Reserve);
    auto stats = pool.alloc<Block>(count);
    Blob z{pool.alloc<B>(limit + 5 * count + 6), pool.alloc<int>(1)};
    deflateBlocks<<<count, 128, 0, pool.stream>>>(src, limit, length, chunks, stats);
    wrapBlocks<<<1, 1, 0, pool.stream>>>(src, limit, length, stats, z.data, z.bytes);
    joinBlocks<<<count, 128, 0, pool.stream>>>(limit, length, chunks, stats, z.data);
    GPU(cudaGetLastError());
    return z;
}
__global__ void extraChoice(Payload *parts, int slot, B *raw, int n, Blob z) {
    if (slot == Metadata && *z.bytes >= n)
        parts[slot] = {raw, n, 0};
    else
        parts[slot] = {z.data, *z.bytes, slot == Metadata ? 1 : 0};
}
} // namespace resident
