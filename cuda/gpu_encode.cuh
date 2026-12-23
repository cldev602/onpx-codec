// SPDX-License-Identifier: BSD-3-Clause
#pragma once
#include "gpu_neural.cuh"
#include "gpu_graphics.cuh"
#include "gpu_extra.cuh"
#include "gpu_deflate.cuh"
#include "gpu_spatial.cuh"
namespace resident {
__global__ void rawCandidate(const B *rgb, int n, B *raw, Payload *parts) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (!i) {
        raw[0] = 20;
        parts[Raw] = {raw, n + 1, 0};
    }
    if (i < n)
        raw[1 + i] = rgb[i];
}
__global__ void selectPayloads(const Payload *options, Payload *result) {
    for (int i = 0; i < Slots; i++) {
        const auto a = options[i];
        int p = i < Extra ? 0 : i < Metadata ? 1 : 2;
        if (a.size > 0 && (!result[p].size || a.size < result[p].size))
            result[p] = a;
    }
}
} // namespace resident
extern "C" int residentFit(const B *rgb, int w, int h, const B *extra, int stride, const B *meta,
                           int len, B *dest, int cap, char *err) {
    using namespace resident;
    std::lock_guard<std::mutex> hold(lock);
    try {
        int n = w * h;
        GPU(cudaSetDeviceFlags(cudaDeviceScheduleBlockingSync));
        Pool pool, graphicsPool(true), extraPool(true);
        cudaEvent_t events[6];
        for (auto &e : events)
            GPU(cudaEventCreate(&e));
        auto parts = pool.alloc<Payload>(Slots, true);
        auto chosen = pool.alloc<Payload>(3, true);
        auto raw = pool.alloc<B>(3 * n + 1);
        dev.init(w, h);
        dev.rgb.send(rgb, 3 * n);
        auto inv = pool.alloc<double>(4097);
        initRatios<<<17, 256>>>(inv);
        GPU(cudaMemcpyToSymbol(reciprocal, inv, sizeof(reciprocal), 0, cudaMemcpyDeviceToDevice));
        rawCandidate<<<(3 * n + 255) / 256, 256>>>(dev.rgb.ptr, 3 * n, raw, parts);
        GPU(cudaStreamSynchronize(nullptr));
        GPU(cudaEventRecord(events[0]));
        auto schedule = [&]() {
            colourSearch(graphicsPool, w, h, parts);
            spatialSearch(graphicsPool, w, h, parts);
            GPU(cudaEventRecord(events[1], graphicsPool.stream));
            if (stride) {
                int size = stride * n;
                auto a = extraPool.alloc<B>(size);
                GPU(cudaMemcpyAsync(a, extra, size, cudaMemcpyHostToDevice, extraPool.stream));
                auto z = compressBytes(extraPool, a, size);
                extraChoice<<<1, 1, 0, extraPool.stream>>>(parts, Extra, a, size, z);
                if (stride == 1)
                    alphaSearch(extraPool, a, w, h, parts);
            }
            if (len) {
                auto a = extraPool.alloc<B>(len);
                GPU(cudaMemcpyAsync(a, meta, len, cudaMemcpyHostToDevice, extraPool.stream));
                auto z = compressBytes(extraPool, a, len);
                extraChoice<<<1, 1, 0, extraPool.stream>>>(parts, Metadata, a, len, z);
            }
            GPU(cudaEventRecord(events[2], extraPool.stream));
        };
        neural(pool, w, h, parts, events, schedule);
        GPU(cudaEventRecord(events[5]));
        GPU(cudaStreamSynchronize(graphicsPool.stream));
        GPU(cudaStreamSynchronize(extraPool.stream));
        selectPayloads<<<1, 1>>>(parts, chosen);
        GPU(cudaGetLastError());
        Payload result[3];
        GPU(cudaMemcpy(result, chosen, sizeof(result), cudaMemcpyDeviceToHost));
        if (std::getenv("ONPX_CUDA_TIMING")) {
            float times[6] = {};
            for (int i = 1; i < 6; i++)
                GPU(cudaEventElapsedTime(&times[i], events[0], events[i]));
            fprintf(stderr,
                    "CUDA completion ms, pool=%d graphics=%.2f extra=%.2f training=%.2f model=%.2f "
                    "neural=%.2f\n",
                    int(pool.async), times[1], times[2], times[3], times[4], times[5]);
        }
        for (auto e : events)
            GPU(cudaEventDestroy(e));
        int pos = 20;
        for (int i = 0; i < 3; i++) {
            int count = result[i].size;
            if (count < 0 || count > cap - pos)
                throw std::runtime_error("invalid payload size");
            memcpy(dest + 4 * i, &count, 4);
            if (i)
                memcpy(dest + 8 + 4 * i, &result[i].tag, 4);
            if (count)
                GPU(cudaMemcpy(dest + pos, result[i].data, count, cudaMemcpyDeviceToHost));
            pos += count;
        }
        return pos;
    } catch (const std::exception &ex) {
        snprintf(err, 512, "%s", ex.what());
        return -1;
    }
}
