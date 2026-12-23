// SPDX-License-Identifier: BSD-3-Clause
#pragma once
#include "gpu_binary.cuh"
namespace resident {
__global__ void scoreSurvey(const U *hist, int *choice) {
    __shared__ double costs[NT * PR * C];
    int t = threadIdx.x;
    const U *p = hist + t * HH;
    double s = 0;
    for (int i = 0; i < 10; i++, p += 256) {
        int n = 0;
        for (int j = 0; j < 256; j++)
            if (p[j]) {
                n += p[j];
                s -= p[j] * log2(double(p[j]));
            }
        if (n)
            s += n * log2(double(n));
    }
    costs[t] = s;
    __syncthreads();
    if (t)
        return;
    double best = 1.e30;
    for (int m = 0; m < NT; m++) {
        double cost = 0;
        for (int c = 0; c < C; c++) {
            double v = 1.e30;
            for (int j = 0; j < PR; ++j)
                v = fmin(v, costs[(m * PR + j) * C + c]);
            cost += v;
        }
        if (cost < best) {
            best = cost;
            *choice = m;
        }
    }
}
__global__ void frequencies(const U *syms, int n, U *hist) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < C * n)
        atomicAdd(hist + (i / n) * NCTX * 256 + (syms[i] & 65535), 1u);
}
struct Model {
    Interval table[C * NCTX * 256];
    U mass[C * NCTX], freq[C * NCTX * 32], gain[129];
    int length, start, active, enabled;
    B bytes[ModelCap];
};
__global__ void normalize(Model *model, const U *hist) {
    int k = blockIdx.x;
    const U *count = hist + 256 * k;
    Interval *row = model->table + 256 * k;
    U total = 0;
    int sum = 0, peak = 0;
    for (int i = 0; i < 256; i++)
        total += count[i];
    for (int i = 0; i < 256; i++) {
        int f = count[i] ? mx(1, int((Large(count[i]) * TOT + total / 2) / total)) : 0;
        row[i].freq = f;
        sum += f;
        if (f > row[peak].freq)
            peak = i;
    }
    if (total && sum < TOT)
        row[peak].freq += TOT - sum;
    while (sum > TOT) {
        for (int i = 0; i < 256; i++)
            if (row[i].freq > row[peak].freq)
                peak = i;
        int take = mn(sum - TOT, mx(1, row[peak].freq / 8));
        row[peak].freq -= take;
        sum -= take;
    }
    sum = 0;
    for (int i = 0; i < 256; i++) {
        row[i].start = sum;
        sum += row[i].freq;
        if (i < 32) {
            model->freq[k * 32 + i] = row[i].freq;
            model->mass[k] = sum;
        }
    }
}
__global__ void startModel(Model *model, const Net *nets) {
    U t[] = {65536, 71468, 77936, 84990, 92682, 101070, 110218, 120194};
    for (int i = 0; i <= 128; i++) {
        int shift = i / 8 - 8;
        U a = t[i % 8];
        model->gain[i] = shift < 0 ? a >> (-shift) : a << shift;
    }
    Writer out{model->bytes, ModelCap, 0};
    for (int i = 0; i < sizeof(Net) * C; i++)
        out.byte(reinterpret_cast<const B *>(nets)[i]);
    for (int i = 0; i < C * NCTX; i++) {
        Interval *row = model->table + 256 * i;
        int n = 256;
        while (n && !row[n - 1].freq)
            n--;
        out.var(n);
        for (int j = 0; j + 1 < n; j++)
            out.var(row[j].freq);
    }
    model->length = out.pos;
}
struct RuleFit {
    double gain;
    int bits;
};
__global__ void fitRows(const Large *hist, Model *model, RuleFit *fits, int8_t *lut) {
    int row = blockIdx.x;
    __shared__ double obs[256], expct[256], g[256];
    __shared__ int active[256], chosen;
    __shared__ double high;
    __shared__ int8_t logs[256], winner[256];
    int j = threadIdx.x;
    obs[j] = double(hist[row * 256 + j]);
    expct[j] = double(hist[65536 + row * 256 + j]) / 16777216.;
    if (!j) {
        high = 0;
        chosen = 0;
    }
    __syncthreads();
    for (int k = 8; k >= 1; k--) {
        int n = 1 << k;
        if (j < n) {
            double x = obs[j], y = expct[j];
            int l = fabs(x - y) < 1.45 * sqrt(y + 1)
                        ? 0
                        : clip(int(round(8 * log2((x + 1.2) / (y + 1.2)))), -48, 48);
            logs[j] = int8_t(l);
            active[j] = l != 0;
            double a = double(model->gain[64 + l]) / 65536.;
            g[j] = l ? x * log2(a) - y * (a - 1) * 1.442695040889 : 0;
        }
        __syncthreads();
        for (int step = n / 2; step; step /= 2) {
            if (j < step) {
                active[j] += active[j + step];
                g[j] += g[j + step];
            }
            __syncthreads();
        }
        if (!j) {
            double value = g[0] - (9 + active[0] * (5. + log2(double(n) / mx(1, active[0]))));
            if (value > high) {
                chosen = k;
                high = value;
            }
        }
        __syncthreads();
        if (chosen == k)
            winner[j] = logs[j % n];
        if (j < n / 2) {
            obs[j] += obs[j + n / 2];
            expct[j] += expct[j + n / 2];
        }
        __syncthreads();
    }
    if (!j)
        fits[row] = {high, chosen};
    lut[row * 256 + j] = chosen ? winner[j] : 0;
}
__global__ void beginChannel(Model *m) {
    m->start = m->length++;
    m->bytes[m->start] = 0;
    m->active = 0;
}
__global__ void addRule(Model *m, int id, const RuleFit *fits, const int8_t *lut) {
    int n = rows(id);
    double gain = 0;
    for (int r = 0; r < n; r++)
        gain += fits[r].gain;
    m->enabled = gain > 64;
    if (!m->enabled)
        return;
    m->active = 1;
    Writer out{m->bytes, ModelCap, m->length};
    ++m->bytes[m->start];
    out.byte(id);
    for (int r = 0; r < n; r++) {
        int b = fits[r].bits;
        out.byte(b);
        if (b)
            for (int j = 0; j < 1 << b; j++)
                out.byte(lut[256 * r + j]);
    }
    m->length = out.pos;
}
struct Stripe {
    U x;
    int bytes;
};
constexpr int AnsChunk = 262144;
// Independent stripe states, each continued across bounded launches.
__global__ void rans(const Model *m, const U *words, const U *corrected, int w, int h, int skip,
                     Stripe *stripes, B *rev) {
    int s = blockIdx.x, n = w * h, begin = s * w * stripesize(h);
    int len = mn(w * stripesize(h), n - begin), count = C * len;
    if (skip >= count)
        return;
    Stripe state = skip ? stripes[s] : Stripe{START, 0};
    U x = state.x;
    int pos = state.bytes;
    __shared__ Interval intervals[256];
    __shared__ U inverses[256];
    const int t = threadIdx.x;
    for (int start = skip; start < mn(count, skip + AnsChunk); start += 256) {
        int k = count - 1 - start - t;
        if (k >= 0) {
            int c = k / len, i = c * n + begin + k % len;
            U adj = corrected[i];
            Interval a = adj ? Interval{uint16_t(adj), uint16_t(adj >> 16)}
                             : m->table[c * NCTX * 256 + (words[i] & 65535)];
            intervals[t] = a;
            inverses[t] = 0xffffffffu / a.freq;
        }
        __syncthreads();
        if (!t)
            for (int j = 0; j < mn(256, count - start); ++j) {
                Interval a = intervals[j];
                while (x >= U(a.freq) * ((START >> PREC) << 8)) {
                    rev[begin * 6 + pos++] = B(x);
                    x >>= 8;
                }
                // The reciprocal underestimates floor(x/f) by at most one.
                U q = __umulhi(x, inverses[j]), r = x - q * a.freq;
                if (r >= a.freq) {
                    q++;
                    r -= a.freq;
                }
                x = (q << PREC) + r + a.start;
            }
        __syncthreads();
    }
    if (threadIdx.x)
        return;
    stripes[s] = {x, pos};
}
__global__ void assemble(const Model *m, const int *mode, const B *packed, const int *sizes,
                         const Stripe *stripes, const B *rev, int w, int h, B *body, Payload *parts) {
    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    int n = w * h, modelSize = m->length, best = -1;
    for (int j = 0; j < 6; j++)
        if (sizes[j] > 0 && sizes[j] < modelSize) {
            best = j;
            modelSize = sizes[j];
        }
    int head = 10 + modelSize, total = head;
    for (int s = 0; s < countRows(h); s++)
        total += 8 + stripes[s].bytes;
    if (total >= 3 * n + 1)
        return;
    if (!idx) {
        parts[Neural] = {body, total, 0};
        Writer out{body, head, 0};
        out.byte(best < 0 ? *mode : 21 + best);
        out.byte(best < 0 ? 1 : *mode);
        out.word(m->length);
        out.word(best < 0 ? 0 : modelSize);
    }
    if (idx < modelSize)
        body[10 + idx] = best < 0 ? m->bytes[idx] : packed[best * ModelCap + idx];
    for (int s = 0; s < countRows(h); ++s) {
        int len = stripes[s].bytes;
        if (idx == 0) {
            Writer out{body, total, head};
            out.word(len + 4);
            out.word(stripes[s].x);
        }
        if (idx >= head + 8 && idx < head + 8 + len)
            body[idx] = rev[6 * s * w * stripesize(h) + head + 8 + len - 1 - idx];
        head += 8 + len;
    }
}
inline void neural(Pool &pool, int w, int h, Payload *parts, cudaEvent_t *events,
                   const std::function<void()> &submit) {
    int n = w * h, runs = mn(2048, (n + 63) / 64);
    auto &d = dev;
    auto mode = pool.alloc<int>(1);
    d.hist.zero(NT * PR * C * HH);
    survey<<<dim3(mn(24, (runs + 3) / 4), NT * PR * C), 256>>>(d.rgb.ptr, w, h, runs, d.hist.ptr);
    scoreSurvey<<<1, NT * PR * C>>>(d.hist.ptr, mode);
    d.planes.zero(C * area(w, h));
    makeplanes<<<(n + 255) / 256, 256>>>(d.rgb.ptr, w, h, 0, d.planes.ptr, mode);
    prepare<<<dim3((n + 255) / 256, C), 256>>>(d.planes.ptr, w, h, d.x.ptr, d.base.ptr);
    GPU(cudaGetLastError());
    train(n, 2400, nullptr, submit);
    GPU(cudaEventRecord(events[3]));
    inference<<<dim3((n + 127) / 128, C), 128>>>(d.x.ptr, d.base.ptr, w, h, d.planes.ptr, d.nets.ptr,
                                                 d.coded.ptr);
    Model *m = pool.alloc<Model>(1, true);
    d.hist.zero(C * NCTX * 256);
    frequencies<<<(C * n + 255) / 256, 256>>>(d.coded.ptr, n, d.hist.ptr);
    normalize<<<C * NCTX, 1>>>(m, d.hist.ptr);
    startModel<<<1, 1>>>(m, d.nets.ptr);
    GPU(cudaMemcpyToSymbol(scales, m->gain, sizeof(m->gain), 0, cudaMemcpyDeviceToDevice));
    hist4.grow(2 * 65536);
    changes.grow(65536);
    auto fits = pool.alloc<RuleFit>(256);
    auto adjusted = pool.alloc<U>(3 * n, true);
    for (int c = 0; c < C; c++) {
        beginChannel<<<1, 1>>>(m);
        if (n < 4096)
            continue;
        GPU(cudaMemcpyToSymbol(masses, m->mass + c * NCTX, sizeof(masses), 0, cudaMemcpyDeviceToDevice));
        GPU(cudaMemcpyToSymbol(freqs, m->freq + c * NCTX * 32, sizeof(freqs), 0,
                               cudaMemcpyDeviceToDevice));
        GPU(cudaMemset(scores4(), 0, size_t(n) * 64));
        std::vector<int> ids;
        if (c == 2)
            ids = {2, 20, 3, 4, 0, 14, 15, 12, 13, 19, 1, 17, 16, 21, 18};
        if (c == 1)
            ids = {3, 0, 1, 5, 18};
        if (!c)
            ids = {0, 18};
        for (int id : {22, 23, 6, 7, 8, 9, 10, 11})
            ids.push_back(id);
        for (int id : ids) {
            hist4.zero(2 * 65536);
            projectCounts<false>
                <<<(n + 7) / 8, 256>>>(d.coded.ptr, w, h, c, id, scores4(), hist4.ptr, nullptr);
            fitRows<<<rows(id), 256>>>(hist4.ptr, m, fits, changes.ptr);
            addRule<<<1, 1>>>(m, id, fits, changes.ptr);
            projectCounts<true><<<(n + 7) / 8, 256>>>(d.coded.ptr, w, h, c, id, scores4(), nullptr,
                                                      changes.ptr, &m->enabled);
        }
        intervals4<<<(n + 7) / 8, 256>>>(n, c, d.coded.ptr, scores4(), adjusted + c * n, &m->active);
    }
    GPU(cudaGetLastError());
    auto rules = pool.alloc<PlaneRule>(6 * ((ModelCap + 15) / 16));
    auto tables = pool.alloc<U>(6 * 6144, true);
    auto packed = pool.alloc<B>(6 * ModelCap);
    auto sizes = pool.alloc<int>(6, true);
    auto states = pool.alloc<State>(6);
    auto stripes = pool.alloc<Stripe>(8);
    auto rev = pool.alloc<B>(6 * n);
    auto body = pool.alloc<B>(3 * n + 1);
    factor<<<dim3((ModelCap + 2047) / 2048, 6), 128>>>(m->bytes, &m->length, rules);
    for (int i = 0; i < ModelCap; i += 16384)
        packModels<<<6, 128>>>(m->bytes, &m->length, rules, packed, sizes, tables, states, i);
    GPU(cudaEventRecord(events[4]));
    for (int i = 0; i < 3 * w * mn(stripesize(h), h); i += AnsChunk)
        rans<<<countRows(h), 256>>>(m, d.coded.ptr, adjusted, w, h, i, stripes, rev);
    assemble<<<(3 * n + 256) / 256, 256>>>(m, mode, packed, sizes, stripes, rev, w, h, body, parts);
    GPU(cudaGetLastError());
}
} // namespace resident
