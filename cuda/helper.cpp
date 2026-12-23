// SPDX-License-Identifier: BSD-3-Clause
// Private, length-framed interface to the Rust front end.
#include <cstdio>
#include <cstring>
#include <cstdint>
#include <vector>
#include <io.h>
#include <fcntl.h>
extern "C" int fit(const uint8_t *, int, int, uint8_t *, int, char *);
extern "C" int residentFit(const uint8_t *, int, int, const uint8_t *, int, const uint8_t *, int,
                           uint8_t *, int, char *);
static int request(const uint32_t wh[2], bool gpu) {
    if (!wh[0] || !wh[1] || wh[0] > 8192 || wh[1] > 8192 ||
        wh[0] * wh[1] > 16777216)
        return 2;
    uint32_t layout[2] = {};
    if (gpu && (fread(layout, 4, 2, stdin) != 2 || layout[1] > 16777216 ||
                (layout[0] != 0 && layout[0] != 1 && layout[0] != 3 && layout[0] != 5)))
        return 2;
    std::vector<uint8_t> a(wh[0] * wh[1] * 3), extra(wh[0] * wh[1] * layout[0]), meta(layout[1]);
    std::vector<uint8_t> dst(gpu ? a.size() + extra.size() + extra.size() / 100 + meta.size() + 1024
                                 : a.size() * 2 + 450000);
    if (fread(a.data(), 1, a.size(), stdin) != a.size())
        return 3;
    char err[512] = {};
    if (!extra.empty() && fread(extra.data(), 1, extra.size(), stdin) != extra.size())
        return 3;
    if (!meta.empty() && fread(meta.data(), 1, meta.size(), stdin) != meta.size())
        return 3;
    int n = gpu ? residentFit(a.data(), wh[0], wh[1], extra.data(), layout[0], meta.data(), layout[1],
                              dst.data(), int(dst.size()), err)
                : fit(a.data(), wh[0], wh[1], dst.data(), int(dst.size()), err);
    if (n <= 0) {
        fprintf(stderr, "CUDA fit failed: %s\n", err);
        return 4;
    }
    if (fwrite(&n, 4, 1, stdout) != 1 || fwrite(dst.data(), 1, n, stdout) != size_t(n))
        return 5;
    return fflush(stdout) != 0;
}

int main(int argc, char **argv) {
    if (argc != 2)
        return 1;
    const bool gpu = std::strcmp(argv[1], "gpu") == 0;
    const bool batch = std::strcmp(argv[1], "batch") == 0;
    if (!batch && !gpu && std::strcmp(argv[1], "base") != 0)
        return 1;
    _setmode(_fileno(stdin), _O_BINARY);
    _setmode(_fileno(stdout), _O_BINARY);
    // Each frame is independent. The process retains the CUDA context,
    // cuBLAS handle, stream and grow-only device buffers until input EOF.
    do {
        uint32_t wh[2];
        size_t bytes = fread(wh, 1, sizeof(wh), stdin);
        if (batch && bytes == 0 && feof(stdin))
            return 0;
        if (bytes != sizeof(wh))
            return 2;
        int status = request(wh, gpu);
        if (status)
            return status;
    } while (batch);
    return 0;
}
