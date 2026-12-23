// SPDX-License-Identifier: BSD-3-Clause
// Optional input process. Only RGB(A) samples and PNG-compatible metadata
// cross the pipe. ONPX decoding never starts this program.
#include <avif/avif.h>
#include <turbojpeg.h>
#include <webp/decode.h>
#include <webp/demux.h>
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <fcntl.h>
#include <io.h>
#include <fstream>
#include <memory>
#include <stdexcept>
#include <vector>

using Bytes = std::vector<uint8_t>;
constexpr uint32_t kMetadata = 16u << 20, kPixels = 1u << 24, kSide = 8192;

static void require(bool ok, const char* reason) {
    if (!ok) throw std::runtime_error(reason);
}

static void dimensions(uint32_t w, uint32_t h) {
    require(w && h && w <= kSide && h <= kSide && w * h <= kPixels,
            "Unsupported dimensions (maximum 8192 per side and 16777216 pixels).");
}

struct Image {
    uint32_t width = 0, height = 0, channels = 0, depth = 0;
    Bytes pixels, icc, exif;

    void allocate(uint32_t w, uint32_t h, bool alpha, bool wide = false) {
        dimensions(w, h);
        width = w;
        height = h;
        channels = alpha ? 4 : 3;
        depth = wide ? 16 : 8;
        pixels.resize(size_t(w) * h * channels * (depth / 8));
    }

    void metadata(const uint8_t* data, size_t n, bool profile) {
        if (!n) return;
        require(data && n <= kMetadata - icc.size() - exif.size(), "Metadata exceeds 16 MiB.");
        if (profile) {
            require(n >= 20 && !memcmp(data + 16, "RGB ", 4), "Expected an RGB ICC profile.");
            icc.assign(data, data + n);
        } else {
            size_t start = 0;
            require(avifGetExifTiffHeaderOffset(data, n, &start) == AVIF_RESULT_OK && start < n,
                    "Invalid EXIF header.");
            exif.assign(data + start, data + n);
        }
    }
};

static void webp(const Bytes& data, Image& out) {
    WebPData blob{data.data(), data.size()};
    std::unique_ptr<WebPDemuxer, decltype(&WebPDemuxDelete)> dm(WebPDemux(&blob), WebPDemuxDelete);
    WebPBitstreamFeatures f{};
    require(dm && WebPGetFeatures(blob.bytes, blob.size, &f) == VP8_STATUS_OK, "Invalid WebP.");
    require(!f.has_animation && WebPDemuxGetI(dm.get(), WEBP_FF_FRAME_COUNT) == 1,
            "Animated WebP is unsupported.");
    out.allocate(f.width, f.height, f.has_alpha != 0);
    for (const char* tag : {"ICCP", "EXIF"}) {
        WebPChunkIterator it{};
        if (WebPDemuxGetChunk(dm.get(), tag, 1, &it)) {
            out.metadata(it.chunk.bytes, it.chunk.size, tag[0] == 'I');
            WebPDemuxReleaseChunkIterator(&it);
        }
    }
    const int stride = int(out.channels * out.width);
    if (f.format == 1) fprintf(stderr, "Lossy WebP: ONPX preserves decoded pixels. The file may grow.\n");
    auto decode = f.has_alpha ? WebPDecodeRGBAInto : WebPDecodeRGBInto;
    require(decode(blob.bytes, blob.size, out.pixels.data(), out.pixels.size(), stride),
            "WebP decoding failed.");
}

// TurboJPEG extracts ICC segments. Keep the TIFF data of the first EXIF
// APP1 marker before the start of scan, ignoring unrelated APP1 payloads.
static bool jpegMarkers(const Bytes& b, Image& out) {
    bool hasICC = false;
    size_t pos = 2;
    while (pos < b.size() && b[pos] == 0xff) {
        while (pos < b.size() && b[pos] == 0xff) ++pos;
        if (pos == b.size()) break;
        const auto marker = b[pos++];
        if (marker == 0xda || marker == 0xd9) break;
        if (marker == 1 || (marker >= 0xd0 && marker <= 0xd8)) continue;
        if (b.size() - pos < 2) break;
        const size_t n = (size_t(b[pos]) << 8) | b[pos + 1];
        require(n >= 2 && n <= b.size() - pos, "Invalid JPEG marker size.");
        if (out.exif.empty() && marker == 0xe1 && n >= 8 && !memcmp(b.data() + pos + 2, "Exif\0\0", 6)) {
            out.metadata(b.data() + pos + 8, n - 8, false);
        }
        if (marker == 0xe2 && n >= 16 && !memcmp(b.data() + pos + 2, "ICC_PROFILE\0", 12))
            hasICC = true;
        pos += n;
    }
    return hasICC;
}

static void jpeg(const Bytes& data, Image& out) {
    std::unique_ptr<void, decltype(&tj3Destroy)> h(tj3Init(TJINIT_DECOMPRESS), tj3Destroy);
    require(bool(h), "JPEG decoder unavailable.");
    auto check = [&](int rc) {
        if (rc < 0) throw std::runtime_error(tj3GetErrorStr(h.get()));
    };
    check(tj3Set(h.get(), TJPARAM_MAXPIXELS, kPixels));
    check(tj3Set(h.get(), TJPARAM_SCANLIMIT, 256));
    check(tj3Set(h.get(), TJPARAM_MAXMEMORY, 256));
    check(tj3Set(h.get(), TJPARAM_STOPONWARNING, 1));
    check(tj3Set(h.get(), TJPARAM_SAVEMARKERS, 2));
    check(tj3DecompressHeader(h.get(), data.data(), data.size()));
    const int cs = tj3Get(h.get(), TJPARAM_COLORSPACE);
    require(tj3Get(h.get(), TJPARAM_PRECISION) == 8 &&
            (cs == TJCS_RGB || cs == TJCS_YCbCr || cs == TJCS_GRAY),
            "Expected an 8-bit colour or grayscale JPEG. CMYK is unsupported.");
    out.allocate(tj3Get(h.get(), TJPARAM_JPEGWIDTH), tj3Get(h.get(), TJPARAM_JPEGHEIGHT), false);
    if (!tj3Get(h.get(), TJPARAM_LOSSLESS))
        fprintf(stderr, "Lossy JPEG: ONPX preserves decoded pixels. The file may grow.\n");
    if (jpegMarkers(data, out)) {
        uint8_t* icc = nullptr;
        size_t size = 0;
        check(tj3GetICCProfile(h.get(), &icc, &size));
        std::unique_ptr<uint8_t, decltype(&tj3Free)> buffer(icc, tj3Free);
        out.metadata(icc, size, true);
    }
    check(tj3Decompress8(h.get(), data.data(), data.size(), out.pixels.data(), 0, TJPF_RGB));
}

static void avif(const Bytes& data, Image& out) {
    std::unique_ptr<avifDecoder, decltype(&avifDecoderDestroy)> d(avifDecoderCreate(), avifDecoderDestroy);
    require(bool(d), "AVIF decoder unavailable.");
    d->maxThreads = 4;
    d->imageSizeLimit = kPixels;
    d->imageDimensionLimit = kSide;
    d->imageCountLimit = 1;
    d->ignoreXMP = AVIF_TRUE;
    auto check = [](avifResult rc) {
        if (rc != AVIF_RESULT_OK) throw std::runtime_error(avifResultToString(rc));
    };
    check(avifDecoderSetIOMemory(d.get(), data.data(), data.size()));
    check(avifDecoderParse(d.get()));
    require(d->imageCount == 1 && !d->imageSequenceTrackPresent, "AVIF sequences are unsupported.");
    check(avifDecoderNextImage(d.get()));
    const avifImage& img = *d->image;
    dimensions(img.width, img.height);
    out.metadata(img.icc.data, img.icc.size, true);
    out.metadata(img.exif.data, img.exif.size, false);

    avifCropRect crop{0, 0, img.width, img.height};
    if (img.transformFlags & AVIF_TRANSFORM_CLAP) {
        require(avifCropRectFromCleanApertureBox(&crop, &img.clap, img.width, img.height, nullptr),
                "Unsupported AVIF crop.");
    }
    require(crop.x < img.width && crop.y < img.height && crop.width <= img.width - crop.x &&
            crop.height <= img.height - crop.y, "Invalid AVIF crop.");
    const int angle = img.transformFlags & AVIF_TRANSFORM_IROT ? img.irot.angle : 0;
    const int mirror = img.transformFlags & AVIF_TRANSFORM_IMIR ? img.imir.axis : -1;
    const bool swap = angle % 2 != 0;
    out.allocate(swap ? crop.height : crop.width, swap ? crop.width : crop.height,
                 img.alphaPlane != nullptr, img.depth > 8);
    // AVIF container transforms take precedence over the EXIF orientation.
    if (!out.exif.empty()) {
        size_t offset = 0;
        check(avifGetExifOrientationOffset(out.exif.data(), out.exif.size(), &offset));
        if (offset < out.exif.size()) out.exif[offset] = 1;
    }
    avifRGBImage rgb{};
    avifRGBImageSetDefaults(&rgb, &img);
    rgb.format = out.channels == 4 ? AVIF_RGB_FORMAT_RGBA : AVIF_RGB_FORMAT_RGB;
    require(img.depth == 8 || img.depth == 10 || img.depth == 12, "Unsupported AVIF bit depth.");
    rgb.depth = img.depth;
    rgb.alphaPremultiplied = AVIF_FALSE;
    const uint32_t stride = out.channels * (out.depth / 8);
    rgb.rowBytes = img.width * stride;
    Bytes decoded(size_t(rgb.rowBytes) * img.height);
    rgb.pixels = decoded.data();
    check(avifImageYUVToRGB(&img, &rgb));
    // Apply clean aperture, counterclockwise rotation and mirror in order.
    for (uint32_t y = 0; y < crop.height; ++y) {
        for (uint32_t x = 0; x < crop.width; ++x) {
            uint32_t u = swap ? y : x, v = swap ? x : y;
            if (angle == 2 || angle == 3) u = out.width - 1 - u;
            if (angle == 1 || angle == 2) v = out.height - 1 - v;
            if (mirror == 0) v = out.height - 1 - v;
            if (mirror == 1) u = out.width - 1 - u;
            const auto src = decoded.data() + (y + crop.y) * rgb.rowBytes + (x + crop.x) * stride;
            auto dst = out.pixels.data() + (v * out.width + u) * stride;
            if (out.depth == 8) {
                memcpy(dst, src, stride);
            } else {
                // Scale the decoded 10/12-bit integers to full-range PNG16.
                // Nearest rounding in the other direction recovers every sample.
                const uint32_t max = (1u << img.depth) - 1;
                for (uint32_t i = 0; i < stride; i += 2) {
                    const uint32_t sample = src[i] | (uint32_t(src[i + 1]) << 8);
                    const uint32_t scaled = (sample * 65535 + max / 2) / max;
                    dst[i] = uint8_t(scaled >> 8);
                    dst[i + 1] = uint8_t(scaled);
                }
            }
        }
    }
}

int wmain(int argc, wchar_t** argv) {
    try {
        require(argc == 2, "Expected one input path.");
        std::ifstream f(argv[1], std::ios::binary | std::ios::ate);
        const auto n = f.tellg();
        require(n >= 12 && n <= (256 << 20), "Unreadable image or file outside the 256 MiB input limit.");
        Bytes data(static_cast<size_t>(n));
        require(bool(f.seekg(0).read(reinterpret_cast<char*>(data.data()), data.size())), "Cannot read input.");
        Image out;
        if (data[0] == 0xff && data[1] == 0xd8) {
            jpeg(data, out);
        } else if (!memcmp(data.data(), "RIFF", 4) && !memcmp(data.data() + 8, "WEBP", 4)) {
            webp(data, out);
        } else {
            avifROData blob{data.data(), data.size()};
            require(avifPeekCompatibleFileType(&blob), "Expected JPEG, WebP or AVIF.");
            avif(data, out);
            fprintf(stderr, "AVIF may be lossy. ONPX preserves decoded pixels. The file may grow.\n");
        }
        // Six little-endian u32 values, then samples, RGB ICC and TIFF EXIF.
        uint32_t header[] = {out.width, out.height, out.channels, out.depth,
                             uint32_t(out.icc.size()), uint32_t(out.exif.size())};
        require(_setmode(_fileno(stdout), _O_BINARY) != -1, "Cannot open output pipe.");
        require(fwrite(header, 1, sizeof(header), stdout) == sizeof(header), "Cannot send header.");
        for (auto b : {&out.pixels, &out.icc, &out.exif}) {
            if (!b->empty()) require(fwrite(b->data(), 1, b->size(), stdout) == b->size(), "Cannot send image.");
        }
        require(fflush(stdout) == 0, "Cannot flush output.");
        return 0;
    } catch (const std::exception& e) {
        fprintf(stderr, "Image import failed: %s\n", e.what());
        return 1;
    }
}
