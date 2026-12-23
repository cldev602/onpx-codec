# ONPX architecture

ONPX stores one still image per file. Standard tries several ways to encode the same RGB samples and keeps the shortest payload it produces. A file carries a trained model only when the neural payload wins. Every file decodes on the CPU.

[File layout](format.md) · [Measurements](measurements.md) · [Source review](licensing.md)

## Standard encoding

```mermaid
flowchart TD
    A["Import still image"] --> B["Split samples and metadata"]
    B --> C["High byte of each RGB sample"]
    C --> D["CPU: palette and spatial candidates"]
    C --> E["CUDA: fit three predictors"]
    C --> F["Raw RGB"]
    E --> G["Pack model and rANS stripes"]
    D --> H["Compare payload bytes"]
    G --> H
    F --> H
    H --> I["Frame RGB as v1"]
    I --> J["Add v2 or v3 if needed"]
    B -->|Alpha and low bytes| J
    J --> K["Add v4 if needed"]
    B -->|Selected PNG records| K
    K --> L["Decode and compare with input"]
    L -->|Match| M["Write ONPX"]
    L -->|Mismatch| N["Return an error"]
```

PNG uses the Rust reader. For WebP, JPEG and AVIF, [the importer](../native/import.cpp) decodes one still image in a separate process. [The Rust reader](../src/import.rs) checks the returned plane sizes, then passes RGB(A) and supported metadata to the same pipeline. The helper does not participate in ONPX decoding.

[Raster::split](../src/raster.rs) separates the RGB base from the remaining sample bytes. The CPU search and NVIDIA helper can run concurrently. The host packs the Standard neural stream and checks alternative encodings of the model. [The CLI](../src/main.rs) decodes the assembled file and compares samples and retained metadata before creating the output.

Standard requires a successful CUDA fit, including on flat images. A failed helper stops compression. Earlier CPU, Fast and Ultra files remain readable. With `--skip-larger` the CLI verifies the complete stream in memory and omits the write when it exceeds the source file size.

A batch reuses the helper process and device buffers. Training starts fresh for each image.

## Why a candidate wins

[The selector](../src/encode.rs) compares serialized payloads. All candidates have the same 18 bytes of v1 framing. Alpha, low bytes and retained metadata have the same cost for a given image regardless of the RGB method. For an image with `N` pixels, raw RGB therefore caps the **base file** at `3N + 19` bytes, including its method byte. Extra samples and metadata can increase the final size.

| Method | What the payload stores |
| --- | --- |
| 20 | RGB bytes in raster order. |
| 31 | Up to 256 colours and [coded indices](../src/digits.rs). |
| 27 | An [adaptive dictionary](../src/icon.rs) with up to 4,096 entries. Partial mode can send a one-off colour as a literal without adding it. |
| 30 | [Exact relations](../src/spatial.rs) between pixels or channels and the bits those relations leave undetermined. |
| Neural | Transform ID, packed predictors, probability tables, correction rules and coded residuals. |

For example, if every blue sample satisfies `B = R + G (mod 16)`, the decoder can recover the low four blue bits from red and green. Method 30 can store the high four bits plus a shared rule. The encoder checks the relation across the image and counts the rule bytes in the comparison.

## Neural path

1. **Transform.** [The helper](../cuda/learn.cu) ranks 20 reversible transforms by sampled residual entropy. It fits the best estimate. The final selector compares actual encoded lengths.
2. **Predict.** For each transformed plane, the base predictor clamps `left + above - upper_left` between the left and upper values. A network with 32 inputs, 32 hidden units and two outputs predicts a correction and an error scale. The inputs use previously decoded neighbours and any completed earlier planes.
3. **Fit and quantize.** Standard runs 2,400 training steps per image. Each network stores 1,024 signed 8-bit input weights and 64 signed 16-bit output weights. The three networks occupy 3,456 bytes before packing. Frequency tables and correction rules cost additional bytes.
4. **Code the residual.** [Integer inference](../cuda/core.h) chooses a prediction, a sign and one of 24 contexts per plane. [Correction rules](../src/field.rs) can redistribute probability among the first 32 symbols while preserving their combined mass. [The packer](../cuda/pack.cpp) writes symbols in reverse order so range asymmetric numeral systems (rANS) decoding visits pixels in forward order.

A prediction may be wrong without losing a pixel. In one transformed plane, let `p` be the prediction, `x` the true byte and `s` the predicted sign, either +1 or −1. The encoder represents `s × (x − p)` modulo 256 as a signed residual `e`. The decoder recovers `(p + s × e) mod 256` because `s² = 1`. Both sides must reproduce the same integer prediction and symbol intervals.

## CPU decoding

```mermaid
flowchart TD
    A["Read ONPX and validate framing"] --> B["Unwrap optional metadata and extra streams"]
    B --> C{"RGB method byte"}
    C -->|20| D["Copy RGB"]
    C -->|27 or 31| E["Rebuild palette indices and colours"]
    C -->|30| F["Reconstruct implied bits"]
    C -->|Neural| G["Unpack model and validate stripe lengths"]
    G --> H["Predict and decode residuals per stripe"]
    H --> I["Invert colour transform"]
    D --> J["Check RGB checksum"]
    E --> J
    F --> J
    I --> J
    J --> K["Restore alpha and low bytes if present"]
    K --> L["Check extra samples and emit PNG with retained metadata"]
```

[RGB dispatch](../src/lib.rs) uses the method byte. A file labelled Standard may contain a palette. The decoder never repeats the encoder search.

[Neural stripes](../src/neural.rs) are up to `max(128, ceil(height / 8))` rows high. Each starts with zero padding and an independent rANS state. Up to eight stripes can decode concurrently. Within a stripe, the decoder finishes one plane before starting the next. This makes the right and lower neighbours of a completed plane available without reading future samples of the current plane.

[Portable Rust](../src/predict.rs) and [AVX2](../src/predict/avx2.rs) evaluate the same integer model. The decoder checks each stripe's final state and byte consumption. A malformed stream or checksum mismatch returns an error.

For RGBA8 the encoder compares zlib with two [predictive alpha](../src/alpha.rs) streams, one of which uses decoded RGB. The 16-bit layouts keep low RGB bytes and any alpha samples in the extra stream. [Metadata](../src/metadata.rs) preserves supported PNG records on their original side of the image data. Pixel equality does not imply byte-identical PNG files.

## Related work

These references identify shared techniques. The [source review](licensing.md) separately records the scope of code comparisons and distribution terms.

| Reference | Connection to ONPX |
| --- | --- |
| [LOCO-I / JPEG-LS](https://www.sfu.ca/~jiel/courses/861/ref/LOCOI.pdf) | Median edge prediction supplies the base estimate. |
| [JPEG XL Modular](https://github.com/libjxl/libjxl/blob/v0.13.0/lib/jxl/modular/transform/rct.cc) | Both use reversible colour transforms. ONPX defines its own modes and stream layout. |
| [Duplex Neural Networks](https://doi.org/10.1109/ACCESS.2021.3088936) | Jointly predicting a value and its uncertainty. ONPX fits one predictor per transformed plane. |
| [FNLIC](https://openaccess.thecvf.com/content/CVPR2025/papers/Zhang_Fitted_Neural_Lossless_Image_Compression_CVPR_2025_paper.pdf) | Per-image fitting. ONPX stores the quantized predictors in the image file. |
| [Asymmetric numeral systems](https://arxiv.org/abs/1311.2540) | ONPX uses byte-renormalized rANS for neural residuals. |

## Verification and viewing

Before writing an ONPX file, the encoder decodes its candidate in memory and compares all imported samples and supported metadata. This check requires no PNG export. The size report compares the full source file and ONPX stream. Lossy WebP and JPEG notices use the native decoder's header information. AVIF gets a general warning because its container alone cannot establish losslessness.

The [Windows viewer](../viewer/Viewer.cs) checks the bundled CLI digest and reads a PNG from its stdout pipe. The [offline HTML viewer](../viewer/index.html) uses the [WebAssembly adapter](../examples/viewer.rs) and processes stripes sequentially in a browser worker. Both save the decoder's PNG bytes directly without resampling the display.
