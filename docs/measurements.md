# ONPX Standard measurements

These are archived results for 0.0.1-alpha on Windows x64, an Intel Core i5-10600KF and a GeForce RTX 3070. Both datasets were used during development. The figures describe this build and hardware.

## Full-resolution photographs

Each RGB8 image was encoded separately with `--standard` after removing ancillary PNG chunks. The CPU decoder restored all 124 images with zero differing pixels. This run covers photographs only. It does not measure alpha, 16-bit samples or metadata preservation.

| Dataset | Images | ONPX bytes | Bits per sample | Encode (s/image) | Decode (s/image) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Kodak | 24 | 8,748,801 | 2.472 | 1.263 | 0.200 |
| [DIV2K validation HR](https://data.vision.ee.ethz.ch/cvl/DIV2K/) | 100 | 280,042,075 | 2.634 | 2.203 | 1.057 |

Bits per sample = 8 × total ONPX bytes / total RGB channel samples. Larger images contribute proportionally more samples. Times are arithmetic means of separate CLI invocations including process startup and file I/O. Encoding includes the CLI round trip. The independent PNG comparison was untimed.

**Example.** The file for `kodim01.png` contains 10,915 bytes of packed model data, 388,815 bytes of coded stripes including rANS states, and 44 bytes of framing including length fields. The total is 399,774 bytes, or 2.711 bits per sample at 768 × 512 × 3 samples.

## Component tests

Each row changes one configuration relative to Standard. Values are changes in total file bytes over the same images, computed as `100 × (variant bytes / Standard bytes − 1)`. Positive values mean larger files. The changes interact and cannot be added.

| Change from Standard | Kodak | DIV2K |
| --- | ---: | ---: |
| Remove the neural correction and scale outputs | +16.512% | +17.544% |
| Disable probability correction rules | +15.312% | +1.042% |
| Fix the colour transform to identity and refit | +15.318% | +4.519% |
| Reduce hidden width from 32 to 16 | +0.771% | +0.928% |
| Increase hidden width from 32 to 64 | −0.013% | −0.443% |

Removing the network leaves the median edge predictor and a single context per plane. The tables and rules are refitted. This measures the combined effect of both outputs against that specific baseline. Identity RGB still allows cross-plane features. Doubling the hidden width saved 1,134 bytes across Kodak and 1,239,977 bytes across DIV2K.

These research builds used batch Standard with per-image initialization. The 124 baseline file hashes matched the single-image run. All 744 image and configuration pairs passed the encoder's round-trip check. A separate check decoded 24 saved files and compared their RGB samples. The modified network layouts are experimental and unavailable as release flags.

## Repeat the baseline

Use the [Windows build instructions](../README.md) and the matching NVIDIA helper. Use the Kodak Lossless True Color Image Suite (kodim01–kodim24) and DIV2K validation images 0801–0900 at original dimensions. Prepare RGB8 PNGs without ancillary chunks. For each image, use fresh output paths and time the first two commands separately.

```powershell
& $onpx encode input.png image.onpx --standard
& $onpx decode image.onpx restored.png
& $onpx verify image.onpx input.png
& $onpx verify image.onpx restored.png
```

Record the complete file length, dimensions and timings. Compare the decoded RGB samples with the input using an independent PNG reader. GPU model, driver and floating-point training can affect the encoded size. The [architecture](architecture.md) describes the integer decoder and byte accounting.
