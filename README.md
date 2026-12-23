# ONPX

ONPX is an experimental lossless image codec. The Windows demos accept still PNG, WebP, JPEG and AVIF files and restore them as PNG. Standard encoding requires an NVIDIA GPU. The Rust decoder runs on the CPU without CUDA or external model files.

## Windows x64

To create `ONPX-0.1.0-alpha-Portable-Windows-x64.zip`, follow the [Windows packaging instructions](docs/licensing.md#recheck-locally). Verify the ZIP with its companion SHA-256 file before use. Standard requires an NVIDIA GPU with compute capability 7.5 or newer and a compatible driver. Read the [GPU terms](docs/GPU-TERMS.txt). The [ONPX GUI](https://github.com/cldev602/onpx-gui) provides same-folder conversion and a size filter.

Extract the whole ZIP to a writable folder. Drop an image onto `START.bat`. ONPX verifies the decoded pixels and supported metadata in memory, reports the size change and writes only an `.onpx` file in `output`. Drop that file onto `START.bat` to export a PNG.

The ZIP includes **ONPX Viewer**. Open `ONPX-Viewer.exe` on Windows or `ONPX-Viewer.html` offline in Chrome or Edge. Drop an ONPX file into the viewer, zoom or select **Save PNG**. Viewing requires no GPU.

**Already compressed images.** Lossy WebP, JPEG and AVIF are accepted. ONPX preserves the pixels produced by its importer. It cannot undo earlier loss or reconstruct the original compressed file. Output can be larger, especially for lossy inputs. For lossless compression comparisons, start from identical pixels.

## Build

Use stable Rust and Cargo. Run these commands in PowerShell from the repository root.

```powershell
cargo build --release --locked
$onpx = ".\target\release\onpx.exe"
```

Cargo alone supports PNG input and all ONPX decoding. For WebP, JPG/JPEG and AVIF input, [build the optional importer](docs/licensing.md#building-the-windows-importer) and keep `onpx-import.exe` beside `onpx.exe`.

For NVIDIA encoding, install the Visual Studio x64 C++ build tools and CUDA Toolkit with cuBLAS. Make sure `nvcc` and the runtime libraries are on PATH, then run `.\cuda\build.cmd`.

## Usage

```powershell
& $onpx encode input.png image.onpx --standard
& $onpx verify image.onpx input.png
& $onpx decode image.onpx restored.png
```

Replace `input.png` with a supported image path for both encoding and verification. The Windows demos accept drag and drop or mixed batches in the `input` folder.

Add `--skip-larger` to skip writing a verified ONPX file if it exceeds the complete source file size. The CLI writes all results by default. A skipped image is reported on stdout and counts as success. PNG export is unaffected.

```powershell
& $onpx encode input.png standard.onpx --skip-larger
& $onpx batch input_folder new_output_folder --skip-larger
```

Use new output paths. Run `& $onpx --help` for all options.

## Limits

- RGB/RGBA PNG (8/16 bits), still WebP, 8-bit JPEG including grayscale, and still AVIF (8/10/12 bits). AVIF depths above 8 use 16-bit RGB(A). CMYK JPEG and animation are unsupported.
- Maximum 8,192 pixels per side and 16,777,216 pixels total. The native importer accepts files up to 256 MiB.
- The offline HTML viewer accepts ONPX files up to 128 MiB. Use the Windows viewer or CLI for larger files.
- The restored PNG preserves the imported samples, including RGB under zero alpha. AVIF color conversion may differ across decoders.
- RGB ICC, EXIF and PNG text are retained up to 16 MiB combined. AVIF rotation and mirroring are applied during import. Other metadata is discarded. Check for private metadata before sharing.

This is an alpha build. Keep originals and use trusted files.

## Documentation

[Architecture](docs/architecture.md) | [File format](docs/format.md) | [Measurements](docs/measurements.md) | [GPU demo](docs/portable.txt)

## License

This software is based in part on the work of the Independent JPEG Group.

[BSD 3-Clause](LICENSE) | [Third-party notices](THIRD_PARTY_NOTICES.md) | [GPU terms](docs/GPU-TERMS.txt) | [Source and redistribution](docs/licensing.md)
