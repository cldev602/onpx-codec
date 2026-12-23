# ONPX file format

The version byte identifies the layout of an individual file. One release can read and write several layouts. All four layouts below are supported by the 0.1.0-alpha preview.

## Version 1

Unsigned integers use little-endian byte order. An image is stored in one file.

| Byte offset | Length | Meaning |
| --- | ---: | --- |
| 0 | 4 | ASCII ONPX |
| 4 | 1 | Version 1 |
| 5 | 1 | Encoder ID, 1 Standard. The decoder also accepts 0 Fast, 2 Ultra and 3 CPU from older files. |
| 6 | 2 | Width |
| 8 | 2 | Height |
| 10 | 4 | CRC32 of interleaved row-major RGB bytes |
| 14 | variable | Payload starting with a one-byte method |
| Final 4 bytes | 4 | CRC32 of all preceding file bytes |

The decoder chooses the payload method independently of the profile. A raw image costs 19 bytes beyond its RGB samples. Legacy AG4, AG6 and AG7 inputs have a three-byte magic, dimensions, RGB CRC and payload. They lack the version, profile and trailing checksum.

## Payloads

- 0–19 or 32–51 select a neural colour transform with optional parity features. The following byte selects the predictor prior. The next two 32-bit words give the plain and compressed model lengths. A zero compressed length signals plain model bytes. Otherwise the model uses MSZIP blocks. The decoder supplies the previous 32 KiB window using a stored Deflate block.
- 21–26 select a binary entropy model for the same tables. Byte two carries the transform. The prior is 1. The length words are followed by the packed model and the stripe stream.
- 20 stores RGB directly.
- 27 stores an adaptive palette with optional literal colours.
- 30 stores modular grid, mixed-difference or cross-channel constraints. The decoder reconstructs implied low bits in raster order and reads the free high bits from a bit stream, optionally wrapped in zlib.
- 31 stores a palette of 1–256 RGB colours and arithmetic-coded indices using already reconstructed neighbours.

### Method 27

One byte after the method selects full (0) or partial (1) mode. The remaining bytes form a single binary arithmetic-coded stream with a four-byte termination value. The RGB dictionary starts empty. Index zero denotes an explicit colour and indices 1 through 4096 follow insertion order. Full mode inserts every literal. In partial mode one coded bit per literal tells the decoder whether to insert it. The current encoder skips colours that occur once. No external table or histogram is needed.

The decoder scans left to right, top to bottom. It tests distinct nonzero indices from the left, above, upper right and upper left, then previous transitions from the left and above colours, and the first dictionary entry. Five neighbour comparisons select the probability context. On a miss it tests for a literal, then tries the recent history and a 12-bit index tree truncated to populated branches. A literal uses modulo-256 differences from the previous literal in G, R−G, B−G order, initially zero. The history and transitions update identically on both sides. See [the shared implementation](../src/icon.rs) for the exact order and context numbers.

The candidate search is encoder-only. It tests method 27 on multi-colour images with at least two pixels per horizontal run on average. It bounds the histogram at 16,384 colours and can stop early past 4,096 colours on busy input. Full mode needs at most 4,096 distinct RGB colours. Partial mode needs at most 4,096 repeated colours. Existing raw, spatial, neural and method 31 candidates remain available under their original conditions. Ties favour the pre-existing method over method 27 when the earlier candidate was already selected. Alpha and low bytes are coded independently of the selected method.

## Neural decoding

The model contains three quantized networks, 72 cumulative frequency models encoded as counts, and per-plane correction rules. Each network uses 32 inputs, 32 clipped hidden activations and two outputs for residual location and scale. Each stripe starts with a byte length including its four-byte rANS state. Frequency precision is 14 bits. Stripes use separate padded planes so their threads share no pixel state. Each stripe must consume exactly its payload and finish at state 2^23.

The Rust reference for integer rounding and interpolation is in [predict.rs](../src/predict.rs), [field.rs](../src/field.rs) and [neural.rs](../src/neural.rs). The decoder never calls the trainer. This note summarizes the layout and does not specify an independent implementation of every modelling rule.

## Version 2

Bytes 0 through 3 hold ONPX, byte 4 is 2, byte 5 repeats the nested profile and byte 6 sets flag 1 for alpha and 2 for 16-bit samples. Only flag values 1, 2 and 3 are valid. Two little-endian u32 fields follow, the byte length of a complete nested v1 RGB file and CRC32 of the uncompressed extra bytes. The v1 stream begins at offset 15. One zlib stream follows, ending immediately before a final little-endian CRC32 covering everything up to that CRC. Nested v2 is forbidden.

Each v1 pixel stores the most significant byte of R, G and B. In pixel order, append the remaining bytes in PNG sample order to the extra stream. RGBA8 stores A, RGB16 stores the three low bytes and RGBA16 stores the three low bytes followed by alpha high then low. Use Raster::read for all versions. The original decode function remains the RGB8 API.

## Experimental version 3 (RGBA8 only)

The v2 field offsets and CRC rules stay unchanged. Byte 4 is 3 and flags at byte 6 are either 1 (alpha neighbors) or 5 (also use the restored RGB). The payload after the nested v1 file is a single binary arithmetic stream instead of zlib. The encoder compares both modes to the original v2 stream and retains v2 on equal size. RGB8 and 16-bit formats are unchanged. Older readers reject version 3.

In raster order use left, upper, upper-left and upper-right alpha to choose a gradient context and a clamped linear predictor. In guided mode use RGB differences to refine the context and favor a strong matching neighbor at an edge. Encode a nonzero flag then the folded modulo-256 residual in eight bits MSB first with adaptive counts by prefix. The final four bytes flush the low bound. See src/alpha.rs and src/digits.rs for context thresholds and normalization. Decoding checks exact consumption, termination, the alpha checksum and both existing inner and outer integrity checks.

## Version 4 (selected PNG metadata)

Only files with at least one supported chunk use this wrapper. No changes are made to the nested Standard or CPU pixel stream. All outer integers are little-endian.

| Byte offset | Length | Meaning |
| --- | ---: | --- |
| 0 | 4 | ASCII ONPX |
| 4 | 1 | Version 4 |
| 5 | 1 | Profile matching the nested file |
| 6 | 1 | 0 for raw metadata or 1 for a single zlib stream when smaller |
| 7 | 4 | Byte length N of one complete v1, v2 or v3 file |
| 11 | 4 | Total decoded PNG record bytes, at most 16 MiB |
| 15 | 4 | Number of decoded record bytes to write before IDAT |
| 19 | N | Nested pixel file |
| 19 + N | variable | Metadata payload |
| Final 4 bytes | 4 | CRC32 of every preceding byte |

The decoded metadata is a concatenation of original PNG records with big-endian lengths, types, unmodified data and big-endian PNG CRC32. Only iCCP, eXIf, tEXt, zTXt and iTXt are allowed. There may be at most one ICC profile before IDAT and at most one EXIF record. The split must occur between records. Preserve the order within each group, including repeated text keywords. Never interpret compressed ICC or text contents as ONPX data. Readers reject invalid framing, unknown types, CRC errors, unused zlib input and recursive v4 streams.
