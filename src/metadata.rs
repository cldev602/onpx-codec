// SPDX-License-Identifier: BSD-3-Clause
//! Preserve selected PNG chunks verbatim, including their order on either side of IDAT.
use crate::Raster;
use flate2::{write::ZlibEncoder, Compression, Decompress, FlushDecompress, Status};
use std::io::{BufRead, Seek, SeekFrom, Write};

const LIMIT: usize = 16 * 1024 * 1024;
const HEADER: usize = 19;
const MAX_PIXELS_FILE: usize = 195_000_000;
type PngResult<T> = Result<T, Box<dyn std::error::Error>>;

#[derive(Debug, Default, PartialEq, Eq)]
pub(crate) struct Metadata {
    pub(crate) raw: Vec<u8>,
    split: usize,
}

fn keep(tag: &[u8]) -> bool {
    matches!(tag, b"iCCP" | b"eXIf" | b"tEXt" | b"zTXt" | b"iTXt")
}

impl Metadata {
    // Store imported RGB profiles and TIFF-form EXIF in the same records
    // used by the PNG path. Existing v4 readers can restore both unchanged.
    pub(crate) fn from_import(icc: &[u8], exif: &[u8]) -> PngResult<Self> {
        let mut raw = Vec::new();
        let mut add = |tag: &[u8; 4], bytes: &[u8]| -> PngResult<()> {
            if bytes.len() + 12 > LIMIT - raw.len() {
                return Err("imported metadata exceeds 16 MiB".into());
            }
            raw.extend((bytes.len() as u32).to_be_bytes());
            let start = raw.len();
            raw.extend(tag);
            raw.extend(bytes);
            raw.extend(crc32fast::hash(&raw[start..]).to_be_bytes());
            Ok(())
        };
        if !icc.is_empty() {
            let mut z = ZlibEncoder::new(b"ICC\0\0".to_vec(), Compression::default());
            z.write_all(icc)?;
            add(b"iCCP", &z.finish()?)?;
        }
        if !exif.is_empty() {
            add(b"eXIf", exif)?;
        }
        let metadata = Self {
            split: raw.len(),
            raw,
        };
        metadata.validate()?;
        Ok(metadata)
    }

    fn scan(r: &mut (impl BufRead + Seek)) -> PngResult<Self> {
        let start = r.stream_position()?;
        let mut header = [0u8; 8];
        r.read_exact(&mut header)?;
        if &header != b"\x89PNG\r\n\x1a\n" {
            return Err("expected a PNG".into());
        }
        let mut meta = Self::default();
        let mut after = false;
        loop {
            r.read_exact(&mut header)?;
            let n = u32::from_be_bytes(header[..4].try_into()?) as usize;
            if n > i32::MAX as usize {
                return Err("invalid PNG chunk length".into());
            }
            let tag = &header[4..];
            if tag == b"IEND" {
                break;
            }
            if tag == b"IDAT" {
                after = true;
            }
            if !keep(tag) {
                r.seek(SeekFrom::Current(n as i64 + 4))?;
                continue;
            }
            if n + 12 > LIMIT - meta.raw.len() {
                return Err("selected PNG metadata exceeds 16 MiB".into());
            }
            meta.raw.extend(header);
            let at = meta.raw.len();
            meta.raw.resize(at + n + 4, 0);
            r.read_exact(&mut meta.raw[at..])?;
            if !after {
                meta.split = meta.raw.len();
            }
        }
        meta.validate()?;
        r.seek(SeekFrom::Start(start))?;
        Ok(meta)
    }

    // Treat compressed PNG text and ICC data as opaque. Never interpret or
    // inflate the embedded payloads. Reject structural chunks and bad CRCs.
    fn validate(&self) -> Result<(), String> {
        if self.split > self.raw.len() {
            return Err("invalid metadata boundary".into());
        }
        let mut icc = false;
        let mut exif = false;
        for (after, mut data) in [
            (false, &self.raw[..self.split]),
            (true, &self.raw[self.split..]),
        ] {
            while !data.is_empty() {
                if data.len() < 12 {
                    return Err("truncated metadata record".into());
                }
                let n = u32::from_be_bytes(data[..4].try_into().unwrap()) as usize;
                let tag = &data[4..8];
                if n > data.len() - 12
                    || !keep(tag)
                    || crc32fast::hash(&data[4..8 + n]).to_be_bytes() != data[8 + n..12 + n]
                {
                    return Err("invalid PNG metadata record".into());
                }
                if (tag == b"iCCP" && (icc || after)) || (tag == b"eXIf" && exif) {
                    return Err("duplicate or misplaced PNG metadata".into());
                }
                icc |= tag == b"iCCP";
                exif |= tag == b"eXIf";
                data = &data[n + 12..];
            }
        }
        Ok(())
    }

    pub(crate) fn wrap(&self, pixels: Vec<u8>) -> Result<Vec<u8>, String> {
        if self.raw.is_empty() {
            return Ok(pixels);
        }
        let mut z = ZlibEncoder::new(Vec::new(), Compression::default());
        z.write_all(&self.raw).map_err(|e| e.to_string())?;
        let compressed = z.finish().map_err(|e| e.to_string())?;
        let use_zlib = compressed.len() < self.raw.len();
        let payload = if use_zlib { &compressed } else { &self.raw };
        self.wrap_payload(pixels, payload, use_zlib)
    }

    pub(crate) fn wrap_payload(
        &self,
        pixels: Vec<u8>,
        payload: &[u8],
        use_zlib: bool,
    ) -> Result<Vec<u8>, String> {
        if self.raw.is_empty() && payload.is_empty() && !use_zlib {
            return Ok(pixels);
        }
        if payload.is_empty()
            || (use_zlib && payload.len() >= self.raw.len())
            || (!use_zlib && payload != self.raw)
        {
            return Err("invalid metadata payload".into());
        }
        let mut out = Vec::with_capacity(HEADER + pixels.len() + payload.len() + 4);
        out.extend(b"ONPX\x04");
        out.extend([pixels[5], u8::from(use_zlib)]);
        for size in [pixels.len(), self.raw.len(), self.split] {
            out.extend((size as u32).to_le_bytes());
        }
        out.extend(pixels);
        out.extend(payload);
        out.extend(crc32fast::hash(&out).to_le_bytes());
        Ok(out)
    }

    pub(crate) fn unpack(b: &[u8]) -> Result<(&[u8], Self), String> {
        if !(HEADER + 19 + 1 + 4..=Raster::MAX_FILE_BYTES).contains(&b.len()) || b[6] > 1 {
            return Err("invalid v4 header".into());
        }
        let end = b.len() - 4;
        let word = |i| u32::from_le_bytes(b[i..i + 4].try_into().unwrap()) as usize;
        let (size, n, split) = (word(7), word(11), word(15));
        if !(19..=MAX_PIXELS_FILE).contains(&size)
            || size >= end - HEADER
            || !(12..=LIMIT).contains(&n)
            || split > n
            || crc32fast::hash(&b[..end]).to_le_bytes() != b[end..]
        {
            return Err("invalid v4 lengths or checksum".into());
        }
        let (pixels, payload) = b[HEADER..end].split_at(size);
        if &pixels[..4] != b"ONPX" || !(1..=3).contains(&pixels[4]) || pixels[5] != b[5] {
            return Err("invalid nested pixel stream".into());
        }
        let raw = match b[6] {
            0 if payload.len() == n => payload.to_vec(),
            1 if payload.len() < n => {
                let mut raw = vec![0; n + 1];
                let mut decoder = Decompress::new(true);
                let status = decoder
                    .decompress(payload, &mut raw, FlushDecompress::Finish)
                    .map_err(|_| "bad metadata compression")?;
                if status != Status::StreamEnd
                    || decoder.total_out() != n as u64
                    || decoder.total_in() != payload.len() as u64
                {
                    return Err("metadata length mismatch".into());
                }
                raw.pop();
                raw
            }
            _ => return Err("invalid metadata payload".into()),
        };
        let meta = Self { raw, split };
        meta.validate()?;
        Ok((pixels, meta))
    }

    fn emit<W: Write>(&self, writer: &mut png::Writer<W>, after: bool) -> PngResult<()> {
        // Only reachable for validated records.
        let mut data = if after {
            &self.raw[self.split..]
        } else {
            &self.raw[..self.split]
        };
        while !data.is_empty() {
            let n = u32::from_be_bytes(data[..4].try_into()?) as usize;
            writer.write_chunk(
                png::chunk::ChunkType(data[4..8].try_into()?),
                &data[8..8 + n],
            )?;
            data = &data[12 + n..];
        }
        Ok(())
    }
}

impl Raster {
    pub const MAX_FILE_BYTES: usize = MAX_PIXELS_FILE + HEADER + LIMIT + 4;

    /// Combined size of the preserved PNG chunks before ONPX compression.
    pub fn metadata_bytes(&self) -> usize {
        self.metadata.raw.len()
    }

    /// Read a single RGB(A) PNG, keeping ICC, EXIF and all three text chunk types.
    pub fn read_png(mut input: impl BufRead + Seek) -> PngResult<Self> {
        let metadata = Metadata::scan(&mut input)?;
        let mut decoder = png::Decoder::new(input);
        decoder.set_ignore_text_chunk(true);
        decoder.set_ignore_iccp_chunk(true);
        let mut reader = decoder.read_info()?;
        let i = reader.info();
        if !matches!(i.color_type, png::ColorType::Rgb | png::ColorType::Rgba)
            || !matches!(i.bit_depth, png::BitDepth::Eight | png::BitDepth::Sixteen)
            || i.trns.is_some()
            || i.animation_control.is_some()
        {
            return Err("expected single RGB or RGBA 8/16-bit PNG".into());
        }
        let (width, height) = (i.width as usize, i.height as usize);
        if !crate::valid(width, height) {
            return Err("image too large".into());
        }
        let alpha = i.color_type == png::ColorType::Rgba;
        let wide = i.bit_depth == png::BitDepth::Sixteen;
        let mut pixels = vec![0; reader.output_buffer_size().ok_or("oversize")?];
        reader.next_frame(&mut pixels)?;
        reader.finish()?;
        let mut img = Self::split(width, height, alpha, wide, pixels)?;
        img.metadata = metadata;
        Ok(img)
    }

    /// Export preserved chunks on the original side of the pixel data.
    pub fn write_png(&self, output: impl Write) -> PngResult<()> {
        let (w, h) = self.dimensions();
        let mut e = png::Encoder::new(output, w as u32, h as u32);
        e.set_color(if self.has_alpha() {
            png::ColorType::Rgba
        } else {
            png::ColorType::Rgb
        });
        e.set_depth(if self.is_16bit() {
            png::BitDepth::Sixteen
        } else {
            png::BitDepth::Eight
        });
        let mut writer = e.write_header()?;
        self.metadata.emit(&mut writer, false)?;
        writer.write_image_data(&self.samples())?;
        self.metadata.emit(&mut writer, true)?;
        writer.finish()?;
        Ok(())
    }
}
