// SPDX-License-Identifier: BSD-3-Clause
//! Extended samples in PNG byte order. Only a v1 RGB stream may be nested.
use crate::{decode, encode, metadata::Metadata, Image, Profile};
use flate2::{write::ZlibEncoder, Compression, Decompress, FlushDecompress, Status};
use std::io::Write;

#[derive(Debug, PartialEq, Eq)]
pub struct Raster {
    pub(crate) rgb: Image,
    pub(crate) alpha: bool,
    pub(crate) wide: bool,
    extra: Vec<u8>,
    pub(crate) metadata: Metadata,
}

impl Raster {
    pub fn dimensions(&self) -> (usize, usize) {
        (self.rgb.width, self.rgb.height)
    }
    /// Compare all sample values, layout and dimensions, excluding metadata.
    pub fn same_samples(&self, other: &Self) -> bool {
        self.rgb == other.rgb
            && self.alpha == other.alpha
            && self.wide == other.wide
            && self.extra == other.extra
    }
    pub fn has_alpha(&self) -> bool {
        self.alpha
    }
    pub fn is_16bit(&self) -> bool {
        self.wide
    }
    pub fn split(
        width: usize,
        height: usize,
        alpha: bool,
        wide: bool,
        pixels: Vec<u8>,
    ) -> Result<Self, String> {
        let stride = (3 + usize::from(alpha)) << usize::from(wide);
        if !crate::valid(width, height) || pixels.len() != width * height * stride {
            return Err("bad raster size".into());
        }
        let rgb = Image {
            width,
            height,
            pixels: Vec::new(),
        };
        if stride == 3 {
            return Ok(Self {
                rgb: Image { pixels, ..rgb },
                alpha,
                wide,
                extra: vec![],
                metadata: Metadata::default(),
            });
        }
        // The v1 codec always sees the high byte of each RGB sample. Preserve
        // the remaining bytes in input order, even when alpha is zero.
        let mut base = Vec::with_capacity(width * height * 3);
        let mut extra = Vec::with_capacity(width * height * (stride - 3));
        for p in pixels.chunks_exact(stride) {
            for (i, &b) in p.iter().enumerate() {
                if i < (3 << usize::from(wide)) && (!wide || i % 2 == 0) {
                    base.push(b)
                } else {
                    extra.push(b)
                }
            }
        }
        Ok(Self {
            rgb: Image {
                pixels: base,
                ..rgb
            },
            alpha,
            wide,
            extra,
            metadata: Metadata::default(),
        })
    }
    pub fn samples(&self) -> Vec<u8> {
        if self.extra.is_empty() {
            return self.rgb.pixels.clone();
        }
        let mut out = Vec::with_capacity(self.rgb.pixels.len() + self.extra.len());
        let mut it = self.extra.iter().copied();
        for p in self.rgb.pixels.chunks_exact(3) {
            for &b in p {
                out.push(b);
                if self.wide {
                    out.push(it.next().unwrap())
                }
            }
            if self.alpha {
                out.extend(it.by_ref().take(1 + usize::from(self.wide)))
            }
        }
        out
    }
    pub fn encode(&self, profile: Profile) -> Result<Vec<u8>, String> {
        self.wrap_rgb(encode(&self.rgb, profile)?)
    }
    pub fn encode_batch(
        &self,
        session: &mut crate::BatchEncoder,
    ) -> Result<(Vec<u8>, crate::Route), String> {
        let (base, route) = session.rgb(&self.rgb)?;
        Ok((self.wrap_rgb(base)?, route))
    }
    fn wrap_extra(&self, base: Vec<u8>, extra: &[u8], tag: u8) -> Vec<u8> {
        let mut out = b"ONPX".to_vec();
        let layout = u8::from(self.alpha) + 2 * u8::from(self.wide);
        out.extend([
            if tag == 0 { 2 } else { 3 },
            base[5],
            if tag == 0 { layout } else { tag },
        ]);
        out.extend((base.len() as u32).to_le_bytes());
        out.extend(crc32fast::hash(&self.extra).to_le_bytes());
        out.extend(base);
        out.extend(extra);
        out.extend(crc32fast::hash(&out).to_le_bytes());
        out
    }
    fn wrap_rgb(&self, base: Vec<u8>) -> Result<Vec<u8>, String> {
        self.metadata.wrap(self.encode_pixels(base)?)
    }
    fn encode_pixels(&self, base: Vec<u8>) -> Result<Vec<u8>, String> {
        if self.extra.is_empty() {
            return Ok(base);
        }
        let mut tag = 0;
        let mut z = ZlibEncoder::new(Vec::new(), Compression::default());
        z.write_all(&self.extra).map_err(|e| e.to_string())?;
        let mut best = z.finish().map_err(|e| e.to_string())?;
        // Only RGBA8 has a predictive alpha stream. Both v3 alternatives
        // have the same framing cost as v2, so payload lengths suffice.
        if self.alpha && !self.wide {
            for guided in [false, true] {
                let candidate = crate::alpha::encode(&self.rgb, &self.extra, guided);
                if candidate.len() < best.len() {
                    tag = if guided { 5 } else { 1 };
                    best = candidate;
                }
            }
        }
        Ok(self.wrap_extra(base, &best, tag))
    }
    pub fn read(b: &[u8]) -> Result<Self, String> {
        if b.starts_with(b"ONPX\x04") {
            let (pixels, metadata) = Metadata::unpack(b)?;
            let mut raster = Self::read_pixels(pixels)?;
            raster.metadata = metadata;
            return Ok(raster);
        }
        Self::read_pixels(b)
    }
    fn read_pixels(b: &[u8]) -> Result<Self, String> {
        let predictive = b.starts_with(b"ONPX\x03");
        if !predictive && !b.starts_with(b"ONPX\x02") {
            return Ok(Self {
                rgb: decode(b)?,
                alpha: false,
                wide: false,
                extra: vec![],
                metadata: Metadata::default(),
            });
        }
        if !(42..=195_000_000).contains(&b.len())
            || if predictive {
                !matches!(b[6], 1 | 5)
            } else {
                !(1..=3).contains(&b[6])
            }
        {
            return Err("bad extended header".into());
        }
        let end = b.len() - 4;
        let cut = 15usize
            .checked_add(u32::from_le_bytes(b[7..11].try_into().unwrap()) as usize)
            .ok_or("overflow")?;
        if cut < 34
            || cut >= end
            || &b[15..20] != b"ONPX\x01"
            || b[20] != b[5]
            || crc32fast::hash(&b[..end]).to_le_bytes() != b[end..]
        {
            return Err("invalid extended frame".into());
        }
        let rgb = decode(&b[15..cut])?;
        let alpha = b[6] & 1 != 0;
        let wide = b[6] & 2 != 0;
        let n = rgb.width * rgb.height * (((3 + usize::from(alpha)) << usize::from(wide)) - 3);
        let extra = if predictive {
            crate::alpha::decode(&rgb, &b[cut..end], b[6] == 5)?
        } else {
            let mut extra = vec![0; n + 1];
            let mut z = Decompress::new(true);
            if z.decompress(&b[cut..end], &mut extra, FlushDecompress::Finish)
                .map_err(|_| "invalid extra samples")?
                != Status::StreamEnd
                || z.total_out() != n as u64
                || z.total_in() != (end - cut) as u64
            {
                return Err("invalid extra length".into());
            }
            extra.pop();
            extra
        };
        if crc32fast::hash(&extra).to_le_bytes() != b[11..15] {
            return Err("extra checksum mismatch".into());
        }
        Ok(Self {
            rgb,
            alpha,
            wide,
            extra,
            metadata: Metadata::default(),
        })
    }
}
