// SPDX-License-Identifier: BSD-3-Clause
//! Still-image import. Decoding an ONPX stream never loads a foreign codec.
use crate::{metadata::Metadata, valid, Raster};
use std::{error::Error, fs::File, io::BufReader, path::Path, process::Command};

type Result<T> = std::result::Result<T, Box<dyn Error>>;

/// Supported input extensions, shared by the CLI and portable batch launcher.
pub fn is_image(path: &Path) -> bool {
    path.extension().is_some_and(|suffix| {
        ["png", "webp", "jpg", "jpeg", "avif"]
            .iter()
            .any(|s| suffix.eq_ignore_ascii_case(s))
    })
}

impl Raster {
    /// PNG stays entirely in Rust. The Windows packages include a sibling
    /// helper for other formats, so no system codec installation is required.
    pub fn read_image(path: &Path) -> Result<Self> {
        Self::import(path, false)
    }

    /// Emit the native decoder's format notes only when encoding.
    pub fn read_for_encoding(path: &Path) -> Result<Self> {
        Self::import(path, true)
    }

    fn import(path: &Path, report: bool) -> Result<Self> {
        if !is_image(path) {
            return Err("expected a PNG, WebP, JPG, JPEG or AVIF image".into());
        }
        if path
            .extension()
            .is_some_and(|s| s.eq_ignore_ascii_case("png"))
        {
            return Self::read_png(BufReader::new(File::open(path)?));
        }
        let exe = std::env::current_exe()?.with_file_name("onpx-import.exe");
        if !exe.is_file() {
            return Err(
                "missing onpx-import.exe. Extract the complete demo or build the input helper"
                    .into(),
            );
        }
        let output = Command::new(exe).arg(std::path::absolute(path)?).output()?;
        if !output.status.success() {
            let reason = String::from_utf8_lossy(&output.stderr);
            return Err(
                format!("image import failed ({}). {}", output.status, reason.trim()).into(),
            );
        }
        if report && !output.stderr.is_empty() {
            eprintln!(
                "{}: {}",
                path.display(),
                String::from_utf8_lossy(&output.stderr).trim()
            );
        }
        Self::from_import(output.stdout)
    }

    fn from_import(mut data: Vec<u8>) -> Result<Self> {
        let header = data.get(..24).ok_or("truncated image header")?;
        let word = |i: usize| u32::from_le_bytes(header[i..i + 4].try_into().unwrap()) as usize;
        let (w, h, c, depth, icc, exif) = (word(0), word(4), word(8), word(12), word(16), word(20));
        let limit = 16 << 20;
        if !valid(w, h)
            || !matches!(c, 3 | 4)
            || !matches!(depth, 8 | 16)
            || icc > limit
            || exif > limit - icc
        {
            return Err("invalid imported image dimensions, depth or metadata".into());
        }
        let n = w * h * c * (depth / 8);
        if data.len() != 24 + n + icc + exif {
            return Err("invalid image payload length".into());
        }
        let (profile, tags) = data[24 + n..].split_at(icc);
        let metadata = Metadata::from_import(profile, tags)?;
        data.copy_within(24..24 + n, 0);
        data.truncate(n);
        let mut image = Self::split(w, h, c == 4, depth == 16, data)?;
        image.metadata = metadata;
        Ok(image)
    }
}

/// Compare complete files, including headers and retained metadata.
pub fn size_report(before: u64, after: usize) -> String {
    let mut line = format!("Input {before} B -> ONPX {after} B");
    if before > 0 {
        let ratio = 100.0 * after as f64 / before as f64;
        line += &format!(" ({ratio:.2}% of input). ");
        match (after as u64).cmp(&before) {
            std::cmp::Ordering::Less => line += &format!("Saved {:.2}%.", 100.0 - ratio),
            std::cmp::Ordering::Equal => line += "Same size.",
            std::cmp::Ordering::Greater => {
                line += &format!("WARNING: {:.2}% larger. Original kept.", ratio - 100.0)
            }
        }
    }
    line
}
