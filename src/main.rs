// SPDX-License-Identifier: BSD-3-Clause
#![forbid(unsafe_code)]
use onpx::{BatchEncoder, Profile, Raster};
use std::{
    env, fs,
    io::{BufWriter, Write},
    path::Path,
};
const HELP:&str="onpx encode INPUT OUTPUT.onpx [--standard] [--skip-larger]\nonpx batch INPUT_DIR NEW_OUTPUT_DIR [--standard] [--skip-larger]\nonpx decode INPUT.onpx OUTPUT.png\nonpx preview INPUT.onpx (binary PNG to stdout)\nonpx verify INPUT.onpx [ORIGINAL]\nonpx info INPUT.onpx\nImage input: PNG, WebP, JPG, JPEG or AVIF. Restored images are PNG.";
type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;
fn save_verified(img: &Raster, bytes: &[u8], dst: &Path, limit: Option<u64>) -> Result<()> {
    if Raster::read(bytes)? != *img {
        return Err("round trip failed".into());
    }
    if limit.is_some_and(|n| bytes.len() as u64 > n) {
        println!(
            "Skipped larger ONPX file ({} bytes). No output written.",
            bytes.len()
        );
        return Ok(());
    }
    fs::File::create_new(dst)?.write_all(bytes)?;
    Ok(())
}
fn batch(src: &Path, dst: &Path, skip_larger: bool) -> Result<()> {
    let mut files = vec![];
    for item in fs::read_dir(src)? {
        let item = item?;
        if item.file_type()?.is_file() && onpx::is_image(&item.path()) {
            files.push(item.path());
        }
    }
    if files.is_empty() {
        return Err("no supported input images".into());
    }
    files.sort();
    // Preserve legacy PNG-only names. Keep extensions for mixed datasets
    // so photo.png and photo.jpg cannot overwrite one another.
    let keep_ext = files
        .iter()
        .any(|p| !p.extension().unwrap().eq_ignore_ascii_case("png"));
    fs::create_dir(dst)?;
    let mut session = BatchEncoder::default();
    for (i, path) in files.iter().enumerate() {
        let t = std::time::Instant::now();
        let result = (|| -> Result<_> {
            let img = Raster::read_for_encoding(path)?;
            let before = fs::metadata(path)?.len();
            let (bytes, route) = img.encode_batch(&mut session)?;
            let mut out = dst.join(path.file_name().unwrap());
            if keep_ext {
                out.as_mut_os_string().push(".onpx");
            } else {
                out.set_extension("onpx");
            }
            save_verified(&img, &bytes, &out, skip_larger.then_some(before))?;
            eprintln!(
                "{}: {}",
                path.display(),
                onpx::size_report(before, bytes.len())
            );
            Ok((route, bytes.len()))
        })();
        let (route, size) = result.map_err(|e| format!("{}: {e}", path.display()))?;
        println!(
            "{}\t{route:?}\t{size}\t{}\t{}",
            i + 1,
            t.elapsed().as_micros(),
            path.file_name().unwrap().to_string_lossy()
        );
    }
    session.close()?;
    Ok(())
}
fn run() -> Result<()> {
    let a: Vec<_> = env::args_os().collect();
    let op = a.get(1).and_then(|s| s.to_str()).unwrap_or("--help");
    if matches!(op, "-h" | "--help") {
        println!("onpx {}\n\n{HELP}", env!("CARGO_PKG_VERSION"));
        return Ok(());
    }
    if op == "--version" {
        println!("onpx {}", env!("CARGO_PKG_VERSION"));
        return Ok(());
    }
    if a.len() < 3 {
        return Err(HELP.into());
    }
    let src = Path::new(&a[2]);
    if matches!(op, "encode" | "batch") && (4..=6).contains(&a.len()) {
        let mut skip_larger = false;
        let mut standard = false;
        for opt in &a[4..] {
            match opt.to_str() {
                Some("--standard") if !standard => standard = true,
                Some("--skip-larger") if !skip_larger => skip_larger = true,
                _ => return Err(HELP.into()),
            }
        }
        if op == "batch" {
            return batch(src, Path::new(&a[3]), skip_larger);
        }
        let before = fs::metadata(src)?.len();
        let img = Raster::read_for_encoding(src)?;
        let b = img.encode(Profile::Standard)?;
        save_verified(&img, &b, Path::new(&a[3]), skip_larger.then_some(before))?;
        println!("{}", onpx::size_report(before, b.len()));
        println!(
            "Standard {} bytes, samples verified, {} metadata bytes",
            b.len(),
            img.metadata_bytes()
        );
        return Ok(());
    }
    if !matches!(
        (op, a.len()),
        ("preview", 3) | ("decode", 4) | ("verify", 3..=4) | ("info", 3)
    ) {
        return Err(HELP.into());
    }
    if fs::metadata(src)?.len() > Raster::MAX_FILE_BYTES as u64 {
        return Err("file too large".into());
    }
    let b = fs::read(src)?;
    let img = Raster::read(&b)?;
    let (w, h) = img.dimensions();
    if op == "preview" {
        let mut out = BufWriter::new(std::io::stdout().lock());
        img.write_png(&mut out)?;
        out.flush()?;
        return Ok(());
    }
    if op == "decode" {
        img.write_png(BufWriter::new(fs::File::create_new(&a[3])?))?;
    } else if op == "verify" && a.len() == 4 {
        let original = Raster::read_image(Path::new(&a[3]))?;
        if !img.same_samples(&original) {
            return Err("original pixel samples or dimensions differ".into());
        }
        if img != original {
            return Err(
                "pixels match but ICC, EXIF or PNG text differs. Older encoders discarded metadata"
                    .into(),
            );
        }
    }
    let profile = if b.starts_with(b"ONPX") {
        ["Fast", "Standard", "Ultra", "CPU"][b[5] as usize]
    } else {
        "Legacy"
    };
    println!(
        "{profile} {w}x{h} {}{} {} bytes, {:.5} BPSP, verified, {} metadata bytes",
        if img.has_alpha() { "RGBA" } else { "RGB" },
        if img.is_16bit() { 16 } else { 8 },
        b.len(),
        b.len() as f64 * 8. / ((3 + usize::from(img.has_alpha())) * w * h) as f64,
        img.metadata_bytes()
    );
    Ok(())
}
fn main() {
    if let Err(e) = run() {
        eprintln!("onpx: {e}");
        std::process::exit(1)
    }
}
