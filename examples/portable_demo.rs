// SPDX-License-Identifier: BSD-3-Clause
//! Windows launcher for the local portable build. No installation or network.
#![forbid(unsafe_code)]
use std::{
    env, fs, io,
    io::Write,
    path::{Path, PathBuf},
    process::{Command, ExitCode},
    time::Instant,
};

fn kind(path: &Path) -> Option<&'static str> {
    if onpx::is_image(path) {
        Some("image")
    } else if path.extension()?.eq_ignore_ascii_case("onpx") {
        Some("onpx")
    } else {
        None
    }
}

fn fresh_folder(root: &Path) -> io::Result<PathBuf> {
    fs::create_dir_all(root)?;
    for n in 1..=99999 {
        let p = root.join(format!("run-{n:04}"));
        match fs::create_dir(&p) {
            Ok(()) => return Ok(p),
            Err(e) if e.kind() == io::ErrorKind::AlreadyExists => continue,
            Err(e) => return Err(e),
        }
    }
    Err(io::Error::other("Too many output folders"))
}

fn cli(bin: &Path, op: &str, input: &Path, output: &Path) -> io::Result<()> {
    let mut command = Command::new(bin.join("onpx.exe"));
    command.current_dir(bin).arg(op).arg(input).arg(output);
    let status = command.status()?;
    if !status.success() {
        return Err(io::Error::other(format!("{op} failed ({status})")));
    }
    Ok(())
}

fn process(
    bin: &Path,
    file: &Path,
    out: &Path,
    session: Option<&mut onpx::BatchEncoder>,
) -> io::Result<()> {
    let start = Instant::now();
    let name = file
        .file_stem()
        .ok_or_else(|| io::Error::other("Invalid file name"))?;
    let mut restored = name.to_owned();
    restored.push("-restored.png");
    let restored = out.join(restored);
    if kind(file) == Some("image") {
        let stream = out.join(file.file_name().unwrap()).with_extension("onpx");
        if let Some(session) = session {
            let before = file.metadata()?.len();
            let image = onpx::Raster::read_for_encoding(file)
                .map_err(|e| io::Error::other(e.to_string()))?;
            let (bytes, route) = image.encode_batch(session).map_err(io::Error::other)?;
            if onpx::Raster::read(&bytes).map_err(io::Error::other)? != image {
                return Err(io::Error::other("Standard verification failed"));
            }
            fs::File::create_new(&stream)?.write_all(&bytes)?;
            println!("  {}", onpx::size_report(before, bytes.len()));
            println!("  Image -> ONPX Standard (CUDA {route:?})");
        } else {
            for component in ["onpx-fit.exe", "cublas64_13.dll", "cublasLt64_13.dll"] {
                if !bin.join(component).is_file() {
                    return Err(io::Error::other(format!(
                        "Missing {component}. Extract the entire ZIP."
                    )));
                }
            }
            println!("  Image -> ONPX Standard (NVIDIA GPU)");
            cli(bin, "encode", file, &stream)?;
        }
        println!("  OK  Pixels, transparency and supported metadata verified in memory");
    } else {
        println!("  ONPX -> PNG (CPU)");
        cli(bin, "decode", file, &restored)?;
        cli(bin, "verify", file, &restored)?;
        println!("  OK  Restored PNG samples and supported metadata verified");
    }
    println!("  Total {:.2} s", start.elapsed().as_secs_f64());
    Ok(())
}

fn run() -> io::Result<()> {
    let exe = env::current_exe()?;
    let bin = exe
        .parent()
        .ok_or_else(|| io::Error::other("No bin folder"))?;
    let root = bin
        .parent()
        .ok_or_else(|| io::Error::other("No demo folder"))?;
    println!(
        "ONPX {}  |  Portable demo  |  Windows x64",
        env!("CARGO_PKG_VERSION")
    );
    println!("Use trusted files. Images can contain ICC, EXIF and PNG text. Check privacy before sharing.");
    println!("NVIDIA components have separate terms. See GPU-TERMS.txt.\n");
    let mut files = vec![];
    if let Some(arg) = env::args_os().nth(1).filter(|v| !v.is_empty()) {
        let file = std::path::absolute(arg)?;
        if !file.is_file() || kind(&file).is_none() {
            return Err(io::Error::other(
                "Drop a PNG, WebP, JPG, JPEG, AVIF or ONPX file. For batches use input/.",
            ));
        }
        files.push(file);
    } else {
        let input = root.join("input");
        fs::create_dir_all(&input)?;
        for entry in fs::read_dir(&input)? {
            let entry = entry?;
            if entry.file_type()?.is_file() && kind(&entry.path()).is_some() {
                files.push(entry.path());
            }
        }
        files.sort();
    }
    let sample = files.is_empty();
    if sample {
        println!("Running the built-in example. Drop an image or ONPX file on START.bat to use your own.");
        files.push(root.join("sample/demo.png"));
    }
    let output = fresh_folder(&root.join("output"))?;
    let mut session = (files.len() > 1).then(onpx::BatchEncoder::default);
    let mut failed = 0;
    for (i, file) in files.iter().enumerate() {
        println!("\n[{}/{}] {}", i + 1, files.len(), file.display());
        let mut folder = output.clone();
        if files.len() > 1 {
            folder.push(format!("{:04}", i + 1));
            fs::create_dir(&folder)?;
        }
        if let Err(err) = process(bin, file, &folder, session.as_mut()) {
            failed += 1;
            eprintln!("  ERROR  {err}");
            if kind(file) == Some("image") {
                eprintln!(
                    "  Check the input format, NVIDIA GPU and driver. Extract the entire ZIP."
                );
            }
            if sample {
                eprintln!("  Checking the included reference in memory on the CPU.");
                cli(bin, "verify", &root.join("sample/reference.onpx"), file)?;
            }
        }
    }
    if let Some(mut encoder) = session {
        encoder.close().map_err(io::Error::other)?;
    }
    println!("\nOutput: {}", output.display());
    if failed > 0 {
        return Err(io::Error::other(format!(
            "{failed} of {} requested operations failed. See above.",
            files.len()
        )));
    }
    println!("Done. {} verified.", files.len());
    Ok(())
}

fn main() -> ExitCode {
    if let Err(e) = run() {
        eprintln!("ONPX: {e}");
        return ExitCode::FAILURE;
    }
    ExitCode::SUCCESS
}
