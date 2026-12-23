// SPDX-License-Identifier: BSD-3-Clause
use onpx::{decode, Image};
fn image(w: usize, h: usize) -> Image {
    let mut seed = 1003u32;
    let pixels = (0..w * h * 3)
        .map(|_| {
            seed ^= seed << 13;
            seed ^= seed >> 17;
            seed ^= seed << 5;
            seed as u8
        })
        .collect();
    Image {
        width: w,
        height: h,
        pixels,
    }
}
#[test]
#[ignore = "requires the Windows CUDA helper next to the release CLI"]
fn neural_cli() {
    let cli = std::path::Path::new(env!("CARGO_BIN_EXE_onpx"));
    let dir = std::env::temp_dir().join(format!("onpx-test-{}", std::process::id()));
    std::fs::create_dir(&dir).unwrap();
    let a = image(117, 131);
    let mut png = png::Encoder::new(
        std::fs::File::create(dir.join("input.png")).unwrap(),
        117,
        131,
    );
    png.set_color(png::ColorType::Rgb);
    png.set_depth(png::BitDepth::Eight);
    let mut w = png.write_header().unwrap();
    w.write_image_data(&a.pixels).unwrap();
    w.finish().unwrap();
    for (id, arg) in ["", "--standard"].iter().enumerate() {
        let dst = format!("test{id}.onpx");
        let mut cmd = std::process::Command::new(cli);
        cmd.current_dir(&dir).args(["encode", "input.png", &dst]);
        if !arg.is_empty() {
            cmd.arg(arg);
        }
        assert!(cmd.status().unwrap().success());
        let b = std::fs::read(dir.join(&dst)).unwrap();
        assert_eq!(b[5], 1);
        assert_eq!(decode(&b).unwrap(), a);
        std::fs::remove_file(dir.join(dst)).unwrap();
    }
    std::fs::remove_file(dir.join("input.png")).unwrap();
    std::fs::remove_dir(dir).unwrap();
}

#[test]
fn removed_encoder_flags_are_rejected() {
    let cli = env!("CARGO_BIN_EXE_onpx");
    let help = std::process::Command::new(cli)
        .arg("--help")
        .output()
        .unwrap();
    assert!(help.status.success());
    let usage = String::from_utf8(help.stdout).unwrap();
    for flag in ["--fast", "--ultra", "--cpu", "--auto", "--gpu"] {
        assert!(!usage.contains(flag));
        let run = std::process::Command::new(cli)
            .args(["encode", "missing-input.png", "unused.onpx", flag])
            .output()
            .unwrap();
        assert!(!run.status.success());
        assert!(String::from_utf8_lossy(&run.stderr).contains("onpx encode"));
    }
}
