# SPDX-License-Identifier: BSD-3-Clause
"""Exercise the extracted Windows demo with locally generated still images."""
import argparse
import hashlib
import os
from pathlib import Path
import shutil
import subprocess as sp
import tempfile
import zipfile

import imagecodecs as ic
import numpy as np
from PIL import Image, ImageCms


def fixtures(folder):
    y, x = np.indices((65, 97))
    rgba = np.stack((x * 2, y * 3, x ^ y, (x * 7 + y * 4) % 256), axis=-1).astype("uint8")
    rgba[:3, :, 3] = 0
    rgb = rgba[:, :, :3].copy()
    profile = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()
    exif = Image.Exif()
    exif[270] = "ONPX example"
    exif[274] = 1
    meta = dict(icc_profile=profile, exif=exif.tobytes())
    refs = {}
    for name, pixels, options in [
        ("same.JPG", rgb, {}),
        ("same.jpeg", rgb, dict(progressive=True, **meta)),
        ("gray.jpg", rgb[:, :, 0], {}),
        ("same.WebP", rgba, dict(lossless=True, exact=True, **meta)),
        ("lossy.webp", rgb, dict(quality=88)),
        ("alpha-lossy.webp", rgba, dict(quality=80)),
        ("same.AVIF", rgba, dict(quality=90, subsampling="4:4:4", speed=10, **meta)),
        ("lossy.avif", rgb, dict(speed=10)),
        ("same.png", rgba, meta),
    ]:
        path = folder / name
        Image.fromarray(pixels).save(path, **options)
        with Image.open(path) as src:
            refs[name] = np.array(src.convert("RGBA" if pixels.ndim == 3 and pixels.shape[2] == 4 else "RGB"))
    assert np.array_equal(refs["same.WebP"], rgba)
    for bits in [8, 10, 12]:
        samples = rgba if bits == 8 else rgba.astype(np.uint16) << (bits - 8)
        path = folder / f"rgb{bits}.avif"
        path.write_bytes(ic.avif_encode(samples, level=100, speed=10, bitspersample=bits,
                                        pixelformat=ic.AVIF.PIXEL_FORMAT.YUV444))
        ref = ic.avif_decode(path.read_bytes())
        refs[path.name] = ref if bits == 8 else np.rint(
            ref.astype(np.float64) * 65535 / ((1 << bits) - 1)).astype(np.uint16)
    return refs, profile


def check(archive, source, refs, profile, work):
    folder = work / "gpu"
    with archive.open("rb") as f:
        assert hashlib.file_digest(f, "sha256").hexdigest() == archive.with_suffix(".sha256").read_text().split()[0]
    with zipfile.ZipFile(archive) as z:
        z.extractall(folder)
    root = folder / archive.stem
    binary = root / "bin"
    cli = binary / "onpx.exe"
    env = dict(os.environ, PATH=os.environ["SystemRoot"] + r"\System32",
               ONPX_NO_PAUSE="1", CUDA_PATH="", ONPX_AUTO="", ONPX_GPU_PAYLOADS="")

    def run(*args, fail=False, stdin=b""):
        p = sp.run(args, env=env, cwd=root, input=stdin, capture_output=True, timeout=180)
        if (p.returncode != 0) != fail:
            raise RuntimeError(args, p.returncode, p.stdout[-800:], p.stderr[-800:])
        return p.stdout + p.stderr

    def launch(name, *args, **kw):
        return run(env["COMSPEC"], "/d", "/c", name, *args, **kw)

    for name in refs:
        shutil.copyfile(source / name, root / "input" / name)
    messages = launch("START.bat", stdin=b"1")
    assert messages.count(b"% of input") == len(refs)
    assert messages.count(b"Lossy WebP") == 2
    assert messages.count(b"Lossy JPEG") == 3
    assert messages.count(b"AVIF may be lossy") == 5
    assert not list((root / "output").rglob("*.png"))
    assert len(list((root / "output").rglob("*.onpx"))) == len(refs)
    outputs = []
    for i, name in enumerate(sorted(refs), 1):
        path = source / name
        sub = root / "output/run-0001" / f"{i:04}"
        encoded = sub / (path.stem + ".onpx")
        restored = sub / (path.stem + "-restored.png")
        run(cli, "decode", encoded, restored)
        run(cli, "verify", encoded, path)
        run(cli, "verify", encoded, restored)
        outputs.append((encoded, restored))
        actual = ic.png_decode(restored.read_bytes())
        expected = refs[name]
        assert actual.shape == expected.shape and actual.dtype == expected.dtype
        if name in ("same.AVIF", "lossy.avif"):
            # These use YUV with decoder-dependent chroma conversion. The
            # CLI checks exact imported pixels above. Check alpha independently.
            if actual.shape[-1] == 4:
                assert np.array_equal(actual[:, :, 3], expected[:, :, 3])
            print(name, "RGB max difference from Pillow", np.abs(
                actual[:, :, :3].astype(int) - expected[:, :, :3]).max())
        else:
            assert np.array_equal(actual, expected), name
        if name in {"same.png", "same.WebP", "same.jpeg", "same.AVIF"}:
            with Image.open(restored) as im:
                assert im.info["icc_profile"] == profile
                assert im.getexif()[270] == "ONPX example"
    print(archive.name, len(outputs), "mixed batch round trips passed", flush=True)
    for i, name in enumerate(["same.WebP", "same.JPG", "same.AVIF"], 2):
        drop = root / ("test \ud55c\uae00 " + name)
        shutil.copyfile(source / name, drop)
        launch("START.bat", drop)
        encoded = root / "output" / f"run-{i:04}" / (drop.stem + ".onpx")
        run(cli, "verify", encoded, drop)
        assert not encoded.with_name(encoded.stem + "-restored.png").exists()
    launch("START.bat", encoded)
    run(cli, "verify", encoded, root / "output/run-0005" / (encoded.stem + "-restored.png"))
    tiny = root / "tiny.webp"
    Image.new("RGB", (128, 128), "white").save(tiny, lossless=True)
    result = run(cli, "encode", tiny, root / "tiny.onpx", "--standard")
    assert b"Lossy WebP" not in result
    if (root / "tiny.onpx").stat().st_size > tiny.stat().st_size:
        assert b"larger. Original kept." in result
    for name in ("bad.webp", "bad.jpg", "bad.avif", "animated.webp", "animated.avif", "cmyk.jpg"):
        dst = root / (name + ".onpx")
        run(cli, "encode", work / name, dst, "--standard", fail=True)
        assert not dst.exists()
    # Check the optional file-size gate against actual complete outputs.
    Image.new("RGB", (128, 128), "white").save(source / "plain.png", compress_level=0)
    for name, expected_skip in [("same.JPG", True), ("plain.png", False)]:
        src = source / name
        dst = root / (name + ".limited.onpx")
        result = run(cli, "encode", src, dst, "--standard", "--skip-larger")
        assert (b"Skipped larger" in result) == expected_skip, (name, result)
        assert dst.exists() != expected_skip
        if dst.exists():
            assert dst.stat().st_size <= src.stat().st_size
            run(cli, "verify", dst, src)
    (binary / "onpx-import.exe").rename(binary / "disabled-import.exe")
    for i, (encoded, _) in enumerate(outputs):
        run(cli, "decode", encoded, root / f"restored-{i}.png")
        run(cli, "verify", encoded, root / f"restored-{i}.png")
    viewer = root / "ONPX-Viewer.exe"
    for i, (encoded, restored) in enumerate(outputs):
        viewed = root / f"viewer-{i}.png"
        run(viewer, "--check", encoded, viewed)
        assert viewed.read_bytes() == restored.read_bytes()
    run(viewer, "--check", work / "bad.webp", root / "bad.png", fail=True)
    assert not (root / "bad.png").exists()
    print("Drops, invalid inputs, independent decode and WPF viewer passed", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    archives = sorted(args.directory.resolve().glob("ONPX-*-Windows-x64.zip"))
    assert len(archives) == 1
    with tempfile.TemporaryDirectory() as temp:
        work = Path(temp)
        source = work / "inputs"
        source.mkdir()
        refs, profile = fixtures(source)
        for ext in ("webp", "jpg", "avif"):
            (work / ("bad." + ext)).write_bytes((source / ("same." + ext)).read_bytes()[:32])
        for ext in ("avif", "webp"):
            first, last = (Image.new("RGB", (24, 24), color) for color in ("red", "blue"))
            first.save(work / ("animated." + ext), save_all=True, append_images=[last], duration=150)
        Image.new("CMYK", (24, 24)).save(work / "cmyk.jpg")
        for a in archives:
            check(a, source, refs, profile, work)


if __name__ == "__main__":
    main()
