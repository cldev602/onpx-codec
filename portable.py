# SPDX-License-Identifier: BSD-3-Clause
"""Build the Standard GPU demo. Run from the repo root."""
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import struct
import subprocess as sp
import tempfile
import tomllib
import zipfile
import zlib
from notices import collect, check_inventory
import importers
import viewer

WORK = Path("target/portable-build").resolve()
RUST = WORK / "rust/release"
# Only the two app-local DLLs are copied. Check build inputs and terms too.
PINS = {
    "bin/x64/cublas64_13.dll": "101ae2b98be62704ec96e90a3c49373b76122fc6b502497a7b6fae9ab0f01564",
    "bin/x64/cublasLt64_13.dll": "517b6a69ac9faa7354cffcbd92179aec0cc18a8f6237d36b28d9adfe8c912d8d",
    "lib/x64/cudart_static.lib": "c17e9b13638fcd6ad97428540863456b7de5ba8de9eaa088863f71b54cff4351",
    "lib/x64/cudadevrt.lib": "9d30cd851a80454952d2e6d12b929e57270f8fa07c48db3a2b5ab3f006d2cd16",
    "lib/x64/cublas.lib": "e6a7e1cb87932e28bc000c0d364b354759c6c29c92b6db38140cca816f5acbff",
    "EULA.txt": "c8acca4db5b97135ce5cfcffb807e8f6231293f5d54436151413d6536082b12d",
    "LICENSE": "72c22161fc1ebf242443d45158a7dd382d68597b00eeb7a7f539be5c6114be33",
}


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def build(cuda):
    for name, sha in PINS.items():
        if digest(cuda / name) != sha:
            raise ValueError(f"Unexpected CUDA 13.1.0 file. Review before packaging: {name}")
    env = dict(os.environ, ONPX_CUDA=str(cuda), CARGO_TARGET_DIR=str(WORK / "rust"),
               CARGO_ENCODED_RUSTFLAGS="\x1f".join([
                   "-Ctarget-feature=+crt-static",
                   f"--remap-path-prefix={Path.home()}=/home/builder",
                   f"--remap-path-prefix={Path.cwd()}=/src/onpx"]))
    sp.run(["cargo", "build", "--offline", "--release", "--locked", "--bin", "onpx",
            "--example", "portable_demo"], env=env, check=True)
    sp.run(["cmd.exe", "/d", "/c", r"cuda\portable.cmd"], env=env, check=True)
    imports = (WORK / "imports.txt").read_bytes().lower()
    names = set(re.findall(rb"(?m)^\s+([\w.-]+\.dll)\s*$", imports))
    allowed = {b"kernel32.dll", b"cabinet.dll", b"ntdll.dll", b"api-ms-win-core-synch-l1-2-0.dll",
               b"cublas64_13.dll", b"cublaslt64_13.dll"}
    if names != allowed:
        raise ValueError(f"Review changed DLL imports: {names ^ allowed}")


def sample():
    """Synthetic RGBA test pattern with nontrivial RGB even under zero alpha."""
    def chunk(tag, data):
        return (struct.pack(">I", len(data)) + tag + data
                + struct.pack(">I", zlib.crc32(tag + data)))

    w, h = 384, 256
    data = bytearray()
    for y in range(h):
        data.append(0)
        for x in range(w):
            wave = math.sin(x * .036 + math.cos(y * .046) * 2)
            ring = math.hypot(x - 192, y - 128)
            r = 30 + x // 2 + int(22 * wave)
            g = 50 + int(75 * (1 + math.sin(ring * .053))) + y // 6
            b = 135 + int(85 * math.cos(.027 * y - .016 * x)) + int(16 * wave)
            a = min(255, max(0, int((169 - ring) * 7)))
            data.extend((r, g, b, a))
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 6, 0, 0, 0))
            + chunk(b"tEXt", b"Title\0ONPX RGBA demo")
            + chunk(b"IDAT", zlib.compress(data, 9))
            + chunk(b"iTXt", b"Description\0\0\0en\0\0Synthetic ONPX sample")
            + chunk(b"IEND", b""))


def stage(root, cuda, version):
    licenses, doc = collect()
    if Path("THIRD_PARTY_NOTICES.md").read_bytes().replace(b"\r\n", b"\n") != doc:
        raise ValueError("Rust notices changed; review before building.")
    # The repository notice describes the original CPU-only ZIP.
    header = doc.index(b"No CUDA SDK,")
    doc = (doc[:header] + b"This GPU demo includes NVIDIA runtime components. See GPU-TERMS.txt "
           b"and licenses/NVIDIA/ for the separate terms and third-party notices."
           + doc[doc.index(b"\n", header):])
    files = {**licenses, **importers.package_files(), "THIRD_PARTY_NOTICES.md": doc, "sample/demo.png": sample(),
             **{name: Path(name).read_text().replace("\n", "\r\n").encode()
                for name in ("START.bat",)}}
    for key, data in files.items():
        (root / key).parent.mkdir(parents=True, exist_ok=True)
        (root / key).write_bytes(data)
    for d in ["input", "output", "bin", "licenses/NVIDIA", "licenses/rust"]:
        (root / d).mkdir(parents=True, exist_ok=True)
    for src, dst in [(RUST / "onpx.exe", "bin/onpx.exe"),
                     (importers.EXE, "bin/onpx-import.exe"),
                     (RUST / "examples/portable_demo.exe", "bin/onpx-demo.exe"),
                     (WORK / "onpx-fit.exe", "bin/onpx-fit.exe"),
                     (Path("docs/portable.txt"), "README.txt"),
                     (Path("docs/GPU-TERMS.txt"), "GPU-TERMS.txt"),
                     (Path("LICENSE"), "LICENSE")]:
        if src.suffix == ".exe":
            binary = src.read_bytes().lower()
            for path in (str(Path.home()), str(Path.cwd()), "C:\\Users\\"):
                if any(path.encode(enc).lower() in binary for enc in ("utf8", "utf-16le", "mbcs")):
                    raise ValueError(f"Local build path in {src.name}")
        shutil.copyfile(src, root / dst)
    rust = Path(sp.check_output(["rustc", "--print", "sysroot"], text=True).strip()) / "share/doc/rust"
    shutil.copyfile(rust / "COPYRIGHT.html", root / "licenses/rust/COPYRIGHT.html.txt")
    for src in (rust / "licenses").glob("*.txt"):
        shutil.copyfile(src, root / "licenses/rust" / src.name)
    for name, sha in PINS.items():
        if name.endswith(".lib"):
            continue
        dest = root / ("bin" if name.endswith(".dll") else "licenses/NVIDIA") / Path(name).name
        shutil.copyfile(cuda / name, dest)
        if digest(dest) != sha:
            raise ValueError(f"CUDA file changed: {name}")
    # Do not copy the workspace, benchmark inputs or compiled development artifacts.
    cli = root / "bin/onpx.exe"
    src, ref = root / "sample/demo.png", root / "sample/reference.onpx"
    env = dict(os.environ, PATH=os.environ["SystemRoot"] + r"\System32", CUDA_PATH="")
    sp.run([cli, "encode", src, ref], check=True, cwd=root, env=env)
    sp.run([cli, "verify", ref, src], check=True, cwd=root, env=env)
    data = ref.read_bytes()
    if data[:5] != b"ONPX\x04":
        raise ValueError("Demo metadata was dropped")
    data = data[19:19 + int.from_bytes(data[7:11], "little")]
    offset = 14 if data[4] == 1 else 29
    if data[5] != 1 or data[offset] not in range(0, 20) and data[offset] not in range(21, 27):
        raise ValueError("Demo must exercise the neural decoder")
    print("Sample neural method", data[offset], flush=True)
    for path, body in viewer.bundle(cli, version, ref.read_bytes(), doc).items():
        (root / path).write_bytes(body)
    return licenses


def main():
    cuda = Path(shutil.which("nvcc.exe")).resolve().parents[1]
    if json.loads((cuda / "version.json").read_bytes())["cuda"]["version"] != "13.1.0":
        raise ValueError("Use the reviewed CUDA Toolkit 13.1.0")
    version = tomllib.loads(Path("Cargo.toml").read_text())["package"]["version"]
    name = f"ONPX-{version}-Portable-Windows-x64"
    archive = Path(os.environ.get("ONPX_DIST_DIR", "target")) / (name + ".zip")
    archive.parent.mkdir(parents=True, exist_ok=True)
    if archive.exists() or archive.with_suffix(".sha256").exists():
        raise FileExistsError(f"Use a clean output location or archive the previous {archive}")
    build(cuda)
    with tempfile.TemporaryDirectory(dir=WORK) as temp:
        root = Path(temp) / name
        licenses = stage(root, cuda, version)
        contents = {p.relative_to(root).as_posix(): digest(p) for p in sorted(root.rglob("*")) if p.is_file()}
        check_inventory(contents, licenses)
        (root / "SHA256SUMS.txt").write_text("".join(f"{v}  {k}\n" for k, v in contents.items()), encoding="utf-8")
        zipped = Path(temp) / archive.name
        with zipfile.ZipFile(zipped, "x", zipfile.ZIP_DEFLATED, compresslevel=3) as z:
            for file in sorted(root.rglob("*")):
                z.write(file, file.relative_to(root.parent))
        with zipfile.ZipFile(zipped) as z:
            if z.testzip() is not None:
                raise ValueError("ZIP integrity error")
        zipped.rename(archive)
    archive.with_suffix(".sha256").write_text(f"{digest(archive)}  {archive.name}\n", encoding="ascii")
    print(archive, archive.stat().st_size)


if __name__ == "__main__":
    main()
