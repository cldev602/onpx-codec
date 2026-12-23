# SPDX-License-Identifier: BSD-3-Clause
"""Smoke test a trusted local Windows demo archive without a developer PATH."""
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import tomllib
import zipfile

from portable import digest, PINS


def main():
    version = tomllib.loads(Path("Cargo.toml").read_text())["package"]["version"]
    name = f"ONPX-{version}-Portable-Windows-x64"
    archive = Path(os.environ.get("ONPX_DIST_DIR", "target")) / (name + ".zip")
    if archive.with_suffix(".sha256").read_text().split()[0] != digest(archive):
        raise ValueError("Wrong archive digest")
    with tempfile.TemporaryDirectory(prefix="ONPX test ", dir="target") as temp:
        root = Path(temp).resolve() / name
        with zipfile.ZipFile(archive) as z:
            if any(not p.startswith(name + "/") or ".." in Path(p).parts for p in z.namelist()):
                raise ValueError("Unexpected archive paths")
            z.extractall(temp)
        for line in (root / "SHA256SUMS.txt").read_text().splitlines():
            sha, filename = line.split("  ", 1)
            if digest(root / filename) != sha:
                raise ValueError(filename)
        for key, sha in PINS.items():
            if key.endswith(".lib"):
                continue
            folder = "bin" if key.endswith(".dll") else "licenses/NVIDIA"
            if digest(root / folder / Path(key).name) != sha:
                raise ValueError(key)
        if (root / "LICENSE").read_bytes() != Path("LICENSE").read_bytes():
            raise ValueError("ONPX license mismatch")
        print("ZIP, manifest, ONPX and NVIDIA checks passed", flush=True)
        env = {k: v for k, v in os.environ.items() if k.upper() in {
            "SYSTEMROOT", "WINDIR", "COMSPEC", "TEMP", "TMP", "USERPROFILE", "LOCALAPPDATA", "APPDATA"}}
        env.update(PATH=str(Path(env["SYSTEMROOT"]) / "System32"), ONPX_NO_PAUSE="1")

        def launch(*args, code=0, launcher="START.bat"):
            p = subprocess.run([env["COMSPEC"], "/d", "/c", launcher, *args], cwd=root,
                               env=env, capture_output=True, timeout=90)
            if p.returncode != code:
                raise RuntimeError((p.returncode, p.stdout, p.stderr))
            return p.stdout

        def verify(stream, src):
            subprocess.run([root / "bin/onpx.exe", "verify", stream, src], env=env,
                           cwd=root, check=True, timeout=60, stdout=subprocess.DEVNULL)

        sample = root / "sample/demo.png"
        ref = root / "sample/reference.onpx"
        out = root / "output"
        first = launch()
        if f"ONPX {version} ".encode() not in first:
            raise ValueError("Launcher version differs from the package")
        if subprocess.check_output([root / "bin/onpx.exe", "--version"], env=env).strip() != f"onpx {version}".encode():
            raise ValueError("CLI version differs from the package")
        print(first.decode("utf-8", errors="replace"), flush=True)
        verify(out / "run-0001/demo.onpx", sample)
        if list(out.rglob("*.png")):
            raise ValueError("Encoding unexpectedly wrote a PNG")
        verify(ref, sample)
        first_hash = digest(out / "run-0001/demo.onpx")
        dropped = root / "test \ud55c\uae00 !.PNG"
        shutil.copyfile(sample, dropped)
        launch(dropped.name)
        verify(out / "run-0002" / dropped.with_suffix(".onpx").name, sample)
        launch("sample\\reference.onpx")
        verify(ref, out / "run-0003/reference-restored.png")
        for item in [sample, ref]:
            shutil.copyfile(item, root / "input" / item.name)
        launch()
        verify(out / "run-0004/0001/demo.onpx", sample)
        verify(ref, out / "run-0004/0002/reference-restored.png")
        if digest(out / "run-0001/demo.onpx") != first_hash:
            raise ValueError("Previous run was overwritten")
        launch("README.txt", code=1)
        if b"Standard (NVIDIA GPU)" not in launch(dropped.name):
            raise ValueError("Expected the Standard GPU encoder")
        verify(out / "run-0005" / dropped.with_suffix(".onpx").name, sample)
        print("START.bat CUDA encode and Rust verification passed", flush=True)
        shutil.copyfile(sample, root / "input/demo2.png")
        result = launch()
        if result.count(b"CUDA Start") != 1 or result.count(b"CUDA Reuse") != 1:
            raise ValueError("Expected a single CUDA session for the two PNGs")
        verify(out / "run-0006/0001/demo.onpx", sample)
        verify(out / "run-0006/0002/demo2.onpx", sample)
        verify(ref, out / "run-0006/0003/reference-restored.png")
        print("START.bat shared CUDA session and mixed input passed", flush=True)
        print("PNG and ONPX drops, mixed batch, non-overwrite and bad input passed", flush=True)
        # Hide the encoder and both DLLs only inside this temporary copy.
        for filename in ("onpx-fit.exe", "cublas64_13.dll", "cublasLt64_13.dll"):
            (root / "bin" / filename).rename(root / (filename + ".disabled"))
        # Even flat graphics need CUDA. A missing helper must not create a raw file.
        cli = root / "bin/onpx.exe"
        for op in ["encode", "batch"]:
            dest = root / ("blocked-" + op)
            result = subprocess.run([cli, op, sample if op == "encode" else root / "input", dest],
                                    capture_output=True, env=env, timeout=30)
            assert result.returncode and b"onpx-fit" in result.stderr
            assert not dest.is_file() and not list(dest.glob("*.onpx"))
        launch("sample\\reference.onpx")
        verify(ref, out / "run-0007/reference-restored.png")
        (root / "input").rename(root / "saved-input")
        failed = launch(code=1)
        if b"verified" not in failed or list((out / "run-0008").rglob("*.png")):
            raise ValueError("Expected CPU verification in memory after GPU failure")
        print("CPU decode and verification after GPU failure passed")


if __name__ == "__main__":
    main()
