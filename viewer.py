# SPDX-License-Identifier: BSD-3-Clause
"""Build the two offline viewers from the same decoder as the CLI."""
import base64
import hashlib
import html
import os
from pathlib import Path
import subprocess as sp
import tempfile


def wasm_decoder():
    target = Path("target/viewer-build").resolve()
    env = dict(os.environ, CARGO_TARGET_DIR=str(target),
               CARGO_ENCODED_RUSTFLAGS="\x1f".join([
                   "-Copt-level=s",
                   f"--remap-path-prefix={Path.home()}=/home/builder",
                   f"--remap-path-prefix={Path.cwd()}=/src/onpx"]))
    sp.run(["cargo", "build", "--offline", "--release", "--locked", "--no-default-features",
            "--target", "wasm32-unknown-unknown", "--example", "viewer"], env=env, check=True)
    return (target / "wasm32-unknown-unknown/release/examples/viewer.wasm").read_bytes()


def bundle(cli, version, sample, doc):
    net = Path(os.environ["WINDIR"]) / "Microsoft.NET/Framework64/v4.0.30319"
    code = Path("viewer/Viewer.cs").read_text(encoding="utf8").replace("__VERSION__", version)
    code = code.replace("__BIN__", "bin")
    code = code.replace("__HASH__", hashlib.sha256(cli.read_bytes()).hexdigest())
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        (work / "Viewer.cs").write_text(code, encoding="utf-8-sig")
        refs = ["WindowsBase", "PresentationCore", "PresentationFramework"]
        sp.run([net / "csc.exe", "/nologo", "/target:winexe", "/optimize+", "/platform:x64",
                "/out:ONPX-Viewer.exe", "/reference:System.Xaml.dll",
                *["/reference:" + str(net / "WPF" / (name + ".dll")) for name in refs],
                "Viewer.cs"], cwd=work, check=True)
        exe = (work / "ONPX-Viewer.exe").read_bytes()
    wasm = wasm_decoder()
    for data in [exe, wasm]:
        for path in (Path.home(), Path.cwd(), work):
            for encoding in ("utf8", "utf-16le"):
                if str(path).encode(encoding).lower() in data.lower():
                    raise ValueError("Local build path in viewer")
    terms = Path("LICENSE").read_text(encoding="utf8") + "\n\n" + doc.decode()
    page = Path("viewer/index.html").read_text(encoding="utf8").replace("__VERSION__", version)
    page = page.replace("WASM64", base64.b64encode(wasm).decode("ascii"))
    page = page.replace("SAMPLE64", base64.b64encode(sample).decode("ascii"))
    page = page.replace("NOTICES", html.escape(terms))
    return {"ONPX-Viewer.exe": exe, "ONPX-Viewer.html": page.encode("utf8")}
