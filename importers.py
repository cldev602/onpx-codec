# SPDX-License-Identifier: BSD-3-Clause
"""Build the optional Windows still-image importer. No network access at runtime."""
import hashlib
import json
import os
import re
from pathlib import Path
import shutil
import subprocess as sp
import sys
import tarfile
import tempfile
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parent
WORK = ROOT / "target/import-build"
SOURCE = ROOT / "native/import.cpp"
EXE = WORK / "onpx-import.exe"
PINS = {
    "libwebp": ("webmproject", "1.6.0", "4fa21912338357f89e4fd51cf2368325b59e9bd9",
                "923f3382a47a2af185c3240c954cf004428b237bd7317413a95146d01eb4b94b",
                ("COPYING", "PATENTS", "AUTHORS")),
    "libjpeg-turbo": ("libjpeg-turbo", "3.2.2", "1c00544ba99ec151c3f4aa3c93c099f9079950cc",
                      "2ce4c8609bf2a17340b0625a1004a14e5051fc8762a64aac6d14e53cb19d3451",
                      ("LICENSE.md", "README.ijg", "src/spng/LICENSE", "src/spng/zlib/LICENSE")),
    "libavif": ("AOMediaCodec", "1.4.2", "c5240fc79fe5c2407e10afd35f5505ef6333ea49",
                "5e9aa73e43af8021a57d744712ee0bc145267863afb7c9b118723a15dbd4cfbf",
                ("LICENSE",)),
    "dav1d": ("videolan", "1.5.5", "6c7bee685677fd997a431302be4fea8ea4017606",
              "725d0ebe5bd19316aaaeee84a170b0f6f3930fc7cf53fa0c5bbe3c86ba1c2b15",
              ("COPYING", "THANKS.md", "doc/PATENTS")),
}
ACK = "This software is based in part on the work of the Independent JPEG Group."


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def archive(name, fetch=False):
    owner, _, rev, expected, _ = PINS[name]
    path = WORK / (name + ".tar.gz")
    if fetch and not path.exists():
        with urlopen(f"https://codeload.github.com/{owner}/{name}/tar.gz/{rev}", timeout=90) as r:
            blob = r.read()
        if hashlib.sha256(blob).hexdigest() != expected:
            raise ValueError(f"Review changed upstream archive: {name}")
        path.write_bytes(blob)
    if sha(path) != expected:
        raise ValueError(f"Bad archive: {name}")
    return path


def license_names():
    return {f"licenses/input/{n}-{v}/{f}" for n, (_, v, _, _, files) in PINS.items()
            for f in (*files, "COPYRIGHTS.txt")}


def receipt():
    return {p.name: sha(p) for p in [SOURCE, Path(__file__), EXE]}


def package_files():
    if json.loads((WORK / "build.json").read_text()) != receipt():
        raise ValueError("Rebuild the input helper")
    files = {}
    for name, (_, version, rev, _, terms) in PINS.items():
        with tarfile.open(archive(name)) as t:
            for term in terms:
                data = t.extractfile(f"{name}-{rev}/{term}").read()
                if not data.strip():
                    raise ValueError(f"Empty upstream notice: {name}/{term}")
                files[f"licenses/input/{name}-{version}/{term}"] = data
            # Keep supplemental author attributions from file headers too.
            notices = set()
            for member in t:
                rel = member.name.split("/", 1)[-1]
                if not member.isfile() or not rel.startswith(("src/", "include/")):
                    continue
                if not rel.endswith((".c", ".cc", ".h", ".inc", ".inl")):
                    continue
                header = t.extractfile(member).read(4096).decode("utf8", errors="replace")
                for line in header.splitlines()[:45]:
                    line = line.strip(" \t*/;")
                    if re.match(r"(?i)^(?:copyright\s+(?:\(c\)\s*|\u00a9\s*)?|\(c\)\s*)[12][0-9]{3}", line):
                        notices.add(line)
            if not notices:
                raise ValueError("Review file-level notices for " + name)
            files[f"licenses/input/{name}-{version}/COPYRIGHTS.txt"] = (
                "\n".join(sorted(notices)) + "\n").encode("utf8")
    for doc in ("demo.txt", "portable.txt"):
        if ACK not in (ROOT / "docs" / doc).read_text(encoding="utf-8"):
            raise ValueError("Missing IJG acknowledgement")
    return files


def build():
    WORK.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env.setdefault("PROCESSOR_ARCHITECTURE", "AMD64")
    env["PATH"] = str(Path(sys.executable).parent) + os.pathsep + env["PATH"]
    if not shutil.which("cl.exe"):
        vswhere = Path(env["PROGRAMFILES(X86)"]) / "Microsoft Visual Studio/Installer/vswhere.exe"
        vs = sp.check_output([vswhere, "-latest", "-products", "*", "-requires",
                              "Microsoft.VisualStudio.Component.VC.Tools.x86.x64",
                              "-property", "installationPath"], text=True).strip()
        vc = Path(vs) / "VC/Auxiliary/Build/vcvars64.bat"
        lines = sp.check_output(["cmd.exe", "/d", "/u", "/c", "call", vc, "&&", "set"],
                                env=env).decode("utf-16le", errors="replace")
        for line in lines.splitlines():
            key, sep, val = line.partition("=")
            if key and sep:
                env[key.upper()] = val
    # Only the build script may download. Packaging rechecks local archives offline.
    with tempfile.TemporaryDirectory(dir=WORK) as temp:
        tmp = Path(temp)
        src = {}
        for name, (_, _, rev, _, _) in PINS.items():
            with tarfile.open(archive(name, fetch=True)) as t:
                t.extractall(tmp, filter="data")
            src[name] = tmp / (name + "-" + rev)

        def run(*args):
            exe = shutil.which(args[0], path=env["PATH"])
            if not exe:
                raise FileNotFoundError(f"Missing build tool: {args[0]}")
            sp.run([exe, *args[1:]], cwd=tmp, env=env, check=True)

        def cmake(name, builddir, targets, *flags):
            run("cmake", "-S", src[name], "-B", builddir, "-G", "Ninja",
                "-DCMAKE_BUILD_TYPE=Release", "-DBUILD_SHARED_LIBS=OFF",
                "-DCMAKE_POLICY_DEFAULT_CMP0091=NEW", "-DCMAKE_MSVC_RUNTIME_LIBRARY=MultiThreaded",
                *flags)
            run("cmake", "--build", builddir, "-j", "6", "--target", *targets)

        run("meson", "setup", "dav", src["dav1d"], "--prefix", tmp / "installed",
            "--libdir", "lib", "--buildtype=release", "--default-library=static",
            "-Db_vscrt=mt", "-Denable_asm=false", "-Denable_tools=false",
            "-Denable_tests=false", "--wrap-mode=nodownload")
        run("meson", "compile", "-C", "dav", "-j", "6")
        run("meson", "install", "-C", "dav", "--no-rebuild")
        dav = tmp / "installed/lib/libdav1d.a"
        cmake("libavif", "av", ["avif_static"], "-DAVIF_CODEC_DAV1D=SYSTEM",
              "-DAVIF_LIBYUV=OFF", "-DAVIF_LIBSHARPYUV=OFF", "-DAVIF_BUILD_APPS=OFF",
              "-DAVIF_BUILD_TESTS=OFF", "-DAVIF_LIBXML2=OFF",
              "-DDAV1D_INCLUDE_DIR=" + (tmp / "installed/include").as_posix(),
              "-DDAV1D_LIBRARY=" + dav.as_posix())
        cmake("libwebp", "wp", ["webpdecoder", "webpdemux"],
              *["-DWEBP_BUILD_" + key + "=OFF" for key in
                "ANIM_UTILS CWEBP DWEBP GIF2WEBP IMG2WEBP VWEBP WEBPINFO LIBWEBPMUX WEBPMUX EXTRAS".split()])
        cmake("libjpeg-turbo", "jp", ["turbojpeg-static"], "-DENABLE_SHARED=OFF",
              "-DWITH_TOOLS=OFF", "-DWITH_SIMD=OFF", "-DWITH_CRT_DLL=OFF")
        shutil.copyfile(dav, tmp / "dav1d.lib")
        run("cl", "/nologo", "/std:c++17", "/EHsc", "/utf-8", "/O2", "/MT", "/DAVIF_USING_STATIC_LIBS",
            "/I", src["libwebp"] / "src", "/I", src["libavif"] / "include",
            "/I", src["libjpeg-turbo"] / "src", "/I", "jp", SOURCE,
            "av/avif.lib", "dav1d.lib", "wp/libwebpdemux.lib", "wp/libwebpdecoder.lib",
            "jp/turbojpeg-static.lib", "/Fe:onpx-import.exe")
        helper = tmp / EXE.name
        imports = sp.check_output([shutil.which("dumpbin", path=env["PATH"]), "/dependents", helper])
        dlls = set(re.findall(rb"(?im)^\s+([\w.-]+\.dll)\s*$", imports.lower()))
        if dlls != {b"kernel32.dll"}:
            raise ValueError(f"Review changed native dependencies: {dlls}")
        print("Input helper imports checked", dlls)
        binary = helper.read_bytes().lower()
        if any(str(p).encode(enc).lower() in binary for p in (ROOT, Path.home())
               for enc in ("utf8", "utf-16le", "mbcs")):
            raise ValueError("Local path in input helper")
        shutil.copyfile(helper, EXE)
        (WORK / "build.json").write_text(json.dumps(receipt()))
        destination = ROOT / "target/release"
        destination.mkdir(exist_ok=True)
        shutil.copyfile(EXE, destination / EXE.name)


if __name__ == "__main__":
    build()
