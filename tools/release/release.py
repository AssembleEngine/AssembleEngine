#!/usr/bin/env python3
"""Builds and checks the files of a release (.github/workflows/release.yml).

    release.py version                          the version in Cargo.toml
    release.py notices OUT                      THIRD_PARTY.txt
    release.py sdk OUT_DIR                      the SDK archive
    release.py bundle PLATFORM BINS GAME NOTICES OUT_DIR
                                                one platform's archive
    release.py check-sdl TARGET_DIR             SDL3's drivers (Linux)
    release.py check-libs PLATFORM BINS         what the programs need from
                                                the player's system
    release.py checksums OUT_DIR                SHA256SUMS.txt of the files there
    release.py unpack ARCHIVE DIR               unpack, dropping the top directory

Standard library only; run from anywhere in the checkout.
"""

import hashlib
import json
import re
import subprocess
import sys
import tarfile
import tomllib
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
PROGRAMS = ["ae-client", "ae-headless", "ae-relay", "ae-tool"]
PLATFORMS = ["linux-x64", "linux-arm64", "windows-x64"]
# The newest glibc symbol version a Linux program may ask for (Ubuntu 24.04).
GLIBC = (2, 39)

# The shared libraries a Linux program may need: glibc, GCC's runtime and
# Fontconfig. SDL3 is linked in, and loads X11, Wayland and the sound servers
# at run time.
LINUX_LIBS = re.compile(
    r"(lib(c|m|dl|rt|pthread|gcc_s|stdc\+\+|fontconfig)\.so\.\d+|ld-linux-[\w-]+\.so\.\d+)$"
)
# The DLLs every Windows 10 and 11 has.
WINDOWS_LIBS = re.compile(
    r"(api-ms-win-[\w-]+|advapi32|bcrypt|bcryptprimitives|cfgmgr32|combase|crypt32|dbghelp|dwrite|gdi32|"
    r"imm32|iphlpapi|kernel32|ntdll|ole32|oleaut32|powrprof|propsys|psapi|rpcrt4|secur32|setupapi|shell32|"
    r"shlwapi|ucrtbase|user32|userenv|version|winmm|ws2_32)\.dll$",
    re.I,
)
# Microsoft's C and C++ runtime, which a clean Windows does not have: shipped
# beside the programs.
WINDOWS_RUNTIME = ["msvcp140.dll", "vcruntime140.dll", "vcruntime140_1.dll"]

# The SDK archive: the crates a game builds against, and Skirmish.
SDK_CRATES = ["crates/ae_abi", "crates/ae_math", "crates/ae_model", "crates/ae_render_abi"]
SDK_PATHS = ["sdk", *SDK_CRATES, "games/skirmish", "client/skirmish", "client/skirmish_menu", "packages", "games/clippy.toml", "rust-toolchain.toml"]


def version():
    return tomllib.loads((ROOT / "Cargo.toml").read_text())["workspace"]["package"]["version"]


def run(*args, **kwargs):
    return subprocess.run(args, check=True, stdout=subprocess.PIPE, text=True, encoding="utf-8", **kwargs).stdout


def document(name):
    return (HERE / name).read_text(encoding="utf-8").replace("@VERSION@", version()).encode()


def archive(out, top, files):
    """Writes {path: (bytes, executable)} under the directory `top`."""
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.suffix == ".zip":
        with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as z:
            for path, (data, _) in sorted(files.items()):
                z.writestr(f"{top}/{path}", data)
    else:
        import io

        with tarfile.open(out, "w:gz") as t:
            for path, (data, executable) in sorted(files.items()):
                info = tarfile.TarInfo(f"{top}/{path}")
                info.size = len(data)
                info.mode = 0o755 if executable else 0o644
                t.addfile(info, io.BytesIO(data))
    print(f"{out}: {len(files)} files, {out.stat().st_size / 1e6:.1f} MB")


# --- Notices -------------------------------------------------------------

LICENCE_FILE = re.compile(r"(licen[cs]e|copying|notice|copyright|unlicense)", re.I)


def shipped_crates(manifest, roots, features=()):
    """The packages from outside this repository that `roots` link, and the
    build-time crates that carry native source."""
    meta = json.loads(
        run("cargo", "metadata", "--locked", "--format-version", "1", "--manifest-path", str(manifest), *features)
    )
    packages = {p["id"]: p for p in meta["packages"]}
    nodes = {n["id"]: n for n in meta["resolve"]["nodes"]}
    queue = [i for i, p in packages.items() if p["name"] in roots and p["source"] is None]
    assert len(queue) == len(roots), (manifest, roots)
    seen = set(queue)
    while queue:
        for dep in nodes[queue.pop()]["deps"]:
            normal = any(k["kind"] is None for k in dep["dep_kinds"])
            native_source = packages[dep["pkg"]]["name"].endswith("-src")
            if (normal or native_source) and dep["pkg"] not in seen:
                seen.add(dep["pkg"])
                queue.append(dep["pkg"])
    return [packages[i] for i in seen if packages[i]["source"] is not None]


def licence_texts(package):
    """Licence files in the crate (any depth: native code keeps its own; a
    `LICENSES` directory names its files after the licences, and the GPL is
    there only as a choice not taken), or at the root of the git checkout it
    came from."""
    root = Path(package["manifest_path"]).parent
    found = [
        p
        for p in root.rglob("*")
        if p.is_file()
        and p.suffix not in (".rs", ".py")
        and (LICENCE_FILE.match(p.name) or (p.parent.name == "LICENSES" and not p.name.startswith("GPL")))
    ]
    if not found and package["source"].startswith("git+"):
        for above in list(root.parents)[:3]:
            found = [p for p in above.glob("*") if p.is_file() and LICENCE_FILE.match(p.name)]
            if found:
                break
    return [p.read_text(encoding="utf-8", errors="replace").strip() for p in sorted(found)]


def rmlui_licences():
    with tarfile.open(ROOT / "vendor/rmlui-6.3.tar.gz") as t:
        return [
            t.extractfile(m).read().decode("utf-8", "replace").strip()
            for m in t.getmembers()
            if m.isfile() and LICENCE_FILE.match(Path(m.name).name) and "/Samples/" not in m.name
        ]


def notices(out):
    crates = {}
    for manifest, roots, features in [
        ("Cargo.toml", PROGRAMS, ("--features", "ae-client/bundled-sdl")),
        ("games/skirmish/Cargo.toml", ["ae_game_skirmish"], ()),
        ("client/skirmish/Cargo.toml", ["ae_client_skirmish"], ()),
        ("client/skirmish_menu/Cargo.toml", ["ae_client_skirmish_menu"], ()),
    ]:
        for p in shipped_crates(ROOT / manifest, roots, features):
            crates[(p["name"], p["version"])] = p

    texts, silent = {}, []
    for (name, ver), p in sorted(crates.items()):
        found = licence_texts(p)
        for text in found:
            texts.setdefault(text, []).append(f"{name} {ver}")
        if not found:
            silent.append(f"{name} {ver}: {p['license']}; {', '.join(p['authors']) or 'authors not stated'}; {p['repository']}")
    rmlui = rmlui_licences()
    assert rmlui, "no licence in the vendored RmlUi"
    for text in rmlui:
        texts.setdefault(text, []).append("RmlUi 6.3")
    assert any("sdl3-src" in u for users in texts.values() for u in users), "no licence for SDL3"

    parts = [(ROOT / "THIRD_PARTY.md").read_text(encoding="utf-8").strip()]
    parts.append((ROOT / "assets/hrtf/LICENSE").read_text(encoding="utf-8").strip())
    content = ROOT / "games/skirmish/content"
    notices = [
        *sorted((content / "models").glob("*.LICENSE.md")),
        *sorted((content / "tilesets").glob("*/LICENSE.md")),
        content / "audio/music/LICENSE.md",
        *sorted((ROOT / "packages").glob("*/LICENSE.md")),
        ROOT / "games/skirmish/sounds/SOURCES.md",
    ]
    for path in notices:
        parts.append(path.read_text(encoding="utf-8").strip())
    parts.append(
        "Crates whose package holds no licence file, with the licence each declares:\n\n" + "\n".join(silent)
    )
    for text, users in sorted(texts.items(), key=lambda t: t[1]):
        parts.append("Used by: " + ", ".join(sorted(set(users))) + "\n\n" + text)
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(("\n\n" + "=" * 78 + "\n\n").join(parts) + "\n", encoding="utf-8")
    print(f"{out}: {len(crates)} crates, {len(texts)} licence texts, {len(silent)} crates without one")


# --- Archives ------------------------------------------------------------


def sdk(out_dir):
    tracked = run("git", "-C", str(ROOT), "ls-files", "-z", "--", *SDK_PATHS).split("\0")
    files = {p: ((ROOT / p).read_bytes(), False) for p in tracked if p}
    workspace = (ROOT / "Cargo.toml").read_text(encoding="utf-8")
    keep = {Path(p).name for p in SDK_CRATES} | {p.name for p in (ROOT / "sdk").iterdir()}
    head = f"""# The SDK's workspace: what the crates in `sdk/` and `crates/` share.
[workspace]
resolver = "3"
members = ["sdk/*", "crates/*"]

[workspace.package]
version = "{version()}"
edition = "{tomllib.loads(workspace)['workspace']['package']['edition']}"
license = "{tomllib.loads(workspace)['workspace']['package']['license']}"

[workspace.dependencies]
"""
    for name, spec in tomllib.loads(workspace)["workspace"]["dependencies"].items():
        path = isinstance(spec, dict) and spec.get("path")
        if not path or Path(path).name in keep:
            line = re.search(rf"^{re.escape(name)} = .*$", workspace, re.M)
            head += line.group(0) + "\n"
    files["Cargo.toml"] = (head.encode(), False)
    files["README.md"] = (document("SDK.md"), False)
    files["LICENSE"] = ((ROOT / "LICENSE").read_bytes(), False)
    files[".gitignore"] = (b"target/\n", False)
    top = f"assemble-engine-sdk-{version()}"
    archive(Path(out_dir) / f"{top}.zip", top, files)


def bundle(platform, bins, game, notice, out_dir):
    assert platform in PLATFORMS, platform
    windows = platform.startswith("windows")
    bins, game = Path(bins), Path(game)
    files = {
        "README.md": (document("README.md"), False),
        "LICENSE": ((ROOT / "LICENSE").read_bytes(), False),
        "THIRD_PARTY.txt": (Path(notice).read_bytes(), False),
    }
    for name in PROGRAMS:
        name += ".exe" if windows else ""
        files[name] = ((bins / name).read_bytes(), True)
    if windows:
        for name in WINDOWS_RUNTIME:
            files[name] = ((bins / name).read_bytes(), False)
    for name in ["skirmish.aegame", "mesas.aemap", "straits.aemap"]:
        files[name] = ((game / name).read_bytes(), False)
    # The engine's own packages, where the programs look for them (`ae_modules::engine_packages`).
    for package in sorted((game / "packages").iterdir()):
        files[f"packages/{package.name}"] = (package.read_bytes(), False)
    for script in sorted((HERE / "scripts").glob("*.bat" if windows else "*.sh")):
        data = script.read_bytes()
        files[script.name] = (data.replace(b"\n", b"\r\n") if windows else data, True)
    top = f"assemble-engine-{version()}-{platform}"
    archive(Path(out_dir) / (top + (".zip" if windows else ".tar.gz")), top, files)


def unpack(file, out):
    out = Path(out)
    out.mkdir(parents=True)
    if file.endswith(".zip"):
        with zipfile.ZipFile(file) as z:
            z.extractall(out)
    else:
        with tarfile.open(file) as t:
            t.extractall(out, filter="data")
    (top,) = out.iterdir()
    for p in list(top.iterdir()):
        p.rename(out / p.name)
    top.rmdir()


# --- Checks --------------------------------------------------------------


def check_sdl(target):
    """A source build of SDL3 leaves out, without an error, each backend whose
    headers it does not find."""
    configs = list(Path(target).rglob("SDL_build_config.h"))
    assert configs, f"no SDL_build_config.h under {target}"
    for config in configs:
        text = config.read_text()
        for driver in ["VIDEO_DRIVER_X11", "VIDEO_DRIVER_WAYLAND"] + [
            f"AUDIO_DRIVER_{a}" for a in ["PIPEWIRE", "PULSEAUDIO", "ALSA"]
        ]:
            assert re.search(rf"^#define SDL_{driver} 1$", text, re.M), f"SDL3 was built without {driver}"
    print("SDL3: X11, Wayland, PipeWire, PulseAudio and ALSA")


def check_libs(platform, bins):
    bad = []
    for name in PROGRAMS:
        if platform.startswith("windows"):
            text = run("objdump", "-p", str(Path(bins) / f"{name}.exe"))
            libs = re.findall(r"DLL Name: (\S+)", text)
            refused = [l for l in libs if not WINDOWS_LIBS.match(l) and l.lower() not in WINDOWS_RUNTIME]
            print(f"{name}: {', '.join(libs)}")
        else:
            text = run("readelf", "--wide", "--dynamic", "--version-info", str(Path(bins) / name))
            libs = re.findall(r"\(NEEDED\).*\[(.+)\]", text)
            refused = [l for l in libs if not LINUX_LIBS.match(l)]
            newest = max(tuple(map(int, v.split("."))) for v in re.findall(r"GLIBC_(\d+\.\d+)", text))
            print(f"{name}: glibc {'.'.join(map(str, newest))}; {', '.join(libs)}")
            if newest > GLIBC:
                refused.append(f"glibc {newest}, newer than {GLIBC}")
        assert libs, f"no libraries listed for {name}"
        bad += [f"{name} needs {r}" for r in refused]
    if bad:
        sys.exit("\n".join(bad))


def checksums(out_dir):
    out_dir = Path(out_dir)
    files = sorted(p for p in out_dir.iterdir() if p.name != "SHA256SUMS.txt")
    lines = [f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.name}\n" for p in files]
    (out_dir / "SHA256SUMS.txt").write_text("".join(lines), newline="\n")
    print("".join(lines), end="")


COMMANDS = {
    "version": lambda: print(version()),
    "notices": notices,
    "sdk": sdk,
    "bundle": bundle,
    "unpack": unpack,
    "checksums": checksums,
    "check-sdl": check_sdl,
    "check-libs": check_libs,
}

if __name__ == "__main__":
    if len(sys.argv) < 2 or sys.argv[1] not in COMMANDS:
        sys.exit(__doc__)
    COMMANDS[sys.argv[1]](*sys.argv[2:])
