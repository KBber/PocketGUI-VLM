#!/usr/bin/env python3
"""Build the PocketGUI accessibility bridge APK with the SDK command-line tools only (no Gradle).

Needs a JDK on PATH (or JAVA_HOME) and an Android SDK directory containing one `platforms/android-NN`
and one `build-tools/X.Y.Z` (sdkmanager names: "platforms;android-36" and "build-tools;36.0.0"; JDK 14
is enough). The SDK is located from --sdk, ANDROID_SDK_ROOT, ANDROID_HOME, or
%LOCALAPPDATA%/PocketGUI/android-sdk.

    python android/a11y_bridge/build_apk.py
    python android/a11y_bridge/build_apk.py --install

The signing key is a throwaway debug key kept outside the repository, so rebuilt APKs install over
each other and the key can never be committed by accident.
"""

import argparse
import os
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
BUILD = HERE / "build"
APK = BUILD / "pocketgui-bridge.apk"
MIN_SDK = 30
VERSION_CODE = 10
VERSION_NAME = "0.2.1"
KEY_PASSWORD = "android"


def state_dir() -> Path:
    base = os.environ.get("LOCALAPPDATA") or str(Path.home() / ".local" / "share")
    return Path(base) / "PocketGUI"


def find_sdk(explicit: str) -> Path:
    for cand in (explicit, os.environ.get("ANDROID_SDK_ROOT"), os.environ.get("ANDROID_HOME"),
                 str(state_dir() / "android-sdk")):
        if cand and (Path(cand) / "build-tools").is_dir() and (Path(cand) / "platforms").is_dir():
            return Path(cand)
    raise SystemExit("Android SDK not found. Pass --sdk or set ANDROID_SDK_ROOT.")


def newest(parent: Path) -> Path:
    def key(p: Path):
        return [int(x) for x in p.name.replace("android-", "").split(".") if x.isdigit()]
    dirs = [p for p in parent.iterdir() if p.is_dir() and key(p)]
    if not dirs:
        raise SystemExit(f"nothing installed under {parent}")
    return max(dirs, key=key)


def java_tool(name: str) -> str:
    home = os.environ.get("JAVA_HOME")
    if home:
        for suffix in ("", ".exe"):
            cand = Path(home) / "bin" / (name + suffix)
            if cand.exists():
                return str(cand)
    found = shutil.which(name)
    if not found:
        raise SystemExit(f"{name} not found; install a JDK or set JAVA_HOME.")
    return found


def run(*cmd) -> None:
    res = subprocess.run([str(c) for c in cmd], capture_output=True, text=True, encoding="utf-8", errors="replace")
    if res.returncode != 0:
        sys.stderr.write(res.stdout + res.stderr)
        raise SystemExit(f"failed: {Path(str(cmd[0])).name} (exit {res.returncode})")


def exe(tools: Path, name: str) -> Path:
    for cand in (tools / (name + ".exe"), tools / name):
        if cand.exists():
            return cand
    raise SystemExit(f"{name} missing from {tools}")


def ensure_keystore() -> Path:
    ks = state_dir() / "debug.keystore"
    if not ks.exists():
        ks.parent.mkdir(parents=True, exist_ok=True)
        run(java_tool("keytool"), "-genkeypair", "-keystore", ks, "-storepass", KEY_PASSWORD,
            "-keypass", KEY_PASSWORD, "-alias", "debug", "-keyalg", "RSA", "-keysize", "2048",
            "-validity", "10000", "-dname", "CN=PocketGUI Debug")
    return ks


def build(sdk: Path) -> Path:
    tools = newest(sdk / "build-tools")
    platform = newest(sdk / "platforms")
    android_jar = platform / "android.jar"
    target_sdk = platform.name.replace("android-", "")
    java = java_tool("java")

    shutil.rmtree(BUILD, ignore_errors=True)
    classes, dex = BUILD / "classes", BUILD / "dex"
    for d in (classes, dex):
        d.mkdir(parents=True)

    run(exe(tools, "aapt2"), "compile", "--dir", HERE / "res", "-o", BUILD / "res.zip")
    unsigned = BUILD / "unsigned.apk"
    run(exe(tools, "aapt2"), "link", "-o", unsigned, "-I", android_jar,
        "--manifest", HERE / "AndroidManifest.xml",
        "--min-sdk-version", MIN_SDK, "--target-sdk-version", target_sdk,
        "--version-code", VERSION_CODE, "--version-name", VERSION_NAME,
        BUILD / "res.zip")

    sources = sorted((HERE / "src").rglob("*.java"))
    run(java_tool("javac"), "-encoding", "UTF-8", "-source", "8", "-target", "8", "-Xlint:-options",
        "-bootclasspath", android_jar, "-d", classes, *sources)
    run(java, "-cp", tools / "lib" / "d8.jar", "com.android.tools.r8.D8", "--release",
        "--lib", android_jar, "--min-api", MIN_SDK, "--output", dex, *sorted(classes.rglob("*.class")))

    with zipfile.ZipFile(unsigned, "a", zipfile.ZIP_DEFLATED) as zf:
        zf.write(dex / "classes.dex", "classes.dex")

    aligned = BUILD / "aligned.apk"
    run(exe(tools, "zipalign"), "-f", "-p", "4", unsigned, aligned)
    run(java, "-jar", tools / "lib" / "apksigner.jar", "sign", "--ks", ensure_keystore(),
        "--ks-pass", "pass:" + KEY_PASSWORD, "--key-pass", "pass:" + KEY_PASSWORD,
        "--ks-key-alias", "debug", "--out", APK, aligned)
    run(java, "-jar", tools / "lib" / "apksigner.jar", "verify", APK)
    return APK


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--sdk", default="", help="Android SDK directory")
    ap.add_argument("--install", action="store_true", help="adb install -r the result")
    args = ap.parse_args()

    apk = build(find_sdk(args.sdk))
    print(f"built {apk} ({apk.stat().st_size} bytes)")
    if args.install:
        sys.path.insert(0, str(HERE.parent.parent))
        import a11y_bridge
        a11y_bridge.install(str(apk))
        print("installed; next: python a11y_bridge.py enable")
    return 0


if __name__ == "__main__":
    sys.exit(main())
