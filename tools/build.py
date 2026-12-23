"""Builds the application folder, and from it the installer.

    python tools/build.py            build/VibeVoice Studio/VibeVoice Studio.exe
    python tools/build.py --setup    ... and build/VibeVoiceStudio_<version>_Setup.exe

Run it with a Python 3.11 that has the packages of requirements.txt; that Python
and those packages go into the folder. Needs Visual Studio 2022 with C++, the
folder vibevoice-models (tools/convert_models.py), and Inno Setup for --setup.
"""
import compileall
import hashlib
import os
import re
import shutil
import subprocess
import sys
import tempfile
import zipfile
from importlib import metadata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "build"
APP = OUT / "VibeVoice Studio"
HERE = ROOT / "tools"
VERSION = re.search(r'__version__ = "(.+)"', (ROOT / "src/vibevoice/__init__.py").read_text(encoding="utf-8")).group(1)

PACKAGES = ("PySide6_Essentials", "PySide6_Addons", "shiboken6", "onnxruntime-directml", "tokenizers", "numpy",
            "scipy", "soundfile", "soxr", "sounddevice", "cffi", "python-docx", "lxml", "typing_extensions")
QT = ("Core", "Gui", "Widgets", "Svg", "Multimedia", "Network")
QT_PLUGINS = ("platforms/qwindows.dll", "styles/qmodernwindowsstyle.dll", "iconengines/qsvgicon.dll",
              "imageformats/qsvg.dll", "imageformats/qico.dll", "multimedia/ffmpegmediaplugin.dll",
              "multimedia/windowsmediaplugin.dll")
QT_OTHER = re.compile(r"PySide6/(__init__\.py|_[a-z_]+\.py|support/.+\.py|pyside6\.abi3\.dll|(av|sw)\w+-\d+\.dll)$")
# Folders of other packages that the application never imports.
SKIP = re.compile(r"(^|/)(tests?|testing/tests|__pycache__|include|benchmarks)/|\.(pyi|lib|a|h|hpp|c|pyx|pxd|f90)$|"
                  r"^scipy/(stats|signal|optimize|integrate|interpolate|io|datasets|ndimage|fft|fftpack|odr|misc|"
                  r"differentiate)/|^onnxruntime/(quantization|transformers|tools|backend)/|^\.\./|"
                  r"_libsoundfile_(arm|x86)|lxml/(isoschematron|html)/")
STDLIB_SKIP = {"site-packages", "test", "tests", "idlelib", "tkinter", "turtledemo", "lib2to3", "ensurepip",
               "venv", "__pycache__", "msilib", "pydoc_data"}
DLL_SKIP = re.compile(r"^(_test|_ctypes_test|_tkinter|_msi|xxlimited|tcl|tk|py)|\.(ico|cat)$")


def wanted(name: str) -> bool:
    if name.startswith("PySide6/"):
        return bool(QT_OTHER.search(name)) or name in {
            *(f"PySide6/Qt{m}.pyd" for m in QT), *(f"PySide6/Qt6{m}.dll" for m in QT),
            *(f"PySide6/plugins/{p}" for p in QT_PLUGINS)}
    if ".dist-info/" in name:
        return bool(re.search(r"(licen[sc]e|copying|notice|metadata)", name, re.I))
    # The runtime folder has the newest C++ library; it is loaded first.
    return not SKIP.search(name) and not re.search(r"/(msvcp|vcruntime|concrt)140[_a-z0-9]*\.dll$", name)


def copy_packages(target: Path) -> None:
    for package in PACKAGES:
        dist = metadata.distribution(package)
        for file in dist.files:
            name = file.as_posix()
            if wanted(name):
                (target / name).parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(dist.locate_file(file), target / name)


def compile_sources(folder: Path) -> None:
    """Compiled files next to the sources' names: a faster first start."""
    if not compileall.compile_dir(folder, quiet=1, legacy=True, workers=0, optimize=0,
                                  stripdir=str(folder)):
        raise SystemExit(f"Could not compile {folder}")
    for source in folder.rglob("*.py"):
        source.unlink()


def copy_python(target: Path) -> None:
    home = Path(sys.base_prefix)
    target.mkdir(parents=True)
    for name in ("python3.dll", "python311.dll"):
        shutil.copy2(home / name, target)
    shutil.copy2(home / "LICENSE.txt", target / "PYTHON_LICENSE.txt")
    redist = sorted(Path(visual_studio(), "VC/Redist/MSVC").glob("14.*/x64/Microsoft.VC143.CRT"))[-1]
    for name in ("vcruntime140.dll", "vcruntime140_1.dll", "msvcp140.dll", "msvcp140_1.dll", "msvcp140_2.dll"):
        shutil.copy2(redist / name, target)
    (target / "DLLs").mkdir()
    for file in (home / "DLLs").iterdir():
        if not DLL_SKIP.search(file.name):
            shutil.copy2(file, target / "DLLs")
    with tempfile.TemporaryDirectory() as tmp:
        lib = Path(tmp, "Lib")
        shutil.copytree(home / "Lib", lib, ignore=lambda _d, names: STDLIB_SKIP & set(names))
        compile_sources(lib)
        with zipfile.ZipFile(target / "python311.zip", "w", zipfile.ZIP_STORED) as z:
            for file in sorted(lib.rglob("*.pyc")):
                z.write(file, file.relative_to(lib))


def visual_studio() -> str:
    where = Path(os.environ["ProgramFiles(x86)"], "Microsoft Visual Studio/Installer/vswhere.exe")
    return subprocess.check_output([where, "-latest", "-property", "installationPath"], text=True).strip()


def compile_launcher(target: Path) -> None:
    numbers = ",".join((VERSION.split(".") + ["0"] * 4)[:4])
    # A helper of Visual Studio may still hold the folder at the end.
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        Path(tmp, "app.rc").write_text(f'''1 ICON "{(ROOT / "src/vibevoice/ui/app.ico").as_posix()}"
1 24 "{(HERE / "launcher/app.manifest").as_posix()}"
1 VERSIONINFO FILEVERSION {numbers} PRODUCTVERSION {numbers} {{
 BLOCK "StringFileInfo" {{ BLOCK "040904b0" {{
  VALUE "FileDescription", "VibeVoice Studio"
  VALUE "ProductName", "VibeVoice Studio"
  VALUE "FileVersion", "{VERSION}"
  VALUE "ProductVersion", "{VERSION}"
  VALUE "OriginalFilename", "VibeVoice Studio.exe" }} }}
 BLOCK "VarFileInfo" {{ VALUE "Translation", 0x409, 1200 }} }}
''', encoding="utf-8")
        Path(tmp, "build.bat").write_text(
            f'@call "{visual_studio()}\\VC\\Auxiliary\\Build\\vcvars64.bat" >nul\n'
            "@rc /nologo app.rc || exit /b 1\n"
            f'@cl /nologo /O2 /W4 /wd4115 /MT /DUNICODE /I"{sys.base_prefix}\\include" '
            f'"{HERE / "launcher" / "launcher.c"}" app.res /Fe:launcher.exe /link /NODEFAULTLIB:python311.lib '
            "/NODEFAULTLIB:python3.lib /MANIFEST:NO /SUBSYSTEM:WINDOWS user32.lib\n", encoding="mbcs")
        subprocess.run(["cmd", "/c", str(Path(tmp, "build.bat"))], cwd=tmp, check=True)
        shutil.copy2(Path(tmp, "launcher.exe"), target)


def build() -> None:
    models = ROOT / "vibevoice-models"
    if not models.is_dir():
        raise SystemExit("vibevoice-models is missing: run tools/convert_models.py first.")
    if APP.exists():
        shutil.rmtree(APP)
    copy_python(APP / "runtime")
    copy_packages(APP / "runtime" / "packages")
    compile_sources(APP / "runtime" / "packages")
    shutil.copytree(ROOT / "src", APP / "app", ignore=shutil.ignore_patterns("__pycache__"))
    compile_sources(APP / "app")
    for empty in sorted(APP.rglob("*"), reverse=True):
        if empty.is_dir() and not any(empty.iterdir()):
            empty.rmdir()
    for file in models.rglob("*"):                  # a link costs no space and no time
        if file.is_file():
            to = APP / "vibevoice-models" / file.relative_to(models)
            to.parent.mkdir(parents=True, exist_ok=True)
            os.link(file, to)
    for text in ("LICENSE", "THIRD_PARTY_LICENSES.md"):
        shutil.copy2(ROOT / text, APP)
    shutil.copytree(ROOT / "licenses", APP / "licenses")
    compile_launcher(APP / "VibeVoice Studio.exe")
    subprocess.run([sys._base_executable, "-I", "-S", HERE / "check_app.py", APP], check=True)
    size = sum(f.stat().st_size for f in APP.rglob("*") if f.is_file() and "vibevoice-models" not in f.parts)
    print(f"{APP}: {size / 1e6:.0f} MB and the models")


def setup() -> None:
    for base in ("ProgramFiles", "ProgramFiles(x86)"):
        for version in ("7", "6"):
            iscc = Path(os.environ[base], f"Inno Setup {version}", "ISCC.exe")
            if iscc.is_file():
                subprocess.run([iscc, "/Qp", f"/DVersion={VERSION}", f"/DApp={APP}", f"/DOut={OUT}",
                                f"/DIcon={ROOT / 'src/vibevoice/ui/app.ico'}",
                                HERE / "installer" / "VibeVoiceStudio.iss"], check=True)
                for file in sorted(OUT.glob(f"VibeVoiceStudio_{VERSION}_Setup*")):
                    if file.suffix in (".exe", ".bin"):
                        with open(file, "rb") as f:
                            digest = hashlib.file_digest(f, "sha256").hexdigest()
                        Path(f"{file}.sha256").write_text(f"{digest}  {file.name}\n", encoding="ascii", newline="\n")
                        print(f"{file}  {file.stat().st_size / 1e6:.1f} MB")
                return
    raise SystemExit("Inno Setup was not found (https://jrsoftware.org).")


if __name__ == "__main__":
    if sys.version_info[:2] != (3, 11):
        raise SystemExit("Python 3.11 is needed.")
    if "--only-setup" not in sys.argv:
        build()
    if "--setup" in sys.argv or "--only-setup" in sys.argv:
        setup()
