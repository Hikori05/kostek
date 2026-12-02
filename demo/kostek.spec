# -*- mode: python ; coding: utf-8 -*-
"""Konfiguracja PyInstaller dla Kostek AI (działa na Windows, Linux i macOS).

Budowanie lokalne (z katalogu demo/):
    pyinstaller kostek.spec --noconfirm
Wynik: demo/dist/Kostek/Kostek (lub Kostek.exe na Windows)
"""
from pathlib import Path
from PyInstaller.utils.hooks import collect_dynamic_libs, collect_submodules

spec_dir = Path(SPECPATH).resolve()

datas = [
    (str(spec_dir / "templates"), "templates"),
    (str(spec_dir / "static"), "static"),
]
for onnx_file in sorted((spec_dir / "models").glob("*.onnx")):
    datas.append((str(onnx_file), "models"))

binaries = collect_dynamic_libs("onnxruntime")

hiddenimports = (
    collect_submodules("uvicorn")
    + collect_submodules("onnxruntime")
    + ["multipart", "python_multipart", "openpyxl", "jinja2", "cv2", "PIL"]
)

a = Analysis(
    [str(spec_dir / "launcher.py")],
    pathex=[str(spec_dir)],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=["torch", "torchvision", "ultralytics", "matplotlib", "scipy", "albumentations"],
    noarchive=False,
)

pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="Kostek",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=True,
)

coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=False,
    upx_exclude=[],
    name="Kostek",
)
