"""Native PyO3 extension loader for rust_meridian.

Supports both wheel-installed `rust_meridian._native` and in-repo development
builds located in `target/{release,debug}/librust_meridian.{dylib,so,dll}`.
"""

from __future__ import annotations

import atexit
import importlib
import importlib.util
import shutil
import sys
import tempfile
from pathlib import Path
from types import ModuleType

_CACHED_NATIVE: ModuleType | None = None


def get_native() -> ModuleType:
    """Return the compiled PyO3 `_native` module."""
    global _CACHED_NATIVE
    if _CACHED_NATIVE is not None:
        return _CACHED_NATIVE

    try:
        _native = importlib.import_module("rust_meridian._native")
        _CACHED_NATIVE = _native
        return _native
    except ImportError:
        pass

    repo_root = Path(__file__).resolve().parent.parent.parent
    candidates = [
        repo_root / "target" / "release" / "librust_meridian.dylib",
        repo_root / "target" / "release" / "librust_meridian.so",
        repo_root / "target" / "release" / "rust_meridian.dll",
        repo_root / "target" / "debug" / "librust_meridian.dylib",
        repo_root / "target" / "debug" / "librust_meridian.so",
        repo_root / "target" / "debug" / "rust_meridian.dll",
    ]
    lib_path = next((p for p in candidates if p.exists()), None)
    if lib_path is None:
        raise ImportError(
            "rust_meridian native extension not found. Build it with:\n"
            "  cargo build --release -p meridian-py --features extension-module\n"
            "or install the wheel via `pip install rust-meridian` / `uv add rust-meridian`."
        )

    suffix = ".pyd" if sys.platform == "win32" else ".so"
    tmp_dir = Path(tempfile.mkdtemp(prefix="rust_meridian_native_"))
    atexit.register(shutil.rmtree, tmp_dir, ignore_errors=True)
    ext_path = tmp_dir / f"_native{suffix}"
    shutil.copy2(lib_path, ext_path)

    spec = importlib.util.spec_from_file_location("rust_meridian._native", ext_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Failed to create module spec for {ext_path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["rust_meridian._native"] = mod
    spec.loader.exec_module(mod)
    _CACHED_NATIVE = mod
    return mod
