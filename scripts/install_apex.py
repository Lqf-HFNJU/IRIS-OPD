#!/usr/bin/env python3
"""Build the editing teacher's NVIDIA Apex RMSNorm dependency from a pinned archive.

Use the teacher environment's Python. CUDA_HOME may select an existing matching
CUDA toolkit. --install-toolkit can provision CUDA 12.8 in a separate prefix with
Conda when the host only has another CUDA version; it never changes system CUDA.
"""
from __future__ import annotations

import argparse
import importlib.util
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys

REPO = Path(__file__).resolve().parents[1]
APEX_SOURCE = "https://codeload.github.com/NVIDIA/apex/tar.gz/3c98f93d1a960d3595bde036528271b8bdcdd347"


def toolkit_version(root):
    executable = Path(root) / "bin/nvcc" if root else None
    if executable is None or not executable.is_file():
        return None
    output = subprocess.check_output([str(executable), "--version"], text=True)
    match = re.search(r"release (\d+\.\d+)", output)
    return match.group(1) if match else None


def select_toolkit(args, torch_cuda):
    from torch.utils.cpp_extension import CUDA_HOME
    root = Path(CUDA_HOME) if CUDA_HOME else None
    if toolkit_version(root) == torch_cuda:
        return root
    prefix = args.toolkit_prefix or Path(sys.prefix) / "cuda-toolkit"
    if prefix.exists():
        if toolkit_version(prefix) == torch_cuda:
            return prefix
        raise RuntimeError(f"Refusing to overwrite an existing incompatible toolkit: {prefix}")
    command = [os.environ.get("CONDA_EXE") or shutil.which("conda") or "conda", "create", "--yes",
               "--prefix", str(prefix), "--override-channels", "-c", "nvidia/label/cuda-12.8.1",
               "-c", "conda-forge", "cuda-nvcc=12.8.93", "cuda-cudart-dev=12.8.90",
               "libcublas-dev=12.8.4.1", "cuda-profiler-api=12.8.90", "gcc_linux-64=13", "gxx_linux-64=13"]
    if not args.install_toolkit or torch_cuda != "12.8" or shutil.which(command[0]) is None:
        raise RuntimeError(
            f"NVIDIA Apex needs nvcc {torch_cuda}; selected toolkit {root} provides {toolkit_version(root)}. "
            "Set CUDA_HOME to a matching development toolkit. For the pinned cu128 environment, "
            f"install Conda and run {sys.executable} {Path(__file__).resolve()} --install-toolkit "
            f"--toolkit-prefix {prefix}. The toolkit is installed only in that prefix."
        )
    subprocess.run(command, check=True)
    if toolkit_version(prefix) != torch_cuda:
        raise RuntimeError("The isolated CUDA toolkit did not provide the required nvcc version")
    return prefix


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--install-toolkit", action="store_true")
    parser.add_argument("--toolkit-prefix", type=Path)
    parser.add_argument("--archive", type=Path, help="Local NVIDIA Apex source archive for offline installation")
    args = parser.parse_args()
    import torch
    if torch.__version__.split("+", 1)[0] != "2.10.0":
        raise RuntimeError("Use the pinned teacher environment with torch 2.10.0")
    toolkit = select_toolkit(args, torch.version.cuda).resolve()
    environment = dict(os.environ, CUDA_HOME=str(toolkit), APEX_CPP_EXT="1", APEX_CUDA_EXT="1")
    environment["PATH"] = str(toolkit / "bin") + os.pathsep + environment.get("PATH", "")
    environment.setdefault("MAX_JOBS", "4")
    environment.setdefault("APEX_PARALLEL_BUILD", "2")
    for name, executable in [("CC", "x86_64-conda-linux-gnu-cc"), ("CXX", "x86_64-conda-linux-gnu-c++")]:
        compiler = toolkit / "bin" / executable
        if compiler.is_file():
            environment.setdefault(name, str(compiler))
    # PyTorch's CUDA wheels already provide the matching math-library headers.
    # A standalone nvcc/cudart toolkit does not include cusparse.h/cusolverDn.h,
    # which ATen includes even when this extension does not call those libraries.
    nvidia = importlib.util.find_spec("nvidia")
    wheel_includes = []
    if nvidia is not None:
        for location in nvidia.submodule_search_locations or []:
            wheel_includes.extend(str(path) for path in sorted(Path(location).glob("*/include")) if path.is_dir())
    # Conda stores CUDA's private crt headers under targets/<platform>/include.
    # nvcc finds them implicitly; ordinary C++ compilation also needs this path.
    toolkit_includes = [str(path) for path in sorted(toolkit.glob("targets/*/include")) if path.is_dir()]
    environment["CPATH"] = os.pathsep.join(toolkit_includes + wheel_includes +
                                           ([environment["CPATH"]] if environment.get("CPATH") else []))
    source = str(args.archive.resolve()) if args.archive else APEX_SOURCE
    subprocess.run([sys.executable, "-m", "pip", "install", "--no-build-isolation", "--no-deps",
                    "--no-cache-dir", "--verbose", source], env=environment, check=True)
    # Use a fresh process: Transformers may have selected plain T5LayerNorm before installation.
    code = ("import sys; sys.path.insert(0, sys.argv[1]); "
            "from iris_opd.teachers.editing import require_native_t5_norm; "
            "print(require_native_t5_norm())")
    subprocess.run([sys.executable, "-c", code, str(REPO)], check=True)
    print("Installed NVIDIA Apex; native T5 FusedRMSNorm is active.", flush=True)


if __name__ == "__main__":
    main()
