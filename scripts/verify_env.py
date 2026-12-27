"""Environment and NVIDIA GPU verification script for TerraVue.

Verifies:
    - Python version and executable path
    - PyTorch and Torchvision installation
    - CUDA availability and CUDA toolkit build version
    - NVIDIA GPU name, compute capability, and VRAM capacity
    - Basic GPU tensor allocation & matrix multiplication sanity check
"""

from __future__ import annotations

import platform
import sys
from dataclasses import dataclass
from typing import Optional


@dataclass(frozen=True)
class EnvironmentReport:
    """Structured snapshot of the Python, PyTorch, and GPU environment."""

    python_version: str
    python_executable: str
    os_info: str
    torch_version: Optional[str]
    torchvision_version: Optional[str]
    cuda_available: bool
    cuda_version: Optional[str]
    cudnn_version: Optional[int]
    gpu_count: int
    gpu_name: Optional[str]
    gpu_memory_total_gb: Optional[float]
    gpu_compute_capability: Optional[str]
    gpu_smoke_test_passed: bool


def inspect_environment() -> EnvironmentReport:
    """Collect runtime details for Python, PyTorch, Torchvision, and CUDA."""
    py_version = platform.python_version()
    py_exec = sys.executable
    os_info = f"{platform.system()} {platform.release()} ({platform.machine()})"

    try:
        import torch
    except ImportError:
        return EnvironmentReport(
            python_version=py_version,
            python_executable=py_exec,
            os_info=os_info,
            torch_version=None,
            torchvision_version=None,
            cuda_available=False,
            cuda_version=None,
            cudnn_version=None,
            gpu_count=0,
            gpu_name=None,
            gpu_memory_total_gb=None,
            gpu_compute_capability=None,
            gpu_smoke_test_passed=False,
        )

    try:
        import torchvision

        tv_version: Optional[str] = torchvision.__version__
    except ImportError:
        tv_version = None

    cuda_available = bool(torch.cuda.is_available())
    cuda_version = torch.version.cuda
    cudnn_version = torch.backends.cudnn.version() if torch.backends.cudnn.is_available() else None
    gpu_count = torch.cuda.device_count() if cuda_available else 0

    gpu_name: Optional[str] = None
    gpu_memory_gb: Optional[float] = None
    compute_cap: Optional[str] = None
    smoke_ok = False

    if cuda_available and gpu_count > 0:
        props = torch.cuda.get_device_properties(0)
        gpu_name = props.name
        gpu_memory_gb = round(props.total_memory / (1024**3), 2)
        compute_cap = f"{props.major}.{props.minor}"
        try:
            a = torch.randn((256, 256), device="cuda", dtype=torch.float16)
            b = torch.randn((256, 256), device="cuda", dtype=torch.float16)
            c = a @ b
            torch.cuda.synchronize()
            smoke_ok = bool(c.shape == (256, 256) and torch.isfinite(c).all().item())
            del a, b, c
            torch.cuda.empty_cache()
        except Exception:
            smoke_ok = False

    return EnvironmentReport(
        python_version=py_version,
        python_executable=py_exec,
        os_info=os_info,
        torch_version=torch.__version__,
        torchvision_version=tv_version,
        cuda_available=cuda_available,
        cuda_version=cuda_version,
        cudnn_version=cudnn_version,
        gpu_count=gpu_count,
        gpu_name=gpu_name,
        gpu_memory_total_gb=gpu_memory_gb,
        gpu_compute_capability=compute_cap,
        gpu_smoke_test_passed=smoke_ok,
    )


def print_report(report: EnvironmentReport) -> None:
    """Display the environment report in a readable terminal format."""
    print("=" * 68)
    print("TerraVue Environment & GPU Verification")
    print("=" * 68)
    print(f"OS                   : {report.os_info}")
    print(f"Python Version       : {report.python_version}")
    print(f"Python Executable    : {report.python_executable}")
    print(f"PyTorch Version      : {report.torch_version or 'NOT INSTALLED'}")
    print(f"Torchvision Version  : {report.torchvision_version or 'NOT INSTALLED'}")
    print(f"CUDA Available       : {report.cuda_available}")
    print(f"CUDA Build Version   : {report.cuda_version or 'N/A'}")
    print(f"cuDNN Version        : {report.cudnn_version or 'N/A'}")
    print(f"GPU Count            : {report.gpu_count}")
    if report.cuda_available and report.gpu_name:
        print(f"GPU Name             : {report.gpu_name}")
        print(f"GPU Total Memory     : {report.gpu_memory_total_gb:.2f} GB")
        print(f"Compute Capability   : {report.gpu_compute_capability}")
        print(f"FP16 GPU Smoke Test  : {'PASSED' if report.gpu_smoke_test_passed else 'FAILED'}")
    else:
        print("GPU Name             : None detected (CPU mode)")
        print("GPU Total Memory     : N/A")
    print("=" * 68)


def main() -> int:
    report = inspect_environment()
    print_report(report)
    if report.torch_version is None:
        print("[ERROR] PyTorch is not installed in the active Python environment.")
        return 1
    if not report.cuda_available:
        print("[WARNING] CUDA is not available. PyTorch will fall back to CPU.")
        return 2
    if not report.gpu_smoke_test_passed:
        print("[ERROR] CUDA detected, but the FP16 GPU smoke test failed.")
        return 3
    print("[OK] TerraVue Python & NVIDIA GPU environment is ready.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
