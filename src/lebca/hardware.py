"""Hardware profiler and safe subprocess runtime/ISA prober."""

from __future__ import annotations

import json
import os
import platform
import re
import shutil
import subprocess
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import psutil


@dataclass
class GPUInfo:
    """Detected GPU device metadata."""

    name: str
    vendor: str
    backend: str  # "cuda" | "rocm" | "metal" | "directml" | "integrated_only" | "unknown"
    vram_mb: float
    fp8_capable: bool = False
    unified_memory: bool = False


@dataclass
class RuntimeStatus:
    """Result of probing a Python inference runtime in an isolated subprocess."""

    name: str
    installed: bool
    usable: bool
    version: str | None = None
    providers: list[str] = field(default_factory=list)
    error: str | None = None


@dataclass
class HardwareProfile:
    """Complete host hardware and runtime capability snapshot."""

    os_name: str
    os_release: str
    arch: str
    cpu_model: str
    cpu_cores_physical: int
    cpu_threads_logical: int
    isa_flags: list[str]
    has_sse4_1: bool
    has_sse4_2: bool
    has_avx: bool
    has_avx2: bool
    has_avx512: bool
    has_native_fp16: bool
    ram_total_mb: float
    ram_available_mb: float
    swap_total_mb: float
    disk_free_mb: float
    gpus: list[GPUInfo] = field(default_factory=list)
    best_gpu_backend: str = "none"
    best_gpu_vram_mb: float = 0.0
    is_apple_silicon: bool = False
    has_fp8_gpu: bool = False
    runtimes: dict[str, RuntimeStatus] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Serialize profile to a JSON-friendly dictionary."""
        return asdict(self)


def _detect_cpu_model_and_flags() -> tuple[str, list[str]]:
    system = platform.system()
    cpu_model = platform.processor() or platform.machine() or "Unknown CPU"
    flags: list[str] = []

    if system == "Linux":
        cpuinfo = Path("/proc/cpuinfo")
        if cpuinfo.exists():
            text = cpuinfo.read_text(encoding="utf-8", errors="ignore")
            for line in text.splitlines():
                if line.startswith("model name") and ":" in line:
                    cpu_model = line.split(":", 1)[1].strip()
                    break
            for line in text.splitlines():
                if line.startswith("flags") and ":" in line:
                    flags = sorted(set(line.split(":", 1)[1].strip().split()))
                    break
    elif system == "Windows":
        try:
            out = subprocess.check_output(
                [
                    "powershell",
                    "-NoProfile",
                    "-Command",
                    "(Get-CimInstance Win32_Processor | Select-Object -First 1 -ExpandProperty Name)",
                ],
                text=True,
                timeout=5,
            ).strip()
            if out:
                cpu_model = out
        except Exception:
            pass
    elif system == "Darwin":
        try:
            out = subprocess.check_output(
                ["sysctl", "-n", "machdep.cpu.brand_string"],
                text=True,
                timeout=5,
            ).strip()
            if out:
                cpu_model = out
            feat = subprocess.check_output(
                ["sysctl", "-n", "machdep.cpu.features"],
                text=True,
                timeout=5,
            ).strip()
            flags = sorted({f.lower() for f in feat.split()})
        except Exception:
            pass

    return cpu_model, flags


def _detect_gpus(ram_total_mb: float) -> list[GPUInfo]:
    gpus: list[GPUInfo] = []
    system = platform.system()

    # 1. NVIDIA via nvidia-smi
    if shutil.which("nvidia-smi"):
        try:
            out = subprocess.check_output(
                [
                    "nvidia-smi",
                    "--query-gpu=name,memory.total",
                    "--format=csv,noheader,nounits",
                ],
                text=True,
                timeout=5,
            ).strip()
            for line in out.splitlines():
                parts = [p.strip() for p in line.split(",")]
                if len(parts) >= 2:
                    name = parts[0]
                    vram = float(parts[1])
                    fp8 = any(tag in name.upper() for tag in ("H100", "H200", "B100", "B200", "RTX 40", "RTX 50", "L40", "L4"))
                    gpus.append(GPUInfo(name=name, vendor="NVIDIA", backend="cuda", vram_mb=vram, fp8_capable=fp8))
            if gpus:
                return gpus
        except Exception:
            pass

    # 2. Apple Silicon unified memory
    if system == "Darwin" and platform.machine().lower() in ("arm64", "aarch64"):
        gpus.append(
            GPUInfo(
                name="Apple Silicon GPU (Metal)",
                vendor="Apple",
                backend="metal",
                vram_mb=round(ram_total_mb * 0.75, 1),
                unified_memory=True,
            )
        )
        return gpus

    # 3. Windows WMI fallback (note: AdapterRAM caps at 4GB in 32-bit WMI)
    if system == "Windows":
        try:
            ps_cmd = (
                "Get-CimInstance Win32_VideoController | "
                "Select-Object Name,AdapterRAM | ConvertTo-Json -Compress"
            )
            raw = subprocess.check_output(
                ["powershell", "-NoProfile", "-Command", ps_cmd],
                text=True,
                timeout=8,
            ).strip()
            if raw:
                parsed = json.loads(raw)
                if isinstance(parsed, dict):
                    parsed = [parsed]
                for item in parsed:
                    name = str(item.get("Name") or "Unknown GPU")
                    ram_bytes = float(item.get("AdapterRAM") or 0)
                    vram_mb = round(ram_bytes / (1024 * 1024), 1)
                    is_discrete = any(k in name.upper() for k in ("NVIDIA", "RADEON", "RX ", "ARC "))
                    backend = "cuda" if "NVIDIA" in name.upper() else ("directml" if is_discrete else "integrated_only")
                    vendor = "NVIDIA" if "NVIDIA" in name.upper() else ("AMD" if "AMD" in name.upper() or "RADEON" in name.upper() else "Intel")
                    gpus.append(
                        GPUInfo(
                            name=name,
                            vendor=vendor,
                            backend=backend,
                            vram_mb=vram_mb if backend != "integrated_only" else 0.0,
                        )
                    )
                if gpus:
                    return gpus
        except Exception:
            pass

    # 4. Linux lspci fallback for integrated / non-NVIDIA GPUs
    if system == "Linux" and shutil.which("lspci"):
        try:
            out = subprocess.check_output(["lspci"], text=True, timeout=5)
            for line in out.splitlines():
                if "VGA compatible controller" in line or "3D controller" in line:
                    desc = line.split(":", 2)[-1].strip()
                    vendor = "Intel" if "Intel" in desc else ("AMD" if "AMD" in desc or "ATI" in desc else "Unknown")
                    gpus.append(GPUInfo(name=desc, vendor=vendor, backend="integrated_only", vram_mb=0.0))
        except Exception:
            pass

    return gpus


def _probe_single_runtime(name: str, code: str) -> RuntimeStatus:
    """Import and inspect a runtime in an isolated subprocess to survive SIGILL."""
    try:
        proc = subprocess.run(
            [sys.executable, "-c", code],
            capture_output=True,
            text=True,
            timeout=12,
        )
    except subprocess.TimeoutExpired:
        return RuntimeStatus(name=name, installed=True, usable=False, error="Timeout during import probe")

    if proc.returncode == 0:
        try:
            payload = json.loads(proc.stdout.strip().splitlines()[-1])
            return RuntimeStatus(
                name=name,
                installed=True,
                usable=bool(payload.get("usable", True)),
                version=payload.get("version"),
                providers=list(payload.get("providers", [])),
                error=payload.get("error"),
            )
        except Exception as exc:
            return RuntimeStatus(name=name, installed=True, usable=True, error=f"Probe parse warning: {exc}")

    if proc.returncode in (-4, 132, -11, 139):
        sig_label = "SIGILL (CPU ISA incompatível)" if proc.returncode in (-4, 132) else "SIGSEGV"
        return RuntimeStatus(name=name, installed=True, usable=False, error=f"Crash nativo {sig_label} ao importar")

    err_text = (proc.stderr or proc.stdout or "").strip()
    if "ModuleNotFoundError" in err_text or "No module named" in err_text:
        return RuntimeStatus(name=name, installed=False, usable=False, error="Não instalado")

    short_err = err_text.splitlines()[-1] if err_text else f"Exit code {proc.returncode}"
    return RuntimeStatus(name=name, installed=True, usable=False, error=short_err)


def probe_runtimes() -> dict[str, RuntimeStatus]:
    """Safely probe installed ML runtimes in isolated subprocesses."""
    probes = {
        "onnxruntime": (
            "import json, onnxruntime as ort; "
            "print(json.dumps({'usable': True, 'version': ort.__version__, 'providers': ort.get_available_providers()}))"
        ),
        "tokenizers": (
            "import json, tokenizers; "
            "print(json.dumps({'usable': True, 'version': getattr(tokenizers, '__version__', 'ok')}))"
        ),
        "torch": (
            "import json, torch; "
            "prov = ['cpu']; "
            "\nif torch.cuda.is_available(): prov.append('cuda')\n"
            "if getattr(torch.backends, 'mps', None) and torch.backends.mps.is_available(): prov.append('mps')\n"
            "print(json.dumps({'usable': True, 'version': torch.__version__, 'providers': prov}))"
        ),
        "laya": (
            "import json, laya; "
            "print(json.dumps({'usable': True, 'version': getattr(laya, '__version__', 'ok')}))"
        ),
        "llama_cpp": (
            "import json, llama_cpp; "
            "print(json.dumps({'usable': True, 'version': getattr(llama_cpp, '__version__', 'ok')}))"
        ),
        "mlx": (
            "import json, mlx.core as mx; "
            "print(json.dumps({'usable': True, 'version': getattr(mx, '__version__', 'ok')}))"
        ),
    }
    return {name: _probe_single_runtime(name, code) for name, code in probes.items()}


def detect_hardware(workspace_path: Path | str = ".", probe: bool = True) -> HardwareProfile:
    """Detect real host hardware, ISA flags, storage, GPUs, and Python runtimes."""
    mem = psutil.virtual_memory()
    swap = psutil.swap_memory()
    disk = psutil.disk_usage(str(Path(workspace_path).resolve()))
    ram_total_mb = round(mem.total / (1024 * 1024), 1)
    ram_avail_mb = round(mem.available / (1024 * 1024), 1)
    swap_total_mb = round(swap.total / (1024 * 1024), 1)
    disk_free_mb = round(disk.free / (1024 * 1024), 1)

    cpu_model, flags = _detect_cpu_model_and_flags()
    flag_set = set(flags)

    gpus = _detect_gpus(ram_total_mb)
    compute_gpus = [g for g in gpus if g.backend not in ("integrated_only", "unknown") and g.vram_mb > 0]
    best_gpu = max(compute_gpus, key=lambda g: g.vram_mb, default=None)

    is_apple_silicon = platform.system() == "Darwin" and platform.machine().lower() in ("arm64", "aarch64")
    has_fp8_gpu = any(g.fp8_capable for g in gpus)

    runtimes = probe_runtimes() if probe else {}

    return HardwareProfile(
        os_name=platform.system(),
        os_release=platform.release(),
        arch=platform.machine(),
        cpu_model=cpu_model,
        cpu_cores_physical=psutil.cpu_count(logical=False) or 1,
        cpu_threads_logical=psutil.cpu_count(logical=True) or 1,
        isa_flags=flags,
        has_sse4_1=("sse4_1" in flag_set or "sse4.1" in flag_set),
        has_sse4_2=("sse4_2" in flag_set or "sse4.2" in flag_set),
        has_avx=("avx" in flag_set),
        has_avx2=("avx2" in flag_set),
        has_avx512=any(f.startswith("avx512") for f in flag_set),
        has_native_fp16=("f16c" in flag_set or is_apple_silicon),
        ram_total_mb=ram_total_mb,
        ram_available_mb=ram_avail_mb,
        swap_total_mb=swap_total_mb,
        disk_free_mb=disk_free_mb,
        gpus=gpus,
        best_gpu_backend=best_gpu.backend if best_gpu else "none",
        best_gpu_vram_mb=best_gpu.vram_mb if best_gpu else 0.0,
        is_apple_silicon=is_apple_silicon,
        has_fp8_gpu=has_fp8_gpu,
        runtimes=runtimes,
    )


def simulate_hardware(
    base: HardwareProfile,
    ram_gb: float | None = None,
    vram_gb: float | None = None,
    gpu_name: str | None = None,
    avx2: bool | None = None,
    apple_silicon: bool | None = None,
    disk_free_gb: float | None = None,
) -> HardwareProfile:
    """Create a simulated HardwareProfile to preview candidate filtering for another PC."""
    data = base.to_dict()
    hw = HardwareProfile(
        os_name="Darwin" if apple_silicon else data["os_name"],
        os_release=data["os_release"],
        arch="arm64" if apple_silicon else data["arch"],
        cpu_model=data["cpu_model"],
        cpu_cores_physical=data["cpu_cores_physical"],
        cpu_threads_logical=data["cpu_threads_logical"],
        isa_flags=list(data["isa_flags"]),
        has_sse4_1=True if avx2 else data["has_sse4_1"],
        has_sse4_2=True if avx2 else data["has_sse4_2"],
        has_avx=True if avx2 else data["has_avx"],
        has_avx2=bool(avx2) if avx2 is not None else data["has_avx2"],
        has_avx512=data["has_avx512"],
        has_native_fp16=bool(apple_silicon) or data["has_native_fp16"],
        ram_total_mb=round(ram_gb * 1024, 1) if ram_gb is not None else data["ram_total_mb"],
        ram_available_mb=round(ram_gb * 1024 * 0.8, 1) if ram_gb is not None else data["ram_available_mb"],
        swap_total_mb=data["swap_total_mb"],
        disk_free_mb=round(disk_free_gb * 1024, 1) if disk_free_gb is not None else data["disk_free_mb"],
        gpus=[GPUInfo(**g) for g in data["gpus"]],
        best_gpu_backend=data["best_gpu_backend"],
        best_gpu_vram_mb=data["best_gpu_vram_mb"],
        is_apple_silicon=bool(apple_silicon) if apple_silicon is not None else data["is_apple_silicon"],
        has_fp8_gpu=data["has_fp8_gpu"],
        runtimes={k: RuntimeStatus(**v) for k, v in data.get("runtimes", {}).items()},
    )

    if vram_gb is not None or gpu_name is not None:
        vram_mb = round((vram_gb or 0.0) * 1024, 1)
        gname = gpu_name or ("Apple Silicon GPU (Metal)" if apple_silicon else "Simulated Discrete GPU")
        backend = "metal" if apple_silicon else ("cuda" if "NVIDIA" in gname.upper() or "RTX" in gname.upper() else ("directml" if vram_mb > 0 else "none"))
        if vram_mb > 0:
            fp8 = any(tag in gname.upper() for tag in ("H100", "RTX 40", "RTX 50", "B200"))
            hw.gpus = [GPUInfo(name=gname, vendor="Simulated", backend=backend, vram_mb=vram_mb, fp8_capable=fp8, unified_memory=bool(apple_silicon))]
            hw.best_gpu_backend = backend
            hw.best_gpu_vram_mb = vram_mb
            hw.has_fp8_gpu = fp8
        else:
            hw.gpus = []
            hw.best_gpu_backend = "none"
            hw.best_gpu_vram_mb = 0.0
            hw.has_fp8_gpu = False

    return hw
