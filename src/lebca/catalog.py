"""Model catalog loader, Cartesian candidate expansion, and hardware feasibility pruning."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from .hardware import HardwareProfile


def precision_to_bits(precision: str) -> int:
    """Map quantization/precision label to approximate numeric bit-width."""
    p = precision.upper()
    if "FP32" in p or "F32" in p:
        return 32
    if any(k in p for k in ("BF16", "FP16", "F16", "16")):
        return 16
    if any(k in p for k in ("INT8", "Q8", "8-BIT", "MXFP8", "FP8")):
        return 8
    if any(k in p for k in ("Q4", "4-BIT", "MXFP4", "INT4")):
        return 4
    if "Q2" in p:
        return 2
    return 8


@dataclass
class Candidate:
    """One concrete (model × quantization × device × vision) benchmark candidate."""

    candidate_id: str
    model_id: str
    model_name: str
    hf_repo: str
    quant_repo: str
    precision: str
    format: str
    device: str  # "cpu" | "gpu"
    vision: bool
    parameters_m: int
    size_mb: float
    estimated_ram_mb: float
    estimated_vram_mb: float
    engine: str
    onnx_file: str | None
    allow_patterns: list[str]
    license: str
    commercial_ok: bool
    supports_batch_decisions: bool
    precision_bits: int = 8
    notes: str = ""
    viable: bool = True
    runnable_now: bool = False
    rejection_reasons: list[str] = field(default_factory=list)
    runtime_requirements: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def load_catalog(catalog_path: Path | str = "data/models_catalog.json") -> dict[str, Any]:
    """Load the JSON model catalog."""
    path = Path(catalog_path)
    return json.loads(path.read_text(encoding="utf-8"))


def _required_runtimes_for_engine(engine: str) -> list[str]:
    mapping = {
        "onnx_laya": ["onnxruntime", "tokenizers"],
        "onnx_laya_vision": ["onnxruntime"],
        "pytorch_laya": ["torch", "laya"],
        "pytorch_laya_vision": ["torch", "laya"],
        "pytorch_clef": ["torch"],
        "gguf_laya": ["llama_cpp"],
        "gguf_clef": ["llama_cpp"],
        "mlx_clef": ["mlx"],
    }
    return mapping.get(engine, [])


def expand_and_filter_candidates(
    catalog: dict[str, Any],
    hw: HardwareProfile,
    commercial_only: bool = False,
    include_vision: bool = True,
    include_text: bool = True,
    sort_by: str = "recommended",
) -> tuple[list[Candidate], list[Candidate]]:
    """Expand model × quantization × device × vision and prune infeasible combinations."""
    viable: list[Candidate] = []
    rejected: list[Candidate] = []

    for model in catalog.get("models", []):
        vision = bool(model.get("vision", False))
        if vision and not include_vision:
            continue
        if not vision and not include_text:
            continue

        for q in model.get("quantizations", []):
            precision = str(q["precision"])
            fmt = str(q["format"])
            size_mb = float(q["size_mb"])
            engine = str(q["engine"])
            devices = list(q.get("supported_devices", ["cpu"]))

            for device in devices:
                cid = f"{model['id']}__{precision.lower()}__{fmt}__{device}__vis{1 if vision else 0}"
                # Overhead factor (~1.25x weights for activations/runtime buffers)
                est_ram = round(size_mb * 1.25 + 180.0, 1) if device == "cpu" else round(280.0 + min(size_mb * 0.25, 600.0), 1)
                est_vram = round(size_mb * 1.25 + 150.0, 1) if device == "gpu" else 0.0

                reasons: list[str] = []
                warnings: list[str] = []

                if commercial_only and not bool(model.get("commercial_ok", False)):
                    reasons.append(f"Licença não comercial ({model.get('license')})")

                if device == "gpu":
                    if hw.best_gpu_vram_mb <= 0:
                        reasons.append("Sem GPU dedicada/VRAM computável disponível")
                    elif est_vram > hw.best_gpu_vram_mb * 0.90:
                        reasons.append(f"VRAM insuficiente ({est_vram:.0f} MB > 90% de {hw.best_gpu_vram_mb:.0f} MB)")

                if bool(q.get("requires_apple_silicon", False)) and not hw.is_apple_silicon:
                    reasons.append("Requer Apple Silicon (MLX)")

                if bool(q.get("requires_fp8_gpu", False)) and not hw.has_fp8_gpu:
                    reasons.append("Requer GPU com suporte nativo FP8/MXFP (Hopper/Ada/Blackwell)")

                if device == "cpu" and est_ram > hw.ram_total_mb * 0.85:
                    reasons.append(f"RAM insuficiente ({est_ram:.0f} MB > 85% de {hw.ram_total_mb:.0f} MB)")

                if size_mb * 1.15 > hw.disk_free_mb:
                    reasons.append(f"Disco livre insuficiente ({size_mb:.0f} MB necessários, {hw.disk_free_mb:.0f} MB livres)")

                if device == "cpu" and fmt == "onnx" and precision == "FP16" and not hw.has_native_fp16:
                    reasons.append("FP16 ONNX em CPU sem F16C causa emulação ~10x mais lenta")

                if not model.get("commercial_ok", False):
                    warnings.append(f"Licença {model.get('license')} (apenas P&D/pessoal)")

                reqs = _required_runtimes_for_engine(engine)
                missing_or_broken: list[str] = []
                if hw.runtimes:
                    for req in reqs:
                        rt = hw.runtimes.get(req)
                        if rt is None or not rt.usable:
                            detail = rt.error if rt and rt.error else "não instalado"
                            missing_or_broken.append(f"{req} ({detail})")
                    if device == "gpu" and engine.startswith("pytorch") and hw.runtimes.get("torch"):
                        t_prov = hw.runtimes["torch"].providers
                        if "cuda" not in t_prov and "mps" not in t_prov:
                            missing_or_broken.append("torch sem CUDA/MPS")

                runnable_now = (len(reasons) == 0) and (len(missing_or_broken) == 0)
                if missing_or_broken and not reasons:
                    warnings.append("Runtime pendente: " + ", ".join(missing_or_broken))

                cand = Candidate(
                    candidate_id=cid,
                    model_id=str(model["id"]),
                    model_name=str(model["name"]),
                    hf_repo=str(model["hf_repo"]),
                    quant_repo=str(q.get("hf_quant_repo", model["hf_repo"])),
                    precision=precision,
                    format=fmt,
                    device=device,
                    vision=vision,
                    parameters_m=int(model.get("parameters_m", 0)),
                    size_mb=size_mb,
                    estimated_ram_mb=est_ram,
                    estimated_vram_mb=est_vram,
                    engine=engine,
                    onnx_file=q.get("onnx_file"),
                    allow_patterns=list(q.get("allow_patterns", [])),
                    license=str(model.get("license", "unknown")),
                    commercial_ok=bool(model.get("commercial_ok", False)),
                    supports_batch_decisions=bool(model.get("supports_batch_decisions", True)),
                    precision_bits=precision_to_bits(precision),
                    notes=str(q.get("notes", "")),
                    viable=(len(reasons) == 0),
                    runnable_now=runnable_now,
                    rejection_reasons=reasons,
                    runtime_requirements=reqs,
                    warnings=warnings,
                )

                if cand.viable:
                    viable.append(cand)
                else:
                    rejected.append(cand)

    if sort_by == "bits":
        viable.sort(key=lambda c: (-c.precision_bits, -c.parameters_m, not c.runnable_now, c.vision, c.size_mb))
    elif sort_by == "size":
        viable.sort(key=lambda c: (c.size_mb, not c.runnable_now, c.vision))
    else:
        # Sort viable: runnable first, then GPU before CPU, then smaller size
        viable.sort(key=lambda c: (not c.runnable_now, c.vision, c.device != "gpu", c.size_mb))
    return viable, rejected
