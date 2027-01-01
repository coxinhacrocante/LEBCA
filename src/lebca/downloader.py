"""Selective Hugging Face downloader and per-candidate isolated cache manager."""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any

from huggingface_hub import snapshot_download

from .catalog import Candidate


def get_dir_size_mb(path: Path) -> float:
    """Calculate total disk usage of a directory in MiB."""
    if not path.exists():
        return 0.0
    total = sum(f.stat().st_size for f in path.rglob("*") if f.is_file())
    return round(total / (1024 * 1024), 2)


def download_candidate(candidate: Candidate, cache_root: Path | str = "models_cache") -> tuple[Path, float]:
    """Download only the selected quantization files for one candidate into an isolated folder."""
    root = Path(cache_root)
    target_dir = root / candidate.candidate_id
    target_dir.mkdir(parents=True, exist_ok=True)

    patterns = candidate.allow_patterns if candidate.allow_patterns else None
    snapshot_download(
        repo_id=candidate.quant_repo,
        local_dir=str(target_dir),
        allow_patterns=patterns,
    )
    size_mb = get_dir_size_mb(target_dir)
    return target_dir, size_mb


def list_cached_candidates(cache_root: Path | str = "models_cache") -> list[dict[str, Any]]:
    """List all cached candidate folders and their disk usage."""
    root = Path(cache_root)
    if not root.exists():
        return []
    entries: list[dict[str, Any]] = []
    for child in sorted(root.iterdir()):
        if child.is_dir():
            entries.append(
                {
                    "candidate_id": child.name,
                    "path": str(child),
                    "size_mb": get_dir_size_mb(child),
                }
            )
    return entries


def delete_candidate_cache(candidate_id: str, cache_root: Path | str = "models_cache") -> float:
    """Delete one candidate's cache directory and return freed MiB."""
    target = Path(cache_root) / candidate_id
    if not target.exists():
        return 0.0
    freed = get_dir_size_mb(target)
    shutil.rmtree(target, ignore_errors=True)
    return freed
