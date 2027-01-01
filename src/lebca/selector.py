"""Final winner selection for Text and Vision models and non-selected cache cleanup."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .benchmark import BenchmarkResult
from .downloader import delete_candidate_cache, list_cached_candidates


def rank_results(results: list[BenchmarkResult]) -> tuple[list[BenchmarkResult], list[BenchmarkResult]]:
    """Split and rank successful results into Text/DOM and Vision lists (fastest P50 first)."""
    ok = [r for r in results if r.status == "ok"]
    text_ranked = sorted([r for r in ok if not r.vision], key=lambda r: r.seq_p50_ms)
    vision_ranked = sorted([r for r in ok if r.vision], key=lambda r: r.seq_p50_ms)
    return text_ranked, vision_ranked


def apply_selection_and_cleanup(
    text_candidate_id: str | None,
    vision_candidate_id: str | None,
    results: list[BenchmarkResult],
    hardware_dict: dict[str, Any],
    cache_root: Path | str = "models_cache",
    config_path: Path | str = "config/active_models.json",
    cleanup_unselected: bool = True,
) -> dict[str, Any]:
    """Persist selected winners to active_models.json and optionally delete unselected cached models."""
    cache_dir = Path(cache_root)
    cfg_file = Path(config_path)
    cfg_file.parent.mkdir(parents=True, exist_ok=True)

    by_id = {r.candidate_id: r for r in results}
    keep_ids = {cid for cid in (text_candidate_id, vision_candidate_id) if cid}

    deleted: list[dict[str, Any]] = []
    freed_total_mb = 0.0
    if cleanup_unselected:
        for entry in list_cached_candidates(cache_dir):
            cid = entry["candidate_id"]
            if cid not in keep_ids:
                freed = delete_candidate_cache(cid, cache_dir)
                freed_total_mb += freed
                deleted.append({"candidate_id": cid, "freed_mb": freed})

    def _model_entry(cid: str | None) -> dict[str, Any] | None:
        if not cid:
            return None
        r = by_id.get(cid)
        return {
            "candidate_id": cid,
            "path": str((cache_dir / cid).resolve()),
            "engine": r.engine if r else None,
            "device": r.device if r else None,
            "precision": r.precision if r else None,
            "seq_p50_ms": r.seq_p50_ms if r else None,
            "max_decisions_per_sec": r.max_decisions_per_sec if r else None,
        }

    active_cfg = {
        "selected_at": datetime.now(timezone.utc).isoformat(),
        "text_model": _model_entry(text_candidate_id),
        "vision_model": _model_entry(vision_candidate_id),
        "hardware_snapshot": hardware_dict,
    }
    cfg_file.write_text(json.dumps(active_cfg, indent=2, ensure_ascii=False), encoding="utf-8")

    return {
        "config_path": str(cfg_file),
        "kept_ids": sorted(keep_ids),
        "deleted": deleted,
        "freed_total_mb": round(freed_total_mb, 2),
    }
