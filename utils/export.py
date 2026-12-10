"""CSV / JSON export and on-disk result storage (``results/`` folder)."""
from __future__ import annotations

import json
import re
from pathlib import Path

import pandas as pd

from simulation.metrics import statistical_tests, summarize

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"


def to_csv_bytes(df: pd.DataFrame) -> bytes:
    return df.to_csv(index=False).encode("utf-8")


def _slug(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9]+", "-", text).strip("-").lower()[:40] or "experiment"


def experiment_basename(result) -> str:
    stamp = result.created.replace(":", "").replace(" ", "_").replace("-", "")
    return f"{stamp}_{_slug(result.label)}"


def config_json(result) -> str:
    cfg = result.config.to_dict()
    cfg["budget_note"] = result.config.budget_note()
    cfg["created"] = result.created
    cfg["best_known"] = {str(n): {"length": v[0], "source": v[1]} for n, v in result.best_known.items()}
    return json.dumps(cfg, indent=2, default=str)


def save_experiment(result, folder: Path = RESULTS_DIR) -> dict[str, Path]:
    folder.mkdir(parents=True, exist_ok=True)
    base = experiment_basename(result)
    paths = {
        "runs": folder / f"{base}_runs.csv",
        "summary": folder / f"{base}_summary.csv",
        "tests": folder / f"{base}_tests.csv",
        "config": folder / f"{base}_config.json",
    }
    result.runs.to_csv(paths["runs"], index=False)
    summarize(result.runs).to_csv(paths["summary"], index=False)
    statistical_tests(result.runs).to_csv(paths["tests"], index=False)
    paths["config"].write_text(config_json(result), encoding="utf-8")
    return paths


def saved_runs_files(folder: Path = RESULTS_DIR) -> list[Path]:
    if not folder.exists():
        return []
    return sorted(folder.glob("*_runs.csv"), key=lambda p: p.stat().st_mtime, reverse=True)


def load_runs(path: Path) -> pd.DataFrame:
    return pd.read_csv(path)
