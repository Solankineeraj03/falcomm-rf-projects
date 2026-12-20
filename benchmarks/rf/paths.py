"""Paths shared by the RF benchmark commands."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ARCHIVE = Path(__file__).with_name("results")
WORK = ROOT / "work/rf-benchmarks"
