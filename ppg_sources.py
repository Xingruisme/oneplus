"""Locate the reference PPG stream inside a OnePlus Pad session folder.

A session can carry a MAX30101 serial trace, a front-camera trace, or both, and
the camera monitor writes an *empty* ``ppg_green.csv`` even when adb/camera fail
— so existence alone never decides which file to score against.

Live recording, ``oneplus_view``, and ``oneplus_curate`` scores all use
MAX30101 when that file has samples; camera PPG is the fallback and a
comparison overlay.
"""

from __future__ import annotations

from pathlib import Path

from oneplus_strategies import PPG_FILENAME

MAX30101_LABEL = "MAX30101"
CAMERA_LABEL = "Camera PPG red"
SERIAL_PPG_FILENAME = "serial_ppg.csv"
CAMERA_PPG_FILENAME = "camera_ppg.csv"


def ppg_csv_has_samples(path: Path) -> bool:
    """True when a PPG CSV exists and has at least one data row."""
    if not path.is_file():
        return False
    try:
        with path.open("r", encoding="utf-8") as handle:
            handle.readline()  # header
            return bool(handle.readline().strip())
    except OSError:
        return False


def reference_ppg_filename(session_dir: Path) -> str:
    """Prefer MAX30101 ``serial_ppg.csv`` when it has samples; else camera green.

    Older MAX30101-only runs stored green in ``ppg_green.csv``.
    """
    session_dir = Path(session_dir).resolve()
    serial_path = session_dir / SERIAL_PPG_FILENAME
    green_path = session_dir / PPG_FILENAME
    if ppg_csv_has_samples(serial_path):
        return SERIAL_PPG_FILENAME
    if ppg_csv_has_samples(green_path):
        return PPG_FILENAME
    if serial_path.is_file():
        return SERIAL_PPG_FILENAME
    return PPG_FILENAME


def available_ppg_sources(session_dir: Path) -> list[tuple[str, str]]:
    """Available pulse references, ordered MAX30101 first and camera second."""
    session_dir = Path(session_dir)
    sources: list[tuple[str, str]] = []
    if ppg_csv_has_samples(session_dir / SERIAL_PPG_FILENAME):
        sources.append((MAX30101_LABEL, SERIAL_PPG_FILENAME))
    elif ppg_csv_has_samples(session_dir / PPG_FILENAME):
        # Older MAX30101 recordings used ppg_green.csv.
        sources.append((MAX30101_LABEL, PPG_FILENAME))
    if ppg_csv_has_samples(session_dir / CAMERA_PPG_FILENAME):
        sources.append((CAMERA_LABEL, CAMERA_PPG_FILENAME))
    return sources


def live_scoring_ppg_source(session_dir: Path) -> tuple[str, str] | None:
    """MAX30101 when it has samples; otherwise camera.

    Live recording, ``oneplus_view``, and ``oneplus_curate`` score against this.
    """
    sources = available_ppg_sources(session_dir)
    return sources[0] if sources else None


def ppg_value_column(channel_label: str) -> str:
    """Camera PPG uses red; MAX30101 and legacy references use green."""
    return "red" if channel_label == CAMERA_LABEL else "green"
