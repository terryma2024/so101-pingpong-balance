"""Episode-wise physical variations for the five-axis fan task (SI internally)."""

import gzip
import json
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np

from sim.retention_surface import GRID, HALF

MODES = ("none", "tilt", "return", "surface", "all")
GRID_X, GRID_Y = np.meshgrid(*[np.linspace(-HALF, HALF, GRID)] * 2)


@lru_cache
def return_errors_deg():
    archive = (
        Path(__file__).resolve().parents[1]
        / "experiments/2026-12-02-retention/evaluation/poses.manifest.json.gz"
    )
    with gzip.open(archive) as f:
        study = json.load(f)
    residuals = np.array([p["joints"] for p in study["poses"]]) - study["command_deg"]
    # The measured holding pose already includes the systematic offset at this load.
    return residuals - residuals.mean(axis=0)


@dataclass
class FanVariation:
    table_deg: np.ndarray
    return_deg: np.ndarray
    surface: str
    depth_m: float
    angle: float
    centre: np.ndarray
    width_m: float

    @classmethod
    def sample(cls, rng, mode):
        if mode not in MODES:
            raise ValueError(f"unknown fan variation mode {mode!r}")
        table = rng.uniform(-0.25, 0.25, 2)
        rows = return_errors_deg()
        joints = rows[rng.integers(len(rows))] + rng.uniform(-0.5, 0.5, 5) * (
            360 / 4095
        )
        shape = str(rng.choice(["directional_sag", "bump", "dip"]))
        depth = rng.uniform(0.0001, 0.00035)
        angle, azimuth = rng.uniform(-np.pi, np.pi, 2)
        centre = (
            0.025 * np.sqrt(rng.random()) * np.array([np.cos(azimuth), np.sin(azimuth)])
        )
        width = rng.uniform(0.012, 0.024)
        return cls(
            table if mode in ("tilt", "all") else np.zeros(2),
            joints if mode in ("return", "all") else np.zeros(5),
            shape if mode in ("surface", "all") else "none",
            depth,
            angle,
            centre,
            width,
        )

    def tilt_gravity(self, gravity):
        # X is forward and Y is left in the robot base frame. Rotate gravity once
        # about the two fixed horizontal axes, independently of wrist orientation.
        pitch, roll = np.radians(self.table_deg)
        cp, cr = np.cos([pitch, roll])
        sp, sr = np.sin([pitch, roll])
        rotation = np.array(
            [[cp, -sp * sr, sp * cr], [0, cr, sr], [-sp, -cp * sr, cp * cr]]
        )
        return rotation @ gravity

    def height_grid(self):
        """Additional surface height; the outer join matches the existing four lobes."""
        x, y = GRID_X, GRID_Y
        if self.surface == "none":
            return np.zeros_like(x)
        if self.surface == "directional_sag":
            projection = (np.cos(self.angle) * x + np.sin(self.angle) * y) / HALF
            h = -(np.maximum(0, 1 + projection) ** 2)
        else:
            distance2 = (x - self.centre[0]) ** 2 + (y - self.centre[1]) ** 2
            h = np.exp(-0.5 * distance2 / self.width_m**2)
            if self.surface == "dip":
                h = -h
        # Preserve the broad bend across the working area and blend to the rim.
        t = np.clip((HALF - np.maximum(abs(x), abs(y))) / 0.015, 0, 1)
        h = h * t**2 * (3 - 2 * t)
        return h * (self.depth_m / np.max(abs(h)))

    def record(self):
        return {
            "table_deg": self.table_deg.tolist(),
            "return_deg": self.return_deg.tolist(),
            "surface": self.surface,
            "peak_mm": 1000 * self.depth_m if self.surface != "none" else 0,
            "sag_direction_deg": float(np.degrees(self.angle))
            if self.surface == "directional_sag"
            else None,
            "centre_mm": (1000 * self.centre).tolist()
            if self.surface in ("bump", "dip")
            else None,
            "width_mm": 1000 * self.width_m
            if self.surface in ("bump", "dip")
            else None,
        }
