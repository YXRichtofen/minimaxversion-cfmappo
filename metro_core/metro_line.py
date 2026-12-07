# -*- coding: utf-8 -*-
"""Line geometry for the urban rail model."""
from __future__ import annotations

import numpy as np


class MetroLine:
    """Generate station coordinates from inter-station distances."""

    def __init__(self, cfg):
        self.station_distances = np.asarray(cfg.STATION_DISTANCES, dtype=float)
        self.station_positions = np.insert(np.cumsum(self.station_distances), 0, 0.0)
        self.N_stations = int(len(self.station_positions))
        self.line_length = float(self.station_positions[-1])
        self.headway_schedule = np.asarray(cfg.HEADWAY_SCHEDULE, dtype=float)

    def get_current_headway(self, current_time: float) -> float:
        for start, end, headway in self.headway_schedule:
            if start <= current_time < end:
                return float(headway)
        return float(self.headway_schedule[-1, 2])

    def clamp_position(self, position: float) -> float:
        return float(np.clip(position, 0.0, self.line_length))
