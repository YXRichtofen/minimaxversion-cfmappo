# -*- coding: utf-8 -*-
"""Time-domain urban rail train simulator with same-direction separation protection."""
from __future__ import annotations

from typing import List, Optional

from .metro_train import Train


class MetroSimulator:
    """ATO-style train motion simulator coupled with a traction power model.

    The simulator treats the two running directions as two independent tracks.
    Trains in the same direction are protected by a minimum separation rule, so a
    following train cannot enter an occupied station or pass through the train in
    front of it. Opposite-direction trains may share the same coordinate because
    they are assumed to run on different tracks.
    """

    def __init__(self, cfg, line_obj, power_obj):
        self.cfg = cfg
        self.line = line_obj
        self.power_net = power_obj

        self.up_trains: List[Train] = []
        self.down_trains: List[Train] = []
        self.up_counter = 0
        self.down_counter = 0
        self.current_time = 0.0

    def step(self, current_time: float):
        self.current_time = float(current_time)
        self._spawn_due_trains(current_time)
        self._update_fleet(self.up_trains, direction=1, current_time=current_time)
        self._update_fleet(self.down_trains, direction=-1, current_time=current_time)

        active_trains = [
            train for train in (self.up_trains + self.down_trains)
            if train.status in {"Running", "Dwelling"}
        ]
        grid_result = self.power_net.solve_grid_power(active_trains, self.cfg.DT)
        self._write_electrical_feedback(active_trains, grid_result)
        self._record_current_step(current_time)
        return grid_result

    def _spawn_due_trains(self, current_time: float) -> None:
        if self.up_counter < len(self.cfg.UP_DEPARTURE_LIST):
            if current_time >= self.cfg.UP_DEPARTURE_LIST[self.up_counter]:
                self.up_counter += 1
                self.up_trains.append(
                    Train(
                        train_id=self.up_counter,
                        direction=1,
                        start_pos=0.0,
                        next_station_idx=1,
                    )
                )

        if self.down_counter < len(self.cfg.DOWN_DEPARTURE_LIST):
            if current_time >= self.cfg.DOWN_DEPARTURE_LIST[self.down_counter]:
                self.down_counter += 1
                self.down_trains.append(
                    Train(
                        train_id=self.down_counter,
                        direction=-1,
                        start_pos=self.line.line_length,
                        next_station_idx=self.line.N_stations - 2,
                    )
                )

    def _update_fleet(self, fleet: List[Train], direction: int, current_time: float) -> None:
        """Update one direction of trains in leading-to-following order."""
        ordered = self._ordered_active_fleet(fleet, direction)

        for idx, train in enumerate(ordered):
            if train.status == "Terminated":
                continue

            leading = ordered[idx - 1] if idx > 0 else None

            if train.status == "Dwelling":
                self._update_dwelling_train(train, current_time)
                # A dwelling train remains an obstacle for following trains.
                continue

            self._update_running_train(train, leading, direction, current_time)

    def _ordered_active_fleet(self, fleet: List[Train], direction: int) -> List[Train]:
        """Return active trains sorted from front to rear in their travel direction."""
        active = [train for train in fleet if train.status != "Terminated"]
        # Upbound trains move toward larger positions, so the front train has the
        # larger coordinate. Downbound trains move toward smaller positions, so the
        # front train has the smaller coordinate.
        return sorted(active, key=lambda train: train.pos, reverse=(direction > 0))

    def _update_dwelling_train(self, train: Train, current_time: float) -> None:
        train.dwell_timer -= self.cfg.DT
        train.vel = 0.0
        train.acc = 0.0
        train.control_acc = 0.0
        train.current_phase = "Dwelling"
        self.power_net.calculate_train_power(train)

        if train.dwell_timer <= 0.0:
            train.status = "Running"
            train.next_station_idx += train.direction
            if train.next_station_idx < 0 or train.next_station_idx >= self.line.N_stations:
                train.status = "Terminated"
                train.current_phase = "Terminated"
                train.power_electric = 0.0
                train.grid_power_after_chopper = 0.0
                train.brake_resistor_power = 0.0

    def _update_running_train(
        self,
        train: Train,
        leading: Optional[Train],
        direction: int,
        current_time: float,
    ) -> None:
        target_pos = float(self.line.station_positions[train.next_station_idx])
        distance_to_target = abs(target_pos - train.pos)
        resistance_acc = self.power_net.get_resistance_deceleration(train.vel)
        braking_distance = train.vel ** 2 / (2.0 * abs(self.cfg.MAX_SERV_DEC)) if train.vel > 0 else 0.0

        self._choose_station_tracking_control(train, distance_to_target, braking_distance, resistance_acc)
        self._apply_following_train_protection(train, leading, direction, braking_distance)

        previous_pos = train.pos
        previous_vel = train.vel
        actual_acc = train.control_acc - resistance_acc
        new_vel = max(0.0, min(self.cfg.MAX_SPEED, previous_vel + actual_acc * self.cfg.DT))
        proposed_pos = previous_pos + direction * 0.5 * (previous_vel + new_vel) * self.cfg.DT
        proposed_pos = self.line.clamp_position(proposed_pos)

        train.pos = proposed_pos
        train.vel = new_vel
        train.acc = actual_acc

        self._enforce_minimum_separation(train, leading, direction, previous_vel)
        self._handle_station_arrival(train, target_pos, direction, leading)
        self.power_net.calculate_train_power(train)

    def _choose_station_tracking_control(
        self,
        train: Train,
        distance_to_target: float,
        braking_distance: float,
        resistance_acc: float,
    ) -> None:
        if distance_to_target <= braking_distance + 15.0:
            train.current_phase = "Braking"
            if distance_to_target > 0.5:
                required_deceleration = -(train.vel ** 2) / (2.0 * max(distance_to_target, 0.1))
                train.control_acc = max(self.cfg.MAX_SERV_DEC, min(-0.05, required_deceleration))
            else:
                train.control_acc = self.cfg.MAX_SERV_DEC
        elif train.vel < self.cfg.MAX_SPEED - 0.5:
            train.current_phase = "Traction"
            speed_gap = max(0.0, self.cfg.MAX_SPEED - train.vel)
            speed_gap_ratio = speed_gap / self.cfg.MAX_SPEED
            train.control_acc = min(
                self.cfg.MAX_TRAC_ACC,
                self.cfg.MAX_TRAC_ACC * speed_gap_ratio * 4.0 + resistance_acc,
            )
        else:
            train.current_phase = "Cruise"
            train.control_acc = resistance_acc

    def _apply_following_train_protection(
        self,
        train: Train,
        leading: Optional[Train],
        direction: int,
        braking_distance: float,
    ) -> None:
        if leading is None or leading.status == "Terminated":
            return

        gap = (leading.pos - train.pos) * direction
        min_gap = float(self.cfg.MIN_SAFETY_MARGIN)
        relative_braking_margin = max(0.0, (train.vel ** 2 - leading.vel ** 2) / (2.0 * abs(self.cfg.MAX_SERV_DEC)))
        warning_gap = min_gap + relative_braking_margin + 25.0

        if gap <= min_gap + 1.0:
            train.current_phase = "Safety-Hold"
            train.control_acc = 0.0
        elif gap < warning_gap or gap < min_gap + braking_distance:
            train.current_phase = "Safety-Braking"
            train.control_acc = self.cfg.MAX_SERV_DEC

    def _enforce_minimum_separation(
        self,
        train: Train,
        leading: Optional[Train],
        direction: int,
        previous_vel: float,
    ) -> None:
        if leading is None or leading.status == "Terminated":
            return

        min_gap = float(self.cfg.MIN_SAFETY_MARGIN)
        if direction > 0:
            max_allowed_pos = leading.pos - min_gap
            if train.pos > max_allowed_pos:
                train.pos = self.line.clamp_position(max_allowed_pos)
                train.vel = min(train.vel, max(0.0, leading.vel))
                train.acc = (train.vel - previous_vel) / self.cfg.DT
                train.control_acc = 0.0 if train.vel < 0.05 else min(train.control_acc, 0.0)
                train.current_phase = "Safety-Hold"
        else:
            min_allowed_pos = leading.pos + min_gap
            if train.pos < min_allowed_pos:
                train.pos = self.line.clamp_position(min_allowed_pos)
                train.vel = min(train.vel, max(0.0, leading.vel))
                train.acc = (train.vel - previous_vel) / self.cfg.DT
                train.control_acc = 0.0 if train.vel < 0.05 else min(train.control_acc, 0.0)
                train.current_phase = "Safety-Hold"

    def _handle_station_arrival(
        self,
        train: Train,
        target_pos: float,
        direction: int,
        leading: Optional[Train],
    ) -> None:
        # Do not let a following train claim a station if the train ahead is still
        # occupying the same coordinate or the protected approach zone.
        if leading is not None and leading.status in {"Running", "Dwelling"}:
            gap_to_leading = (leading.pos - train.pos) * direction
            if gap_to_leading < self.cfg.MIN_SAFETY_MARGIN - 1e-6:
                return
            same_station_as_leader = abs(leading.pos - target_pos) < 1.0 and leading.status == "Dwelling"
            if same_station_as_leader and abs(train.pos - target_pos) < self.cfg.MIN_SAFETY_MARGIN:
                return

        tolerance = 0.8
        if direction == 1:
            arrived = train.pos >= target_pos - tolerance or (train.vel < 0.15 and train.pos >= target_pos - 2.5)
        else:
            arrived = train.pos <= target_pos + tolerance or (train.vel < 0.15 and train.pos <= target_pos + 2.5)

        if not arrived:
            return

        train.pos = target_pos
        train.vel = 0.0
        train.acc = 0.0
        train.control_acc = 0.0

        is_terminal = (direction == 1 and train.next_station_idx == self.line.N_stations - 1) or \
                      (direction == -1 and train.next_station_idx == 0)
        if is_terminal:
            train.status = "Terminated"
            train.current_phase = "Terminated"
            train.power_electric = 0.0
            train.grid_power_after_chopper = 0.0
            train.brake_resistor_power = 0.0
        else:
            train.status = "Dwelling"
            train.current_phase = "Dwelling"
            train.dwell_timer = self.cfg.DWELL_TIME
            train.power_electric = self.cfg.AUXILIARY_POWER
            train.traction_electric_power = 0.0
            train.mechanical_power = 0.0
            train.auxiliary_power = self.cfg.AUXILIARY_POWER

    def _record_current_step(self, current_time: float) -> None:
        for train in self.up_trains + self.down_trains:
            if train.status == "Terminated" and train.status_history and train.status_history[-1] == "Terminated":
                continue
            train.record_state(current_time)

    def _write_electrical_feedback(self, active_trains: List[Train], grid_result) -> None:
        if len(active_trains) == 0:
            return

        if isinstance(grid_result, tuple):
            result = self.power_net.last_result
        else:
            result = grid_result

        train_voltages = result.get("train_voltages", [])
        train_grid_powers = result.get("train_grid_powers", [])
        brake_powers = result.get("brake_resistor_powers", [])

        for i, train in enumerate(active_trains):
            if i < len(train_voltages):
                train.pantograph_voltage = float(train_voltages[i])
            if i < len(train_grid_powers):
                train.grid_power_after_chopper = float(train_grid_powers[i])
            if i < len(brake_powers):
                train.brake_resistor_power = float(brake_powers[i])
