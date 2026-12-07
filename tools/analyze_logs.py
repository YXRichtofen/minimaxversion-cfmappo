"""Summarise the instrumented run against the six log-check groups."""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np

RUN = Path(sys.argv[1] if len(sys.argv) > 1 else "outputs/obs_test_cf_mappo")


def read_csv(name: str) -> list[dict[str, str]]:
    path = RUN / name
    if not path.is_file():
        return []
    with path.open(encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def col(rows: list[dict[str, str]], key: str) -> np.ndarray:
    return np.asarray([float(r.get(key, "nan")) for r in rows], dtype=float)


train = read_csv("training_history.csv")
val = read_csv("validation_history.csv")
meta = json.loads((RUN / "run_metadata.json").read_text(encoding="utf-8"))
ref = meta.get("reference_metrics", {})

print("=" * 78)
print("1) 性能与数值求解")
print("=" * 78)
roll, upd = col(train, "rollout_s"), col(train, "update_s")
print(f"rollout_s   : mean {roll.mean():.2f}s  min {roll.min():.2f}  max {roll.max():.2f}")
print(f"update_s    : mean {upd.mean():.2f}s  min {upd.min():.2f}  max {upd.max():.2f}")
print(f"仿真占比    : {100*roll.sum()/(roll.sum()+upd.sum()):.2f}%")
print(f"pf_nonconv  : train sum {col(train,'pf_nonconverged_steps').sum():.0f} | "
      f"val sum {col(val,'pf_nonconverged_steps').sum():.0f}")
print(f"pf_residual : max {np.nanmax(col(train,'pf_residual_max_w')):.3f} W (train)")

print()
print("=" * 78)
print("2) SOC 与动作执行")
print("=" * 78)
for name in ("soc_1", "soc_2", "soc_3"):
    print(f"{name:12s}: {np.round(col(train,name),4)}")
print(f"mean_soc    : {np.round(col(train,'mean_soc'),4)}")
print(f"final_gap   : {np.round(col(train,'final_soc_gap'),4)}")
print(f"charge_kwh  : {np.round(col(train,'ess_charge_kwh'),2)}")
print(f"discharge   : {np.round(col(train,'ess_discharge_kwh'),2)}")
print(f"action_mean : {np.round(col(train,'action_mean'),3)}")
print(f"action_std  : {np.round(col(train,'action_std'),3)}")
print(f"sat_lo/hi   : {np.round(col(train,'action_sat_lo_frac'),4)} / "
      f"{np.round(col(train,'action_sat_hi_frac'),4)}")
print(f"req_l1_kw   : {np.round(col(train,'requested_l1_kw_mean'),1)}")
print(f"exec_l1_kw  : {np.round(col(train,'executed_l1_kw_mean'),1)}")
ratio = col(train, "executed_l1_kw_mean") / np.maximum(col(train, "requested_l1_kw_mean"), 1e-9)
print(f"执行/请求   : {np.round(ratio,3)}")

print()
print("=" * 78)
print("3) 电压与能耗（验证集 vs 固定阈值参考）")
print("=" * 78)
print(f"reference   : {ref}")
for row in val:
    print(f"ep {row['episode']:>3}: minV {float(row['min_voltage_v']):.1f} "
          f"maxV {float(row['max_voltage_v']):.1f} limitOK {float(row['limit_ok_percent']):.1f}% "
          f"stable avg/worst {float(row['avg_sub_stable_percent']):.1f}/"
          f"{float(row['worst_sub_stable_percent']):.1f}% "
          f"brake {float(row['brake_kwh']):.2f} grid {float(row['grid_kwh']):.1f} "
          f"line {float(row['line_loss_kwh']):.2f} capture {float(row['capture_kwh']):.2f} "
          f"gridAssist {float(row['grid_assisted_kwh']):.2f} kWh")

print()
print("=" * 78)
print("4) 奖励通道与分项")
print("=" * 78)
print(f"energy_raw  : {np.round(col(train,'energy_raw'),1)}")
print(f"soc_raw     : {np.round(col(train,'soc_raw'),1)}")
terms = [k for k in train[0] if k.startswith("sum_")]
for key in terms:
    print(f"{key:28s}: {float(col(train,key).sum()):+.3f}")
print(f"reserve_lambda: {np.round(col(train,'reserve_lambda'),3)}")

print()
print("=" * 78)
print("5) CF-MAPPO 内部健康度")
print("=" * 78)
for key in ("critic_v_ev_before", "critic_v_ev_after", "critic_d_ev_before",
            "critic_d_ev_after", "adv_head_abs_mean", "adv_scale_energy",
            "adv_scale_soc", "cf_action_frac_energy", "cf_action_frac_soc",
            "cf_adv_std_energy", "cf_adv_std_soc", "adv_active_energy",
            "adv_active_soc", "cf_gate_energy", "cf_gate_soc", "adv_gae_lambda",
            "cf_energy_adv", "cf_soc_adv", "objective_corr",
            "actor_loss", "critic_loss", "critic_v_loss", "critic_d_loss",
            "entropy", "kl", "clip_frac", "kl_early_stop"):
    if key in train[0]:
        print(f"{key:22s}: {np.round(col(train,key),4)}")

print()
print("=" * 78)
print("6) 验证轨迹")
print("=" * 78)
for trace_path in sorted((RUN / "val_traces").glob("*.csv")):
    with trace_path.open(encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    vmin = min(float(r["sub1_v"]) for r in rows)
    vmax = max(float(r["sub1_v"]) for r in rows)
    print(f"{trace_path.name}: {len(rows)} 行, sub1_v [{vmin:.1f}, {vmax:.1f}] V")
