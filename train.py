# -*- coding: utf-8 -*-
"""Unified training / validation entry point.

This file knows nothing about a specific algorithm: it builds the environment,
asks the registry for an agent, and drives act / on_step / on_episode_end /
update.  Adding IPPO, MATD3, MASAC or an MPC baseline requires only a new
algorithms/<name>/ package and a YAML file.

Compared with the original trainer this version adds:

* --seeds: run several seeds in one command and write an aggregated
  mean/std summary.  The environment is fully deterministic, so seed is the
  only source of run-to-run variance and a single-seed comparison carries no
  information about it.
* physical metrics and fixed-threshold reference deltas in best.json /
  best_balanced.json, so a shaped-reward winner cannot silently cost more grid
  energy than the hand-tuned threshold controller.
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import sys
import time
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

import numpy as np

from algorithms.base import EnvSpec, Transition
from algorithms.registry import available_algorithms, build_agent
from env import MetroESSEnv, load_env_config


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train a metro ESS multi-agent controller")
    parser.add_argument("--env-config", default="configs/env/default.yaml")
    parser.add_argument("--algo", default="cf_mappo", choices=available_algorithms())
    parser.add_argument("--algo-config", default="configs/algo/cf_mappo.yaml")
    parser.add_argument("--episodes", type=int, default=400)
    parser.add_argument("--run-name", default="run")
    parser.add_argument("--output-root", default="outputs")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--seed", type=int, default=None,
                        help="single seed; overrides simulator.seed from the env config")
    parser.add_argument("--seeds", default=None,
                        help="comma-separated seed list, e.g. 101,202,303; overrides --seed")
    parser.add_argument("--validate-every", type=int, default=0,
                        help="run a deterministic validation episode every N episodes; 0 = final episode only")
    parser.add_argument("--save-every", type=int, default=5)
    parser.add_argument("--total-time", type=float, default=None,
                        help="override simulator.total_time_s (quick smoke tests)")
    return parser


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    import torch

    torch.manual_seed(seed)


class _Tee:
    """Duplicate stdout/stderr into train.log."""

    def __init__(self, stream: Any, log_path: Path) -> None:
        self.stream = stream
        self.file = log_path.open("a", encoding="utf-8")

    def write(self, data: str) -> None:
        self.stream.write(data)
        self.file.write(data)

    def flush(self) -> None:
        self.stream.flush()
        self.file.flush()

    def close(self) -> None:
        self.file.close()


def append_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    new = not path.is_file()
    with path.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        if new:
            writer.writeheader()
        writer.writerows(rows)


def run_episode(env: MetroESSEnv, agent, deterministic: bool) -> tuple[dict[str, Any], list[Transition]]:
    obs, state = env.reset()
    total_reward = 0.0
    total_energy = 0.0
    total_soc = 0.0
    steps = 0
    transitions: list[Transition] = []
    v_min = np.inf
    v_max = -np.inf
    info: dict[str, Any] = {}
    while True:
        action, aux = agent.act(obs, state, deterministic=deterministic)
        next_obs, next_state, reward, done, info = env.step(action)
        total_reward += reward.scalar_reward
        total_energy += reward.energy_raw
        total_soc += reward.soc_raw
        steps += 1
        v_min = min(v_min, float(info.get("v_min", np.inf)))
        v_max = max(v_max, float(info.get("v_max", -np.inf)))
        if not deterministic:
            transitions.append(Transition(
                obs=obs, state=state, action=action,
                next_obs=next_obs, next_state=next_state,
                scalar_reward=reward.scalar_reward,
                objective_rewards=np.asarray([reward.energy_raw, reward.soc_raw], dtype=np.float32),
                done=done, aux=aux,
            ))
        obs, state = next_obs, next_state
        if done:
            break
    metrics = {
        "return": float(total_reward),
        "energy_raw": float(total_energy),
        "soc_raw": float(total_soc),
        "steps": int(steps),
        "mean_soc": float(info.get("soc_mean", 0.0)),
        "final_soc_gap": float(info.get("soc_gap", 0.0)),
        "min_voltage_v": float(v_min if np.isfinite(v_min) else 0.0),
        "max_voltage_v": float(v_max if np.isfinite(v_max) else 0.0),
    }
    return metrics, transitions


def _selection_payload(validation: dict[str, Any], reference: dict[str, Any],
                       selection: str) -> dict[str, Any]:
    ref_grid = float(reference.get("reference_grid_kwh", float("nan")))
    ref_brake = float(reference.get("reference_brake_kwh", float("nan")))
    grid = float(validation.get("grid_kwh", float("nan")))
    brake = float(validation.get("brake_kwh", float("nan")))
    return {
        "episode": validation.get("episode"),
        "validation_return": float(validation.get("return", float("nan"))),
        "limit_ok_percent": float(validation.get("limit_ok_percent", 0.0)),
        "reference_limit_ok_percent": float(reference.get("reference_limit_ok_percent", 100.0)),
        "min_voltage_v": float(validation.get("min_voltage_v", 0.0)),
        "max_voltage_v": float(validation.get("max_voltage_v", 0.0)),
        "final_soc_gap": float(validation.get("final_soc_gap", 0.0)),
        "brake_kwh": brake,
        "grid_kwh": grid,
        "reference_brake_kwh": ref_brake,
        "reference_grid_kwh": ref_grid,
        "brake_kwh_delta_vs_reference": brake - ref_brake,
        "grid_kwh_delta_vs_reference": grid - ref_grid,
        "avg_sub_stable_percent": float(validation.get("avg_sub_stable_percent", 0.0)),
        "worst_sub_stable_percent": float(validation.get("worst_sub_stable_percent", 0.0)),
        "pf_nonconverged_steps": int(round(float(validation.get("pf_nonconverged_steps", 0)))),
        "action_saturation_frac": (float(validation.get("action_sat_lo_frac", 0.0))
                                   + float(validation.get("action_sat_hi_frac", 0.0))),
        "selection": selection,
    }


def train_one(args: argparse.Namespace, env_cfg, seed: int, run_name: str) -> dict[str, Any]:
    set_seed(seed)
    env = MetroESSEnv(env_cfg)
    spec = EnvSpec(obs_dim=env.obs_dim, state_dim=env.state_dim,
                   n_agents=env.n_agents, action_dim=1,
                   objective_names=("energy", "soc"))
    agent = build_agent(args.algo, spec, args.algo_config, device=args.device)

    run_dir = Path(args.output_root) / run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    original_stdout, original_stderr = sys.stdout, sys.stderr
    tee = _Tee(sys.stdout, run_dir / "train.log")
    sys.stdout = tee
    sys.stderr = tee
    try:
        reference = dict(env.reference.metrics)
        (run_dir / "run_metadata.json").write_text(json.dumps({
            "algorithm": args.algo,
            "algo_config": args.algo_config,
            "env_config": args.env_config,
            "episodes": args.episodes,
            "seed": seed,
            "device": args.device,
            "env_spec": asdict(spec),
            "env": asdict(env_cfg.simulator),
            "objective_weights": getattr(agent.cfg, "objective_weights", None),
            "cf_gate_mode": getattr(agent.cfg, "cf_gate_mode", None),
            "adv_scaling": getattr(agent.cfg, "adv_scaling", None),
            "reference_metrics": reference,
        }, indent=2, default=str), encoding="utf-8")
        (run_dir / "algo_config.yaml").write_text(
            Path(args.algo_config).read_text(encoding="utf-8"), encoding="utf-8")
        (run_dir / "env_config.yaml").write_text(
            Path(args.env_config).read_text(encoding="utf-8"), encoding="utf-8")

        print(f"[train] algo={args.algo} obs={spec.obs_dim} state={spec.state_dim} "
              f"agents={spec.n_agents} episodes={args.episodes} seed={seed} "
              f"run_dir={run_dir}", flush=True)
        reference_limit_ok = float(reference.get("reference_limit_ok_percent", 100.0))
        best_return = float("-inf")
        best_balanced_return = float("-inf")
        best_validation: dict[str, Any] = {}
        best_balanced_validation: dict[str, Any] = {}
        validation_returns: list[float] = []

        for episode in range(1, int(args.episodes) + 1):
            env.training = True
            t0 = time.perf_counter()
            metrics, transitions = run_episode(env, agent, deterministic=False)
            rollout_s = time.perf_counter() - t0
            metrics.update(env.episode_summary())
            metrics["rollout_s"] = round(rollout_s, 3)

            t1 = time.perf_counter()
            for transition in transitions:
                agent.on_step(transition)
            agent.on_episode_end()
            update_stats = agent.update()
            update_stats["update_s"] = round(time.perf_counter() - t1, 3)

            history = {"episode": episode, **metrics, **update_stats}
            append_csv(run_dir / "training_history.csv", [history])
            print(f"[ep {episode:03d}] return={metrics['return']:+.2f} "
                  f"energy={metrics['energy_raw']:+.1f} soc={metrics['soc_raw']:+.2f} "
                  f"minV={metrics['min_voltage_v']:.1f} "
                  f"rollout={rollout_s:.1f}s update={update_stats['update_s']:.2f}s "
                  f"pf_bad={int(metrics['pf_nonconverged_steps'])} "
                  f"actor={update_stats.get('actor_loss', 0.0):+.4f} "
                  f"critic={update_stats.get('critic_loss', 0.0):.4f} "
                  f"kl={update_stats.get('kl', 0.0):.4f}", flush=True)

            if ((int(args.validate_every) > 0 and episode % int(args.validate_every) == 0)
                    or episode == args.episodes):
                env.training = False
                t_val = time.perf_counter()
                validation, _ = run_episode(env, agent, deterministic=True)
                validation.update(env.episode_summary())
                validation["rollout_s"] = round(time.perf_counter() - t_val, 3)
                validation["episode"] = episode
                append_csv(run_dir / "validation_history.csv",
                           [dict(validation, episode=episode)])
                validation_returns.append(float(validation["return"]))
                if episode % 20 == 0 or episode == args.episodes or int(args.validate_every) > 0:
                    append_csv(run_dir / "val_traces" / f"ep_{episode:04d}.csv",
                               env.step_trace())
                if episode % 20 == 0 or episode == args.episodes:
                    agent.save(run_dir / "val_checkpoints" / f"ep_{episode:04d}.pt",
                               extra={"episode": episode, "validation": validation})

                limit_ok = float(validation.get("limit_ok_percent", 0.0))
                if limit_ok >= reference_limit_ok - 1e-9 and float(validation["return"]) > best_return:
                    best_return = float(validation["return"])
                    best_validation = dict(validation)
                    agent.save(run_dir / "best.pt",
                               extra={"episode": episode, "validation": validation})
                    (run_dir / "best.json").write_text(json.dumps(
                        _selection_payload(validation, reference,
                                           "max validation return subject to limit_ok >= reference"),
                        indent=2, default=str), encoding="utf-8")
                    print(f"[best] ep {episode:03d} return={best_return:+.2f} limitOK={limit_ok:.1f}%",
                          flush=True)

                balanced_ok = (limit_ok >= 99.99
                               and int(round(float(validation.get("pf_nonconverged_steps", 1)))) == 0
                               and float(validation.get("final_soc_gap", 1.0)) <= 0.03)
                if balanced_ok and float(validation["return"]) > best_balanced_return:
                    best_balanced_return = float(validation["return"])
                    best_balanced_validation = dict(validation)
                    agent.save(run_dir / "best_balanced.pt",
                               extra={"episode": episode, "validation": validation})
                    (run_dir / "best_balanced.json").write_text(json.dumps(
                        _selection_payload(validation, reference,
                                           "limit_ok>=99.99 and pf_nonconverged==0 and "
                                           "final_soc_gap<=0.03; max return"),
                        indent=2, default=str), encoding="utf-8")
                    print(f"[best-balanced] ep {episode:03d} return={best_balanced_return:+.2f} "
                          f"gap={validation.get('final_soc_gap', 0.0):.3f} limitOK={limit_ok:.2f}%",
                          flush=True)
                print(f"[val {episode:03d}] return={validation['return']:+.2f} "
                      f"minV={validation['min_voltage_v']:.1f} "
                      f"gap={validation['final_soc_gap']:.3f} "
                      f"limitOK={validation['limit_ok_percent']:.1f}% "
                      f"grid={validation.get('grid_kwh', 0.0):.1f} "
                      f"brake={validation.get('brake_kwh', 0.0):.2f} "
                      f"pf_bad={int(validation['pf_nonconverged_steps'])}", flush=True)
                env.training = True

            if episode % max(1, int(args.save_every)) == 0 or episode == args.episodes:
                agent.save(run_dir / "checkpoint.pt", extra={"episode": episode})
                print(f"[save] {run_dir / 'checkpoint.pt'}", flush=True)

        last4 = validation_returns[-4:]
        summary = {
            "run_name": run_name,
            "seed": seed,
            "algorithm": args.algo,
            "algo_config": args.algo_config,
            "episodes": int(args.episodes),
            "n_validations": len(validation_returns),
            "best_return": best_return if np.isfinite(best_return) else None,
            "best_episode": best_validation.get("episode"),
            "best_final_soc_gap": best_validation.get("final_soc_gap"),
            "best_grid_kwh": best_validation.get("grid_kwh"),
            "best_brake_kwh": best_validation.get("brake_kwh"),
            "best_avg_sub_stable_percent": best_validation.get("avg_sub_stable_percent"),
            "last_return": validation_returns[-1] if validation_returns else None,
            "last4_mean_return": float(np.mean(last4)) if last4 else None,
            "best_balanced_return": (best_balanced_return
                                     if np.isfinite(best_balanced_return) else None),
            "best_balanced_episode": best_balanced_validation.get("episode"),
            "reference_grid_kwh": reference.get("reference_grid_kwh"),
            "reference_brake_kwh": reference.get("reference_brake_kwh"),
        }
        print(f"[summary] {run_name} best={summary['best_return']} "
              f"last4_mean={summary['last4_mean_return']} last={summary['last_return']}",
              flush=True)
        return summary
    finally:
        sys.stdout = original_stdout
        sys.stderr = original_stderr
        tee.close()


_AGGREGATE_KEYS = ("best_return", "last4_mean_return", "last_return",
                   "best_balanced_return", "best_final_soc_gap",
                   "best_grid_kwh", "best_brake_kwh", "best_avg_sub_stable_percent")


def aggregate(args: argparse.Namespace, summaries: list[dict[str, Any]]) -> None:
    out_dir = Path(args.output_root)
    out_dir.mkdir(parents=True, exist_ok=True)
    stats: dict[str, Any] = {}
    for key in _AGGREGATE_KEYS:
        values = [float(s[key]) for s in summaries if s.get(key) is not None]
        if not values:
            continue
        stats[key] = {
            "mean": float(np.mean(values)),
            "std": float(np.std(values, ddof=1)) if len(values) > 1 else 0.0,
            "min": float(np.min(values)),
            "max": float(np.max(values)),
            "n": len(values),
        }
    payload = {
        "algorithm": args.algo,
        "algo_config": args.algo_config,
        "episodes": int(args.episodes),
        "seeds": [s["seed"] for s in summaries],
        "runs": summaries,
        "aggregate": stats,
        "note": ("The environment is deterministic, so seed-to-seed spread is the only "
                 "variance estimate available. Compare algorithms on mean +/- std over "
                 "seeds, not on a single best-of-N validation return."),
    }
    path = out_dir / f"{args.run_name}_summary.json"
    path.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")

    append_csv(out_dir / f"{args.run_name}_summary.csv", [
        {"seed": s["seed"], **{k: s.get(k) for k in _AGGREGATE_KEYS}}
        for s in summaries
    ])

    print()
    print("=" * 78)
    print(f"aggregate over {len(summaries)} seed(s)  ->  {path}")
    print("=" * 78)
    for key, value in stats.items():
        print(f"{key:32s}: mean {value['mean']:+10.4f}  std {value['std']:9.4f}  "
              f"[{value['min']:+.4f}, {value['max']:+.4f}]  n={value['n']}")


def main() -> None:
    args = build_parser().parse_args()
    env_cfg = load_env_config(args.env_config)
    if args.total_time is not None:
        env_cfg = replace(env_cfg, simulator=replace(env_cfg.simulator,
                                                     total_time_s=float(args.total_time)))
    if args.seeds:
        seeds = [int(part.strip()) for part in str(args.seeds).split(",") if part.strip()]
    elif args.seed is not None:
        seeds = [int(args.seed)]
    else:
        seeds = [int(env_cfg.simulator.seed)]
    if not seeds:
        raise ValueError("no seeds given")

    summaries: list[dict[str, Any]] = []
    for seed in seeds:
        run_name = args.run_name if len(seeds) == 1 else f"{args.run_name}_seed{seed}"
        summaries.append(train_one(args, env_cfg, seed, run_name))
    if len(summaries) > 1:
        aggregate(args, summaries)


if __name__ == "__main__":
    main()
