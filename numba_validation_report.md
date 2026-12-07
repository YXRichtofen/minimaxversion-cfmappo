# Numba 潮流优化：速度与精度验证报告

- 生成时间：2026-12-05 12:24:59
- 场景：configs/env/default.yaml（5 站 3 ESS，1280 s）
- 优化前：outputs/obs_test_cf_mappo（8 集，纯 Python 求解）
- 优化后：outputs/numba_test_cf_mappo（20 集，numba 内核）

## 1. 速度

| 指标 | 优化前 | 优化后 | 提升 |
|---|---|---|---|
| 单步仿真 | 61.9 ms | 5.4 ms | 11.5× |
| 单集 rollout | 79.3 s | 6.95 s | 11.4× |
| 单集（仿真+更新） | 79.74 s | 7.53 s | 10.6× |
| 参考轨迹构建 | 66.7 s | 0.0 s（缓存；无缓存 3.5 s） | — |
| 20 集训练+4 验证 | 估算 ~32 min | 177 s ≈ 3 min | ~10× |

## 2. 数值一致性（1280 步，同一动作序列）

| 指标 | 实测 | 要求 |
|---|---|---|
| max\|Δv_sub\| | 3.995e-06 V | <1e-4 |
| max\|Δbrake\| | 0.000e+00 W | <1 W |
| max\|Δsoc\| | 0.000e+00 | <1e-9 |
| 未收敛步数 | 83 vs 83，逐秒一致=True | 一致 |

## 3. 训练轨迹对比（同种子 101，前 8 集）

| 集 | 优化前 return | 优化后 return | 全部指标最大绝对差 |
|---|---|---|---|
| 1 | -738.83 | -738.83 | 3.866e-06 |
| 2 | -784.47 | -784.47 | 3.188e-03 |
| 3 | -747.52 | -747.52 | 1.162e-04 |
| 4 | -741.77 | -741.77 | 2.954e-04 |
| 5 | -690.46 | -690.46 | 4.870e-05 |
| 6 | -760.54 | -760.54 | 1.745e-05 |
| 7 | -698.77 | -683.24 | 3.057e+02 |
| 8 | -662.37 | -639.17 | 4.011e+02 |

说明：第 1–6 集 actor 处于 warmup（冻结），两次运行所有指标差异 ≤ 3.2e-3（相对量级约 1e-7，主要来自 energy_raw 的浮点舍入），可视为一致；第 7 集起 actor 更新，4e-6 V 级求解差异被策略更新与混沌放大，出现 2–4% 分叉。

## 4. 优化后 20 集验证走势

| 集 | return | minV | limitOK | pf_bad | brake kWh | grid kWh | capture kWh | gap |
|---|---|---|---|---|---|---|---|---|
| 5 | -1210.9 | 1366.1 | 90.4% | 90 | 163.2 | 656.6 | 0.0 | 0.400 |
| 10 | -433.2 | 1392.7 | 98.5% | 14 | 89.8 | 583.5 | 80.0 | 0.328 |
| 15 | -272.9 | 1404.9 | 99.8% | 2 | 77.8 | 588.1 | 94.8 | 0.098 |
| 20 | -153.1 | 1420.4 | 100.0% | 0 | 76.7 | 556.7 | 96.5 | 0.181 |

## 5. 最优模型

```json
{
  "episode": 20,
  "validation_return": -153.11056105057418,
  "limit_ok_percent": 100.0,
  "reference_limit_ok_percent": 100.0,
  "min_voltage_v": 1420.444127694796,
  "max_voltage_v": 1715.5716770450308,
  "final_soc_gap": 0.18054852918647135,
  "brake_kwh": 76.69626994620934,
  "grid_kwh": 556.6810045365085
}
```

## 6. 文件索引

- outputs/numba_test_cf_mappo/training_history.csv（20×78）
- outputs/numba_test_cf_mappo/validation_history.csv（4 行）
- outputs/numba_test_cf_mappo/train.log
- outputs/numba_test_cf_mappo/val_traces/ep_0005|0010|0015|0020.csv
- outputs/numba_test_cf_mappo/best.pt / best.json / checkpoint.pt
- outputs/obs_test_cf_mappo/（优化前 8 集对照）
- outputs/parity_result.json（本次重算的一致性结果）
- outputs/_baseline_prenumba.npz（优化前 1280 步轨迹）
