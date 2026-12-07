# cf-mappo-minimax

CF-MAPPO 的修正版。修掉了让反事实信用分配完全失效的优势头缺陷，
并补上了原仓库缺失的消融开关与多种子评测。

## 与原仓库的关系

以下目录与原仓库**逐字节相同**，未做任何改动：

```
metro_core/          物理内核（列车 + DC 电网）
scenarios/           场景加载
env/                 环境层（观测/状态/奖励/潮流）
configs/env/         共享物理与奖励配置
configs/scenario_5station_3ess.yaml
algorithms/mappo/    标准 MAPPO 基线（保持可比，未改动）
tools/               仅 analyze_logs.py 的诊断列名有更新
```

改动只发生在：

```
algorithms/cf_mappo/{config.py,core.py,agent.py}
configs/algo/*.yaml
train.py
tools/analyze_logs.py
```

## 改了什么

### 1. 优势头改为回归绝对优势，去掉零点锚定（核心修复）

原实现用下面这个损失训练优势头：

```python
d_pred   = advantage_centered_normalized(s, a, center)   # D_raw(s,a) - D_raw(s,center)
d_center = advantage_raw_normalized(s, center_t)
loss = mse(d_pred, gae_norm) + 0.1 * d_center.pow(2).mean()
```

两条要求互相冲突：回归项要求 `D_raw(s,a) ≈ A(s,a)`，而 `A` 的方差几乎全部由状态决定
（value head 的 EV ≈ 0.99）；正则项又要求 `D_raw(s, center(s)) = 0`。
网络必须在策略均值动作处输出 0、在随机采样的动作处输出一个非零的状态相关值，
这不是平滑网络能表示的函数。实测结果是优势头整体塌缩到 0：

| 指标（原仓库 200 集） | 数值 |
|---|---|
| `critic_d_ev_after` 后 50 集均值 | 0.015 |
| `critic_d_loss`（目标已归一化到单位 RMS） | 0.65 ~ 1.0，等于预测均值 |
| `cf_gate_energy` / `cf_gate_soc` | 0.011 / 0.009 |

也就是说 actor 用的优势里**只有约 1% 来自反事实信用分配**，99% 是双目标 GAE 回退。

修复：优势头直接回归绝对优势 `A(s,a)`，同时删掉 `center` 中心化与零点正则。

```python
d_pred = advantage_raw_normalized(s, a)
loss   = mse(d_pred, gae_norm)
```

**零点锚定对正确性完全没有必要**：反事实优势是差分
`A(s,a) - A(s,(a_{-i}, base_i))`，任何状态相关的偏移都会在两侧抵消，
所以规范（gauge）是自由的，优势头可以直接拟合目标。

### 2. 优势头目标 λ 默认改为 0.0（一步 TD）

`adv_gae_lambda` 现在默认 0.0，即目标为 `r + gamma*V(s') - V(s)`。
value head 的 EV ≈ 0.99 且环境完全确定，此时
`Q^pi(s,a) - V^pi(s) = A^pi(s,a)` 精确成立，一步 TD 是方差最低的估计。
原配置用 0.2（有效视界约 1.25 步），方向接近但被零点锚定掩盖了。
`compute_vector_gae` 的 λ 语义保持不变：0.0 = 一步 TD，0.95 = GAE，1.0 = 蒙特卡洛。

### 3. 梯度裁剪覆盖优势分支的全部参数

原实现只裁剪 `adv_net`，但损失还会经过 `state_enc` 和 `action_enc`，
这两个模块的梯度没有被裁剪。现在用 `critic.advantage_parameters()` 统一裁剪。

### 4. critic 两个分支改用独立优化器

原实现用一个 Adam 同时管 `value_net` 和优势分支，两个分支回归的目标尺度差别很大。
现在拆成 `value_opt` 和 `adv_opt`。

### 5. 删掉从未被使用的配置项

`normalize_returns` 和 `return_std_floor` 在原 agent 里没有任何引用，已从
`CFMAPPOConfig` 移除（YAML 严格校验，未知键会被拒绝）。

### 6. 两个消融开关

- `cf_gate_mode`: `ev`（默认，按 EV 门控）/ `disabled`（gate 强制 0，退化为双目标 GAE-MAPPO）/ `forced`（gate 强制 1，纯反事实）
  注意不要写裸 `on` / `off`：PyYAML 会把它们解析成布尔值。
- `adv_scaling`: `per_objective`（默认，每目标独立 z-score 后加权）/ `raw_sum`（先求和再 z-score，**精确复现 MAPPO 的目标函数**）

第二个开关解决了一个方法论问题：环境给 MAPPO 的 scalar 是
`(energy_raw + soc_raw) / 20`，实测 `energy_raw ≈ 1500`、`soc_raw ≈ -50`，
所以 MAPPO 实际优化约 97% energy / 3% SOC。而 `per_objective` 会把每个目标
独立 z-score，实测两个通道的优势尺度相差约 47 倍，等于把 SOC 通道放大 47 倍，
有效权重变成 65:35。**两个算法原本在优化不同的目标函数，却用同一个 raw 求和
return 报告成绩。** `raw_sum` 是做公平算法对比时应该用的设置。

### 7. train.py：多种子 + 物理指标 + 参考基线对比

- `--seeds 101,202,303`：一次跑多个种子，输出 `outputs/<run>_seed<N>/` 和
  `outputs/<run>_summary.json` / `_summary.csv`（均值 ± 标准差）。
  环境完全确定性，种子是唯一的运行间方差来源，单种子对比无法给出任何方差信息。
- `best.json` / `best_balanced.json` 增加 `grid_kwh`、`brake_kwh`、
  `avg_sub_stable_percent`、`worst_sub_stable_percent` 以及相对固定阈值参考的差值。

## 运行

```bash
pip install -r requirements.txt

# 主配置
python train.py --env-config configs/env/default.yaml \
                --algo cf_mappo --algo-config configs/algo/cf_mappo.yaml \
                --episodes 200 --validate-every 20 --run-name cf_main

# 多种子
python train.py --env-config configs/env/default.yaml \
                --algo cf_mappo --algo-config configs/algo/cf_mappo.yaml \
                --episodes 200 --validate-every 20 --seeds 101,202,303 \
                --run-name cf_main

# 标准 MAPPO 基线
python train.py --env-config configs/env/default.yaml \
                --algo mappo --algo-config configs/algo/mappo.yaml \
                --episodes 200 --validate-every 20 --seeds 101,202,303 \
                --run-name mappo

python tools/analyze_logs.py outputs/cf_main_seed101
```

## 建议的消融矩阵

要回答"反事实信用分配到底有没有用"，至少需要下面 4 组，每组 3 个种子：

| 配置 | 作用 |
|---|---|
| `mappo.yaml` | 单目标基线 |
| `cf_mappo_ablation_nocf.yaml` | `cf_gate_mode: disabled`，纯双目标 GAE-MAPPO |
| `cf_mappo.yaml` | 完整 CF-MAPPO |
| `cf_mappo_ablation_rawsum.yaml` | 目标函数与 MAPPO 完全一致，只差信用分配 |

判读方式：

- 如果 `ablation_nocf` 已经接近 `cf_mappo`，说明反事实机制没有贡献，
  原仓库报告的增益来自多目标优势归一化 + 超参。
- 如果 `ablation_rawsum` 明显超过 `mappo`，在**同一目标函数**下才说明信用分配有效。
- `cf_mappo_legacy.yaml`（旧超参 + 修好的优势头）用来把"超参重调"和"优势头修复"分开：
  原仓库旧版用 `gamma = 0.999`，在 1280 步单集 rollout 上有效视界约 1000 步，
  这本身就可能是旧版弱于 MAPPO 的主因，而不是算法缺陷。

## 动作敏感度诊断

`cf_action_frac_energy` / `cf_action_frac_soc` 衡量优势头的输出方差里有多少来自
各 agent 自己的动作（反事实差分两侧共享状态，状态部分抵消）。

- 接近 0 且 `critic_d_ev_after` 很高 → 优势头在拟合状态，不是动作
- 0.2~0.8 → 学到了真实的单站边际效应
- 随机初始化时该比值本身约 0.17~0.23，所以基线不是 0

配套还有 `cf_adv_std_*`（分子绝对量）和 `adv_scale_*`（归一化尺度，用于解释
`critic_d_loss` 的数值）。

## 已知局限

1. **环境完全确定性。** `metro_core/` 和 `env/` 里没有任何随机源，时刻表和
   初始 SOC 都写死在 YAML。验证集就是训练场景本身，测的是 in-sample 拟合，
   不是泛化能力。
2. **两个算法的物理能耗都差于固定阈值参考。** 原仓库数据：
   grid_kwh 参考 344.66，MAPPO 377.0，CF-MAPPO 388.0；
   brake_kwh 参考 23.55，MAPPO 29.61，CF-MAPPO 28.45。
   RL 学到的是更平滑的电压和 SOC，代价是多取 9~12% 电网电量、
   多浪费 21~25% 再生制动能量。作为交换，SOC 一致性大幅改善
   （参考 final gap 0.371，MAPPO 0.012，CF 0.004~0.069）。
   `return` 是 shaped reward，与物理目标并不一致，所以评测必须并列物理量。
3. **`limit_ok_percent` 判据很弱。** 它只检查 1400/1800 V 物理极限，
   100% 很容易达到。真正有区分度的是 `avg_sub_stable_percent`（两个算法都只有 68~73%）。
4. **本仓库的修复效果尚未在完整 200 集上验证。** 见 VERSION.md。
