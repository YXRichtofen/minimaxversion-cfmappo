# 版本说明

## minimax 版（相对 cf-mappo-metro-ess v3）

### 诊断结论

原仓库的对比结果**不支持**"CF-MAPPO 的反事实机制更好"。三条独立证据：

| 证据 | 数值（原仓库 `outputs/cf_mappo101`，200 集） |
|---|---|
| EV 门控 | `cf_gate_energy` 后 10 集均值 0.011，`cf_gate_soc` 0.009 |
| 优势头 EV | `critic_d_ev_after` 后 50 集均值 0.015 |
| 优势头损失 | `critic_d_loss` 从 ep10 的 0.008 涨到 ep140~200 的 0.65~1.0（目标已归一化到单位 RMS，等于预测均值） |

即反事实优势只占 actor 所用优势的约 1%，实际跑的是
"双目标 GAE-MAPPO + 权重 0.65/0.35 + 一套调过的超参"。

根因是优势头的零点锚定与回归目标冲突（见 README 第 1 节）。

### 改动清单

| 文件 | 改动 |
|---|---|
| `algorithms/cf_mappo/core.py` | 移除 `center_action` / `_center_like` / `advantage_centered*`；优势头直接回归绝对优势；新增 `value_parameters()` / `advantage_parameters()`；`normalize_and_combine_advantages` 新增 `scaling` 参数 |
| `algorithms/cf_mappo/agent.py` | 优势头损失去掉中心化与 `0.1 * d_center^2`；拆分为 `value_opt` / `adv_opt`；裁剪覆盖优势分支全部参数；新增 `cf_gate_mode` / `adv_scaling` 校验；统计项 `d_center_offset_abs` 换成 `adv_head_abs_mean` |
| `algorithms/cf_mappo/config.py` | 新增 `adv_gae_lambda`(默认 0.0) / `cf_gate_mode` / `adv_scaling`；删除从未使用的 `normalize_returns` / `return_std_floor` |
| `train.py` | 新增 `--seeds` 与聚合汇总；`best*.json` 增加物理指标与参考差值 |
| `tools/analyze_logs.py` | 诊断列名更新为 `adv_head_abs_mean` / `cf_gate_*` / `adv_gae_lambda` / `critic_*_loss` |
| `configs/algo/` | 新增 `cf_mappo_ablation_nocf.yaml`、`cf_mappo_ablation_rawsum.yaml`；`cf_mappo_legacy.yaml` 改为"旧超参 + 修好的优势头"并明确标注 |

`env/`、`metro_core/`、`scenarios/`、`configs/env/`、`algorithms/mappo/` 未改动。

### 验证状态

- 冒烟测试（8 集 / 120 s 短视界）：通过，无 NaN，`critic_d_loss` 从 1.27 降到 0.013，
  actor 在 warmup 后正常更新。
- **完整 200 集对照尚未运行。** 修复是否真的让反事实门控接管，需要看
  `critic_d_ev_after` 和 `cf_gate_*` 能否从 ~0.01 显著上升，以及消融矩阵里
  `ablation_nocf` 与 `cf_mappo` 的差距。
- 原仓库 `outputs/` 里不存在 VERSION.md 所述"短视界 D + 后期退火"那一版
  （最佳 90.47 / ep200 85.96）的运行产物：`cf_mappo101` 的 `algo_config.yaml`
  快照只到 `return_std_floor`，没有任何目录同时具备 `objective_weights: [0.65, 0.35]`
  和 `adv_gae_lambda` / `lr_decay_episodes` / `entropy_coef_end`。那组数字无法在本仓库复核。

### 已知问题：adv_scale 的慢 EMA 会让 normalised loss 失去可解释性

60 集验证里出现一个不一致：`critic_d_loss`（归一化坐标下的 MSE）只有 0.002，
但 `critic_d_ev_after` 只有 0.03~0.08。两者本应一致（`adv_scale` 只做缩放、不做平移，
EV 对缩放不变）。

原因是 `VectorAdvScale` 用 `decay = value_norm_decay = 0.95` 的慢 EMA，
每集只更新一次，半衰期约 14 集；而优势目标的量级在训练早期下降很快
（原仓库 `adv_std_energy` 从 ep20 的 41 降到 ep200 的 12）。
EMA 尺度滞后偏大时，`gae_norm` 的实际 RMS 远小于 1，归一化 MSE 被人为压小，
同时优势头的有效梯度也被 `1/scale^2` 缩小。

已补充 `adv_scale_energy` / `adv_scale_soc` 两个统计项把这件事量化。
**尚未修改行为**：`value_norm_decay` 同时控制 `value_norm` 和 `adv_scale`，
单独调快 `adv_scale` 需要再跑一次验证。下一步建议把 `VectorAdvScale` 的 decay
独立成配置项，并从 0.95 降到 0.8 或改用偏差修正 EMA。

### 修复：warmup 期污染 adv_scale（外部评审指出，已确认是真 bug）

原实现在 warmup 期（`critic_warmup_updates=5`）把 `gae_d` 设为 `gae_before`，
而 warmup 期 `gae_lambda` 被强制为 1.0，所以 `adv_scale.update()` 拿到的是
**蒙特卡洛优势**（1280 步、γ=0.99，累积约 100 步奖励），量级比 λ=0 的一步 TD 误差
大一个数量级。`decay=0.95` + 每集一次更新 → 半衰期约 14 集，从 10 倍衰减到 1.1 倍
要约 45 集。这期间 `gae_norm` 被压扁，优势头有效梯度被 `1/scale^2` 缩小。

这正是上一轮 60 集验证里 `critic_d_loss`=0.0017 而 `critic_d_ev_after`=0.09 的成因。

**修复**：warmup 期整个跳过 Phase 2（不训优势头、不更新 `adv_scale`）。
`adv_scale.count` 保持 0，第一次真实更新走 `count == 0` 分支直接拷贝当集 RMS，
尺度从第一个训练集就正确。

没有采用"warmup 期按 `adv_lambda` 计算 `gae_d`"的替代方案：那样尺度对了，
但未训练的 value head 会让一步 TD 目标被 V 的差分支配。

### 新增：动作敏感度指标（外部评审建议，已采纳）

`cf_action_frac_energy` / `cf_action_frac_soc`：

```
cf_adv_std_k = counterfactual_advantages(...)[..., k].std(dim=0).mean()   # gating 之前
cf_action_frac_k = cf_adv_std_k / (d_after[:, k].std() + 1e-8)
```

反事实差分 `D(s,a) - D(s,(a_{-i},base_i))` 两侧共享同一状态，状态相关部分抵消，
所以分子纯粹是 agent i 自己的动作引起的差异。

**判读**：比值接近 0 而 EV 很高 → 优势头在拟合状态而非动作；0.2~0.8 → 学到了
真实的边际效应。注意随机初始化时该比值本身就在 0.17~0.23（smoke 配置实测），
所以有意义的比较是「训练后 vs 随机初始化基线」，而不是「vs 0」。

### 未采纳：改用 values_after 计算 λ=0 的优势目标

外部评审建议 λ=0 时用 Phase 1 之后的 `values_after`。未采纳，理由：

1. V 的误差进入 δ 的形式是 `γ·err(s') - err(s)`，γ=0.99 时约等于 `Δerr`（误差在
   一步内的变化量），不是误差本身。同一集内 value head 不更新，误差在状态上平滑，
   `Δerr` 远小于误差幅值。评审把「误差 2%」直接当成「δ 偏差 2%」，量级夸大。
2. `values_after` 已对本集 `value_targets` 拟合过，用它算优势头目标会引入 in-sample 循环。
3. 评审真正担心的「EV 虚高但动作不敏感」是真实风险，但它源于状态/动作方差分解，
   换 V 的口径改变不了 —— 只能由上面的 `cf_action_frac_*` 测出来。

### 待办

1. 跑完整消融矩阵（4 组 × 3 种子 × 200 集）。
2. 确认 `cf_gate_*` 在修复后能显著大于 0；若仍然接近 0，说明优势头本身
   还需要更强的动作条件化（例如把目标改成 Q 形式并增大优势分支容量）。
3. 评测口径改为多种子均值 ± 标准差 + 末期均值，不使用单种子 best-of-N。
4. MAPPO 基线跑到收敛：原仓库 200 集时它的最优点仍在最后一集。
