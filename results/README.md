# results/ 工件索引（论文数字 → JSON → 脚本）

论文（main_DS_v7）中每个 reported number 的溯源表。除非特别说明，所有实验
ckpt=`checkpoints/opcep_full.pt`（30k steps，EMA 0.999），RTX 4060 Laptop，fp32。

## 主结果

| 论文位置 | 工件 | 生成脚本 |
|---|---|---|
| Table I 主表（LMMSE+AR / persistence / Kalman / nocorr / 1-NFE / 2-NFE，N=480） | `sweeps_main.json`（`main` 键） | `training/opcep_sweeps.py` |
| §6.1(iii)/§4.3 导频残差能量（−22.33 → −25.36 dB，N=960，校正 OFF/ON） | `correction_residual.json` | `training/opcep_eval_residual.py`（加载 `opcep_full.pt` 仅评测；2026-12-23 复测 −22.32 → −25.35，差 0.01 dB 为采样器状态抖动） |
| Table I 生成式基线行（AVF-CE / MF-CSI） | `avf_ce_main.json`、`mfcsi_main.json` | `training/avf_ce_main.py`、`training/mfcsi_main.py` |
| Table I 因果历史行（−20.89 …） | `causal_main.json` | `training/opcep_sweeps.py`（causal 模式） |
| Kalman 实测 ρ（0.914−0.074j，60 km/h） | `sweeps_main.json`（`rho` 键） | `training/opcep_sweeps.py` |
| Fig. SNR / 导频密度扫描（240 窗/点） | `sweeps_main.json`（`snr_sweep` / `density_sweep` 键），图 `sweeps_k0.png` | `training/opcep_sweeps.py` |
| Jakes 模拟器稳健性对照 | `jakes_robustness.json` | `training/opcep_sweeps.py`（Jakes 模式） |
| 三 seed 统计（seed std 0.09–0.28 dB 出处） | `seed1_main.json`、`seed2_main.json`（+ 主 run 即 `sweeps_main.json`） | `training/opcep_sweeps.py --seed {1,2}` |
| 校准主表（q̂、PICP、CRPS、宽度、496 窗 NMSE） | `calibration.json` | `training/opcep_calibrate.py` |
| 条件覆盖表（320 窗/bucket） | `robustness.json` | `training/opcep_robustness.py`（q̂ 加载自 `calibration.json`，全论文单一来源） |
| Energy score（M=8/16）与延迟表 | `energy_latency.json`（`energy_score` / `latency_ms` 键） | `training/opcep_energy_latency.py` |
| 物理先验消融（tab:physics，−11.38 vs −13.65 等） | **记录于 `training/README.md` W4 冒烟节**（artifact 制度建立前的实验，未落 JSON）；复现入口 `training/opcep_correct.py`（无注入 12k vs 物理注入 3k）与 `training/physics_prior_test.py`（μ_phy 门检） | 同上 |
| 主动导频（48 episodes，SNR 0/5/20） | `active_pilot_snr{0,5,20}.json` | `training/opcep_active_pilot.py` |
| 2-NFE 消融图 | `nfe_ablation.png`（数据在 `sweeps_main.json` 主表 2-NFE 行） | `training/opcep_sweeps.py` |

## 适配（§V label-free adaptation）

| 内容 | 工件 | 生成脚本 |
|---|---|---|
| **headline 数字**（−5.31 → −8.92，+3.61 dB，3.0 s，源遗忘 1.52 dB） | `adaptation.json` | `training/opcep_adapt.py --ckpt checkpoints/opcep_full.pt` |
| λ_anchor 扫描（λ∈{0,0.3,1,3}，含源场景保持性） | `adaptation_sweep.json`（汇总）、`adaptation_lam{0.0,0.3,1.0,3.0}.json`（单次 run） | `training/opcep_adapt.py --lam_anchor <λ> --tag lam<λ>` |
| 短预算 base（+0.94 dB） | `adaptation_smoke.json` | `training/opcep_adapt.py --ckpt checkpoints/opcep_corr_smoke.pt --tag smoke` |

## 复现性与抖动口径

- 同一配置重复运行存在 **±0.1 dB 量级**的抖动，来源有二：(1) CUDA/cuDNN
  非确定性（同 seed 同脚本两次 run 的 k=0 NMSE 可差 ≈0.07 dB，实测
  λ=1 两次分别为 −8.99 / −8.92）；(2) 跨 seed 统计波动，正文报告的
  seed std 为 0.09–0.28 dB。因此 `adaptation.json`（headline run）与
  `adaptation_sweep.json` 中 λ=1.0 行的 0.07 dB 差异属于正常抖动，
  **正文所有 λ=1 数字统一取自 headline run（`adaptation.json`）**。
- 数字差异超过 0.3 dB 时才需要怀疑代码或配置变更。
- 墙钟时间为单次测量，受机器负载影响（适配 200 步实测 2.6–5.1 s，
  正文取 headline run 的 3.0 s，预算附录按 5 s/场景保守估计）。
- 已知缺口：tab:physics 物理消融数字尚未落 JSON（见上表），如需补工件
  可用 `opcep_correct.py` 两个配置各重跑一次冒烟。
