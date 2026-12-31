# AVF 基线复现 — 运行记录（W2–3 冒烟测试）

## 环境
- WSL2 Ubuntu 22.04，conda env `opcep`：Python 3.12.16，torch 2.14.1+cu126
- GPU：RTX 4060 Laptop 8 GB（训练峰值显存 < 2 GB）
- 运行：`cd /mnt/c/.../15-05-15-3999eedd && python training/avf_baseline.py [args]`

## 关键实现修正（相对朴素 MeanFlow）
1. **自适应损失加权** `w=1/(‖u_tgt‖²+c)`（Geng et al. 2025）——无此项损失尖峰至 690 且不收敛；
2. **x0 方差匹配**（÷√2，复数数据实/虚部各 1/2）；
3. **(t,r) 混合采样**：25% FM（t=r）+ 25% 端点对 (0,1) + 50% 均匀——直训 1-NFE 映射；
4. lr 3e-4 + warmup 500 + cosine；梯度裁剪 1.0。

## 结果（累计 10k 步，1.49M 参数，N_c=64，导频密度 1/4）

| SNR | 1-NFE | 2-NFE | 4-NFE | FM-20步(诊断) | LS | LMMSE |
|---|---|---|---|---|---|---|
| 0 dB | -2.7 | -6.0 | -6.1 | -7.0 | 0.1 | -9.9 |
| 10 dB | -6.0 | -11.8 | -12.9 | -14.7 | -9.1 | -17.4 |
| 20 dB | -6.8 | -14.4 | -17.5 | -18.8 | -14.6 | -25.9 |
| 30 dB | -7.1 | -14.9 | -18.2 | -18.8 | -16.5 | -34.9 |

- 延迟：1-NFE 单样本 4.2 ms（含 Python 开销，批处理远低于此）
- 纯 FM 诊断（fm_prob=1.0, 4000 步）：模型/数据/条件链路健康，20 步 Euler 达 -18.8 dB

## 结论与已知缺口
- **管线端到端验证通过**：数据→MeanFlow 训练（JVP）→1-NFE 评估→延迟测量。
- **4-NFE（-18.2 dB）已追平 FM 20 步（-18.8 dB）**——平均速度场多步使用质量高。
- **1-NFE（-7.1 dB）与多步差距明显**：端点平均速度场是最难学的映射。这正是论文消融④
  （1/2/4-NFE 偏差-方差权衡）要刻画的现象——骨架已复现该动机。
- 待办（工程项，非 blocker）：EMA 权重、更长训练（30k 步）、更大端点对比例、
  高 SNR 平台（-18.8 dB）随训练延长应继续下降。

## 复现命令
```bash
# 正式训练（可分段续训）
python training/avf_baseline.py --steps 6000 --ckpt checkpoints/avf_smoke.pt
python training/avf_baseline.py --steps 4000 --init_from checkpoints/avf_smoke.pt --ckpt checkpoints/avf_smoke.pt
# 长训练（EMA，~19 分钟）
python training/avf_baseline.py --steps 30000 --init_from checkpoints/avf_smoke.pt --ckpt checkpoints/avf_long.pt
# FM 诊断
python training/avf_baseline.py --steps 4000 --fm_prob 1.0 --ckpt checkpoints/fm_diag.pt
# 时序模块（W4）
python training/opcep_temporal.py --steps 4000 --ckpt checkpoints/opcep_temporal_smoke.pt
python training/opcep_temporal.py --steps 4000 --init_from checkpoints/opcep_temporal_smoke.pt
```

---

# OP-CEP 时序模块（W4）冒烟记录

- 结构：TemporalUNet 1.63M（联合向量 (K+1)×2×Nc + GRU 历史编码，W=4, K=3）
- 坑 1：cuDNN GRU 不支持 functorch JVP → 历史编码移到 JVP 外（`encode_hist`），梯度正常回传
- 坑 2：单样本 NMSE 对生成式后验不公平 → 改后验均值（M=8）评估，k=0 提升 4.5 dB
- 结果（12k 步，SNR=20，密度 1/4，后验均值 M=8）：

| horizon | 单样本 | 后验均值 M=8 | persistence 下界 |
|---|---|---|---|
| k=0 估计 | -6.93 | **-11.38** | — |
| k=1 预测 | -2.77 | -5.08 | -7.16 |
| k=2 预测 | 0.04 | -1.72 | -1.98 |
| k=3 预测 | 1.71 | 0.00 | 0.79 |

- 结论：估计-预测联合端到端可训练；k=2/3 已追平或超过老化下界；k=1 差 2 dB（工程预算问题）。
- 已知问题：加权损失随训练缓慢上升（0.4→1.8）但评估指标稳定——待查（候选：end_prob 下调、
  时序任务 lr 减半、加权归一化改 per-batch）；k=1 差距候选：历史条件从 GRU bottleneck
  换 cross-attention、加大 W、更长训练。

---

# 物理注入（W4 §3.2）冒烟记录

## 粗估计器三轮迭代（两轮失败各有病因，均已修复）
1. **逐槽 LS 增益投影** → 近共线延迟列产生巨型对消增益，相位外推时对消瓦解、
   功率爆炸（k≥1 NMSE +17 dB）；
2. **纯匹配滤波增益** → 幅度低估，拟合质量 q 中位 4.3 dB < 5 dB 门限 → 100% 触发能量门控；
3. **匹配追踪（CLEAN 式逐径减除）选 τ + 岭正则 LS（δ=5% 列能量）求 α + 总功率保险丝** →
   q 中位 ~19.5 dB，门控触发率 <2%，μ_phy 成为可用的经典参数预测器：
   60 km/h 时 k=0 -7.5 / k=1 -4.4 / k=2 -1.9 / k=3 -0.7 dB。

## 向量化与线程坑
- 逐槽 Python 循环 19 ms/窗 → 向量化后理论 0.35 ms/窗，但 OpenBLAS 多线程在小矩阵上
  同步开销达 24 ms/次；**数据生成必须 `OMP_NUM_THREADS=1`**（69 倍提速）。

## 物理注入 vs 无注入（同架构，后验均值 M=8，SNR=20，密度 1/4）

| horizon | 无注入 @12k 步 | **物理注入 @3k 步** | persistence 下界 |
|---|---|---|---|
| k=0 估计 | -11.38 | **-13.65** | — |
| k=1 预测 | -5.08 | **-8.37** | -7.35 |
| k=2 预测 | -1.72 | **-4.81** | -2.02 |
| k=3 预测 | 0.00 | **-2.49** | 0.86 |

- **1/4 训练量下全部 horizon 优 2.3–3.3 dB，且首次在所有 horizon 击穿老化下界**——
  物理注入的核心 claim 得到冒烟验证；k=1 这个无注入版始终过不去的坎也过了。
- 实现：x0 = μ_phy + σ_0·ε（σ_0=0.5）；历史窗 W_obs=8、固定导频图样假设；
  能量门控（q<5 dB 时 μ 收缩为 0，退回数据驱动先验）。

---

# 可学习测量一致校正模块（§3.3，🔴1）冒烟记录

- 结构：CorrNet 62K 参数（3×Conv1d + 零初始化输出头，起步无操作）；
  输入 r=(y−x̂)·mask（仅 k=0 时隙）+ x̂ + mask 通道；
- 联合训练：1-NFE 采样路径可微，L = L_MF + 1.0·||x̂+Δ−x1||²，梯度回传两网络；
- 硬性规则执行：所有评估在校正输出端进行（R3）。

## 结果（2500 步，物理注入 ON，后验均值 M=8，SNR=20）

| horizon | 校正 OFF | 校正 ON | persistence |
|---|---|---|---|
| k=0 估计 | -16.27 | **-18.15** | — |
| k=1 预测 | -10.97 | **-11.39** | -7.35 |
| k=2 预测 | -6.93 | **-7.36** | -2.02 |
| k=3 预测 | -4.22 | **-4.70** | 0.86 |

- 导频残差能量：-21.48 → **-23.99 dB**（测量一致性提升 2.5 dB）；
- **意外收获**：联合训练的校正损失经可微采样路径回传，本身成为生成器的额外监督——
  校正 OFF 时 k=0 已达 -16.27 dB，优于纯物理注入版同预算的 -13.65 dB（+2.6 dB）；
- 后续：低 SNR（0 dB）下校正增益应更显著（软加权抑制量测噪声的工况），补一组 SNR 扫描。

---

# 校准模块（§3.5 split conformal）冒烟记录

- 流程：加载 生成器+CorrNet checkpoint → 校准集 1000 样本拟合逐 horizon 分位数 q̂ →
  测试集 496 样本评估，全部在校正输出端（R3 硬性规则）。

## PICP@0.9 对照（money table，消融⑩）

| 方法 | PICP 总体 | k=0 | k=1 | k=2 | k=3 |
|---|---|---|---|---|---|
| Gaussian（未校准） | 0.448 | 0.758 | 0.442 | 0.334 | 0.259 |
| 温度缩放 | 0.901 | 0.995 | 0.950 | 0.871 | 0.788 |
| **split conformal（逐 horizon）** | **0.901** | **0.902** | **0.900** | **0.901** | **0.902** |

- 未校准后验欠覆盖严重（0.448@0.9，比文献 MeanFlow-CSI 的 0.72 更差）——校准组件是必需品；
- **温度缩放的致命伤被定量钉死**：单标量无法处理 horizon 维度失配（k=0 过覆盖 0.995、
  k=3 欠覆盖 0.788）；逐 horizon conformal 全位置精确达标——消融⑩的叙事直接成立；
- q̂ 逐 horizon 递增 [2.63, 5.18, 7.23, 9.19]：预测越远后验越宽且越欠校准，符合物理直觉；
- CRPS（校正输出端）：k=0 0.071 / k=1 0.188 / k=2 0.313 / k=3 0.441；
- 复核 NMSE 与训练评估一致（k=0 -18.5 dB）。

---

# 免真值跨场景适配（§3.4）冒烟记录

## 零样本扫描（后验均值 M=8，k=0 NMSE）
- 场景 B（HRF 510MHz/40kmh/10径/τ=1μs）：**-16.47 dB**——物理先验本身泛化极强，
  零样本已优于训练域表现（-13.65）；
- 场景 C（V2X 5.9GHz/120kmh/4径/τ=0.15μs）：**-6.39 dB**——快时变失配，退化明显，
  选为适配目标；k≥2 预测在该场景物理不可行（K 公式：T_c=0.65ms≈1 时隙，K_max≈1，
  与 v1.2.1 §1 预测一致）。

## 两轮失败与修正
1. **裸观测重构损失 → 灾难性崩溃**：导频点过拟合摧毁先验（-17→-3 dB），
   免真值适配必须配先验保持项；
2. **冻结模型自蒸馏锚定**（l_obs + λ||x̂−x̂_frozen||²）→ 稳定不崩溃；
3. λ_anchor 扫描：1.0 最优（0.3 反而 -0.35 dB，观测信号对全频带的信息量本就是瓶颈）。

## 最终结果（LoRA rank=8，60.9K 参数，主干冻结）
| horizon | 零样本 | 适配后（11.7s / 400 步，免真值） |
|---|---|---|
| k=0 估计 | -6.39 | **-7.54**（+1.15 dB） |
| k=1..3 | 2.6/5.8/2.5 | 2.2/5.3/2.7（物理上界，无法改善） |

- **结论**：免真值秒级适配可行、稳定；HRF 场景零样本强泛化是物理先验的功劳（论文卖点）；
- 论文口径：适配收益集中在估计步，预测步受相干时间物理上界约束——与 K 公式叙事闭环。




---

# 主动导频调度（§3.5 后验触发）实验记录

- 脚本 `training/opcep_active_pilot.py`；协议：16 段 × 48 时隙 @ 30 km/h（T_c≈4.4ms，K_max≈8），
  genie 历史窗（隔离触发质量，论文版再放松）；
- 三方对照：OP-CEP 后验不确定度触发 vs Kalman（AR(1)）+LMMSE 新息触发 vs 周期导频；
- KF 量测噪声用 `calib_r_meas` 在当前 SNR 实测标定（r_meas 随 SNR 自适应，非手调）；
- 运行：`AP_SNR=<20|5|0> python training/opcep_active_pilot.py`（每组约 60s）。

## 结果（平均 NMSE [dB] @ 导频率）

| SNR | 导频率 | OP-CEP 触发 | Kalman+LMMSE | 周期 |
|---|---|---|---|---|
| 20 dB | 1.00 | -17.98 | **-22.24** | -18.04 |
| | 0.50 | — | **-16.05** | -14.88 |
| | 0.25 | -10.98 | -10.18 | -10.90 |
| 5 dB | 1.00 | **-12.10** | -10.72 | -12.16 |
| | 0.50 | — | — | -10.39 |
| | 0.25 | **-7.48** | -5.15 | -7.33 |
| 0 dB | 1.00 | **-9.21** | -7.52 | -9.11 |
| | 0.50 | **-7.12** | — | -8.02 |
| | 0.25 | **-6.02** | -3.49 | -5.60 |

- **清晰交叉**：SNR=20 时 LMMSE 神谕统计强（Kalman 占优 4.3 dB）；
  SNR≤5 时 LMMSE 假定统计（指数 PDP）与真实稀疏多径失配主导，
  OP-CEP 学习后验全面反超（5 dB 时 +1.4~2.3 dB，0 dB 时 +1.7~2.5 dB）；
- **论文口径（R1#8 回应）**：主动导频收益是工况依赖的——高 SNR 经典统计足够，
  低 SNR / 统计失配工况下后验触发有真实增益；三张速率-NMSE 曲线图（SNR 扫描）
  即正文证据：`active_pilot_snr{20,5,0}.png`；
- 待试工况（附录）：更稀疏导频密度、PDP 统计失配（LMMSE 用错 τ_rms）。


---

# 全量训练（30k 步，EMA 0.999，checkpoints/opcep_full.pt）——正式结果

- 命令：`python training/opcep_correct.py --steps 30000 --ema_decay 0.999 --ckpt checkpoints/opcep_full.pt`
- 修复记录：torch≥2.x 中 `get_ema_multi_avg_fn` 须传 `multi_avg_fn=`（传 `avg_fn=` 会逐参数调用报错）；
  persistence 在 k=0 为自比较（无定义），已改为打印 "—"。

## 主表（SNR=20，密度 1/4，N=960，后验均值 M=8，校正输出端评估）

| horizon | 校正 OFF | 校正 ON | 冒烟版 ON（对照） |
|---|---|---|---|
| k=0 估计 | -17.53 | **-20.94** | -18.15 |
| k=1 预测 | -10.60 | **-11.54** | -11.39 |
| k=2 预测 | -6.70 | **-7.19** | -7.36 |
| k=3 预测 | -4.11 | **-4.52** | -4.70 |

- 校正增益从冒烟 1.9 dB 扩大到 **3.4 dB**（k=0）；导频残差 -22.33 → **-25.36 dB**（-3.0 dB）；
- 增益集中在估计步与近端 horizon，远端（k=2/3）与冒烟持平略退——训练后期联合损失权重
  向 k=0 倾斜的现象，论文分析点（可扫 lam_corr 或 horizon 加权）。

## 校准（全量模型，money table）

| 方法 | PICP 总体 | k=0 | k=1 | k=2 | k=3 |
|---|---|---|---|---|---|
| Gaussian（未校准） | 0.306 | 0.512 | 0.256 | 0.238 | 0.221 |
| 温度缩放 | 0.898 | 0.991 | 0.892 | 0.864 | 0.847 |
| **split conformal** | **0.901** | **0.904** | **0.893** | **0.900** | **0.908** |

- 模型变强后未校准欠覆盖更严重（0.448→**0.306**）——校准必要性随模型能力上升，
  叙事强化；温度缩放 horizon 失配依旧（k=3 仅 0.847）；
- q̂=[4.70, 9.48, 10.66, 11.41] 逐 horizon 单调增——**与 §3.6 命题 3 的切换边界叙事直接呼应**；
- CRPS：k=0 0.0576 / k=1 0.2084 / k=2 0.3532 / k=3 （同评估）；平均区间宽度 0.9316。

## 免真值适配（全量模型）

| 场景 | k=0 零样本 | LoRA 适配后 | 增益 |
|---|---|---|---|
| B: HRF 510MHz/40kmh | **-18.84** | —（无需适配） | 冒烟版 -16.47 → 全量更强 |
| C: V2X 5.9GHz/120kmh | -5.31 | **-8.97**（5.1s / 200 步） | **+3.66 dB**（冒烟版仅 +1.15） |

- 基座越强，免真值适配的估计步增益越大（+1.15→+3.66 dB）——适配叙事随主模型同步增强；
- k≥1 仍受相干时间物理上界约束（V2X K_max≈1），与 K 公式闭环不变。

## 主动导频（全量模型，30 km/h；图为 active_pilot_snr{20,5,0}.png 已覆盖为全量版）

| SNR | 导频率 | OP-CEP 触发 | Kalman+LMMSE | 周期 |
|---|---|---|---|---|
| 20 dB | ≈1.0 | -20.92 | **-22.21** | -21.11 |
| | 0.50 | -15.93 | -15.98 | **-16.47** |
| | 0.25 | **-11.36** | -10.18 | -11.37 |
| 5 dB | 1.00 | **-14.09** | -10.94 | -14.08 |
| | 0.50 | -11.51 | — | -11.51 |
| | 0.25 | **-8.46** | -5.30 | -7.98 |
| 0 dB | 1.00 | **-11.77** | -7.42 | -11.65 |
| | 0.50 | **-9.98** | — | -9.71 |
| | 0.25 | **-7.55** | -3.45 | -6.81 |

- **与冒烟版相比结论强化且更干净**：
  - SNR=20：Kalman 满导频仍最优但差距 4.3→**1.3 dB**；rate 0.5 三方基本打平；
    rate 0.25 OP-CEP 已反超 Kalman（-11.36 vs -10.18）；
  - SNR≤5：OP-CEP 触发**整条曲线占优**——满导频领先 Kalman 3.2–4.4 dB，
    rate 0.25 领先 2.7–4.1 dB，且首次全面优于周期导频（触发机制本身的净收益成立）；
- 论文口径最终版：**后验触发在低 SNR/统计失配工况全曲线占优；高 SNR 下与经典相当、
  稀疏导频端反超**——R1#8 因果性证据链完整（三方对照 + SNR 扫描 + 工况边界定量）。


---

# Energy score 与延迟实测（论文 §V-E 效率小节，`training/opcep_energy_latency.py`）

- **Energy score**（多元严格适当评分，校正输出端，仅评估不入训练）：
  M=8 逐 horizon [0.530, 1.747, 3.025, 4.213]（均值 2.379）；
  M=16 [0.518, 1.724, 2.990, 4.170]（均值 2.350）——M=8 已收敛（相对变化 <1.2%），
  O(M²) 成本不值得上 M=16，论文口径定为 M=8；
  ES 随 horizon 单调增，与校准宽度 q̂ 同步——远端 horizon 的难点在后验发散而非点精度。
- **延迟实测**（RTX 4060 Laptop，fp32，300 次平均）：
  单窗 1-NFE（生成器+校正）**4.2 ms**（batch=1）；batch=64 摊薄 **0.069 ms/窗**（远低 0.5 ms 时隙预算）；
  M=8 完整后验（均值+区间）33 ms/窗；GDM-HDCE 类 100-NFE 线性外推 ≈420 ms/窗 → **约 100× 推理成本差**。
- GPU·小时预算表已按实测单位成本推算（总计 ≈16.9 GPU·h），写入论文 §V-G。


---

# 评审 P0 实验（2026-11-20，`training/opcep_sweeps.py`，结果 results/sweeps_main.json）

- 协议：全量模型，后验均值 M=8，校正输出端；基线同批窗口（N=480 主点 / 240 扫描点）；
  LMMSE 用指数 PDP 神谕统计，Kalman 量测噪声 r_meas 逐工况实测标定；ρ=0.9174（实测时隙相关）。
- **基线 bug 记录（评审 #六.2.1 预言的那类错误，我们自己踩了）**：第一版 KF 把原始
  y（mask 外为零）当量测 → 全工况 ≈0 dB 假崩溃；修为逐时隙 LMMSE 估计作量测后正常。

## 主表（SNR=20，d=1/4，N=480，同窗口）

| 方法 | k=0 | k=1 | k=2 | k=3 |
|---|---|---|---|---|
| LMMSE+AR（神谕统计） | **-23.19** | -8.21 | -2.93 | -0.15 |
| Kalman（R 实测标定） | -23.00 | -7.94 | -2.81 | -0.10 |
| OP-CEP 校正 OFF | -17.73 | -10.80 | -6.80 | -3.99 |
| OP-CEP 1-NFE | -21.29 | **-11.97** | **-7.33** | **-4.51** |
| OP-CEP 2-NFE | -21.47 | -11.61 | -6.98 | -4.23 |
| persistence | — | -8.04 | -2.18 | +0.94 |

- 口径：**预测是 OP-CEP 的主场**（k≥1 全胜 +3.8~4.4 dB）；高 SNR+神谕统计下 LMMSE 仍是
  估计天花板（-23.2 vs -21.3），但需协方差+SNR 知识，OP-CEP 全免；
- **SNR 扫描交叉点 ≈15 dB**：0 dB 时 OP-CEP +3.5 dB；>20 dB LMMSE 拉开，OP-CEP 估计
  饱和 ≈-22 dB（归因物理先验前端提取噪声，已如实写入论文）；预测所有 SNR 全胜；
- **密度扫描交叉点 ≈1/8**：1/16 时 +1.8 dB；1/2 时 LMMSE 占优（近满秩观测）；
- **2-NFE 消融（消融④）**：k=0 +0.2 dB、k≥1 略负——Prop 3 的朴素预期未出现；
  解释与坍缩 Remark 闭环：学习映射已近似坍缩到条件均值，中点法只付离散化代价，
  无可恢复的模态结构；部署选择 1-NFE，Prop 3 的实用内容反转为"何时 2-NFE 才值得"
  （真正多模态/保多样性的后验，当前配置不在该区）；
- 图表同源：results/sweeps_k0.png、results/nfe_ablation.png 由同一 json 出图；
  已同步进 paper/latex（表 1 全表、§V-B 扫描小节、§V-C 2-NFE 小节）。


---

# 第二轮复审修复（2026-11-20，复审文档 review/复审意见_2026-11-20_v2.md）

## 🔴1 因果历史敏感性（`training/opcep_robustness.py`，SNR=20，d=1/4，N=480）

- genie 历史 [-21.17, -11.91, -7.33, -4.51] vs 因果 LMMSE 历史 [-20.73, -11.75, -7.13, -4.32]，
  落差 **0.44 / 0.16 / 0.20 / 0.19 dB**（还是 train/test 失配下的下界）——"预测大胜"非历史质量假象；
- 论文 §V-A 已加 "History disclosure" 段；因果重训（35 min）列入 revision 计划。

## 🔴2 persistence 逐序列统计（240 序列）

- k=1 **-7.26±2.27**、k=2 -1.94±2.43、k=3 0.93±2.42 dB（跨序列 std ≈2.3 dB，SEM≈0.15 dB）；
- 全模型 k=1 余量 3.9 dB 安全；短预算物理先验余量 1.0 dB = 对均值显著、非逐序列保证——
  论文 persistence 一律改称 reference，附弥散度。

## 条件覆盖（P1#6）

- q̂（SNR=20 校准点）=[4.66, 9.71, 10.94, 11.72]；分 SNR 桶 PICP：
  0dB [0.667, 0.837, 0.845, 0.847]，10dB [0.753, 0.874, 0.884, 0.889]，
  20dB ≈0.90 精确，30dB [0.927, 0.904, 0.910, 0.916]；
- 口径：边际精确、SNR 条件覆盖偏离校准点退化——已写进 §V-C 小表 tab:condcov +
  Discussion；补救 = local conformal（预案，不重训）。

## 主动导频 48 episodes 重跑（`AP_NEP=48` 默认；实测 ρ=0.9709+0.0488j，|ρ|=0.9721）

> 复现坑：`AP_CKPT` 默认 smoke 检查点，**必须显式 `AP_CKPT=checkpoints/opcep_full.pt`**！

| SNR | rate | OP-CEP | Kalman | periodic |
|---|---|---|---|---|
| 20 dB | ≈1.0 | -21.22 | **-22.68** | -21.45 |
| | 0.25 | **-11.54** | -10.58 | -11.52 |
| 5 dB | 1.0 | **-14.03** | -11.49 | -14.13 |
| | 0.25 | **-8.18** | -5.78 | -8.09 |
| 0 dB | 1.0 | **-11.92** | -8.00 | -11.96 |
| | 0.25 | -6.91 | -3.90 | **-7.01** |

- 结论不变：SNR≤5 全曲线占优（满速率 +2.5/+3.9 dB，rate 0.25 +2.4/+3.0 dB）；
  **vs periodic 在 0.25 打平（≤0.1 dB）**——论文措辞从 "strictly ahead" 改为 "on par"（诚实化）；
  高 SNR 满速率 Kalman 领先 1.5 dB，rate 0.25 OP-CEP 反超 +1.0 dB。
- 图 active_pilot_snr{20,5,0}.png 已重生成并同步 paper/latex/figs/。

## jakes_tdl 稳健性（B 方案承诺项，`SWEEP_JAKES=1`，主工况 N=480，基线同模式实测 ρ=0.9076）

| 方法 | k=0 | k=1 | k=2 | k=3 |
|---|---|---|---|---|
| LMMSE+AR | **-16.38** | -6.47 | -1.41 | +1.16 |
| Kalman | -14.40 | -5.25 | -0.91 | +1.38 |
| OP-CEP 1-NFE（零样本） | -12.29 | **-6.49** | **-2.42** | **-0.22** |

- 结论（已写 §V-F "Channel-family robustness"）：估计端退化（-21.3→-12.3，输给 oracle
  LMMSE，其指数 PDP 恰更匹配 TDL 协方差），**预测 k≥2 仍胜**；估计损失是学习先验的代价，
  由秒级适配兜底——如实报告，不为测试族调训练混合。

## 其他

- 20-NFE 延迟实测 **80.5 ms/窗**（校准 100-NFE≈420 ms 外推）；lr 实为 3e-4（全文统一）；
- main.tex → v0.3：贡献 4/摘要/结论的 ground-truth-free 加损失端限定；理论四条遗留
  （A1 理想化声明、Step 2 锚点措辞、Step 5 恒等式优先、Δ_disc 平方范数注）全部落入；
  `_check.py` 静态自检通过（env 配对 / $ / 花括号 / ref-label / cite-bib / 图文件）。


---

# 因果历史匹配重训（2026-11-20，复审 🔴1 彻底闭环）

- 改动：`opcep_temporal.gen_temporal_dataset` 加 `causal_hist=True`（GRU 历史=过去 4 槽的
  指数-PDP LMMSE 估计，与物理先验共享同一组历史观测）；`opcep_correct.py` 加
  `--causal_hist`；`opcep_sweeps.py` 加 `SWEEP_CAUSAL`/`SWEEP_CKPT` 环境变量。
- 训练：30k 步 EMA 0.999，约 35 min（后台 nohup；注意 WSL 启动后台任务必须给父 shell
  留存活窗口，否则 SIGHUP 竞态杀链）。检查点 `checkpoints/opcep_causal.pt`。
- **匹配主表**（SNR=20，d=1/4，N=480，同窗口，results/causal_main.json）：

| 方法 | k=0 | k=1 | k=2 | k=3 |
|---|---|---|---|---|
| OP-CEP 因果重训 1-NFE | -20.89 | **-11.85** | **-7.14** | **-4.10** |
| OP-CEP genie 1-NFE（对照） | -21.29 | -11.97 | -7.33 | -4.51 |
| LMMSE+AR | **-23.19** | -8.21 | -2.93 | -0.15 |

- 结论：因果重训仅损 0.1–0.4 dB/horizon，对 LMMSE+AR 的预测余量保持 +3.6~4.2 dB——
  🔴1 闭环。已写进论文：Table 1 新增末行、§V-A History disclosure 改写（两条控制：
  零样本失配 0.44/0.16/0.20/0.19 dB + 匹配重训）、Discussion 同步。


---

# AVF-CE 生成式基线复现（2026-11-20，`training/avf_ce_main.py`，results/avf_ce_main.json）

- 口径：与 OP-CEP **完全同协议**——同一 temporal sparse_paths 模拟器（60 km/h）、密度
  1/16–1/2 与 SNR 0–30 训练随机化、batch 256、lr 3e-4、EMA 0.999；模型为 AVF 原式
  UNet1D（1.49M，匹配规模；估计专用，无历史/预测/先验/校正）；MeanFlow 目标
  （fm=end=0.25）；评估为主表同一批 480 窗（rng=7 消耗对齐，LMMSE 核对 -23.19 ✓）。
- **训练轨迹（k=0 NMSE dB，主表工况）**：

| 预算 | 1-NFE | 4-NFE | 20-NFE |
|---|---|---|---|
| 400 步（冒烟） | -4.08 | -7.63 | -8.56 |
| 6k 步 | **-7.62** | -14.66 | -16.09 |
| 12k 步 | -6.88 | -16.67 | -18.76 |
| 30k 步 | -1.11（坍缩） | -16.78 | **-20.03** |

- **发现：1-NFE 端点映射在 6k 步见顶后随训练坍缩（-7.62→-1.11），而多步积分持续改善**——
  一步映射是 MeanFlow 的脆弱部件；OP-CEP 同目标同预算 1-NFE = -21.29 dB，
  物理中心源 + 联合校正消除了该脆弱性（直接支撑贡献 1/2/3 的"必要性"叙事）。
- 论文已更新：Table 1 加两行 AVF-CE（1-NFE best-checkpoint -7.62；20-NFE -20.03，
  est. only）；§III-A 训练稳定性句与 §V-B "Generative baseline" 段改为同协议数字；
  协议节标注 AVF-CE 复现完成、MeanFlow-CSI/Transformer 待跑。
- 运行坑：前台 Bash 上限 300s，≥6k 步的训练一律走 nohup 后台模板。


---

# MeanFlow-CSI 生成式基线复现（2026-11-20，`training/mfcsi_main.py`，results/mfcsi_main.json）

- 口径：预测向生成式基线，TemporalUNet(k_pred=2) 1.63M 同族骨干；genie 历史 + 无导频观测
  + 纯高斯源（对基线慷慨，如原论文设定）；MeanFlow 目标 30k 步同预算；主表同窗 N=480，
  后验均值 M=8。
- **结果（k=1..3 NMSE dB）**：

| 变体 | k=1 | k=2 | k=3 |
|---|---|---|---|
| MFCSI genie 历史 1-NFE | -2.99 | -0.25 | +0.95 |
| MFCSI genie 历史 4-NFE | -6.98 | -3.65 | -1.65 |
| MFCSI 因果 LMMSE 历史 4-NFE | -6.25 | -3.17 | -1.35 |
| OP-CEP 1-NFE（对照） | **-11.97** | **-7.33** | **-4.51** |

- 结论：OP-CEP 1-NFE 对 MFCSI 4-NFE 的预测余量 +5.0/+3.7/+2.9 dB；genie→因果历史只损
  0.5–0.7 dB（与 §V-A 历史披露分析互证）。
- 论文：Table 1 加两行 MFCSI；§V-B 生成式基线段补 MFCSI 句；协议节标注两个生成式
  复现均完成，剩 Transformer。
- **同步事故记录**：AVF 轮的三处文本改动（§III-A 稳定性句、§V-B 段、协议节）曾被
  评审方旧版回流覆盖（表格行/标题未受影响），本轮已全部重新落入；评审方在 Prop 2 公式
  （原 488 行）加了一处 `+\` 换行，已保留合入——若编译报 "no line to end"，改 multline。


---

# 3-seed 方差（2026-11-20，`opcep_correct.py --seed {1,2}`，结果 results/seed{1,2}_main.json）

- 主表口径（N=480 同窗）OP-CEP 1-NFE：

| seed | k=0 | k=1 | k=2 | k=3 |
|---|---|---|---|---|
| 7（原主表） | -21.29 | -11.97 | -7.33 | -4.51 |
| 1 | -21.16 | -11.64 | -6.84 | -4.04 |
| 2 | -21.11 | -11.69 | -6.98 | -4.00 |
| **mean±std** | **-21.19±0.09** | **-11.77±0.18** | **-7.05±0.25** | **-4.18±0.28** |

- 校正模块增益 k=0：3.56 / 2.80 / 3.39 → **3.3±0.4 dB**；
- 所有余量 >10× 种子 std。已写入 §V-B "Seed variance" 段。
- 检查点：checkpoints/opcep_full_s{1,2}.pt。

---

# 第三轮评审修复（2026-11-23，P1×2 + P2×3）

- **P1-1 ρ 披露**：§V-B 基线段已写明主表/扫描用 60 km/h 实测 ρ=0.914−0.074j（|ρ|≈0.917），
  与主动导频节 30 km/h 实测 ρ=0.971 口径区分。
- **P1-2 工件落盘**：
  - `opcep_robustness.py` 重跑 → `results/robustness.json`（因果历史敏感性、persistence
    逐序列散布 std≈2.3 dB/240 序列、conditional coverage q̂+分桶 PICP）。
  - `opcep_energy_latency.py` 重跑 → `results/energy_latency.json`（energy score M=8/16 +
    延迟四项实测）。**延迟表改用新实测**：4.9 / 0.086 / 39.1 / 79.1 / ≈490 ms（旧值
    4.2/0.069/33/80.5/420 无工件，已全文替换）。
  - `opcep_active_pilot.py` 加 json.dump，48-episode × 3 SNR 连跑（AP_CKPT 必须显式指
    全量检查点！）→ `results/active_pilot_snr{20,5,0}.json`。**tab:active 全表改用新工
    件值**；SNR20/rate0.25 处 periodic（-11.47）以 0.08 dB 反超 OP-CEP（-11.39），加粗
    与正文（"+0.8 dB，与 periodic 持平"）已如实改；SNR≤5 结论不变（+2.6~3.9 /
    +2.3~3.1 dB）。三张 figs/active_pilot_snr*.png 已同步更新。
- **P2-3**：Prop 2 公式 `+\` 已回单行（现 489 行）。
- **P2-4**：校正增益统一 3.6 dB（摘要、§V-B (iii)）。
- **P2-5**：MF-CSI 1-NFE 打不过 persistence（k=1,2）已点破为 AVF 坍缩第二实例；
  历史成本改 0.3–0.7 dB。
- **P2-6**：invdiff/dmce/caps/bbdjced/ccpg 五条参考文献补真实作者（pypdf 从 papers/
  目录 PDF 首页提取）。
- **顺带修正**：历史披露段 (i) 数字改与 robustness.json 一致（0.45/0.16/0.18/0.16）；
  (ii) 余量改 +3.6~+4.3 dB（原 4.2 低估了 k=3 的 4.26）。主表因果行 [-20.89,...] 核实
  有工件 `results/causal_main.json`，未动。
- 静态自检（_check.py）通过。

---

# 投稿前排版与内容清理（2026-11-23 上午，用户亲自点单）

- **草稿痕迹清零**：`\thanks{draft v0.3...will populate}` 删除、`\markboth` 改
  "Manuscript for Submission"、`% <- fill in` 与文件头 draft 注释清理、协议节
  "will populate result rows" 改为 "for the extended journal version"。
- **去 SISO/MIMO**：标题/摘要/系统模型/结论的 SISO-OFDM 一律改 OFDM；引言和结论的
  "MIMO extension future work" 删除；老化段的 SISO-vs-massive-MIMO 对比改
  "sidelink/IoT vs large-array"。
- **删 HRF/HPLC**：协议节两段（GW/HRF 验证、HPLC 脉冲噪声附录）整段删除；场景 B 的
  "HRF 510 MHz" 改 "sub-GHz dedicated band, 510 MHz"；预算表数据集行只留 DeepMIMO；
  改为正面强调跨频段适用性（470–510 MHz / 5.9 GHz，引言+协议节+结论各一处）。
- **公式 9 超宽**：equation → multline，第三项断开；附录 Step 6 收集式（超宽 40pt）
  同样改 multline。
- **Table 1 超宽**：method 列改 `p{3.4cm}` 自动换行 + `\tabcolsep=4pt` + `@{}` 去边距；
  tab:physics 表头同步压缩（@12k steps → (12k steps)，tabcolsep 3.5pt）。
- **表注符号冲突**：tab:main 表注 "N = 480" 改 "480 held-out windows"。
- 本机 MiKTeX pdflatex 两遍编译：0 错误、0 Overfull、12 页。新 PDF 已同步评审方。

---

# 结构调整轮（2026-11-23 下午，用户点单，已备份 main_v1_presubmit_backup.tex）

- **章节 II 重排**：原 II-A 测量模型移至 II-D；新顺序 = A 信道模型 → B 老化比值 →
  C 预测预算 K → D 测量模型 → **E Problem formulation（新增）**。
- **II-E 新增**：联合后验目标式 + 五个难点 D1 欠定 / D2 有噪且噪声未知 / D3 无观测预测 /
  D4 跨部署非平稳 / D5 决策级不确定度，每条一段加粗标题展开；末句预告"五组件一一对应"。
- **III-A 承上启下段**：开头新增一段，把 D1–D5 逐条映射到 OP-CEP 五个组件（一步生成器 /
  物理先验 / 校正 / SNR 随机化 / 校准→适配+主动导频）。
- **Table I 表注精简**：长表注改为三句（主工况见 §V-A、同窗对比加粗、生成式基线与因果行
  细节见正文）。
- **III–IV 关系明确**：§IV 开头新增"理论的角色"段——方法节三个可分析的 claim（1-NFE 是
  否原则性 / 校正为何有效 / 何时该花第二次 NFE）逐条对应 Prop 1/2/3，并点明"§III 讲做
  什么，§IV 讲为什么这三个选择是对的"；2-NFE 消融小节补 \label{sec:2nfe}。
- **顺带**：修掉 II-C 遗留的 "The feasible prediction budget" 缺词；Paper organization
  句同步更新。
- 两遍编译：0 错误、0 Overfull、12 页。

---

# 连贯性打磨轮（2026-11-24，用户点单 5 项）

1. **章节 II 顺序调整**：测量模型调回 II-A，最终顺序 = A 测量模型 → B 信道模型 →
   C 老化比值 → D 预测预算 K → E Problem formulation；D3 内交叉引用同步改 II-C。
2. **D1–D5 映射段移位**：从 III-A 开头移到 \section{Method} 章首（属于 III 不属于
   III-A），"of this subsection" 改显式 \ref。
3. **孤句消除**："K is set per scenario..." 融入网络结构句（"operating on windows of
   K+1 slots—the window length K is set per scenario by (3), never globally—conditioned on:"）。
4. **III-B 引导段**：新增 "Why inject physics, and where?" 段——D3 要演化先验而
   N(0,I) 没有（且正是坍缩配置）；II-B 的解析演化允许从观测闭式外推全窗口均值；注入
   位置在源分布，生成变为围绕物理骨架的残差建模。
5. **V-I 开头句精简**：删 "extended journal version" 前半句，只留 "All validation
   tracks below reuse the trained model above without architectural change."
- 两遍编译：0 错误、0 Overfull、12 页；p3/p4 目视检查通过。

---

# main_DS_v2 修订（2026-12-07，基于评审方 main_DS_modf）

- 评审方 DS 版（modf）已完成 11-26 评审的重组（Related Work 独立+定位表、IV 章 Overview+
  映射表+pipeline 图、Prop 3 改 diagnostic、Setup/Results 分章、Discussion 扩写、60km/h
  K_max、参考文献补全），数字抽核全部与工件一致。
- 本版修复 5 处：①摘要 8 个残留 diff 加号（PDF 已印出，P0 笔误）；②q̂ 两处
  [4.70,9.48,10.66,11.41]→工件值 [4.66,9.71,10.94,11.72]；③Discussion ≤0.44→≤0.45；
  ④删除 ccpg 下 % TODO 注释；⑤摘要 313→255 词。顺手：关键词 CSI prediction 拼全称。
- SISO/MIMO 两处（Discussion Scope + Conclusion future work）按保留处理（用户未反对）。
- 两遍编译：0 错误、0 Overfull、15 页；摘要 PDF 提取验证无加号。
- 文件：review_ds/main_DS_v2.{tex,pdf}，已同步评审方目录（modf 原件未动）。

---

# main_DS_v3 修订（2026-12-08，评审第四轮 P0/P1）

- **P0 工件补齐**：`opcep_calibrate.py` + `opcep_adapt.py` 加 json.dump 重跑 →
  `results/calibration.json`（q̂、三种 PICP、宽度、CRPS、NMSE 复核）、
  `results/adaptation.json`（零样本扫描、目标场景适配前后、5.1s/60.9K/200步/lr/λ_anchor）。
  重跑值与论文数字逐位一致（0.306/0.898/0.901、CRPS 0.058/0.208/0.353/0.483、
  -5.31→-8.97、5.1s、60.9K）。
- **重要纠错**：昨日把 q̂ 改成 [4.66,9.71,10.94,11.72] 是错的归因——那是 robustness.json
  条件覆盖抽查的口径；正文理论节与校准结果节引用的是主校准 `opcep_calibrate.py` 的
  [4.70,9.48,10.66,11.41]（calibration.json 已证实）。v3 两处已回退。
- **P0-1c 不成立**：主表 nocorr/2-NFE 行工件早已存在于 sweeps_main.json 的 main 键
  （-17.73/-21.47 等逐位一致），已在 VI-C 加工件溯源句说明。
- **P0-2**：扫描小节加句"每点 240 窗子集，k=0 与主表差 ≤0.5 dB 属采样效应"。
- **P1-1**：Δ_disc 补诚实句"本文未实测，仅作部署时诊断判据，JVP 探测留扩展验证"。
- **P2**：Discussion 的 2-NFE 段镜像 MF-CSI 坍缩句（两类任务、同一失效模式、独立复现）。
- **P1-2（摘要小数）未改**：摘要一位小数是 IEEE 惯例，且 11-27 评审已认可该口径。
- 两遍编译：0 错误、0 Overfull、15 页。v3 与两个新工件已同步评审方。

---

# main_DS_v3 第二轮修订（2026-12-08 上午，评审 09:13 意见）

- **① q̂ 两套工件统一**：`opcep_robustness.py` 的 condcov 抽查改为直接加载
  calibration.json 的 qhat_per_horizon（不再自行拟合），重跑后 condcov 更新为
  SNR0 [0.674,0.835,0.849,0.862] / SNR10 [0.754,0.862,0.880,0.883] /
  SNR20 [0.906,0.905,0.906,0.905] / SNR30 [0.922,0.900,0.894,0.889]。
- **② condcov 表理想值改实测**：20 dB (calib. point) 行 0.900×4 → 实测 0.906/0.905/
  0.906/0.905；正文 "over-covers 0.93 at 30 dB" 同步改 0.92。
- **③ 两套 NMSE 说明**：校准小节补句"496 窗不相交子集复算 NMSE=[-21.17,-11.52,-7.27,
  -4.51]，与主表差 ≤0.5 dB 属窗口采样效应"。
- **④ 可复现性句收窄**："Every reported number" → "Unless noted otherwise, reported
  numbers"。注：评审称主表 nocorr/2-NFE 无工件系误判（在 sweeps_main.json main 键）。
- **⑤ 摘要小数统一**：-21.3→-21.29、-20.9→-20.89、+3.7→+3.66（与表一致精度）。
- **⑥ 窗口预算总表**：VI-C 新增 tab:windows（480/1000+496/240 per bucket/240 per point）。
- 两遍编译：0 错误、0 Overfull、15 页。v3、robustness.json、opcep_robustness.py 已同步。

## 2026-12-08 λ_anchor 扫描 + 短预算 base 适配（评审 09:23 意见 a/b/c）

- `opcep_adapt.py` 补丁：新增源场景 A 保持性评估（`source_nmse_before/after`）与 `--tag` 工件后缀；适配数据生成前先测源场景零样本。
- λ 扫描（full 模型，目标场景 C，工件 `results/adaptation_lam{0.0,0.3,1.0,3.0}.json`，汇总 `adaptation_sweep.json`）：
  - λ=0：目标 k=0 −12.70（拟合最好）但先验崩塌——目标 k=1..3 = +3.61/+9.28/+11.43，源场景 k=0/k=1 从 −21.18/−11.31 退化到 −14.82/+0.20（灾难性遗忘）；
  - λ=0.3：目标 +5.68 dB，源遗忘 2.17 dB；λ=1：+3.61 dB（−5.31→−8.92），源遗忘 1.33 dB，k≥1 ≤0.1 dB；λ=3：+2.09 dB，源遗忘 0.43 dB。
  - 结论：λ 是「目标增益 vs 源保持」的权衡旋钮，论文改写为权衡叙事（替换原"λ=1 最优、0.3 少 0.35 dB"的错误说法）。
- 短预算 base（opcep_corr_smoke.pt，λ=1，`adaptation_smoke.json`）：目标 k=0 −6.39→−7.34（**+0.94 dB**，论文原写 +1.15 已更正）；方向仍支持"增益随基座强度增长"。
- 注意：CUDA 非确定性导致同配置 ±0.1 dB 抖动（λ=1 两次 −8.98/−8.92）；正文主数字以 `adaptation.json`（−8.92 / +3.61 / 3.0 s）为准，摘要同步。
- tab:windows condcov 行更正：40 seqs × 8 win = **320/bucket**（原写 240 系笔误；扫描行 240/point = 30×8 不变）。
- 编译：main_DS_v3.pdf 15 页，0 错误 0 Overfull；`main_DS_v3.log` 已留存并同步评审方。

## 2026-12-08 补：λ=1 同句混 run 修正 + results/README.md 工件索引（评审 09:41）

- 正文 λ=1 句统一取 headline run（adaptation.json）：+3.61 dB 目标增益、源遗忘 **1.52** dB（k=0，原误取 sweep run 的 1.33）、k≥1 ≤0.1 dB；并注明 single run。
- λ=0 崩坏描述改写为 "deteriorate to positive NMSE (+3.6 to +11.4 dB, k=1..3)"，消除与目标增益 +3.61 的数值巧合混淆。
- 新建 `results/README.md`：论文每个数字 → JSON → 脚本的溯源表；±0.1 dB 抖动口径落盘（CUDA 非确定性 ≈0.07 + seed std 0.09–0.28），明确"正文 λ=1 数字统一取 headline run"。
- 重编译 0 错误 0 Overfull，tex/pdf/log 与 results/README.md 已同步评审方。

## 2026-12-11 main_DS_v4：选型说明 + 附录 B 重写（作者自查两处）

- v3 原样保留，改动全部在 v4（16 页，0 错误 0 Overfull）。
- 1) §III-B 开头新增 "Why a one-step flow?" 段：三条候选路线对比——确定性回归器无后验散布（撑不起 D5 与两个决策规则）；多步扩散采样 20-NFE 实测 79.1 ms、~100 NFE ≈400 ms vs 0.5 ms 时隙预算，且少步变体在一步点坍缩（AVF-CE/MF-CSI 复现为独立证据）；一步流训练免模拟，且由 Prop 1 其群体最优即后验均值——1 NFE 是统计上正确的答案而非慢速近似的截断；线性插值近直路径 + 物理先验进一步缩短输运；平均速度参数化使额外 NFE 成为"可选项"而非固定成本。
- 2) 附录 B（Prop 3 证明）整体重写：
  - 开头 Notation 段集中定义全部符号：瞬时速度场 v、平均速度积分关系式 (eq:avgvel)、精确输运映射 φ_{r→t}、路径曲率 φ̈ (eq:curvature)、部署的 2-NFE 双半步复合式 (eq:twonfe，与代码一致)、x̄(c)、L_path，并回指正文的 c、x0、x1、μ̂/σ̂/q̂/n/α；
  - Step 1 补交叉项为零的说明（bias-variance 分解）；
  - Step 2 改正原推导：中点法局部误差 Δs³/24·φ̈ → 两步累计 Δs² 全局率；曲率用 Jacobian 界（空间变化主导假设、A1 直线路径）；明确 eq:deltadisc 是"可计算尺度"而非严格常数不等式——与正文 "one-shot estimable" 口径一致；
  - Step 3 补 scale-coherence 假设的显式表述与 d_k=2N_c 维数因子，推出 κ_α 常数；
  - Step 4 补双峰模型定义（m^±, Γ, 模分离 s_k）、模分辨概率 ρ_k、完整边界式 eq:switch-full（含 √d_k 与归一化坐标两种写法）。
  - 修复一处超宽（40.5pt，switch-full 公式行内注释移出）。

## 2026-12-11 补：附录 B Step 2 严格性修正（依据《中点法一步局部误差的完整推导》）

- 评审方推导文档结论核对：1/24 = 1/6 − 1/8，局部误差配的是**三阶导** φ'''（严格式
  τ = Δs³[1/24·(∇²v)[v,v] + 1/6·(∇v)²v] + O(Δs⁴) = Δs³/24·φ'''|_ξ），写成 φ̈ 是符号滥用
  （文档自己也承认）。v4 第一版 Step 2 误写为 (Δs³/24)φ̈，已修正：
  - eq:local-error 给出显式两项展开 + 积分形式系数来源（∫(s−Δs/2)²/2 ds = Δs³/24），
    并明确点出"φ̈ 项在精确/数值展开中精确对消，文献中写成 φ̈ 属符号滥用，本文避免"；
  - eq:third-deriv：‖φ'''‖ ≤ ‖∇²v‖·‖v‖² + ‖∇v‖²_F·‖v‖，两项分治——
    Jacobian-速度项 → Δ_disc（一阶 JVP 可估）；Hessian 项 O(‖∇²v‖²L⁴_path) 是输运长度的
    二阶小量（物理先验缩短输运时更小），需二阶 JVP，明确排除在 Δ_disc 外并留待扩展版；
  - 这正是 Δ_disc "可计算尺度而非严格上界"的精确含义（与评审方推导文档结论一致）。
- 修复 eq:local-error 超宽（54.8pt，改 multline）。编译 0 错误 0 Overfull，16 页。
- 注意：评审方目录 main_DS_v4.pdf 当时被阅读器占用未能覆盖，tex/log 已同步；
  待关闭阅读器后补拷 PDF。

## 2026-12-14 v4 缩略词首现展开（评审缩略词检查表）

- 核查结论：评审表 17 个缩略词中 11 个已展开（CSI/BLER/AR/LS/LoRA/SURE/EMA/GRU/FiLM/PDP/SCS/
  TDL/PER/CKM——均已在首现处有全称），真实缺口 8 个，已全部补上：
  - 摘要：SNR、NMSE、PICP、OFDM、V2X 五处在摘要首现展开（标题保留 OFDM，IEEE 惯例）；
  - 正文：CRPS（I-C 指标句）、ML/GMM（Related Work）、JVP（4.8 节，展开前移到首次出现处）、
    DDIM（Why-flow 段，few-step denoising-diffusion-implicit samplers）。
- 附录 B 的 "Jacobian--vector-product probing" 统一回退为 "JVP probing"（术语已在正文定义）。
- OP-CEP 标题已含全称（One-Step Posterior Channel Estimation and Prediction），无需改。
- 编译 0 错误 0 Overfull，16 页；tex/pdf/log 已同步评审方（PDF 锁已解除）。

## 2026-12-14 v4：System Model 节去小节化

- "System Model and Problem Formulation"（正文第 III 节）五个小节（Measurement model /
  Channel model / Channel aging / 预算 K / Problem formulation）改为五个粗体段首的段落，
  节首新增一段总起段（测量接口 → 信道模型 → 老化定量 → 预算 K_max → 问题表述的行进路线）。
- 联动：两处 "Sec.~\ref{sec:model}-B/-C" 引用去掉字母后缀。
- 编译 0 错误 0 Overfull，16 页；已同步评审方。

## 2026-12-14 更正：去小节化的目标是 Section II (Related Work)，不是 Section III

- 前一条记录误将 Section III (System Model) 去了小节；作者指出目标应为 Section II。
  已将 Section III 完整恢复原样（五个 \subsection 与 -B/-C 引用后缀全部还原）。
- Section II (Related Work and Positioning)：A–D 四个小节改为四个粗体段首段落
  （Classical and deep-unrolled / Generative estimation and one-step generation /
  Generative prediction and adjacent areas / Positioning），节首新增总起段
  （三条先前工作线索 + requirement triple 的行进路线）。
- 无对 Section II 小节的交叉引用需要联动。编译 0 错误 0 Overfull，16 页，已同步评审方。

## 2026-12-14 v4：D1–D5 困难映射移到 Section IV 末尾

- Section IV-A (Overview) 中的困难映射内容（"five difficulties 非独立"段 + tab:mapping 映射表 +
  D1–D5 五个分析段 + "In short" 收束段）整体移至 Section IV 末尾新小节
  "Retrospective: how the assembled pipeline answers D1–D5"（\label{sec:mapping}），
  作为对装配完成的算法的回看分析，与第三章 sec:problem 的困难呼应（开篇 "close the loop
  with Sec. III-E"）。
- IV-A 保留流水线图与组件职能段，新增指向句：组件逐一在 IV-B–IV-H 展开后，
  Sec. IV-I 再回溯分析五困难（强调 many-to-many 映射）。
- 版面：映射表（Table II）自动落在 Retrospective 小节同页顶部；编译 0 错误 0 Overfull。

## 2026-12-14 v4：附录 B 补 s=0 精确性注记（回应"u_θ=v 精确相等"讨论）

- 评审方提出"A2+A1+线性插值下 u_θ 与 v 精确相等且不依赖 (r,t)"。核查结论：该等式只在
  区间起点 s=0 成立（独立耦合下 v(x_0,0)=E[x_1−x_0|x_0,c]=u_θ(x_0,0,1)，Prop 1 的基础）；
  对内部状态/子区间不成立——条件路径是直线但边际场是配对的混合，边际流弯曲
  （MeanFlow 恒等式 u = v −(t−r)·Du/Dt，u≡v 当且仅当 rectified）。
- 附录 eq:deltadisc 后的说明句改为：两场在区间起点**精确**相等（给出等式链），
  其余状态按路径曲率首阶一致——吸收了对方正确的部分，未采纳过强的全称结论。
- 页数 16→17→16（新注记一度把参考文献 [24] 顶到第 17 页孤页，压缩措辞后回落）。
- 编译 0 错误 0 Overfull；tex/log 已同步评审方；PDF 因评审方阅读器占用暂未覆盖
  （评审方目录的 PDF 落后一个版本，tex 是最新的）。

## 2026-12-15 v4：附录 B 第二轮精修（回应"一处核心矛盾 + 三处技术缺口"评审）

评审方对附录 B（Prop 3 证明）提出 6 条意见，逐条处理后全部采纳（判定与回应如下）：

1. **核心矛盾（Notation vs Step 2 自相矛盾）——成立，已改**。Step 2 开头重写为
   "三对象"框架：精确轨迹区间平均 u（eq:avgvel）/ 瞬时场 v / 部署网络 u_θ 分开；
   明确 A2 群体最优下 u_θ 是**插值路径**上的区间平均（= 插值点处 v），只在区间起点
   与精确轨迹平均精确相等，离开起点的差距**就是**离散化误差——删除原文
   "learned half-interval averages are exact" 的过强表述。
2. **eq:local-error 是 midpoint-on-v 的分析而非复合平均格式——成立，采 Option B**。
   新增论证：区间平均 = 中点处场值 + O(Δs²)，故 eq:twonfe 复合的是两个 midpoint 型
   规则而非 Euler 步；分析对象是理想化 midpoint-on-v 格式，与部署格式首阶一致，
   差距并入 Δ_disc 的 computable-scale 口径。（注：训练目标经核查为 MeanFlow 恒等式
   目标 +(t,r) 混合采样，25% r=t + 25% (0,1)，见 avf_baseline.py meanflow_loss。）
3. **E‖v‖ ≤ L_path 不等式方向反了——成立（硬伤），已改**。正确方向：
   ‖x₁−x₀‖ ≤ ∫‖v‖ds，故 L_path 是平均路径速率的**下界代理**（可从配对样本直接估计）；
   低估方向使切换触发器偏向更常触发 2-NFE，是精度保守方向，与诊断器定位一致。
4. **Step 3 的 σ_k²=trCov/d_k 隐含各向同性——成立，改为定义式**。ξ 按
   tr Cov[ξ]=d_k 归一化，σ_k²:=trCov[x_{1,k}|c]/d_k 定义为逐维平均方差，
   不再假设协方差各向同性；eq:conformal-proxy 末等号成为定义恒等式。
5. **Step 4 的 ρ_k 概率框架算错——成立，换 α_k 残留比例框架**。
   B_k^(2):=trΓ_k+α_k s_k²，α_k∈[0,1/4]（α_k→0 多模态可解析；α_k→1/4 近单模态
   退化为 1-NFE）；有益条件 (1/4−α_k)s_k² ≳ Δ²_disc。概率实例 α_k=1−ρ_k 给出
   对方验算的阈值形式 (ρ_k−3/4)s_k² ≳ Δ²_disc（一步需以 >3/4 概率解析模态才划算）。
   eq:switch-full 最终边界与正文 Prop 3 表述不变。
6. (a) Δs²/24 全局系数经对方验证自洽，**无需改动**；(b) φ''' 静默丢弃的时间导数项
   ——已把"空间变化主导"正则性显式扩展到 ∂²_s v、∂_s(∇_x v)·v 项（被吸收进
   eq:third-deriv 两项）；(c) "φ̈ 项精确对消"补上"在此理想化 midpoint 解读下"限定。

版面：编辑后 16→17 页（参考文献 [12]–[24] 移到第 17 页），压缩 Step 2 措辞约 9 行后
仍为 17 页；第 17 页为 13 条完整参考文献（非孤页），判定可接受，不再压缩内容。
编译 0 错误 0 Overfull；tex/log/pdf 已同步评审方（md5 一致，本次 PDF 未被锁）。

## 2026-12-15 v4：附录 B 第三轮精修（问题1 Prop1/MeanFlow 不一致 + 问题2/3 + 小项 a/b）

评审方提出 3 个问题 + 2 个小项，经独立数值核验后全部采纳（判定与处理如下）：

1. **问题 1（最重要）：Prop 1 的 x̂=x̄ 与 MeanFlow 的 u_θ 定义不一致——成立（已数值核验）**。
   其一维高斯反例 q=N(0,1)/p=N(1,1) 经积分核验完全正确：精确轨迹平均 = 1（常数，
   φ(x₀)=x₀+1 是 transport）、插值路径平均 = 1−0.2146x₀、配对条件期望 = 1−x₀，三者互异；
   纯 identity 最优下 B⁽¹⁾=2·trCov（采样器），anchor 最优下 =trCov（均值估计）。
   **采纳其方案 B 并保留 anchor 特例**：Prop 1 重述为"anchor 最优下逐样本 x̂=x̄（A1 下
   成立）+ MeanFlow identity 最优下源期望 E_{x₀}[x̂]=E[x₁|c] + 路径曲率 origin 的
   残差 R"；A2 加界定句（anchor 目标最优 vs identity 最优，退化区间 r=t 处重合）；
   附录 Step 1 改为 B⁽¹⁾=trCov+R_k（R_k 在 anchor 最优为零、纯 identity 极端达到
   trCov 本身、两种 NFE 共享故在切换比较中抵消）；引言/Remark/nfe-boundary 三处联动
   （"exactly the posterior mean"→限定语；散布来源段承认结构性成分；bias 句加 R 抵消注）。
   论文 440-444 行原有"混合采样使网络不完全坍缩"段与本改法天然一致。
2. **问题 2：α_k=1−ρ_k 与"remains at the posterior mean"不一致——成立（我上一轮笔误）**。
   按其验算改为 α_k=(1−ρ_k)/4（∈[0,1/4]，与区间及两极限自洽；"留错模态"模型会与
   α∈[0,1/4] 矛盾，故不采）。阈值句相应改为 ρ_k s_k² ≳ 4Δ²_disc，删除上一轮的
   "3/4 概率阈值"表述（那是错误模型的产物）。
3. **问题 3：α_k∈[0,1/4] 与 α_k→0 是假设而非 A1–A2 推论——成立**。
   采纳其建议措辞（"we assume ... equivalently, one midpoint step does not degrade the
   estimate in expectation"），并补一句：模态信息经条件 c 进入而非 x₁，该假设正是
   Sec. 2NFE 消融实证检验的对象（与实证阴性结果闭环）。
4. 小项 a（"the two coincide at the interval start"指代不清）——成立，eq:deltadisc 括号
   改为"退化区间极限 u_θ(·,c,r,r)=v(·,r) 处两场值重合；有限子区间上场与 Jacobian 均差
   中点等价项 O(Δs²)，并入 computable-scale 口径"。小项 b（Jacobian 替换需中点等价假设）
   ——同句显式化，一并覆盖。

编译 0 错误 0 Overfull 0 undefined，17 页（未再增长）；改动页（7/15/16）已目检渲染正确；
tex/log/pdf 已同步评审方（md5 一致）。

## 2026-12-15 v4：附录 B 第四轮精修（eq:switch-full 缩放硬伤 + 两条软化）

评审方提出 1 处硬伤 + 2 条措辞，经独立复算后全部采纳：

1. **问题 1（硬伤）：eq:switch-full 的 κ_α^{-1/2}√d_k 缩放因子上下颠倒——成立（已复算）**。
   按其推导独立复算：Step4 强多模态条件 s_k≳2Δ，s_k²≈trCov=d_k σ_k² 得 σ_k≳2Δ/√d_k，
   Step3 的 q̂σ̂≈√κ_α σ_k 代入得正确形式 q̂σ̂ ≳ (2√κ_α/√d_k)Δ。原文 κ_α^{-1/2}√d_k
   把因子弄反，数值验证（σ=1,d=128,κ=1.645²）：正确阈值 Δ≲5.66 vs 原文 Δ≲0.24，
   差 d/(2κ)≈23.65 倍（原文保守 23 倍）。**已改为正确公式**，推导链显式化
   （trCov=d_k σ_k² → σ_k≳2Δ/√d_k → 代入 Step3）；归一化坐标句同步修正并显式定义
   （逐视界误差以 σ̂_k 为单位、离散化尺度以 √d_k σ̂_k/(2√κ_α) 为单位），
   Step 3 结尾句与正文 Prop 3 边界句（加"in the normalized units of Appendix B"注）
   一并联动。注：其提供的选项 (b) 吸收方向（√d/√κ）笔误，正确为 √κ/√d，未采用该路线。
2. **问题 2（措辞偏强）："R_k enters identically and cancels"——成立**。
   R⁽²⁾=R⁽¹⁾ 是假设而非"same objective"的推论（复合可放大或抵消）。已按其建议软化：
   "coincide to leading order in the training mixture"（两极端精确：anchor 皆为零、
   identity 皆为 exact-transport 偏离），显式"we accordingly assume R⁽²⁾=R⁽¹⁾=R_k"；
   Step 4 开头对应改"carry the same residual R_k by the leading-order argument of Step 1"。
3. **问题 3（小）：u_θ−v 在固定点是 O(Δs) 非 O(Δs²)——成立**。
   其展开 u_θ(x,c,r,t)=v(x,r)+(Δs/2)[∂_s v+(∇_x v)v]+O(Δs²) 正确；O(Δs²) 是对中点值
   而非起点值。eq:deltadisc 括号已改为：u_θ(x,c,r,t)=v(x_{s_m},s_m)+O(Δs²)（中点等价），
   故场与 Jacobian 相对 v(x,r) 差中点位移 O(Δs) 加 O(Δs²) 修正，并入 computable-scale。

编译 0 错误 0 Overfull 0 undefined，17 页（未增长）；改动处（p7 Prop3 归一化注、
p16 Step3 结尾/Step4/eq(29)）已目检渲染正确；tex/log/pdf 已同步评审方（md5 一致）。

## 2026-12-15 v4：附录 B 第五轮精修（eq:local-error 第二等号错误 + P3 小项）

评审方发现一处自 φ''' 表述引入以来历轮遗漏的错误，经独立数值实验核验后采纳其修法 B：

1. **eq:local-error 第二等号不成立——成立（已数值核验）**。
   τ/Δs³ = (1/24)(∇²v)[v,v] + (1/6)(∇v)²v ≠ (1/24)φ'''（φ'''=(∇²v)[v,v]+(∇v)²v 时
   Jacobian 项系数 1/6 vs 1/24）。其一维反例 v(x)=x² 经直接数值实验确认：精确解
   x(s)=x₀/(1−x₀s) vs midpoint 一步，τ−(Δs³/24)φ''' = (Δs³/8)(∇v)²v + O(Δs⁴) 逐位吻合
   （ds=0.02 时 3.801e-07 vs 1.250e-07，差 2.55e-07≈2.5e-07）。**采纳修法 B**：引入
   C(x) := (1/24)(∇²v)[v,v] + (1/6)(∇v)²v 显式两项系数；说明段重写为诚实版
   （两系数来源不同：Hessian 项 = 1/6−1/8 精确流 Taylor 系数减 midpoint 中间状态系数；
   Jacobian 项仅来自精确展开；C = (1/24)φ''' + (1/8)(∇v)φ̈，"既不正比于 φ̈ 也不等于
   (Δs³/24)φ''' 单独项，两种简写都是 notational abuse，保留显式两项"）；
   eq:midpoint-global 改为 Δs²·max_s‖C(x_s)‖；eq:third-deriv 左端 ‖φ'''‖→‖C(x)‖
   （系数 1/24、1/6 随之被吸收，\lesssim）。下游 Δ_disc 定义与 computable-scale 口径不变。
   单行 equation 超宽 74.9pt，改 multline 拆两行后 0 Overfull。
2. **P3 小项（交叉项论证不完整）——成立**。Step 1 交叉项为零需要 x̂⁽¹⁾ 是 (x₀,c) 的
   函数且 x₁⊥x₀|c（A1）才能因子化，原文只写 E[x₁−x̄|c]=0 不充分。已补：
   "since the cross term factorizes and vanishes: x̂⁽¹⁾_k is a function of (x₀,c),
   and x₁⊥x₀|c by A1, so E[x_{1,k}−x̄_k(c)|c,x₀]=0"。

编译 0 错误 0 Overfull 0 undefined，17 页；改动处（eq(22)(23)(24)、Step1）已目检；
tex/log/pdf 已同步评审方（md5 一致）。

## 2026-12-15 第六轮评审（附录 B · 系数纠正，评审自认上轮给错）

评审确认第五轮 6 处修改全部正确；同时更正其上一轮给错的一个系数：
错误前提 s_k² ≈ trCov = d_kσ_k² → 正确关系为两等权模态混合的
trCov = trΓ_k + s_k²/4，故 Γ→0 时 s_k² = 4·trCov = 4 d_kσ_k²（而非 d_kσ_k²）。
连锁修正：σ_k ≳ Δ_disc/√d_k（去因子 2）；eq:switch-full 变为
q̂σ̂ ≳ (√κ_α/√d_k)·Δ_disc（去因子 2）；归一化单位 √d_k σ̂_k/√κ_α（去因子 2）。
正文 Prop 3 陈述中的同一单位同步修正（tex ~832 行）。

判定：评审纠正成立。已用蒙特卡洛独立核验（d=64, s=3, Γ=1e-4·I：
trCov 实测 2.2565 = trΓ + s²/4 = 2.2564；s = 2√(trCov−trΓ)·√(d/(d... )) 数值吻合）。
附带收益：Step 4 的 B⁽¹⁾ = trΓ+s²/4 与 Step 1 的 B⁽¹⁾ = trCov+R_k 在 Γ→0 时精确自洽。

改动 3 处：eq:switch-full 段（Step 4 末）、Step 3 末归一化句、正文 Prop 3 注。
编译 0 错误 0 Overfull 0 undefined，17 页不变；tex/log/pdf 已同步评审方（md5 一致）。

## 2026-12-15 P3 小修补（评审可选项，采纳）
Step 4 "then reads" 前加 "in this limit"，并补充分性注：
"sufficient; for trΓ_k>0 the bound is conservative since
s_k²=4(trCov−trΓ_k)<4trCov"。编译 0/0/0，17 页不变，已同步。

## 2026-12-15 P3 修补的方向纠正（评审指出 sufficient 用反，成立）
我上一版括号注写 "sufficient"，方向反了。正确逻辑：trCov = trΓ+s²/4 ≥ s²/4，
故 s_k≳2Δ ⇒ σ_k≳Δ/√d_k（T 是 C 的必要条件）；反向不成立
（反例 trΓ=0.9Δ²、s²/4=0.2Δ² 时 trCov=1.1Δ² 触发但 s≈0.89Δ<2Δ）。
按评审措辞改为："necessary rather than sufficient---the induced trigger is
conservative, engaging 2-NFE whenever the total posterior width, not only the
inter-mode separation, exceeds the discretization scale"；并删去后文
"sufficient, deployment-computable form" 中的 sufficient。
全文 grep 确认无其他 sufficient 冲突。编译 0/0/0，17 页，已同步（md5 一致）。

## 2026-12-16 v5 精简版（v4 封存不动）
用户要求：删 Discussion and Limitations（不可删内容并入 Conclusion）、删 GPU-hour
budget 附录（含 Table X）、精简 TABLE IV（tab:main）表注、整体压缩至 12-13 页。
执行：
1. Discussion 整节删除；并入 Conclusion 的内容：approximate posterior 语义
   （校准区间≠精确贝叶斯可信区间）、LMMSE 估计天花板、评估范围声明
   （synthetic + Jakes-TDL zero-shot；QuaDRiGa/DeepMIMO 留扩展版）。
   同时删除 MIMO 扩展句与 SISO 表述（遵循此前决定）。
2. GPU-hour budget 附录整节删除；清理三处引用（paper organization、
   history disclosure 末尾、附录自身）。
3. tab:main 表注精简为两句。
4. 二轮压缩：Related Work、主结果大段落、Efficiency、Why-a-posterior、
   sweeps/history/active-pilot/robustness 段落、training-inference/complexity、
   retrospective 引言与 D1-D5 逐条段（压缩为一段，信息保留在 Table II）、
   contributions 第 2 条、extended-validation 附录（压缩为一段）。
5. tab:active 由 table* 双栏宽改为单栏 scriptsize（无 overfull）。
6. 删除 fig:active（三联双栏图）：数字全保留在 tab:active，
   原图在 v4 可恢复；文中引用已清理。
结果：17 页 → 15 页（编译 0 错误 / 0 Overfull / 0 undefined）。
页分布：正文至约 p12.2，附录 A/B 证明约 2.3 页，附录 C + 参考文献约 0.7 页。
未达 12-13 的余量主要在附录证明（评审钉死，未动）——若期刊允许，
可将附录作为 supplementary material 单独提交，正文即约 12 页。
tex/log/pdf 已同步评审目录（md5 一致）；v4 全套保留未动。

## 2026-12-16 v6（基于用户改过的 v5；删 Section II，相关内容并入 Introduction）
用户在 v5 的改动（保留）：关键词扩充（channel aging / uncertainty quantification /
V2X sidelink）；摘要末补 cross-band adaptation 回指句。
v6 改动：
1. Motivation 末段与 Section II 合并为一段（classical/deep-unrolled、两个生成族、
   CSI predictors、adjacent areas、positioning triple + Table I 引用），
   Table I（tab:position）移入 Introduction。
2. Section II（Related Work and Positioning）整节删除；paper organization
   同步改写（去掉 sec:related）。
3. 参考文献对齐核验：24 条 bibitem 全部被引用，无缺失无多余（脚本核对）。
结果：15 页（内容总量约 14.8 页，已在 14/15 页边界）；编译 0/0/0。
附录证明仍未动——正文+附录拆分可降至正文约 11.5-12 页。
v5（含用户改动）与 v6 均已同步评审目录。

## 2026-12-16 v6 续：I-C 并入 I-A
用户要求：Introduction 的 C 小节（Why a posterior, and why calibrated）并入
A 小节 Motivation。执行：原 I-C 内容改写后插入 Motivation 第 1 段之后
（开头加 "Freshness and predictivity alone do not suffice, however" 衔接），
原 related-work 合并段开头改为 "Prior work leaves this combined requirement---
fresh, predictive, calibrated, and deployable---open along three lines" 承接。
删除 I-C 小节；Introduction 现为 A. Motivation / B. Contributions /
C. Paper organization（自动重编号）。该小节无 label，无引用残留。
编译 0/0/0，15 页不变；已同步评审目录（md5 一致）。

## 2026-12-16 v6 续 2：III-B 两处
1. 删除句 "Unless stated otherwise, experiments use a 6-path sparse channel at
   fc=3.5 GHz; the training domain is 60 km/h."——与 §V-A simulator（L=6、fc=3.5 GHz、
   60 km/h training）完全重复，信息无丢失。
2. 修复遗留错误引用：Jakes mode 的 robustness check 由 Appendix C 改为
   Sec. VII-H（sec:robustness），与实际位置一致。
编译 0/0/0，15 页；已同步（md5 一致）。

## 2026-12-16 v6 续 3：III-B 压缩（用户批准）
- 诚实披露句保留但去掉 "(240 sequences; see Sec. VI-A)" 细节（主结果节已有）；
- 后果 (iii)（几何模型结构一致、真值可得）删除——原为已删的 GW/HRF 实验服务；
- "three consequences" 改 "two consequences"，(i)(ii) 保留。
编译 0/0/0，15 页；已同步（md5 一致）。

## 2026-12-17 v6 续 4：IV-B 首段挪入 Motivation
1. Introduction 加 \label{sec:intro}。
2. IV-B "Why a one-step flow?" 第一段（三族生成器论证 + 为何一步流）改写为
   "These gaps dictate the generator design...We therefore adopt a one-step flow map..."，
   插入 Motivation 末段（Table I 引句后），与 related-work 合并段自然衔接
   （gap → 设计结论 → Contributions）。
3. IV-B 第一段替换为四行极简复述（回指 sec:intro，保留 Prop 1/Prop 3 引用）。
编译 0/0/0，15 页；已同步（md5 一致）。

## 2026-12-17 第七轮评审（v6 引入的新问题 + 遗留）——10 条处置
P0（4 条全修）：
1. intro 第四段基线坍缩引用 sec:2nfe → sec:main（成立，坍缩证据在 VI-A）。
2. "measured at 79.1ms...≈400ms" → 400ms 为外推，改 "extrapolated to"（成立，
   tab:latency 标的就是 extrapolated）。
3. DDIM/consistency 无引用 → 补 \cite{ddim,consistencymodels}，参考文献新增两条
   （bibitem 24→26，对齐核验通过）。
4. "along three lines" 实为四组 → 改 "four lines"（成立：classical、generative、
   CSI predictors、adjacent 共四组）。
P1（4 条全修）：
5. LMMSE 首次出现处（intro 第三段）展开；Contributions 第 4 条删重复展开。
6. intro 第一段 cross-band 实验引用 sec:adaptation → sec:adaptation-results
   （方法节 vs 结果节，成立）。
7. §V-C "disjoint 496-window split for calibration" 与 Table III 口径矛盾 →
   改 "a disjoint 1000-window calibration set with a 496-window test split"。
8. 结构性：Conclusion caveats 补 exchangeability 句（适配/主动导频破坏
   exchangeability，需重校准）；organization 句改 "summarizes the results,
   delimits the claims, and concludes"。
P2：tab:position "pilots"→"raw pilots"、"LMMSE/KF"→"LMMSE/Kalman"（已修）；
   Prop 3 前 "discretization bound"→"scale"（与附录 B 口径同步，已修）；
   t 重载（flow time vs slot 索引）暂缓——符号全局重构风险大，投稿前再定。
页数控制：新增内容致 16 页（末页仅 2 条文献），压缩 ddim/consistency 两条
bibitem + avf/dmce/bbdjced/ccpg 作者列改 et al. + energy-score 段删尾句，
收回 15 页。编译 0/0/0。已同步（md5 一致）。

## 2026-12-17 第八轮评审（Motivation 逻辑）
第 1/3/4 条（four lines、DDIM 引用、sec:main）在第七轮已修——评审基于旧稿，回复时说明。
新增处置：
- P1 桥接：第四段首改 "Among these gaps, the generator family is the first design
  decision---the physics prior, measurement correction, and calibration components of our
  answer build on it and are laid out in the contributions below (Sec. IV)."。
- P2 汇总：第三段首改 "Prior work leaves the four requirements---freshness, predictivity,
  calibration, and deployability---open when taken together, along four lines."
编译 0/0/0，15 页；已同步（md5 一致）。

## 2026-12-17 v6 续 5：删除附录 C（用户批准推荐方案）
- 附录 C（Extended-validation protocols）整节删除；
- 核心增量折进结论 "Several directions" 段：TDL-A/D/E (30/60/120 km/h)、
  QuaDRiGa NR-V2X（0.125 ms mini-slot → K_max≈2–10, eq:kmax）、DeepMIMO、
  PER 阈值闭环，三条文献引用随句保留（tr38901/quadriga/deepmimo 此前仅被
  附录 C 引用，折入后 26 条 bibitem 仍全部被引，对齐核验通过）；
- 四处引用同步清理：引言第 1 段、paper organization、history disclosure、
  结论 caveats，全文 app:protocols 残留为 0。
编译 0/0/0，15 页；已同步（md5 一致）。

## 2026-12-17 第九轮评审（结论重复 + 术语 + 摘要）
1. 结论 QuaDRiGa/DeepMIMO 重复：caveats 段末半句删除，保留 Several directions 详细版
   （成立）。
2. A2 "identity samples" → "MeanFlow-identity samples (uniform (r,t) pairs)"（成立，
   非标准术语易误读）。
3. 摘要 "On OFDM benchmarks" → "On synthetic OFDM benchmarks"（成立，标准 benchmark
   未验证，避免误导；与 §VI 措辞统一）。
4. bibitem{consistencymodels} 截断——核实为评审粘贴截断，文件本身完整
   （``Consistency models,'' in Proc. ICML, 2023. + end{thebibliography} 齐全），无需改。
5. "Evaluation is on..." 移出 caveats 段，接到结论第一段末（跨频段句之后），
   "Three caveats" 段恢复纯三条结构（成立，原位置读起来像第四个 caveat）。
编译 0/0/0，15 页；已同步（md5 一致）。

---

# v7 变更记录（2026-12-23，评审建议：protocol 用词歧义 + 残差指标可追溯性）

## 1. protocol 用词（16 处，review_ds/main_DS_v7.tex，自 v6 另起）
- 实验流程语义 14 处改词：
  - §5.1 标题 Simulator and training protocol → procedure；
  - §5.2 标题 Baselines and fairness protocol → setup；
  - §5.3 标题 Evaluation protocol and metrics → setup and metrics；
  - "results use the following protocol" → "following setup"；
  - "(the evaluation protocol of Sec. correction)" → "evaluation rule"；
  - §4.3 "\textbf{Evaluation protocol.}" → "Evaluation rule."；
  - §5 理论节两处 "evaluation protocol" → "evaluation rule"；
  - tab:windows 列 protocol → setup，"main-protocol subset" → "main-setup subset"；
  - 4 处 "same-protocol reproduction(s)"（§4.1、§5.2、主表注、§6.1）→ "same-setup"；
  - §6.7 "Protocol: 48 episodes..." → "Simulation setup: 48 episodes..."。
- §5.1 开头加 scope 声明：未实例化任何通信协议栈（PHY/MAC/RLC、HARQ、PC5 Mode-2），
  协议需求抽象进 Sec. problem 的估计-预测建模；与 Conclusion 的 link-level future work 闭环。
- Motivation PC5 Mode-2 句后加衔接句（abstract protocol-induced requirements...）。
- 改后全文 protocol 仅剩 4 处，均为通信协议语义。
- 编译 0 错误，15 页（与 v6 同）；已同步评审目录 main_DS_v7.tex/.pdf（md5 一致）。

## 2. 导频残差能量指标补测（results/correction_residual.json）
- 背景：论文 §6.1(iii) 与 §4.3 的 "pilot residual energy −22.33 → −25.36 dB" 此前只在
  本 README（L223，30k 步全量运行日志）记录，results/ 无结构化 artifact。
- 补测：`training/opcep_eval_residual.py`（仅评测，加载 checkpoints/opcep_full.pt，
  rng 消耗次序复现原运行评测窗口，torch 采样器同种子重置）。
- 实测：**OFF −22.32 dB → ON −25.35 dB**（与论文 −22.33 → −25.36 差 0.01 dB，
  源于 torch 采样器状态差异）；NMSE OFF/ON = −17.54/−20.97（k=0）等四 horizon，
  与本 README 全量表一致。
- 口径澄清：论文主表 −21.29 来自 sweeps_main.json（N=480，opcep_sweeps.py）；
  残差指标来自 opcep_correct.py 的 N=960 评测；两者差异即 tab:windows 注的窗口采样效应。

## 3. 残差指标正文溯源（v7 追加 4 处，2026-12-23）
- §5.3 artifact 清单补 correction residual；tab:windows 新增行
  "correction residual (Sec. main) & 960 & 120 seqs × 8 win."；
- §6.1(iii) 残差数字后标注 "(960 windows; correction\_residual.json)"；
- §4.3 "observed pilot residual reduction" 加 "of Sec.~\ref{sec:main}" 交叉引用。
- results/README.md 登记新行并更新版本号至 v7。编译 0 错误、15 页；已同步评审目录。

## 4. v7 重建（2026-12-23，修正基底错误）
- 此前 v7 误基于本地旧副本（12-17）；用户已在评审目录 v6（12-23 14:23）做了
  4 处编辑：作者署名 Jisheng Peng、关键词删 uncertainty quantification / V2X sidelink、
  清除 \texttt{adaptation\_sweep.json} 与 \texttt{adaptation.json} 文件名。
- 已以用户版 v6 为唯一基底重建 v7（本地 review_ds/main_DS_v6.tex 同步替换为用户版），
  重放全部 21 处修改（16 处 protocol/scope/bridge + 4 处残差溯源（不含文件名）+
  1 处 retention. With 笔误修复）。
- §6.1(iii) 残差溯源改为 "(960 windows, Table~\ref{tab:windows})"，正文不出现任何文件名；
  编译 0 错误、15 页；v7 无 \texttt/.json 残留；已同步评审目录（md5 一致）。

## 5. v7 协议弱化 + §V 合并（2026-12-23，用户指示：论文本质是协议无关的）
- Motivation 衔接句重写：去掉 "protocol-induced requirements / protocol stack"，
  改为 "a requirement we carry into the estimation--prediction problem"（0 处 protocol）。
- Scope 声明压缩为一句：删 PHY/MAC/RLC、HARQ、PC5 Mode-2 枚举与第二句辩护，
  保留实质声明 "no protocol stack is instantiated"（全文 protocol 仅剩此 1 处）。
- §V 三个小节（Simulator/Baselines/Evaluation）合并为一节 Experimental Setup：
  三个 \subsection 标题删除；\label{sec:baselines} 保留（§6.1 有引用，渲染为 Sec. V）；
  sec:simulator、sec:metrics 无引用，标签删除。
- 编译 0 错误、0 undefined、15 页；已同步评审目录（md5 一致）。

## V9 第八轮：全文分号清理（2026-12-31，md5 4036968e）
- 用户要求：正文尽量去掉分号，用断句或连词替代，使行文顺畅。
- 执行：断言脚本替换 89 处（正文与附录证明中连接独立句的分号改为句号断句为主，少数改连词 while/and），另手工补 4 处（§VI-E batch-1、附录证明 3 处）。
- 保留类：数学环境（\;、$[h_t;\dots]$、Quantile）、表格与表注、算法、枚举列表（(i)/(ii) 及 itemize）、括号内参数规格、记号定义段。
- 编译：0 错误 / 0 Overfull / 0 未定义引用，15 页；评审目录与本地副本一致。

## V9 第九轮：PICP 公式化 + §III-C 简化（2026-12-31，md5 15c11e0e）
- 基于用户手改版（9345401b）：用户删贡献2的3.6dB句、贡献4披露句、§IV-C的η=1说明、§V-A协议栈句（核查全部无依赖问题）。
- PICP：§V-C 文字描述改为显式公式 (eq:picp)，补明 overall=四视界平均。
- §III-C Coarse estimation：删 256 点网格/2.13μs/6 次迭代/4ms窗/250Hz/194Hz 等细节参数，保留 MP+ridge LS+lag-1 多普勒公式与低精度→能量门论证；W_obs=8 保留（§III-I 有引用）。
- §III-C Analytic extrapolation：恢复 V6 短版；其中"α̂_l 一阶 AR"从句与贡献2/§III-C引子/§III-I 的 constant-magnitude 表述冲突，按一致性原则未恢复该从句（用户知情待确认）。
- 清理用户删句遗留的行尾空格 2 处。
- 编译：0 错误 / 0 Overfull / 0 未定义引用，15 页；两副本一致。
