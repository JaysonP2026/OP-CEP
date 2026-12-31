# -*- coding: utf-8 -*-
"""
smoke_test.py — 数据管线验证（对应 v1.2.1 W1：主训练管线前置验证）

验证 4 件事：
1. Jakes 自相关：生成序列的时域自相关 ≈ J0(2π f_D τ)（理论曲线对照）；
2. 基线 sanity：LMMSE 显著优于 LS（若干 dB），说明观测模型与协方差实现正确；
3. 信道老化：NMSE-vs-age 随速度上升（论文 money figure 的数据结构可行性）；
4. 可视化：|H(t,f)| 时频图 + 导频 mask 示意。
输出：data_pipeline/validation.png + 控制台数值摘要。
"""

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.special import j0

from tdl_channel import (Scenario, generate_sequence, sample_observation,
                         pilot_observe_fixed, ls_estimate, lmmse_estimate, nmse_db)

rng = np.random.default_rng(42)
OUT = "validation.png"

# ---------------------------------------------------------------- 场景
sc = Scenario(mode="sparse_paths", fc=3.5e9, speed_kmh=60, nc=64,
              scs=30e3, n_slots=64, slot_dur=0.5e-3, n_paths=6, seed=1)
data = generate_sequence(sc)
H, labels = data["H"], data["labels"]
print(f"[场景] f_D={sc.fd:.1f} Hz, T_c={sc.tc*1e3:.2f} ms, "
      f"K_max(slot=0.5ms)={int(sc.tc//sc.slot_dur)}")
print(f"[标签] L={len(labels['tau'])} 径, tau(us)={np.round(labels['tau']*1e6,3)}, "
      f"nu(Hz)={np.round(labels['nu'],1)}")

# ---------------------------------------------------------------- 1. Jakes 自相关
sc_j = Scenario(mode="jakes_tdl", fc=3.5e9, speed_kmh=120, nc=64,
                n_slots=20000, slot_dur=50e-6, seed=2)   # 1 s 长序列压低交叉项残余
Hj = generate_sequence(sc_j)["H"]
# 64 个子载波各自服从同一 Jakes 谱，跨子载波求平均以压低单次实现方差
G = Hj / np.sqrt(np.mean(np.abs(Hj) ** 2, axis=0, keepdims=True))
lags = np.arange(0, 2000)
ac = np.empty(len(lags), dtype=np.complex128)
for i, l in enumerate(lags):
    prod = G[:-l or None] * np.conj(G[l:]) if l else np.ones_like(G)
    ac[i] = prod.mean()                      # 同时平均时间×子载波
tau = lags * sc_j.slot_dur
theory = j0(2 * np.pi * sc_j.fd * tau)
err = np.sqrt(np.mean((np.real(ac) - theory) ** 2))
print(f"[1] Jakes 自相关 RMSE vs J0 理论 = {err:.4f}  (f_D={sc_j.fd:.0f} Hz, "
      f"64 子载波×2000 样本平均)")

# ---------------------------------------------------------------- 2. LS vs LMMSE
snr_list = [0, 10, 20, 30]
res = {"LS": [], "LMMSE": []}
for snr in snr_list:
    e_ls, e_mmse = [], []
    for _ in range(200):
        s = np.random.randint(0, H.shape[0])
        y, mask, _, nv = pilot_observe_fixed(H[s], rng, density=0.25, snr_db=snr)
        e_ls.append(nmse_db(ls_estimate(y, mask, sc.nc), H[s]))
        e_mmse.append(nmse_db(lmmse_estimate(
            y, mask, nv, labels["tau"],
            np.abs(labels["alpha"][:, s]) ** 2, sc.scs), H[s]))
    res["LS"].append(np.mean(e_ls)); res["LMMSE"].append(np.mean(e_mmse))
print(f"[2] NMSE(dB) @SNR {snr_list}: LS={np.round(res['LS'],1)}, "
      f"LMMSE={np.round(res['LMMSE'],1)}")

# ---------------------------------------------------------------- 3. 老化曲线
ages = np.arange(0, 8)
speeds = [30, 60, 120]
aging = {}
for v in speeds:
    sc_v = Scenario(mode="sparse_paths", fc=3.5e9, speed_kmh=v, nc=64,
                    scs=30e3, n_slots=64, slot_dur=0.5e-3, n_paths=6, seed=3)
    Hv = generate_sequence(sc_v)["H"]
    nm = [max(nmse_db(Hv[s], Hv[s + a]), -60.0) if a == 0
          else np.mean([nmse_db(Hv[s], Hv[s + a]) for s in range(0, 40, 4)])
          for a in ages]
    aging[v] = nm
    print(f"[3] {v:>3} km/h: NMSE-vs-age(dB) = {np.round(nm,1)}")

# ---------------------------------------------------------------- 4. 绘图
fig, ax = plt.subplots(1, 4, figsize=(16, 3.6))
im = ax[0].imshow(20 * np.log10(np.abs(H.T) + 1e-6), aspect="auto", origin="lower",
                  extent=[0, sc.n_slots * sc.slot_dur * 1e3, 0, sc.nc])
ax[0].set(title="|H(t,f)| 60 km/h", xlabel="t [ms]", ylabel="subcarrier")
fig.colorbar(im, ax=ax[0])
ax[1].plot(tau * 1e3, np.real(ac), label="empirical")
ax[1].plot(tau * 1e3, theory, "--", label="J0 theory")
ax[1].set(title="Jakes autocorr (120 km/h)", xlabel="lag [ms]"); ax[1].legend()
ax[2].plot(snr_list, res["LS"], "o-", label="LS")
ax[2].plot(snr_list, res["LMMSE"], "s-", label="LMMSE")
ax[2].set(title="NMSE vs SNR (density=1/4)", xlabel="SNR [dB]", ylabel="NMSE [dB]")
ax[2].legend(); ax[2].grid(alpha=.3)
for v in speeds:
    ax[3].plot(ages * sc.slot_dur * 1e3, aging[v], "o-", label=f"{v} km/h")
ax[3].set(title="channel aging", xlabel="CSI age [ms]", ylabel="NMSE [dB]")
ax[3].legend(); ax[3].grid(alpha=.3)
fig.tight_layout(); fig.savefig(OUT, dpi=130)
print(f"[4] 图已保存: {OUT}")
