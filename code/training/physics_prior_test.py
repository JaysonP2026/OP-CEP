# -*- coding: utf-8 -*-
"""
physics_prior_test.py — μ_phy 独立验证（接入训练前的门检）

判据：纯经典参数外推 μ_phy 的逐 horizon NMSE 应明显优于 persistence（老化下界），
否则物理先验没有信息量，接入训练无意义。同时报告能量门控触发率。
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "data_pipeline"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from tdl_channel import (Scenario, generate_sequence, random_pilot_mask,
                         pilot_observe, nmse_db)
from physics_prior import physics_prior

NC, SCS, W, K = 64, 30e3, 8, 3
rng = np.random.default_rng(11)

for speed in [30, 60, 120]:
    res_mu = [[] for _ in range(K + 1)]
    res_pers = [[] for _ in range(K + 1)]
    qs, gated = [], 0
    n_seq = 120
    for i in range(n_seq):
        sc = Scenario(mode="sparse_paths", fc=3.5e9, speed_kmh=speed, nc=NC,
                      scs=SCS, n_slots=32, slot_dur=0.5e-3, n_paths=6,
                      seed=int(rng.integers(1e9)))
        H = generate_sequence(sc)["H"]
        s = int(rng.integers(W, 32 - K))
        # 历史窗每个时隙都有导频观测（密度 1/4，SNR=20）
        Y_hist = np.zeros((W, NC), dtype=np.complex128)
        M_hist = np.zeros((W, NC), dtype=bool)
        for j in range(W):
            M_hist[j] = random_pilot_mask(NC, 0.25, rng)
            Y_hist[j], _ = pilot_observe(H[s - W + j], M_hist[j], 20.0, rng)
        mu, q, g = physics_prior(Y_hist, M_hist, K, NC, SCS)
        qs.append(q); gated += int(g)
        for k in range(K + 1):
            res_mu[k].append(nmse_db(mu[k], H[s + k]))
            res_pers[k].append(nmse_db(H[s], H[s + k]))
    print(f"--- {speed} km/h ---  门控触发率 {gated}/{n_seq} "
          f"({100*gated/n_seq:.0f}%), 拟合质量 q 中位 {np.median(qs):.1f} dB")
    print("horizon | μ_phy NMSE | persistence")
    for k in range(K + 1):
        print(f"  k={k}  | {np.mean(res_mu[k]):8.2f} | {np.mean(res_pers[k]):8.2f}")
