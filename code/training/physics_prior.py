# -*- coding: utf-8 -*-
"""
physics_prior.py — OP-CEP 物理注入模块（W4，v1.2.1 §3.2）

两阶段构造物理源先验 μ_phy：
  ① 粗估计：历史窗各时隙导频观测 → 时延网格匹配滤波 → top-L 多径参数 (τ_l, α_l(t))，
     跨时隙相位 lag-1 估计多普勒 ν_l（轻量 ESPRIT 替代）；
  ② 解析外推：τ_l 恒定、ν_l 线性相位、α_l 保持末值（慢变），覆盖整个预测窗：
     μ[j][k] = Σ_l α_l(T_last) · e^{j2π ν_l (j+1) T_slot} · e^{-j2π k Δf τ_l}
能量门控：粗拟合残差 SNR 低于阈值时 μ 收缩到 0（退回数据驱动先验，§3.2 能量门控）。
"""

import numpy as np


def delay_profile(y: np.ndarray, mask: np.ndarray, scs: float,
                  tau_grid: np.ndarray) -> np.ndarray:
    """时延网格匹配滤波：profile(g) = |Σ_{p∈P} y[p]·e^{+j2π p·Δf·τ_g}|²。y 为单时隙观测。"""
    p_idx = np.where(mask)[0]
    if len(p_idx) == 0:
        return np.zeros(len(tau_grid))
    E = np.exp(1j * 2 * np.pi * scs * np.outer(p_idx, tau_grid))   # (Np, G)
    prof = np.abs(y[p_idx] @ E) ** 2
    return prof


def pick_peaks(prof: np.ndarray, tau_grid: np.ndarray, L: int,
               min_sep: int = 3) -> np.ndarray:
    """贪心 top-L 峰值（最小间隔 min_sep 个网格点）。返回峰值下标。"""
    prof = prof.copy()
    peaks = []
    for _ in range(L):
        g = int(np.argmax(prof))
        if prof[g] <= 0:
            break
        peaks.append(g)
        lo, hi = max(0, g - min_sep), min(len(prof), g + min_sep + 1)
        prof[lo:hi] = 0.0
    return np.array(peaks, dtype=int)


def coarse_paths(Y_hist: np.ndarray, M_hist: np.ndarray, nc: int, scs: float,
                 n_paths: int = 6, tau_max: float = 2.13e-6, grid_mult: int = 4):
    """阶段①：从历史窗导频观测提取多径参数时间序列。

    Y_hist: (W, Nc) 复观测（非导频位置为 0）；M_hist: (W, Nc) bool。
    返回 tau_l (L,)、alpha (L, W)、nu_l (L,)（多普勒 Hz）、tau_grid。
    """
    W = Y_hist.shape[0]
    tau_grid = np.linspace(0, tau_max, nc * grid_mult)
    # 用能量最强的一个历史时隙，匹配追踪（CLEAN 式逐径减除）选 τ_l——
    # 避免共线延迟列（LS 爆炸）与纯相关的幅度低估（全门控），见 README 两轮失败记录
    energy = [np.abs(Y_hist[j][M_hist[j]]).sum() for j in range(W)]
    j0 = int(np.argmax(energy))
    p0 = np.where(M_hist[j0])[0]
    E0 = np.exp(-1j * 2 * np.pi * scs * np.outer(p0, tau_grid))       # (Np, G)
    resid = Y_hist[j0][p0].copy()
    peaks = []
    for _ in range(n_paths):
        g = int(np.argmax(np.abs(E0.conj().T @ resid)))
        e_g = E0[:, g]
        a = (e_g.conj() @ resid) / (e_g.conj() @ e_g)                 # 该径增益
        resid = resid - a * e_g                                        # 减除后再找下一径
        peaks.append(g)
    L = len(peaks)
    tau_l = tau_grid[peaks]
    # 每个时隙在固定延迟集上做岭正则 LS 求 α_l(t)（δ 按列能量比例，兼顾稳定与幅度）
    alpha = np.zeros((L, W), dtype=np.complex128)
    for j in range(W):
        p_idx = np.where(M_hist[j])[0]
        Ej = np.exp(-1j * 2 * np.pi * scs * np.outer(p_idx, tau_l))   # (Np, L)
        G = Ej.conj().T @ Ej
        delta = 0.05 * np.mean(np.diag(G))
        alpha[:, j] = np.linalg.solve(G + delta * np.eye(L),
                                      Ej.conj().T @ Y_hist[j][p_idx])
    # 路径总功率约束：Σ|α_l|² 不超过导频观测信号功率（防增益膨胀，保险丝）
    p_ref = np.where(M_hist[-1])[0]
    sig_pow = np.mean(np.abs(Y_hist[-1][p_ref]) ** 2)
    tot = np.sum(np.abs(alpha[:, -1]) ** 2) + 1e-12
    if tot > sig_pow:
        alpha *= np.sqrt(sig_pow / tot)
    # lag-1 相位斜率估计多普勒 ν_l（轻量 ESPRIT 替代）
    numer = (alpha[:, 1:] * np.conj(alpha[:, :-1])).sum(axis=1)
    nu_l = np.angle(numer) / (2 * np.pi)                              # 周/时隙
    return tau_l, alpha, nu_l, tau_grid


def extrapolate_mu(tau_l: np.ndarray, alpha_last: np.ndarray, nu_cyc: np.ndarray,
                   K: int, nc: int, scs: float) -> np.ndarray:
    """阶段②：解析外推 μ_phy，覆盖当前+未来 K 步。nu_cyc 单位：周/时隙。

    返回 (K+1, Nc) 复数：μ[0]=当前时隙锚点（j=0 不外推，α 用末值）。
    """
    L = len(tau_l)
    k = np.arange(nc)
    Phi = np.exp(-1j * 2 * np.pi * scs * np.outer(k, tau_l))          # (Nc, L)
    mu = np.empty((K + 1, nc), dtype=np.complex128)
    for j in range(K + 1):
        gains = alpha_last * np.exp(1j * 2 * np.pi * nu_cyc * j)
        mu[j] = Phi @ gains
    return mu


def fit_quality(y: np.ndarray, mask: np.ndarray, mu0: np.ndarray) -> float:
    """能量门控依据：μ[0] 对当前导频的拟合 SNR（dB）。"""
    p = np.where(mask)[0]
    resid = y[p] - mu0[p]
    sig = np.mean(np.abs(mu0[p]) ** 2) + 1e-12
    return 10 * np.log10(sig / (np.mean(np.abs(resid) ** 2) + 1e-12))


def physics_prior_fast(Y_hist, mask, K, nc, scs, n_paths=6, gate_db=5.0,
                       tau_max=2.13e-6, grid_mult=4):
    """向量化版（数据管线用）：历史窗共享同一导频 mask（固定图样假设，符合实际系统），
    所有时隙的延迟剖面/增益投影一次矩阵乘完成。约 1–2 ms/窗（原逐槽循环 19 ms）。

    Y_hist: (W, Nc) 复观测（非导频位置为 0）；mask: (Nc,) bool，全窗共享。
    返回 (μ_phy (K+1,Nc), quality_db, gated)。
    """
    W = Y_hist.shape[0]
    p_idx = np.where(mask)[0]
    tau_grid = np.linspace(0, tau_max, nc * grid_mult)
    E = np.exp(-1j * 2 * np.pi * scs * np.outer(p_idx, tau_grid))   # (Np, G)
    Ec = np.conj(E)
    Yp = Y_hist[:, p_idx]                                           # (W, Np)
    prof = np.abs(Yp @ Ec) ** 2                                     # (W, G) 一次完成
    # 匹配追踪选 τ_l（最强时隙）
    j0 = int(np.argmax(np.abs(Yp).sum(1)))
    resid = Yp[j0].copy()
    peaks = []
    for _ in range(n_paths):
        g = int(np.argmax(np.abs(Ec.T @ resid)))
        e_g = E[:, g]
        a = (e_g.conj() @ resid) / (e_g.conj() @ e_g)
        resid = resid - a * e_g
        peaks.append(g)
    L = len(peaks)
    tau_l = tau_grid[peaks]
    Es = E[:, peaks]                                                # (Np, L)
    G = Es.conj().T @ Es
    delta = 0.05 * np.mean(np.diag(G))
    Ginv = np.linalg.inv(G + delta * np.eye(L))
    alpha = Ginv @ (Es.conj().T @ Yp.T)                             # (L, W) 一次解出
    # 路径总功率约束（保险丝）
    sig_pow = np.mean(np.abs(Yp[-1]) ** 2)
    tot = np.sum(np.abs(alpha[:, -1]) ** 2) + 1e-12
    if tot > sig_pow:
        alpha *= np.sqrt(sig_pow / tot)
    # lag-1 多普勒 + 解析外推
    nu_cyc = np.angle((alpha[:, 1:] * np.conj(alpha[:, :-1])).sum(1)) / (2 * np.pi)
    k = np.arange(nc)
    Phi = np.exp(-1j * 2 * np.pi * scs * np.outer(k, tau_l))        # (Nc, L)
    jj = np.arange(K + 1)[:, None]
    gains = alpha[:, -1][None, :] * np.exp(1j * 2 * np.pi * nu_cyc[None, :] * jj)
    mu = gains @ Phi.T                                              # (K+1, Nc)
    q = fit_quality(Y_hist[-1], mask, mu[0])
    if q < gate_db:
        return np.zeros_like(mu), q, True
    scale = np.sqrt(np.mean(np.abs(Yp[-1]) ** 2)
                    / (np.mean(np.abs(mu[0][p_idx]) ** 2) + 1e-12))
    return mu * scale, q, False


def physics_prior(Y_hist, M_hist, K, nc, scs, n_paths=6, gate_db=5.0):
    """一站式：历史窗观测 → (μ_phy, quality_db, gated)。

    μ_phy: (K+1, Nc) 复数；gated=True 表示触发门控（μ 已收缩为 0）。
    """
    tau_l, alpha, nu_cyc, _ = coarse_paths(Y_hist, M_hist, nc, scs, n_paths)
    mu = extrapolate_mu(tau_l, alpha[:, -1], nu_cyc, K, nc, scs)
    q = fit_quality(Y_hist[-1], M_hist[-1], mu[0])
    if q < gate_db:
        return np.zeros_like(mu), q, True
    # 能量校准：μ[0] 功率归一到导频观测功率量级（防尺度漂移）
    p = np.where(M_hist[-1])[0]
    scale = np.sqrt(np.mean(np.abs(Y_hist[-1][p]) ** 2)
                    / (np.mean(np.abs(mu[0][p]) ** 2) + 1e-12))
    return mu * scale, q, False
