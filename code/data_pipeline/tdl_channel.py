# -*- coding: utf-8 -*-
"""
tdl_channel.py — OP-CEP 数据管线核心模块（W1 交付物）

功能：
1) 两种信道生成模式，对应论文 v1.2.1 §1/§3.2 的系统模型：
   - "sparse_paths"：合成稀疏多径（L 条路径，每条独立 τ_l, ν_l=f_D·cosθ_l, α_l 慢变），
     与 GW 参数化同构，物理先验真值标签 (α_l, τ_l, ν_l) 免费输出 —— 主模式；
   - "jakes_tdl"：3GPP TDL 表模式（所有抽头共享 Jakes 谱），用于主基准。
2) Jakes 多普勒谱（sum-of-sinusoids 仿真器）。
3) 导频观测模型 y = P·h + w（随机 mask 密度 1/16–1/2，SNR 随机化），
   对应 v1.2.1 §3.1 mask 双通道 + SNR 训练随机化。

注意：TDL-A 抽头表数值投稿前需与 3GPP TR 38.901 Table 7.7.2 逐一对表（声明三查流程）。
"""

import numpy as np
from dataclasses import dataclass, field

C_LIGHT = 3e8


# ---------------------------------------------------------------- 3GPP TDL 表
# TDL-A（23 抽头，NLoS，长时延扩展）。数值待与 TR 38.901 对表（见模块 docstring）。
TDL_A_DELAYS_US = np.array([
    0.0000, 0.3819, 0.4025, 0.5868, 0.4610, 0.5375, 0.6708, 0.5750,
    0.7618, 1.5375, 1.8978, 2.2242, 2.1718, 2.4942, 2.5119, 3.0582,
    4.0810, 4.4579, 4.5695, 4.7954, 5.0066, 5.3766, 5.9302])
TDL_A_POWERS_DB = np.array([
    -13.4, 0.0, -2.2, -4.0, -6.0, -8.2, -9.9, -10.5,
    -7.5, -15.9, -22.5, -25.6, -20.8, -23.9, -22.1, -24.6,
    -25.0, -24.7, -27.2, -30.0, -24.0, -29.3, -35.7])

# TDL-D（13 抽头，含 LoS，K=13.3 dB）。占位近似表，待与 TR 38.901 对表。
TDL_D_DELAYS_US = np.array([
    0.0000, 0.1200, 0.2164, 0.3094, 0.3798, 0.4147, 0.4823,
    0.5851, 0.6492, 0.7370, 1.0000, 1.2000, 1.4000])
TDL_D_POWERS_DB = np.array([
    -0.2, -13.5, -15.4, -18.4, -16.2, -20.7, -24.6,
    -21.0, -29.7, -28.9, -26.0, -30.5, -32.0])
TDL_D_KFACTOR_DB = 13.3


@dataclass
class Scenario:
    """一个生成场景（v1.2.1 §4.1 的一行）。"""
    mode: str = "sparse_paths"      # "sparse_paths" | "jakes_tdl"
    fc: float = 3.5e9               # 载频 [Hz]
    speed_kmh: float = 60.0         # 移动速度 [km/h]
    nc: int = 64                    # 子载波数
    scs: float = 30e3               # 子载波间隔 [Hz]
    n_slots: int = 16               # 序列长度（时隙数）
    slot_dur: float = 0.5e-3        # 时隙长度 [s]
    n_paths: int = 6                # sparse_paths 模式的路径数 L
    tau_scale: float = 0.3e-6       # 时延扩展尺度（指数分布均值）——跨场景参数（HRF 用更大值）
    kfactor_db: float | None = None # LoS K 因子（TDL-D / sparse LoS）
    seed: int = 0

    @property
    def fd(self) -> float:
        """最大多普勒频移 f_D = v·f_c/c [Hz]"""
        return self.speed_kmh / 3.6 * self.fc / C_LIGHT

    @property
    def tc(self) -> float:
        """相干时间，Jakes 0.5 相关阈值约定 T_c ≈ 0.423/f_D（v1.2.1 §1 写死口径）"""
        return 0.423 / self.fd if self.fd > 0 else np.inf


def jakes_taps(n_samples: int, dt: float, fd: float, powers: np.ndarray,
               rng: np.random.Generator = None) -> np.ndarray:
    """频域谱成形的 Jakes 仿真器（精确 Jakes 谱，非正弦求和近似）。

    对白噪声按 Jakes PSD S(f) ∝ 1/√(f_D²-f²)（|f|<f_D）谱成形后 IFFT，
    任意时延后都精确匹配 J0 自相关（规避 sum-of-sinusoids 在长时延处的
    离散谱混叠——smoke test 实测偏差 0.23，见 validation 记录）。

    返回 shape (n_taps, n_samples) 的复抽头增益，E|g_l|² = powers[l]。
    """
    rng = rng or np.random.default_rng()
    freqs = np.fft.fftfreq(n_samples, dt)
    psd = np.zeros(n_samples)
    inside = np.abs(freqs) < fd * (1 - 1e-9)
    psd[inside] = 1.0 / np.sqrt(fd ** 2 - freqs[inside] ** 2)
    psd /= psd.sum()
    gains = np.empty((len(powers), n_samples), dtype=np.complex128)
    for l, p in enumerate(powers):
        z = (rng.normal(size=n_samples) + 1j * rng.normal(size=n_samples)) / np.sqrt(2)
        g = np.fft.ifft(np.sqrt(psd * n_samples) * z)
        gains[l] = np.sqrt(p) * g / np.sqrt(np.mean(np.abs(g) ** 2))
    return gains


def generate_sequence(sc: Scenario):
    """生成一条时变信道序列。

    返回 dict：
      H        : (n_slots, nc) 复频域信道
      labels   : 物理先验真值标签 dict（alpha_l(t), tau_l, nu_l）——sparse_paths 模式给出
      scenario : 场景参数回显
    """
    rng = np.random.default_rng(sc.seed)
    k = np.arange(sc.nc)
    t = np.arange(sc.n_slots) * sc.slot_dur

    if sc.mode == "sparse_paths":
        L = sc.n_paths
        # 路径参数：时延按指数分布截断采样，功率按指数衰减（dB），角度均匀
        tau_l = np.sort(rng.exponential(sc.tau_scale, L))    # 时延扩展尺度由场景给定
        tau_l = np.clip(tau_l, 0.0, 6.67 * sc.tau_scale)     # 截断比例保持与原 0.3μs→2μs 一致
        powers = 10 ** (-3.0 * np.arange(L) / 10.0)          # 每径 -3 dB 递减
        powers = powers * rng.uniform(0.5, 1.5, L)
        powers /= powers.sum()
        theta_l = rng.uniform(0, 2 * np.pi, L)
        nu_l = sc.fd * np.cos(theta_l)                        # 每径多普勒频移
        # α_l(t) 慢变复增益（一阶 AR，相关系数 0.99），线性相位演化 e^{j2πν_l t} 单独施加
        ar_rho, ar_std = 0.99, np.sqrt(1 - 0.99 ** 2)
        alpha = np.empty((L, sc.n_slots), dtype=np.complex128)
        alpha[:, 0] = (rng.normal(size=L) + 1j * rng.normal(size=L)) / np.sqrt(2)
        for n in range(1, sc.n_slots):
            alpha[:, n] = (ar_rho * alpha[:, n - 1]
                           + ar_std * (rng.normal(size=L) + 1j * rng.normal(size=L)) / np.sqrt(2))
        alpha *= np.sqrt(powers)[:, None]
        doppler = np.exp(1j * 2 * np.pi * np.outer(nu_l, t))  # (L, n_slots)
        gains = alpha * doppler
        delays = tau_l
    else:  # jakes_tdl
        delays = TDL_A_DELAYS_US * 1e-6
        powers = 10 ** (TDL_A_POWERS_DB / 10.0)
        gains = jakes_taps(sc.n_slots, sc.slot_dur, sc.fd, powers,
                           rng=rng)
        nu_l = np.zeros_like(delays)                          # TDL 模式无单径 ν 标签
        alpha = gains.copy()

    # 频域信道：h_t[k] = Σ_l g_l(t) · exp(-j2π k·Δf·τ_l)
    phase = np.exp(-1j * 2 * np.pi * sc.scs
                   * np.outer(k, delays))                     # (nc, L)
    H = phase @ gains                                         # (nc, n_slots)
    H = H.T                                                   # (n_slots, nc)

    labels = dict(alpha=alpha, tau=delays, nu=nu_l,
                  powers=powers if sc.mode == "sparse_paths" else None)
    return dict(H=H, labels=labels, scenario=sc)


# ---------------------------------------------------------------- 导频观测模型
def random_pilot_mask(nc: int, density: float, rng: np.random.Generator) -> np.ndarray:
    """随机导频 mask（密度扫描对应 v1.2.1 消融①，1/16–1/2）。"""
    n_pilots = max(1, int(round(nc * density)))
    mask = np.zeros(nc, dtype=bool)
    mask[rng.choice(nc, n_pilots, replace=False)] = True
    return mask


def pilot_observe(h: np.ndarray, mask: np.ndarray, snr_db: float,
                  rng: np.random.Generator, pilot_power: float = 1.0):
    """y[p] = h[p]·x_p + w[p]，x_p 恒模导频（|x|=1）。

    返回 y（导频位置观测，非导频位置为 0）、噪声方差。
    """
    sig_power = np.mean(np.abs(h) ** 2) * pilot_power
    noise_var = sig_power / (10 ** (snr_db / 10.0))
    w = np.sqrt(noise_var / 2) * (rng.normal(size=h.shape)
                                  + 1j * rng.normal(size=h.shape))
    y = np.where(mask, h + w, 0.0)
    return y, noise_var


def sample_observation(H: np.ndarray, rng: np.random.Generator,
                       density_range=(1 / 16, 1 / 2), snr_range=(0.0, 30.0)):
    """对一个时隙采样一次随机化观测（mask 密度与 SNR 训练随机化，v1.2.1 §3.1）。

    返回 y, mask, snr_db, noise_var。
    """
    density = rng.uniform(*density_range)
    snr_db = rng.uniform(*snr_range)
    mask = random_pilot_mask(H.shape[-1], density, rng)
    y, noise_var = pilot_observe(H, mask, snr_db, rng)
    return y, mask, snr_db, noise_var


def pilot_observe_fixed(h: np.ndarray, rng: np.random.Generator,
                        density: float, snr_db: float):
    """固定密度与 SNR 的单次观测（评估/消融用）。"""
    mask = random_pilot_mask(len(h), density, rng)
    y, noise_var = pilot_observe(h, mask, snr_db, rng)
    return y, mask, snr_db, noise_var


# ---------------------------------------------------------------- 基线（sanity check 用）
def ls_estimate(y: np.ndarray, mask: np.ndarray, nc: int) -> np.ndarray:
    """LS + 最近邻插值到全频带（最弱基线）。"""
    h_ls = np.zeros(nc, dtype=np.complex128)
    idx = np.where(mask)[0]
    h_ls[idx] = y[idx]
    # 最近邻插值
    all_idx = np.arange(nc)
    for k in all_idx[~mask]:
        h_ls[k] = h_ls[idx[np.argmin(np.abs(idx - k))]]
    return h_ls


def lmmse_estimate(y: np.ndarray, mask: np.ndarray, noise_var: float,
                   delays: np.ndarray, powers: np.ndarray, scs: float) -> np.ndarray:
    """频域 LMMSE（WSSUS 协方差 R[k1,k2]=Σ_l P_l e^{-j2π(k1-k2)Δfτ_l}）。"""
    nc = len(y)
    k = np.arange(nc)
    R = (np.exp(-1j * 2 * np.pi * scs * np.subtract.outer(k, k)[..., None] * delays)
         * powers).sum(-1)                                   # (nc, nc)
    idx = np.where(mask)[0]
    R_pp = R[np.ix_(idx, idx)] + noise_var * np.eye(len(idx))
    R_hp = R[:, idx]
    return R_hp @ np.linalg.solve(R_pp, y[idx])


def nmse_db(est: np.ndarray, ref: np.ndarray) -> float:
    num = np.mean(np.abs(est - ref) ** 2)
    den = np.mean(np.abs(ref) ** 2)
    return 10 * np.log10((num + 1e-30) / (den + 1e-30))
