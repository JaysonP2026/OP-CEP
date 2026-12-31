# -*- coding: utf-8 -*-
"""
opcep_active_pilot.py — 不确定性驱动的主动导频调度（v1.2.1 §4.2 核心实验）

因果设计（R1#8 口径）：两种触发机制在同一协议下扫阈值，只有把收益归因于
"更好的后验"才算数。为隔离**触发质量**与误差传播，本冒烟版统一用 genie 历史窗
（论文版再放松为估计历史，单列消融）。
  A. OP-CEP 触发：上一导频点的集成预测（M=4 校正后样本）在 age 步前的 σ̂ > θ → 发导频；
  B. 经典对照：LMMSE（指数 PDP 假定统计，免真值统计）+ 逐子载波 AR(1) 卡尔曼，
     innovation 方差 S=P+R > θ → 发导频（v1 的纯逐子载波 KF 无法插频，已废弃）。
协议：30 km/h（T_c≈4.4ms，K_max≈8，预测有价值）；导频槽估计、非导频槽用 ≤K 步预测。
"""

import os
import sys
from pathlib import Path

import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "data_pipeline"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from tdl_channel import Scenario, generate_sequence, random_pilot_mask, pilot_observe, nmse_db  # noqa: E402
from physics_prior import physics_prior_fast  # noqa: E402
from opcep_temporal import TemporalUNet, NC, K_PRED, W_HIST  # noqa: E402
from opcep_correct import CorrNet, build_resid, mask_channels  # noqa: E402

KP1 = K_PRED + 1
W_OBS = 8                   # 物理先验历史窗（GRU 用其末 W_HIST=4）
DEV = "cuda" if torch.cuda.is_available() else "cpu"
M_UNC = 4
X0_STD = 0.5
SNR = float(os.environ.get("AP_SNR", "20"))     # 低 SNR 是 OP-CEP 后验的优势工况
DENSITY = 0.25
SCS = 30e3
SPEED = 30.0          # 30 km/h：T_c≈4.4ms，K_max≈8，预测有真实价值


def calib_r_meas(rng, n=60):
    """实测当前 SNR 下 LMMSE 平均误差方差（KF 量测噪声标定，随 SNR 自适应）。"""
    errs = []
    for _ in range(n):
        sc = Scenario(mode="sparse_paths", fc=3.5e9, speed_kmh=SPEED, nc=NC, scs=SCS,
                      n_slots=12, slot_dur=0.5e-3, n_paths=6, seed=int(rng.integers(1e9)))
        H = generate_sequence(sc)["H"]
        t = int(rng.integers(4, 12))
        mask = random_pilot_mask(NC, DENSITY, rng)
        y, nv = pilot_observe(H[t], mask, SNR, rng)
        est = lmmse_exp_pdp(y, mask, nv)
        errs.append(np.mean(np.abs(est - H[t]) ** 2))
    return float(np.mean(errs))


def load_model(ckpt=os.environ.get("AP_CKPT", "checkpoints/opcep_corr_smoke.pt")):
    c = torch.load(ckpt, map_location=DEV)
    model = TemporalUNet().to(DEV); model.load_state_dict(c["model"]); model.eval()
    corr = CorrNet(KP1, NC).to(DEV); corr.load_state_dict(c["corr"]); corr.eval()
    return model, corr


def lmmse_exp_pdp(y, mask, noise_var, nc=NC, scs=SCS, tau_rms=0.3e-6):
    """指数 PDP 假定统计的 LMMSE（经典基线，免真值统计）。"""
    k = np.arange(nc)
    dk = np.subtract.outer(k, k)
    R = 1.0 / (1 + 1j * 2 * np.pi * scs * tau_rms * dk)      # 指数 PDP 频域相关
    idx = np.where(mask)[0]
    R_pp = R[np.ix_(idx, idx)] + noise_var * np.eye(len(idx))
    return R[:, idx] @ np.linalg.solve(R_pp, y[idx])


@torch.no_grad()
def opcep_estimate(model, corr, hist_true, y, mask, gen):
    """历史窗（genie，8 槽：GRU 用最后 4、物理先验用全部 8）+ 当前导频 →
    联合向量后验样本均值与逐时隙集成标准差。"""
    rng = np.random.default_rng()
    Yh = np.zeros((8, NC), dtype=np.complex128)
    for j in range(8):
        Yh[j], _ = pilot_observe(hist_true[-8 + j], mask, SNR, rng)
    mu, _, _ = physics_prior_fast(Yh, mask, K_PRED, NC, SCS)
    cond_np = np.tile(np.concatenate([np.stack([y.real, y.imag]),
                                      mask[None].astype(np.float32)]), (KP1, 1))
    C = torch.from_numpy(cond_np[None]).float().to(DEV)
    hg = hist_true[-W_HIST:]
    H = torch.from_numpy(np.concatenate([hg.real, hg.imag], -1)[None]).float().to(DEV)
    MU = torch.from_numpy(np.stack([mu.real, mu.imag], 1).reshape(1, KP1 * 2, NC)).float().to(DEV)
    hemb = model.encode_hist(H)
    outs = []
    for _ in range(M_UNC):
        noise = torch.randn(1, KP1 * 2, NC, device=DEV, generator=gen) / np.sqrt(2)
        x0 = MU + X0_STD * noise
        x = x0 + model(x0, torch.zeros(1, device=DEV), torch.ones(1, device=DEV), C, hemb)
        x = x + corr(x, build_resid(x, C, KP1), mask_channels(C, KP1))
        outs.append(x.reshape(KP1, 2, NC).cpu().numpy())
    s = np.stack(outs)[:, :, 0] + 1j * np.stack(outs)[:, :, 1]
    return s.mean(0), s.std(0).mean(-1)                       # (KP1,Nc), (KP1,)


class KalmanLMMSE:
    """LMMSE 量测 + 逐子载波 AR(1) KF（经典对照）。"""

    def __init__(self, nc, rho, r_meas):
        self.rho, self.q, self.r = rho, 1 - abs(rho) ** 2, r_meas
        self.x = np.zeros(nc, dtype=np.complex128)
        self.P = np.ones(nc)

    def predict(self):
        self.x = self.rho * self.x
        self.P = abs(self.rho) ** 2 * self.P + self.q

    def update(self, z):
        K = self.P / (self.P + self.r)
        self.x = self.x + K * (z - self.x)
        self.P = (1 - K) * self.P

    def innov(self):
        return float((self.P + self.r).mean())


def run_episode(H, trigger, theta, model=None, corr=None, gen=None, rho=0.985, r_meas=2.5e-3):
    T = H.shape[0]
    n_pilot, errs = 0, []
    last_out, last_std, last_t = None, None, -10 ** 9
    kf = KalmanLMMSE(NC, rho, r_meas) if trigger == "kalman" else None
    for t in range(W_OBS, T):
        age = t - last_t
        if trigger == "opcep":
            unc = last_std[min(age, K_PRED)] if last_out is not None else np.inf
        else:
            kf.predict()
            unc = kf.innov()
        send = (unc > theta) or (age > K_PRED) or (last_out is None)
        if send:
            mask = random_pilot_mask(NC, DENSITY, np.random.default_rng())
            y, nv = pilot_observe(H[t], mask, SNR, np.random.default_rng())
            if trigger == "opcep":
                last_out, last_std = opcep_estimate(model, corr, H[max(0, t - 8):t], y, mask, gen)
                h_hat = last_out[0]
            else:
                h_lm = lmmse_exp_pdp(y, mask, nv)
                kf.update(h_lm)
                last_out = True
                h_hat = kf.x
            last_t = t
            n_pilot += 1
        else:
            h_hat = last_out[min(age, K_PRED)] if trigger == "opcep" else kf.x
        errs.append(nmse_db(h_hat, H[t]))
    return n_pilot, errs


def main():
    model, corr = load_model()
    gen = torch.Generator(device=DEV).manual_seed(99)
    rng = np.random.default_rng(99)
    N_EP, T_LEN = int(os.environ.get("AP_NEP", "48")), 48
    # ρ 实测（当前速度，统一口径：不再硬编码）
    num, den = 0j, 0.0
    for _ in range(20):
        scr = Scenario(mode="sparse_paths", fc=3.5e9, speed_kmh=SPEED, nc=NC, scs=SCS,
                       n_slots=64, slot_dur=0.5e-3, n_paths=6, seed=int(rng.integers(1e9)))
        Hr = generate_sequence(scr)["H"]
        num += np.sum(Hr[1:] * np.conj(Hr[:-1])); den += np.sum(np.abs(Hr[:-1]) ** 2)
    rho_meas = num / den
    print(f"[calib] 实测 ρ={rho_meas:.4f}（|ρ|={abs(rho_meas):.4f}，{SPEED:.0f} km/h）")
    seqs = []
    for i in range(N_EP):
        sc = Scenario(mode="sparse_paths", fc=3.5e9, speed_kmh=SPEED, nc=NC, scs=SCS,
                      n_slots=T_LEN, slot_dur=0.5e-3, n_paths=6, seed=int(rng.integers(1e9)))
        seqs.append(generate_sequence(sc)["H"])
    print(f"[data] {N_EP}×{T_LEN} 时隙 @ {SPEED} km/h（T_c≈4.4ms，K_max≈8）")

    r_meas = calib_r_meas(rng)
    print(f"[calib] SNR={SNR:.0f} dB  实测 LMMSE 误差方差 r_meas={r_meas:.2e}")

    curves = {}
    for trigger, thetas in [("kalman", [0.02, 0.05, 0.12, 0.3, 0.8]),
                            ("opcep", [0.03, 0.06, 0.1, 0.18, 0.35])]:
        pts = []
        for th in thetas:
            n_p, errs = 0, []
            for H in seqs:
                p, e = run_episode(H, trigger, th, model=model, corr=corr, gen=gen,
                                   rho=rho_meas, r_meas=r_meas)
                n_p += p; errs += e
            rate = n_p / (N_EP * (T_LEN - W_OBS))
            pts.append((rate, np.mean(errs)))
            print(f"[{trigger}] θ={th:<5} 导频率={rate:.2f}  平均NMSE={np.mean(errs):.2f} dB")
        curves[trigger] = np.array(pts)

    pts = []
    for period in [1, 2, 4]:
        errs = []
        for H in seqs:
            last_out, last_t = None, -10 ** 9
            for t in range(W_OBS, T_LEN):
                if (t - W_OBS) % period == 0:
                    mask = random_pilot_mask(NC, DENSITY, np.random.default_rng())
                    y, _ = pilot_observe(H[t], mask, SNR, np.random.default_rng())
                    last_out, _ = opcep_estimate(model, corr, H[t - W_OBS:t], y, mask, gen)
                    last_t = t
                errs.append(nmse_db(last_out[min(t - last_t, K_PRED)], H[t]))
        pts.append((1 / period, np.mean(errs)))
        print(f"[periodic] 1/{period}  导频率={1/period:.2f}  平均NMSE={np.mean(errs):.2f} dB")
    curves["periodic"] = np.array(pts)

    fig, ax = plt.subplots(figsize=(6, 4.2))
    for name, mk, lb in [("opcep", "o-", "OP-CEP posterior trigger"),
                         ("kalman", "s--", "Kalman+LMMSE innovation"),
                         ("periodic", "^:", "periodic")]:
        c = curves[name]
        ax.plot(c[:, 0], c[:, 1], mk, label=lb)
    ax.set(xlabel="pilot rate", ylabel="avg NMSE [dB]",
           title=f"active pilot scheduling ({SPEED:.0f} km/h, SNR {SNR:.0f} dB)")
    ax.grid(alpha=.3); ax.legend()
    fig.tight_layout(); fig.savefig(f"active_pilot_snr{SNR:.0f}.png", dpi=130)
    print(f"[fig] active_pilot_snr{SNR:.0f}.png saved")

    # 磁盘工件（评审 P1#2）：曲线数据落盘
    import json
    Path("results").mkdir(exist_ok=True)
    payload = {"snr": SNR, "n_episodes": N_EP, "t_len": T_LEN, "speed_kmh": SPEED,
               "rho_meas": [float(rho_meas.real), float(rho_meas.imag)],
               "r_meas": r_meas,
               "curves": {k: [[round(float(r), 4), round(float(v), 4)] for r, v in pts]
                          for k, pts in curves.items()}}
    with open(f"results/active_pilot_snr{SNR:.0f}.json", "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=1)
    print(f"[save] results/active_pilot_snr{SNR:.0f}.json")


if __name__ == "__main__":
    main()
