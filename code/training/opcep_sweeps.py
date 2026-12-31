# -*- coding: utf-8 -*-
"""
opcep_sweeps.py — 评审 P0 实验：主表基线行 + NMSE-vs-SNR + NMSE-vs-密度 + 2-NFE 消融

- 同条件（逐 horizon NMSE，后验均值 M=8，校正输出端）：OP-CEP 1-NFE / OP-CEP 2-NFE /
  LMMSE（指数 PDP 神谕统计）/ LMMSE+AR(ρ^k 外推) / Kalman(逐子载波 AR(1)，r_meas 实测) /
  persistence；
- ρ 用生成器实测时隙相关（genie 相关，LMMSE 同样用神谕统计，公平）；
- 全部结果落盘 results/sweeps_main.npz，图表同源（评审 #三.3 的修法）。
"""

import json
import os
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "data_pipeline"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from tdl_channel import Scenario, generate_sequence, random_pilot_mask, pilot_observe, nmse_db  # noqa: E402
from opcep_temporal import TemporalUNet, NC, K_PRED, W_HIST  # noqa: E402
from opcep_correct import CorrNet, build_resid, mask_channels  # noqa: E402
from opcep_active_pilot import lmmse_exp_pdp  # noqa: E402
from physics_prior import physics_prior_fast  # noqa: E402

KP1 = K_PRED + 1
W_OBS = 8
CKPT = os.environ.get("SWEEP_CKPT", "checkpoints/opcep_full.pt")
CAUSAL = bool(os.environ.get("SWEEP_CAUSAL"))     # 因果历史匹配评估（因果重训模型用）
OUT = Path("results"); OUT.mkdir(exist_ok=True)


def gen_windows(n_seqs, rng, snr, density, speed=60.0, n_slots=32, win_per_seq=8,
                mode="sparse_paths", causal_hist=False):
    """评估窗生成（复刻 gen_temporal_dataset 的 eval 分支，snr/density 可指定，附历史观测）。
    causal_hist=True：GRU 历史改用过去槽 LMMSE 估计（因果重训模型的匹配评估口径）。"""
    from opcep_temporal import _lmmse_exp_pdp
    ws = []
    for _ in range(n_seqs):
        sc = Scenario(mode=mode, fc=3.5e9, speed_kmh=speed, nc=NC, scs=30e3,
                      n_slots=n_slots, slot_dur=0.5e-3, n_paths=6, seed=int(rng.integers(1e9)))
        H = generate_sequence(sc)["H"]
        for _ in range(win_per_seq):
            s = int(rng.integers(W_OBS, n_slots - K_PRED))
            tgt = H[s:s + KP1]
            mask = random_pilot_mask(NC, density, rng)
            y, nv = pilot_observe(H[s], mask, snr, rng)
            mh = random_pilot_mask(NC, density, rng)
            obs_h = [pilot_observe(H[s - W_OBS + j], mh, snr, rng) for j in range(W_OBS)]
            Yh = np.stack([o[0] for o in obs_h])
            nvh = np.array([o[1] for o in obs_h])
            mu, q, _ = physics_prior_fast(Yh, mh, K_PRED, NC, 30e3)
            tgt_ri = np.stack([tgt.real, tgt.imag], 1).reshape(KP1 * 2, NC)
            ymask = np.concatenate([np.stack([y.real, y.imag]), mask[None].astype(np.float32)])
            cond = np.tile(ymask, (KP1, 1))
            if causal_hist:
                hg = np.stack([_lmmse_exp_pdp(Yh[W_OBS - W_HIST + j], mh,
                                              nvh[W_OBS - W_HIST + j])
                               for j in range(W_HIST)])
                hist = np.concatenate([hg.real, hg.imag], -1)
            else:
                hist = np.concatenate([H[s - W_HIST:s].real, H[s - W_HIST:s].imag], -1)
            ws.append(dict(tgt=tgt, tgt_ri=tgt_ri.astype(np.float32),
                           cond=cond.astype(np.float32), hist=hist.astype(np.float32),
                           mu_ri=np.stack([mu.real, mu.imag], 1).reshape(KP1 * 2, NC).astype(np.float32),
                           y=y, mask=mask, nv=nv, Yh=Yh, nvh=nvh, mh=mh))
    return ws


def measure_rho(rng, n_seqs=20, mode="sparse_paths"):
    """生成器实测时隙相关 ρ（复数）。"""
    num, den = 0j, 0.0
    for _ in range(n_seqs):
        sc = Scenario(mode=mode, fc=3.5e9, speed_kmh=60.0, nc=NC, scs=30e3,
                      n_slots=64, slot_dur=0.5e-3, n_paths=6, seed=int(rng.integers(1e9)))
        H = generate_sequence(sc)["H"]
        num += np.sum(H[1:] * np.conj(H[:-1]))
        den += np.sum(np.abs(H[:-1]) ** 2)
    return num / den


@torch.no_grad()
def opcep_eval(model, corr, ws, dev, m=8, nfe=1, use_corr=True):
    """后验均值 NMSE（逐 horizon），nfe=2 时中点法两步，use_corr=False 关校正。"""
    C = torch.from_numpy(np.stack([w["cond"] for w in ws])).float().to(dev)
    H = torch.from_numpy(np.stack([w["hist"] for w in ws])).float().to(dev)
    MU = torch.from_numpy(np.stack([w["mu_ri"] for w in ws])).float().to(dev)
    hemb = model.encode_hist(H)
    ests = []
    for _ in range(m):
        noise = torch.randn(len(C), KP1 * 2, NC, device=dev) / np.sqrt(2)
        x = MU + 0.5 * noise
        if nfe == 1:
            x = x + model(x, torch.zeros(len(C), device=dev),
                          torch.ones(len(C), device=dev), C, hemb)
        else:
            x = x + 0.5 * model(x, torch.zeros(len(C), device=dev),
                                0.5 * torch.ones(len(C), device=dev), C, hemb)
            x = x + 0.5 * model(x, 0.5 * torch.ones(len(C), device=dev),
                                torch.ones(len(C), device=dev), C, hemb)
        if use_corr:
            x = x + corr(x, build_resid(x, C, KP1), mask_channels(C, KP1))
        ests.append(x.reshape(len(C), KP1, 2, NC).cpu().numpy())
    est = np.stack(ests).mean(0)
    est_c = est[:, :, 0] + 1j * est[:, :, 1]
    return est_c


def kf_baseline(w, rho, r_meas, kpred):
    """逐子载波 AR(1) KF：历史窗 LMMSE 量测滤波 + 当前时隙 LMMSE 量测更新，再 ρ^k 外推。

    KF 的量测是 LMMSE 估计（全向量），r_meas 为其误差方差——与主动导频脚本 KalmanLMMSE 一致；
    直接喂原始 y 会把 mask 外零点当量测（评审 #六.2.1 警示的基线输入 bug 类）。
    """
    nc = NC
    x = np.zeros(nc, dtype=np.complex128)
    P = np.ones(nc)
    q = 1 - np.abs(rho) ** 2
    zs = [lmmse_exp_pdp(w["Yh"][j], w["mh"], w["nvh"][j]) for j in range(W_OBS)]
    zs.append(lmmse_exp_pdp(w["y"], w["mask"], w["nv"]))       # 当前时隙也观测（公平）
    for z in zs:
        x = rho * x; P = np.abs(rho) ** 2 * P + q
        K = P / (P + r_meas)
        x = x + K * (z - x); P = (1 - K) * P
    return np.stack([rho ** k * x for k in range(kpred + 1)])


def nmse_per_k(est_c, ws):
    return [float(np.mean([nmse_db(est_c[i, k], ws[i]["tgt"][k])
                           for i in range(len(ws))])) for k in range(KP1)]


def run_point(model, corr, dev, rng, rho, snr, density, n_seqs=30, label=""):
    ws = gen_windows(n_seqs, rng, snr, density, causal_hist=CAUSAL)
    res = {}
    # LMMSE+AR（k=0 即 LMMSE 估计；k≥1 为 ρ^k Wiener 外推）+ persistence
    lm = np.stack([lmmse_exp_pdp(w["y"], w["mask"], w["nv"]) for w in ws])
    res["LMMSE+AR"] = nmse_per_k(np.stack([lm[i][None, :].repeat(KP1, 0) *
                                           np.array([rho ** k for k in range(KP1)])[:, None]
                                           for i in range(len(ws))]), ws)
    res["persistence"] = [float(np.mean([nmse_db(ws[i]["tgt"][0], ws[i]["tgt"][k])
                                         for i in range(len(ws))])) for k in range(KP1)]
    # Kalman（r_meas 实测）
    r_meas = float(np.mean([np.mean(np.abs(lmmse_exp_pdp(w["y"], w["mask"], w["nv"])
                                                     - w["tgt"][0]) ** 2) for w in ws[:30]]))
    kf = np.stack([kf_baseline(w, rho, r_meas, K_PRED) for w in ws])
    res["Kalman"] = nmse_per_k(kf, ws)
    # OP-CEP 1-NFE / 2-NFE / 校正 OFF（同批窗口）
    res["OP-CEP-nocorr"] = nmse_per_k(opcep_eval(model, corr, ws, dev, use_corr=False), ws)
    res["OP-CEP-1NFE"] = nmse_per_k(opcep_eval(model, corr, ws, dev, nfe=1), ws)
    res["OP-CEP-2NFE"] = nmse_per_k(opcep_eval(model, corr, ws, dev, nfe=2), ws)
    print(f"[{label}] SNR={snr} d={density:.3f} N={len(ws)}")
    for m_, v in res.items():
        print(f"  {m_:14s} k0..3 = {[round(x, 2) for x in v]}")
    return res, len(ws)


def main():
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    rng = np.random.default_rng(7)
    ckpt = torch.load(CKPT, map_location=dev)
    model = TemporalUNet().to(dev); model.load_state_dict(ckpt["model"]); model.eval()
    corr = CorrNet(KP1, NC).to(dev); corr.load_state_dict(ckpt["corr"]); corr.eval()
    rho = measure_rho(rng)
    print(f"[env] device={dev}  实测 ρ = {rho:.4f} (|ρ|={abs(rho):.4f})")

    import os
    if os.environ.get("SWEEP_JAKES"):
        # jakes_tdl 稳健性单点（B 方案承诺）：主工况 SNR=20, d=1/4，信道换 Jakes 谱 TDL
        print("===== jakes_tdl 稳健性：SNR=20, d=1/4 =====")
        rho = measure_rho(rng, mode="jakes_tdl")   # 基线统计同模式实测（保持 oracle 口径）
        print(f"[env] jakes_tdl 实测 ρ = {rho:.4f} (|ρ|={abs(rho):.4f})")
        ws = gen_windows(60, rng, 20.0, 0.25, mode="jakes_tdl")
        res = {}
        lm = np.stack([lmmse_exp_pdp(w["y"], w["mask"], w["nv"]) for w in ws])
        res["LMMSE+AR"] = nmse_per_k(np.stack([lm[i][None, :].repeat(KP1, 0) *
                                               np.array([rho ** k for k in range(KP1)])[:, None]
                                               for i in range(len(ws))]), ws)
        res["persistence"] = [float(np.mean([nmse_db(ws[i]["tgt"][0], ws[i]["tgt"][k])
                                             for i in range(len(ws))])) for k in range(KP1)]
        r_meas = float(np.mean([np.mean(np.abs(lmmse_exp_pdp(w["y"], w["mask"], w["nv"])
                                                         - w["tgt"][0]) ** 2) for w in ws[:30]]))
        kf = np.stack([kf_baseline(w, rho, r_meas, K_PRED) for w in ws])
        res["Kalman"] = nmse_per_k(kf, ws)
        res["OP-CEP-1NFE"] = nmse_per_k(opcep_eval(model, corr, ws, dev, nfe=1), ws)
        for m_, v in res.items():
            print(f"  {m_:14s} k0..3 = {[round(x, 2) for x in v]}")
        with open(OUT / "jakes_robustness.json", "w", encoding="utf-8") as f:
            json.dump({"N": len(ws), "res": res}, f, ensure_ascii=False, indent=1)
        print(f"[save] {OUT/'jakes_robustness.json'}")
        return

    if CAUSAL:
        # 因果重训模型的匹配主表评估（只跑主点）：历史与训练同为因果 LMMSE
        print(f"===== 因果历史匹配主表：SNR=20, d=1/4，CKPT={CKPT} =====")
        res, n = run_point(model, corr, dev, rng, rho, 20.0, 0.25, n_seqs=60,
                           label="causal-main")
        with open(OUT / "causal_main.json", "w", encoding="utf-8") as f:
            json.dump({"N": n, "ckpt": CKPT, "res": res}, f, ensure_ascii=False, indent=1)
        print(f"[save] {OUT/'causal_main.json'}")
        return

    out = {"rho": [rho.real, rho.imag], "snr_sweep": {}, "density_sweep": {}}

    print("===== 主表工况 SNR=20, d=1/4（基线行 + 2-NFE 消融） =====")
    res, n = run_point(model, corr, dev, rng, rho, 20.0, 0.25, n_seqs=60, label="main")
    out["main"] = res; out["main_N"] = n

    print("===== NMSE-vs-SNR（d=1/4） =====")
    for snr in [0, 5, 10, 15, 20, 25, 30]:
        res, n = run_point(model, corr, dev, rng, rho, float(snr), 0.25, label="snr")
        out["snr_sweep"][str(snr)] = res

    print("===== NMSE-vs-导频密度（SNR=20） =====")
    for d in [1 / 16, 1 / 8, 1 / 4, 1 / 2]:
        res, n = run_point(model, corr, dev, rng, rho, 20.0, d, label="density")
        out["density_sweep"][f"{d:.4f}"] = res

    with open(OUT / "sweeps_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print(f"[save] {OUT/'sweeps_main.json'}")

    # ---- 图表同源：直接从 out 出图（评审 #三.3 修法） ----
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for name, mk in [("OP-CEP-1NFE", "o-"), ("LMMSE+AR", "s--"), ("Kalman", "^--")]:
        xs = sorted(int(s) for s in out["snr_sweep"])
        ys = [out["snr_sweep"][str(s)][name][0] for s in xs]
        axes[0].plot(xs, ys, mk, label=name, ms=4)
    axes[0].set(xlabel="SNR [dB]", ylabel="NMSE k=0 [dB]", title="NMSE vs SNR (d=1/4)")
    axes[0].grid(alpha=.3); axes[0].legend(fontsize=8)
    for name, mk in [("OP-CEP-1NFE", "o-"), ("LMMSE+AR", "s--"), ("Kalman", "^--")]:
        xs = sorted(float(d) for d in out["density_sweep"])
        ys = [out["density_sweep"][f"{d:.4f}"][name][0] for d in xs]
        axes[1].plot(xs, ys, mk, label=name, ms=4)
    axes[1].set(xlabel="pilot density", ylabel="NMSE k=0 [dB]", title="NMSE vs pilot density (SNR=20)")
    axes[1].grid(alpha=.3); axes[1].legend(fontsize=8)
    fig.tight_layout(); fig.savefig("results/sweeps_k0.png", dpi=130)
    print("[fig] results/sweeps_k0.png")

    # 2-NFE 消融图（逐 horizon，Prop 3 可证伪预测）
    fig2, ax2 = plt.subplots(figsize=(5, 4))
    ks = list(range(KP1))
    ax2.plot(ks, out["main"]["OP-CEP-1NFE"], "o-", label="1-NFE")
    ax2.plot(ks, out["main"]["OP-CEP-2NFE"], "s--", label="2-NFE (midpoint)")
    ax2.plot(ks[1:], out["main"]["persistence"][1:], "k:", label="persistence")
    ax2.plot(ks[1:], out["main"]["LMMSE+AR"][1:], "^-.", label="LMMSE+AR")
    ax2.set(xlabel="horizon k", ylabel="NMSE [dB]",
            title="1 vs 2 NFE (SNR=20, d=1/4) — Prop. 3 check")
    ax2.grid(alpha=.3); ax2.legend(fontsize=8)
    fig2.tight_layout(); fig2.savefig("results/nfe_ablation.png", dpi=130)
    print("[fig] results/nfe_ablation.png")


if __name__ == "__main__":
    main()
