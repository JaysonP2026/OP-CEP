# -*- coding: utf-8 -*-
"""
opcep_calibrate.py — 后验校准模块（v1.2.1 §3.5，split conformal 主体）

- 加载 opcep_correct.py 训练好的 生成器+CorrNet，全部在校正输出端评估（R3 硬性规则）；
- split conformal：校准集上计算归一化非一致性分数 V=|x−μ̂|/ŝ，取 (1−α)(1+1/n) 分位数 q̂，
  按 horizon 分别拟合（k=0..K）——有限样本边际覆盖保证，无分布假设；
- 对照①（消融⑩）：未校准 Gaussian 区间（μ̂ ± 1.64ŝ）→ 预期欠覆盖（MeanFlow-CSI 式 0.72@0.9）；
- 对照②（消融⑩）：温度缩放（校准集拟合标量 T 乘 ŝ）；
- 指标：PICP@0.9（总体+逐 horizon）、平均区间宽度、ensemble CRPS（校正输出端）。
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "data_pipeline"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from tdl_channel import nmse_db  # noqa: E402
from opcep_temporal import TemporalUNet, gen_temporal_dataset, NC, K_PRED  # noqa: E402
from opcep_correct import CorrNet, build_resid, mask_channels  # noqa: E402

KP1 = K_PRED + 1


@torch.no_grad()
def posterior_samples(model, corr, C, H, MU, gen, m=8, x0_std=0.5):
    """M 次 1-NFE + 校正，返回 (N, M, kp1, 2, Nc)。"""
    dev = C.device
    hemb = model.encode_hist(H)
    outs = []
    for _ in range(m):
        noise = torch.randn(len(C), KP1 * 2, NC, device=dev, generator=gen) / np.sqrt(2)
        x0 = MU + x0_std * noise
        x = x0 + model(x0, torch.zeros(len(C), device=dev),
                       torch.ones(len(C), device=dev), C, hemb)
        x = x + corr(x, build_resid(x, C, KP1), mask_channels(C, KP1))
        outs.append(x.reshape(len(C), KP1, 2, NC).cpu().numpy())
    return np.stack(outs, 1)                                   # (N, M, kp1, 2, Nc)


def crps_ensemble(samples, truth):
    """ensemble CRPS（逐点，实/虚部独立），samples (..., M)，truth (...)。"""
    term1 = np.mean(np.abs(samples - truth[..., None]), axis=-1)
    d = np.abs(samples[..., :, None] - samples[..., None, :])
    term2 = 0.5 * np.mean(d, axis=(-2, -1))
    return np.mean(term1 - term2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=str, default="checkpoints/opcep_corr_smoke.pt")
    ap.add_argument("--n_cal", type=int, default=1000)
    ap.add_argument("--n_test", type=int, default=500)
    ap.add_argument("--alpha", type=float, default=0.1, help="目标 1-α=0.9")
    ap.add_argument("--m", type=int, default=8)
    ap.add_argument("--x0_std", type=float, default=0.5)
    args = ap.parse_args()

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    rng = np.random.default_rng(21)
    gen = torch.Generator(device=dev).manual_seed(21)

    ckpt = torch.load(args.ckpt, map_location=dev)
    model = TemporalUNet().to(dev); model.load_state_dict(ckpt["model"]); model.eval()
    corr = CorrNet(KP1, NC).to(dev); corr.load_state_dict(ckpt["corr"]); corr.eval()
    print(f"[env] 加载 {args.ckpt}，校正在输出端评估")

    t0 = time.time()
    cal = gen_temporal_dataset(args.n_cal // 8, 32, rng, train=False, physics=True)
    tst = gen_temporal_dataset(args.n_test // 8, 32, rng, train=False, physics=True)
    print(f"[data] 校准 {len(cal['tgt'])} / 测试 {len(tst['tgt'])} 样本 {time.time()-t0:.1f}s")

    def tensorize(d):
        return (torch.from_numpy(d["cond"]).float().to(dev),
                torch.from_numpy(d["hist"]).float().to(dev),
                torch.from_numpy(d["mu"]).float().to(dev))

    Cc, Hc, Mc = tensorize(cal)
    Ct, Ht, Mt = tensorize(tst)
    S_cal = posterior_samples(model, corr, Cc, Hc, Mc, gen, m=args.m, x0_std=args.x0_std)
    S_tst = posterior_samples(model, corr, Ct, Ht, Mt, gen, m=args.m, x0_std=args.x0_std)

    # 真值：ref (N, kp1, Nc) 复 → (N, kp1, 2, Nc)
    def ref_ri(d):
        r = d["ref"]
        return np.stack([r.real, r.imag], 2)
    T_cal, T_tst = ref_ri(cal), ref_ri(tst)

    mu_c, sd_c = S_cal.mean(1), S_cal.std(1) + 1e-6           # (N, kp1, 2, Nc)
    mu_t, sd_t = S_tst.mean(1), S_tst.std(1) + 1e-6

    # ---------------- split conformal：逐 horizon 拟合 q̂
    alpha = args.alpha
    qs = []
    for k in range(KP1):
        V = np.abs(T_cal[:, k] - mu_c[:, k]) / sd_c[:, k]     # (N, 2, Nc)
        q = np.quantile(V, (1 - alpha) * (1 + 1 / len(V)))
        qs.append(q)
    print(f"[conformal] 逐 horizon q̂ = {np.round(qs, 2)}")

    # ---------------- 温度缩放对照：拟合标量 T 使覆盖率≈0.9
    V_all = np.abs(T_cal - mu_c) / sd_c
    T_scale = np.quantile(V_all, 1 - alpha) / 1.6449          # 相对 Gaussian 90% 的倍率

    # ---------------- 测试集评估
    def picp(width_mult):
        cov = []
        for k in range(KP1):
            w = width_mult[k] if hasattr(width_mult, "__len__") else width_mult
            inside = np.abs(T_tst[:, k] - mu_t[:, k]) <= w * sd_t[:, k]
            cov.append(inside.mean())
        return np.array(cov)

    picp_conf = picp(np.array(qs) / 1.0)                      # conformal（w=q̂）
    picp_gauss = picp(1.6449)                                 # 未校准 Gaussian 90%
    picp_temp = picp(1.6449 * T_scale)                        # 温度缩放
    width = np.mean([2 * qs[k] * sd_t[:, k].mean() for k in range(KP1)])

    print(f"[eval] 目标覆盖 0.90，N={len(T_tst)}")
    print("[eval] 方法 | PICP 总体 | 逐 horizon (k=0..3)")
    for name, p in [("Gaussian(未校准)", picp_gauss),
                    ("温度缩放", picp_temp),
                    ("split conformal", picp_conf)]:
        print(f"[eval] {name:14s} | {p.mean():6.3f} | {np.round(p, 3)}")
    print(f"[eval] conformal 平均区间宽度(2q̂ŝ) = {width:.4f}")
    print(f"[eval] 温度缩放拟合 T = {T_scale:.2f}")

    # ---------------- CRPS（实/虚部分别，校正输出端）
    S_cplx = S_tst[:, :, :, 0, :] + 1j * S_tst[:, :, :, 1, :]  # (N, M, kp1, Nc)
    T_cplx = T_tst[:, :, 0, :] + 1j * T_tst[:, :, 1, :]
    for k in range(KP1):
        c = crps_ensemble(np.moveaxis(S_cplx[:, :, k], 1, -1), T_cplx[:, k])
        print(f"[eval] CRPS k={k}: {c:.4f}")

    # ---------------- NMSE 复核（后验均值）
    est = mu_t[:, :, 0] + 1j * mu_t[:, :, 1]
    nmses = []
    for k in range(KP1):
        n = np.mean([nmse_db(est[i, k], T_cplx[i, k]) for i in range(len(T_cplx))])
        nmses.append(float(n))
        print(f"[eval] NMSE k={k}: {n:.2f} dB")

    # ---------------- 工件落盘（评审 P0：校准主表数字可追溯）
    crps_list = []
    for k in range(KP1):
        crps_list.append(float(crps_ensemble(np.moveaxis(S_cplx[:, :, k], 1, -1),
                                             T_cplx[:, k])))
    out = {
        "ckpt": args.ckpt, "n_cal": len(T_cal), "n_test": len(T_tst),
        "alpha": args.alpha, "m": args.m,
        "qhat_per_horizon": [float(q) for q in qs],
        "picp": {
            "gaussian_uncal": {"overall": float(picp_gauss.mean()),
                               "per_horizon": [float(x) for x in picp_gauss]},
            "temp_scaling": {"overall": float(picp_temp.mean()),
                             "per_horizon": [float(x) for x in picp_temp],
                             "T_scale": float(T_scale)},
            "split_conformal": {"overall": float(picp_conf.mean()),
                                "per_horizon": [float(x) for x in picp_conf]},
        },
        "mean_interval_width": float(width),
        "crps_per_horizon": crps_list,
        "nmse_per_horizon": nmses,
    }
    outdir = Path(__file__).resolve().parent.parent / "results"
    outdir.mkdir(exist_ok=True)
    with open(outdir / "calibration.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print(f"[save] {outdir / 'calibration.json'}")


if __name__ == "__main__":
    main()
