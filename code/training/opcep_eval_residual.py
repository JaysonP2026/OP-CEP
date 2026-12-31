# -*- coding: utf-8 -*-
"""
opcep_eval_residual.py — 仅评测：复测论文 §6.1/§4.3 的导频残差能量指标
（校正 OFF/ON 的导频位置残差能量，单位 dB），输出 results/correction_residual.json。

复现口径：加载 checkpoints/opcep_full.pt（30k 步、EMA 0.999、seed 7 全量训练），
np 随机序列按原脚本相同的消耗次序生成训练集（仅用于推进 rng 状态），
从而评测窗口与原始运行一致；torch 采样生成器同种子（其状态与原运行训练后不同，
M=8 后验均值统计在 480 窗口上等效）。
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "data_pipeline"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from tdl_channel import nmse_db  # noqa: E402
from opcep_temporal import (TemporalUNet, gen_temporal_dataset, NC, K_PRED)  # noqa: E402
from opcep_correct import CorrNet, build_resid, mask_channels, unpack_cond  # noqa: E402

SEED = 7
CKPT = "checkpoints/opcep_full.pt"
OUT = "results/correction_residual.json"
X0_STD = 0.5
M_POST = 8


def main():
    root = Path(__file__).resolve().parent.parent
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    rng = np.random.default_rng(SEED)
    gen = torch.Generator(device=dev).manual_seed(SEED)
    kp1 = K_PRED + 1
    print(f"[env] device={dev}")

    t0 = time.time()
    # 与原始运行相同的 rng 消耗次序：先生成训练集（仅推进 rng），再生成评测集
    _ = gen_temporal_dataset(30000 // 8, 32, rng, train=True,
                             win_per_seq=8, physics=True, causal_hist=False)
    print(f"[data] train consumed (rng advance) {time.time()-t0:.1f}s")
    ev = gen_temporal_dataset(120, 32, rng, train=False, physics=True,
                              causal_hist=False)
    print(f"[data] eval windows: {len(ev['ref'])}")

    model = TemporalUNet().to(dev)
    corr = CorrNet(kp1, NC).to(dev)
    sd = torch.load(root / CKPT, map_location=dev, weights_only=False)
    model.load_state_dict(sd["model"])
    corr.load_state_dict(sd["corr"])
    model.eval(); corr.eval()

    Cev = torch.from_numpy(ev["cond"]).float().to(dev)
    Hev = torch.from_numpy(ev["hist"]).float().to(dev)
    MUev = torch.from_numpy(ev["mu"]).float().to(dev)
    ref = ev["ref"]

    ests_raw, ests_cor = [], []
    with torch.no_grad():
        hemb = model.encode_hist(Hev)
        for _ in range(M_POST):
            noise = torch.randn(MUev.shape, device=dev, generator=gen) / np.sqrt(2)
            x0 = MUev + X0_STD * noise
            x_est = x0 + model(x0, torch.zeros(len(Cev), device=dev),
                               torch.ones(len(Cev), device=dev), Cev, hemb)
            resid = build_resid(x_est, Cev, kp1)
            delta = corr(x_est, resid, mask_channels(Cev, kp1))
            ests_raw.append(x_est.cpu().numpy())
            ests_cor.append((x_est + delta).cpu().numpy())

    def to_cpx(arr):
        a = np.stack(arr).mean(0)
        a = a.reshape(len(a), kp1, 2, NC)
        return a[:, :, 0] + 1j * a[:, :, 1]

    e_raw, e_cor = to_cpx(ests_raw), to_cpx(ests_cor)

    nmse_off, nmse_on = [], []
    for k in range(kp1):
        n0 = np.mean([nmse_db(e_raw[i, k], ref[i, k]) for i in range(len(ref))])
        n1 = np.mean([nmse_db(e_cor[i, k], ref[i, k]) for i in range(len(ref))])
        nmse_off.append(float(n0)); nmse_on.append(float(n1))
        print(f"[eval] k={k} | OFF {n0:8.2f} | ON {n1:8.2f}")

    y0 = unpack_cond(Cev, kp1)[0][:, 0].cpu().numpy()
    y0 = y0[:, 0] + 1j * y0[:, 1]
    m0b = unpack_cond(Cev, kp1)[1][:, 0, 0].cpu().numpy().astype(bool)
    res0 = float(np.mean(np.abs((y0 - e_raw[:, 0]) * m0b) ** 2))
    res1 = float(np.mean(np.abs((y0 - e_cor[:, 0]) * m0b) ** 2))
    res0_db = float(10 * np.log10(res0))
    res1_db = float(10 * np.log10(res1))
    print(f"[eval] 导频残差能量: OFF {res0_db:.2f} dB → ON {res1_db:.2f} dB")

    out = {
        "metric": "pilot residual energy at pilot positions, k=0 slot (dB)",
        "checkpoint": CKPT,
        "seed": SEED,
        "n_windows": int(len(ref)),
        "posterior_samples_M": M_POST,
        "x0_std": X0_STD,
        "causal_hist": False,
        "pilot_residual_off_db": res0_db,
        "pilot_residual_on_db": res1_db,
        "nmse_off_db_per_horizon": nmse_off,
        "nmse_on_db_per_horizon": nmse_on,
        "paper_values": {"off_db": -22.33, "on_db": -25.36,
                         "source": "training/README.md L223 (original 30k-step run)"},
        "note": ("eval windows replicate the original run's rng consumption order; "
                 "torch sampling generator re-seeded (state differs from post-training), "
                 "M=8 posterior-mean statistics equivalent over 480 windows."),
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S %z"),
    }
    (root / OUT).parent.mkdir(parents=True, exist_ok=True)
    with open(root / OUT, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print(f"[json] saved -> {OUT}")


if __name__ == "__main__":
    main()
