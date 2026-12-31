# -*- coding: utf-8 -*-
"""
opcep_robustness.py — 评审二轮 🔴1/🔴2 + P1#6 定量（零训练，评估专用）

1. 🔴1 因果历史敏感性：GRU 历史输入从真值换成逐槽 LMMSE 估计（与基线同口径），
   测现有 genie-训练模型的性能落差（train/test 失配下界；根治靠因果重训）；
2. 🔴2 persistence 逐序列方差：240 序列逐序列 NMSE 均值±std，量化"击穿下界"余量；
3. P1#6 conditional coverage 抽查：SNR 20 校准 q̂，分 SNR 桶算 PICP（边际 vs 条件）。
"""

import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "data_pipeline"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from tdl_channel import nmse_db  # noqa: E402
from opcep_temporal import TemporalUNet, NC, K_PRED, W_HIST  # noqa: E402
from opcep_correct import CorrNet, build_resid, mask_channels  # noqa: E402
from opcep_active_pilot import lmmse_exp_pdp  # noqa: E402
from opcep_sweeps import gen_windows, nmse_per_k  # noqa: E402

KP1 = K_PRED + 1
CKPT = "checkpoints/opcep_full.pt"


@torch.no_grad()
def eval_with_hist(model, corr, ws, dev, hist_mode="genie", m=8):
    """hist_mode: 'genie' 真值历史 | 'causal' 逐槽 LMMSE 估计历史。"""
    C = torch.from_numpy(np.stack([w["cond"] for w in ws])).float().to(dev)
    if hist_mode == "genie":
        Hh = torch.from_numpy(np.stack([w["hist"] for w in ws])).float().to(dev)
    else:
        hs = []
        for w in ws:
            est = np.stack([lmmse_exp_pdp(w["Yh"][j], w["mh"], w["nvh"][j])
                            for j in range(w["Yh"].shape[0])])     # (8, Nc)
            hs.append(np.concatenate([est[-W_HIST:].real, est[-W_HIST:].imag], -1))
        Hh = torch.from_numpy(np.stack(hs)).float().to(dev)
    MU = torch.from_numpy(np.stack([w["mu_ri"] for w in ws])).float().to(dev)
    hemb = model.encode_hist(Hh)
    ests = []
    for _ in range(m):
        noise = torch.randn(len(C), KP1 * 2, NC, device=dev) / np.sqrt(2)
        x0 = MU + 0.5 * noise
        x = x0 + model(x0, torch.zeros(len(C), device=dev),
                       torch.ones(len(C), device=dev), C, hemb)
        x = x + corr(x, build_resid(x, C, KP1), mask_channels(C, KP1))
        ests.append(x.reshape(len(C), KP1, 2, NC).cpu().numpy())
    est = np.stack(ests).mean(0)
    return est[:, :, 0] + 1j * est[:, :, 1]


def per_seq_persistence(rng, n_seqs=240, n_slots=32):
    """逐序列 persistence NMSE（k=1..3）→ 均值±std（跨序列）。"""
    from tdl_channel import Scenario, generate_sequence
    rows = {1: [], 2: [], 3: []}
    for _ in range(n_seqs):
        sc = __import__("tdl_channel").Scenario(
            mode="sparse_paths", fc=3.5e9, speed_kmh=60.0, nc=NC, scs=30e3,
            n_slots=n_slots, slot_dur=0.5e-3, n_paths=6, seed=int(rng.integers(1e9)))
        H = __import__("tdl_channel").generate_sequence(sc)["H"]
        for k in (1, 2, 3):
            rows[k].append(nmse_db(H[:-k].ravel(), H[k:].ravel()))
    return {k: (float(np.mean(v)), float(np.std(v))) for k, v in rows.items()}


def main():
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    rng = np.random.default_rng(7)
    ckpt = torch.load(CKPT, map_location=dev)
    model = TemporalUNet().to(dev); model.load_state_dict(ckpt["model"]); model.eval()
    corr = CorrNet(KP1, NC).to(dev); corr.load_state_dict(ckpt["corr"]); corr.eval()

    out = {"ckpt": CKPT}                                    # 磁盘工件（评审 P1#2）

    print("===== 🔴1 因果历史敏感性（SNR=20, d=1/4, N=480） =====")
    ws = gen_windows(60, rng, 20.0, 0.25)
    out["causal_hist"] = {"N": len(ws)}
    for mode in ("genie", "causal"):
        est = eval_with_hist(model, corr, ws, dev, hist_mode=mode)
        res = [round(x, 4) for x in nmse_per_k(est, ws)]
        out["causal_hist"][mode] = res
        print(f"  hist={mode:7s} k0..3 = {[round(x, 2) for x in res]}")

    print("===== 🔴2 persistence 逐序列统计（240 序列） =====")
    st = per_seq_persistence(rng)
    out["persistence_per_seq"] = {str(k): {"mean": m_, "std": s_, "n_seqs": 240}
                                  for k, (m_, s_) in st.items()}
    for k, (m_, s_) in st.items():
        print(f"  k={k}: persistence {m_:.2f} ± {s_:.2f} dB（跨序列 std）")

    print("===== P1#6 conditional coverage 抽查（q̂ 与主校准统一，来自 calibration.json） =====")
    from opcep_calibrate import posterior_samples
    import json as _json
    with open("results/calibration.json", encoding="utf-8") as _f:
        qs = _json.load(_f)["qhat_per_horizon"]          # 主校准的 q̂，全论文唯一来源
    print(f"  q̂（主校准，calibration.json）= {np.round(qs, 2)}")
    out["condcov"] = {"qhat_source": "calibration.json",
                      "qhat_snr20": [round(float(q), 4) for q in qs], "picp": {}}
    for snr in (0, 10, 20, 30):
        wt = gen_windows(40, rng, float(snr), 0.25)
        Ct = torch.from_numpy(np.stack([w["cond"] for w in wt])).float().to(dev)
        Ht = torch.from_numpy(np.stack([w["hist"] for w in wt])).float().to(dev)
        MUt = torch.from_numpy(np.stack([w["mu_ri"] for w in wt])).float().to(dev)
        St = posterior_samples(model, corr, Ct, Ht, MUt,
                               torch.Generator(device=dev).manual_seed(4), m=8)
        Tt = np.stack([np.stack([w["tgt"].real, w["tgt"].imag], 1) for w in wt])
        mu_t, sd_t = St.mean(1), St.std(1) + 1e-6
        picp = [float((np.abs(Tt[:, k] - mu_t[:, k]) <= qs[k] * sd_t[:, k]).mean())
                for k in range(KP1)]
        out["condcov"]["picp"][f"snr{snr}"] = [round(p, 4) for p in picp]
        print(f"  SNR={snr:4.0f}: 逐 horizon PICP = {np.round(picp, 3)}")

    import json
    Path("results").mkdir(exist_ok=True)
    with open("results/robustness.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print("[save] results/robustness.json")


if __name__ == "__main__":
    main()
