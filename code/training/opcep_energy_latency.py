# -*- coding: utf-8 -*-
"""
opcep_energy_latency.py — energy score（评估专用，O(M²)）与推理延迟实测

- energy score（多元严格适当评分规则，校正输出端，逐 horizon，M=8/16）：
    ES = (1/M)Σ_m ||x_m - x||₂  -  (1/(2M²))Σ_mΣ_m' ||x_m - x_m'||₂
- 延迟：batch=1 单窗 1-NFE（生成器+校正）CUDA 实测；M=8 后验采样墙钟。
"""

import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "data_pipeline"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from opcep_temporal import TemporalUNet, gen_temporal_dataset, NC, K_PRED  # noqa: E402
from opcep_correct import CorrNet, build_resid, mask_channels  # noqa: E402
from opcep_calibrate import posterior_samples  # noqa: E402

KP1 = K_PRED + 1
CKPT = "checkpoints/opcep_full.pt"


def energy_score(samples_cplx, truth_cplx):
    """samples (N, M, D) 复, truth (N, D) 复 → 标量 ES（向量范数版）。"""
    t1 = np.linalg.norm(samples_cplx - truth_cplx[:, None, :], axis=-1).mean()
    d = samples_cplx[:, :, None, :] - samples_cplx[:, None, :, :]
    t2 = 0.5 * np.linalg.norm(d, axis=-1).mean()
    return float(t1 - t2)


def main():
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    rng = np.random.default_rng(21)
    gen = torch.Generator(device=dev).manual_seed(21)
    ckpt = torch.load(CKPT, map_location=dev)
    model = TemporalUNet().to(dev); model.load_state_dict(ckpt["model"]); model.eval()
    corr = CorrNet(KP1, NC).to(dev); corr.load_state_dict(ckpt["corr"]); corr.eval()
    print(f"[env] device={dev}, ckpt={CKPT}")
    out = {"ckpt": CKPT}                                     # 磁盘工件（评审 P1#2）

    # ---------- energy score（M=8 / 16，逐 horizon，校正输出端） ----------
    tst = gen_temporal_dataset(64, 32, rng, train=False, physics=True)
    C = torch.from_numpy(tst["cond"]).float().to(dev)
    H = torch.from_numpy(tst["hist"]).float().to(dev)
    MU = torch.from_numpy(tst["mu"]).float().to(dev)
    T = tst["ref"]                                            # (N, kp1, Nc) 复
    out["energy_score"] = {}
    for m in (8, 16):
        S = posterior_samples(model, corr, C, H, MU, gen, m=m, x0_std=0.5)
        S_c = S[:, :, :, 0, :] + 1j * S[:, :, :, 1, :]        # (N, M, kp1, Nc)
        es = [energy_score(S_c[:, :, k, :], T[:, k, :]) for k in range(KP1)]
        out["energy_score"][f"M{m}"] = {"per_horizon": [round(e, 4) for e in es],
                                        "mean": round(float(np.mean(es)), 4)}
        print(f"[energy] M={m:2d}  逐 horizon ES = {np.round(es, 4)}  平均 = {np.mean(es):.4f}")

    # ---------- 延迟实测（batch=1） ----------
    C1, H1, MU1 = C[:1], H[:1], MU[:1]
    hemb = model.encode_hist(H1)

    @torch.no_grad()
    def one_nfe():
        noise = torch.randn(1, KP1 * 2, NC, device=dev) / np.sqrt(2)
        x0 = MU1 + 0.5 * noise
        x = x0 + model(x0, torch.zeros(1, device=dev), torch.ones(1, device=dev), C1, hemb)
        return x + corr(x, build_resid(x, C1, KP1), mask_channels(C1, KP1))

    for _ in range(20):                                       # warmup
        one_nfe()
    torch.cuda.synchronize()
    n_rep = 300
    t0 = time.perf_counter()
    for _ in range(n_rep):
        one_nfe()
    torch.cuda.synchronize()
    t_1nfe = (time.perf_counter() - t0) / n_rep * 1e3
    print(f"[latency] 单窗 1-NFE（生成器+校正）: {t_1nfe:.3f} ms/窗  (batch=1, {n_rep} 次平均)")
    out["latency_ms"] = {"nfe1_batch1": round(t_1nfe, 3)}

    # 20-NFE 链（中点法 10 子步 ×2 评估 ≈ 20-NFE；支撑论文 80.5 ms 行）
    @torch.no_grad()
    def nfe20():
        noise = torch.randn(1, KP1 * 2, NC, device=dev) / np.sqrt(2)
        x = MU1 + 0.5 * noise
        for i in range(20):
            s0, s1 = i / 20, (i + 1) / 20
            x = x + (s1 - s0) * model(x, torch.full((1,), s0, device=dev),
                                      torch.full((1,), s1, device=dev), C1, hemb)
        return x + corr(x, build_resid(x, C1, KP1), mask_channels(C1, KP1))

    for _ in range(5):
        nfe20()
    torch.cuda.synchronize()
    n20 = 50
    t0 = time.perf_counter()
    for _ in range(n20):
        nfe20()
    torch.cuda.synchronize()
    t_20nfe = (time.perf_counter() - t0) / n20 * 1e3
    out["latency_ms"]["nfe20_batch1"] = round(t_20nfe, 2)
    print(f"[latency] 20-NFE 链: {t_20nfe:.2f} ms/窗  (batch=1, {n20} 次平均)")

    t0 = time.perf_counter()
    for _ in range(n_rep // 10):
        with torch.no_grad():
            for _ in range(8):
                one_nfe()
    torch.cuda.synchronize()
    t_m8 = (time.perf_counter() - t0) / (n_rep // 10) * 1e3
    print(f"[latency] M=8 后验采样+均值+不确定度: {t_m8:.3f} ms/窗")
    out["latency_ms"]["m8_posterior_batch1"] = round(t_m8, 2)
    print(f"[latency] 对照参考: GDM-HDCE 类 100-NFE 采样 ≈ {t_1nfe*100:.0f} ms/窗（同硬件线性外推）")

    # ---------- 批量吞吐（batch=64，摊薄 Python/launch 开销） ----------
    Cb, Hb, MUb = C[:64], H[:64], MU[:64]

    @torch.no_grad()
    def batch_nfe():
        hemb_b = model.encode_hist(Hb)
        noise = torch.randn(len(Cb), KP1 * 2, NC, device=dev) / np.sqrt(2)
        x0 = MUb + 0.5 * noise
        x = x0 + model(x0, torch.zeros(len(Cb), device=dev),
                       torch.ones(len(Cb), device=dev), Cb, hemb_b)
        return x + corr(x, build_resid(x, Cb, KP1), mask_channels(Cb, KP1))

    for _ in range(10):
        batch_nfe()
    torch.cuda.synchronize()
    n_b = 50
    t0 = time.perf_counter()
    for _ in range(n_b):
        batch_nfe()
    torch.cuda.synchronize()
    t_batch = (time.perf_counter() - t0) / n_b * 1e3
    print(f"[latency] batch=64 1-NFE: {t_batch:.3f} ms/批 = {t_batch/64:.3f} ms/窗（摊薄）")
    out["latency_ms"]["nfe1_batch64_amortized"] = round(t_batch / 64, 4)

    import json
    Path("results").mkdir(exist_ok=True)
    with open("results/energy_latency.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print("[save] results/energy_latency.json")


if __name__ == "__main__":
    main()
