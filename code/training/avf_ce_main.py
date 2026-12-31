# -*- coding: utf-8 -*-
"""
avf_ce_main.py — AVF-CE 生成式基线的主表工况复现（复审遗留：生成式基线至少跑通一行）

口径（与 OP-CEP 同条件，只隔离方法差异）：
- 训练数据：同一 temporal sparse_paths 模拟器（60 km/h 训练域）的单时隙切片，
  密度 1/16–1/2、SNR 0–30 dB 训练随机化（与 OP-CEP 完全一致）；
- 模型：AVF 原式 UNet1D（估计专用，无历史/无预测/无物理先验/无校正模块）；
- 训练：MeanFlow 目标（fm_prob=end_prob=0.25），30k 步，batch 256，lr 3e-4，EMA 0.999；
- 评估：主表同一批 480 窗（rng=7 + measure_rho 消耗对齐），SNR=20，d=1/4，
  报 1-NFE / 4-NFE / 20-NFE（use_avg），对照 LMMSE（神谕统计）。
"""

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "data_pipeline"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from tdl_channel import nmse_db  # noqa: E402
from avf_baseline import UNet1D, meanflow_loss, one_step_sample, NC  # noqa: E402
from opcep_temporal import gen_temporal_dataset  # noqa: E402
from opcep_sweeps import gen_windows, measure_rho  # noqa: E402
from opcep_active_pilot import lmmse_exp_pdp  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=30000)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--n_train", type=int, default=30000)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--ema_decay", type=float, default=0.999)
    ap.add_argument("--ckpt", type=str, default="checkpoints/avf_ce_main.pt")
    ap.add_argument("--eval_only", action="store_true")
    args = ap.parse_args()

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    rng = np.random.default_rng(0)
    gen = torch.Generator(device=dev).manual_seed(0)
    print(f"[env] device={dev}  AVF-CE 主表复现（同协议：密度/SNR 随机化）")

    model = UNet1D().to(dev)
    print(f"[model] UNet1D 参数量 = {sum(p.numel() for p in model.parameters())/1e6:.2f}M")

    if not args.eval_only:
        t0 = time.time()
        data = gen_temporal_dataset(args.n_train // 8, 32, rng, train=True,
                                    win_per_seq=8, physics=False)
        # 单时隙切片：tgt[:,0] 为目标，cond 取 slot0 的 y/mask（(K+1)*3 → 3）
        tgt0 = data["tgt"][: , 0:2, :]                      # (N,2,Nc) slot0 的 re/im
        cond0 = data["cond"].reshape(len(data["cond"]), -1, 3, NC)[:, 0]  # (N,3,Nc)
        print(f"[data] {len(tgt0)} 样本 {time.time()-t0:.1f}s")
        H = torch.from_numpy(tgt0).to(dev)
        C = torch.from_numpy(cond0).to(dev)

        opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
        warm = torch.optim.lr_scheduler.LinearLR(opt, 1e-2, 1.0, 300)
        cos = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.steps - 300)
        sched = torch.optim.lr_scheduler.SequentialLR(opt, [warm, cos], [300])
        ema = AveragedModel(model, multi_avg_fn=get_ema_multi_avg_fn(args.ema_decay))

        n = len(H)
        for step in range(1, args.steps + 1):
            idx = torch.randint(0, n, (args.batch,), device=dev, generator=gen)
            loss = meanflow_loss(model, H[idx], C[idx], gen,
                                 fm_prob=0.25, end_prob=0.25)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step()
            ema.update_parameters(model)
            if step % 500 == 0:
                print(f"[train] step {step:5d}/{args.steps}  loss={loss.item():.4f}")

        model = ema.module
        Path(args.ckpt).parent.mkdir(parents=True, exist_ok=True)
        torch.save(dict(model=model.state_dict()), args.ckpt)
        print(f"[ckpt] saved (EMA) -> {args.ckpt}")
    else:
        model.load_state_dict(torch.load(args.ckpt, map_location=dev)["model"])
        print(f"[ckpt] loaded <- {args.ckpt}")
    model.eval()

    # ---------------- 主表同窗评估：rng 消耗对齐（7 → measure_rho → gen_windows(60)）
    rng7 = np.random.default_rng(7)
    measure_rho(rng7)                                        # 只為对齐 rng 消耗
    ws = gen_windows(60, rng7, 20.0, 0.25)
    print(f"[eval] 主表同窗 N={len(ws)}，SNR=20，d=1/4")
    conds = torch.from_numpy(np.stack([
        np.concatenate([np.stack([w["y"].real, w["y"].imag]),
                        w["mask"][None].astype(np.float32)]) for w in ws
    ])).float().to(dev)
    refs = np.stack([w["tgt"][0] for w in ws])

    row = []
    for steps in [1, 4, 20]:
        est = one_step_sample(model, conds, gen, steps=steps, use_avg=True)
        est = est.cpu().numpy()
        est = est[:, 0] + 1j * est[:, 1]
        row.append(float(np.mean([nmse_db(est[i], refs[i]) for i in range(len(ws))])))
        print(f"[eval] AVF-CE {steps}-NFE  k=0 NMSE = {row[-1]:.2f} dB")
    lm = np.stack([lmmse_exp_pdp(w["y"], w["mask"], w["nv"]) for w in ws])
    print(f"[eval] LMMSE（神谕，同窗核对）k=0 = "
          f"{np.mean([nmse_db(lm[i], refs[i]) for i in range(len(ws))]):.2f} dB")


if __name__ == "__main__":
    main()
