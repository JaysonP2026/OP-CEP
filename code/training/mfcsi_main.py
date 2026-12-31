# -*- coding: utf-8 -*-
"""
mfcsi_main.py — MeanFlow-CSI 预测向生成式基线的主表工况复现（复审遗留：生成式基线第二行）

口径（对基线慷慨，如原论文的预测设定）：
- 输入：genie 历史窗（W_HIST=4 槽真值），**无导频观测**（cond 全零）；
- 输出：未来 3 槽联合向量（k=1..3），纯高斯源，MeanFlow 一步生成；
- 骨干：TemporalUNet(k_pred=2)（与 OP-CEP 同族同规模），GRU 历史编码保留；
- 训练：meanflow_loss（fm=end=0.25），30k 步，batch 256，lr 3e-4，EMA 0.999；
- 评估：主表同一批 480 窗（rng=7 消耗对齐），报 k=1..3 NMSE；
  另报 LMMSE 因果历史变体（免训练，仅换历史输入），量化其对干净历史的依赖。
"""

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "data_pipeline"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from tdl_channel import nmse_db  # noqa: E402
from avf_baseline import meanflow_loss  # noqa: E402
from opcep_temporal import TemporalUNet, gen_temporal_dataset, NC, K_PRED  # noqa: E402
from opcep_sweeps import gen_windows, measure_rho  # noqa: E402

KF = K_PRED          # 预测未来 3 槽 → TemporalUNet(k_pred=KF-1) 的 kp1=KF


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=30000)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--n_train", type=int, default=30000)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--ema_decay", type=float, default=0.999)
    ap.add_argument("--ckpt", type=str, default="checkpoints/mfcsi_main.pt")
    ap.add_argument("--eval_only", action="store_true")
    args = ap.parse_args()

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    rng = np.random.default_rng(0)
    gen = torch.Generator(device=dev).manual_seed(0)
    print(f"[env] device={dev}  MeanFlow-CSI 复现（genie 历史，无观测，纯高斯源）")

    model = TemporalUNet(k_pred=KF - 1).to(dev)
    print(f"[model] 参数量 = {sum(p.numel() for p in model.parameters())/1e6:.2f}M")

    if not args.eval_only:
        t0 = time.time()
        data = gen_temporal_dataset(args.n_train // 8, 32, rng, train=True,
                                    win_per_seq=8, physics=False)
        tgt = data["tgt"].reshape(len(data["tgt"]), K_PRED + 1, 2, NC)[:, 1:]  # (N,K,2,Nc)
        T = torch.from_numpy(tgt.reshape(len(tgt), KF * 2, NC)).to(dev)
        Hi = torch.from_numpy(data["hist"]).to(dev)
        print(f"[data] {len(T)} 样本 {time.time()-t0:.1f}s")

        opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
        warm = torch.optim.lr_scheduler.LinearLR(opt, 1e-2, 1.0, 300)
        cos = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.steps - 300)
        sched = torch.optim.lr_scheduler.SequentialLR(opt, [warm, cos], [300])
        ema = AveragedModel(model, multi_avg_fn=get_ema_multi_avg_fn(args.ema_decay))

        n = len(T)
        for step in range(1, args.steps + 1):
            idx = torch.randint(0, n, (args.batch,), device=dev, generator=gen)
            hemb = model.encode_hist(Hi[idx])
            cond = torch.zeros(len(idx), KF * 3, NC, device=dev)   # 无观测条件
            loss = meanflow_loss(lambda x, r_, t_, c_: model(x, r_, t_, c_, hemb),
                                 T[idx], cond, gen, fm_prob=0.25, end_prob=0.25)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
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

    # ---------------- 主表同窗评估（rng 消耗对齐）：genie 历史 + 因果 LMMSE 历史两变体
    rng7 = np.random.default_rng(7)
    measure_rho(rng7)
    ws_g = gen_windows(60, rng7, 20.0, 0.25, causal_hist=False)
    rng7 = np.random.default_rng(7)
    measure_rho(rng7)
    ws_c = gen_windows(60, rng7, 20.0, 0.25, causal_hist=True)
    print(f"[eval] 主表同窗 N={len(ws_g)}，SNR=20，d=1/4")

    for tag, ws in [("genie 历史", ws_g), ("因果 LMMSE 历史", ws_c)]:
        H = torch.from_numpy(np.stack([w["hist"] for w in ws])).float().to(dev)
        cond = torch.zeros(len(ws), KF * 3, NC, device=dev)
        hemb = model.encode_hist(H)
        for nfe in [1, 4]:
            with torch.no_grad():
                ests = []
                for _ in range(8):                                # 后验均值 M=8，同主表口径
                    x = torch.randn(len(ws), KF * 2, NC, device=dev, generator=gen) / np.sqrt(2)
                    for i in range(nfe):                          # 中点法多步（nfe=1 即一步）
                        s0, s1 = i / nfe, (i + 1) / nfe
                        x = x + (s1 - s0) * model(
                            x, torch.full((len(ws),), s0, device=dev),
                            torch.full((len(ws),), s1, device=dev), cond, hemb)
                    ests.append(x.reshape(len(ws), KF, 2, NC).cpu().numpy())
            est = np.stack(ests).mean(0)
            est_c = est[:, :, 0] + 1j * est[:, :, 1]
            row = [float(np.mean([nmse_db(est_c[i, k], ws[i]["tgt"][k + 1])
                                  for i in range(len(ws))])) for k in range(KF)]
            print(f"[eval] {tag} {nfe}-NFE  k=1..3 NMSE = {[round(v, 2) for v in row]}")


if __name__ == "__main__":
    main()
