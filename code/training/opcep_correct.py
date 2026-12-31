# -*- coding: utf-8 -*-
"""
opcep_correct.py — 可学习测量一致校正模块（v1.2.1 §3.3，🔴1 修复命门）

设计要点（三轮评审定稿口径）：
- 校正网络 CorrNet：输入残差 r=(y−x̂)·mask（仅当前时隙有导频）、x̂、mask，
  输出全联合向量的加性修正 Δ；末层零初始化 → 从无操作起步，训练稳定；
- 与生成器**联合训练**：1-NFE 采样路径可微（x̂ = x0 + u_θ(x0,0,1,c)），
  L = L_MeanFlow + λ·||x̂+Δ − x1||²，梯度同时回传生成器与校正网络；
- 硬性规则：NMSE/校准指标一律在**校正模块输出端**评估（R3）；
- 无手工步长 η——"免调参"以学习化形式成立（R2 修正后版本）。
"""

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "data_pipeline"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from tdl_channel import nmse_db  # noqa: E402
from avf_baseline import meanflow_loss  # noqa: E402
from opcep_temporal import (TemporalUNet, gen_temporal_dataset, NC, W_HIST, K_PRED)  # noqa: E402


# ------------------------------------------------------------ 校正网络
class CorrNet(nn.Module):
    """输入 x̂((K+1)*2,Nc) + 残差 r((K+1)*2,Nc) + mask((K+1)*1,Nc)，输出 Δ 同 x̂。"""

    def __init__(self, kp1, nc, ch=96):
        super().__init__()
        self.kp1 = kp1
        cin = kp1 * 5
        self.body = nn.Sequential(
            nn.Conv1d(cin, ch, 3, padding=1), nn.SiLU(),
            nn.Conv1d(ch, ch, 3, padding=1), nn.SiLU(),
            nn.Conv1d(ch, ch, 3, padding=1), nn.SiLU(),
        )
        self.head = nn.Conv1d(ch, kp1 * 2, 1)
        nn.init.zeros_(self.head.weight)                      # 零初始化 → 起步为无操作
        nn.init.zeros_(self.head.bias)

    def forward(self, x_est, resid, msk):
        return self.head(self.body(torch.cat([x_est, resid, msk], 1)))


def unpack_cond(cond, kp1):
    """cond ((K+1)*3, Nc) → y(kp1,2,Nc)、mask(kp1,1,Nc)。"""
    B = cond.shape[0]
    c = cond.reshape(B, kp1, 3, -1)
    return c[:, :, :2], c[:, :, 2:3]


def build_resid(x_est, cond, kp1):
    """r = (y − x̂)·mask，只施加于当前时隙（k=0）。返回与 x̂ 同形的残差。"""
    y, m = unpack_cond(cond, kp1)                             # (B,kp1,2,Nc),(B,kp1,1,Nc)
    x = x_est.reshape(x_est.shape[0], kp1, 2, -1)
    r = torch.zeros_like(x)
    r[:, 0] = (y[:, 0] - x[:, 0]) * m[:, 0]
    return r.reshape(x_est.shape)


def mask_channels(cond, kp1):
    """从 cond 提取当前时隙 mask，铺成 (B, kp1, Nc) 的指示通道。"""
    _, m = unpack_cond(cond, kp1)                             # (B,kp1,1,Nc)
    m0 = m[:, 0, 0]                                           # (B, Nc)
    return torch.stack([m0] * kp1, 1)                         # (B, kp1, Nc)


# ------------------------------------------------------------ 主流程
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=2500)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--n_train", type=int, default=30000)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--lam_corr", type=float, default=1.0, help="校正损失权重 λ")
    ap.add_argument("--x0_std", type=float, default=0.5)
    ap.add_argument("--ema_decay", type=float, default=0.0, help="EMA 衰减率；0=关闭")
    ap.add_argument("--ckpt", type=str, default="checkpoints/opcep_corr_smoke.pt")
    ap.add_argument("--causal_hist", action="store_true",
                    help="GRU 历史用因果 LMMSE 估计（复审 🔴1 修复的重训口径）")
    ap.add_argument("--seed", type=int, default=7, help="训练数据/采样种子（3-seed 用）")
    args = ap.parse_args()

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    rng = np.random.default_rng(args.seed)
    gen = torch.Generator(device=dev).manual_seed(args.seed)
    kp1 = K_PRED + 1
    print(f"[env] device={dev}  物理注入=ON, 校正模块=ON, 因果历史={'ON' if args.causal_hist else 'OFF(genie)'}"
          f", seed={args.seed}")

    t0 = time.time()
    data = gen_temporal_dataset(args.n_train // 8, 32, rng, train=True,
                                win_per_seq=8, physics=True,
                                causal_hist=args.causal_hist)
    print(f"[data] {len(data['tgt'])} 样本 {time.time()-t0:.1f}s")
    T = torch.from_numpy(data["tgt"]).to(dev)
    C = torch.from_numpy(data["cond"]).to(dev)
    Hi = torch.from_numpy(data["hist"]).to(dev)
    MU = torch.from_numpy(data["mu"]).to(dev)

    model = TemporalUNet().to(dev)
    corr = CorrNet(kp1, NC).to(dev)
    n_all = sum(p.numel() for p in model.parameters()) + sum(p.numel() for p in corr.parameters())
    print(f"[model] 生成器+校正 总参数 = {n_all/1e6:.2f}M"
          f"（校正 {sum(p.numel() for p in corr.parameters())/1e3:.0f}K）")
    opt = torch.optim.AdamW(list(model.parameters()) + list(corr.parameters()),
                            lr=args.lr, weight_decay=1e-4)
    warm = torch.optim.lr_scheduler.LinearLR(opt, 1e-2, 1.0, 300)
    cos = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.steps - 300)
    sched = torch.optim.lr_scheduler.SequentialLR(opt, [warm, cos], [300])
    ema = AveragedModel(model, multi_avg_fn=get_ema_multi_avg_fn(args.ema_decay)) \
        if args.ema_decay > 0 else None

    n = len(T)
    for step in range(1, args.steps + 1):
        idx = torch.randint(0, n, (args.batch,), device=dev, generator=gen)
        cond, hemb = C[idx], model.encode_hist(Hi[idx])
        x0m = MU[idx]
        l_mf = meanflow_loss(lambda x, r_, t_, c_: model(x, r_, t_, c_, hemb),
                             T[idx], cond, gen, fm_prob=0.25, end_prob=0.25,
                             x0_mean=x0m, x0_std=args.x0_std)
        # 可微 1-NFE 采样 → 校正 → 监督损失（联合训练，梯度回传两网络）
        noise = torch.randn(T[idx].shape, device=dev, generator=gen) / np.sqrt(2)
        x0 = x0m + args.x0_std * noise
        r0 = torch.zeros(len(idx), device=dev)
        t1 = torch.ones(len(idx), device=dev)
        x_est = x0 + model(x0, r0, t1, cond, hemb)
        resid = build_resid(x_est, cond, kp1)
        mch = mask_channels(cond, kp1)
        delta = corr(x_est, resid, mch)
        l_corr = F.mse_loss(x_est + delta, T[idx])
        loss = l_mf + args.lam_corr * l_corr
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(list(model.parameters()) + list(corr.parameters()), 1.0)
        opt.step(); sched.step()
        if ema is not None:
            ema.update_parameters(model)
        if step % 500 == 0:
            print(f"[train] step {step:5d}/{args.steps}  l_mf={l_mf.item():.4f}  "
                  f"l_corr={l_corr.item():.4f}")

    if ema is not None:
        model = ema.module
    Path(args.ckpt).parent.mkdir(parents=True, exist_ok=True)
    torch.save(dict(model=model.state_dict(), corr=corr.state_dict()), args.ckpt)
    print(f"[ckpt] saved -> {args.ckpt}")

    # ---------------- 评估：校正开/关（消融⑦口径），全部在校正输出端评估（R3 硬性规则）
    model.eval(); corr.eval()
    ev = gen_temporal_dataset(120, 32, rng, train=False, physics=True,
                              causal_hist=args.causal_hist)
    Cev = torch.from_numpy(ev["cond"]).float().to(dev)
    Hev = torch.from_numpy(ev["hist"]).float().to(dev)
    MUev = torch.from_numpy(ev["mu"]).float().to(dev)
    ref = ev["ref"]
    M_POST = 8
    ests_raw, ests_cor = [], []
    with torch.no_grad():
        hemb = model.encode_hist(Hev)
        for _ in range(M_POST):
            noise = torch.randn(len(Cev), kp1 * 2, NC, device=dev, generator=gen) / np.sqrt(2)
            x0 = MUev + args.x0_std * noise
            x_est = x0 + model(x0, torch.zeros(len(Cev), device=dev),
                               torch.ones(len(Cev), device=dev), Cev, hemb)
            resid = build_resid(x_est, Cev, kp1)
            delta = corr(x_est, resid, mask_channels(Cev, kp1))
            ests_raw.append(x_est.cpu().numpy())
            ests_cor.append((x_est + delta).cpu().numpy())

    def to_cpx(arr):
        a = np.stack(arr).mean(0)                             # 后验均值
        a = a.reshape(len(a), kp1, 2, NC)
        return a[:, :, 0] + 1j * a[:, :, 1]

    e_raw, e_cor = to_cpx(ests_raw), to_cpx(ests_cor)
    print(f"[eval] SNR=20, 密度=1/4, N={len(ref)}, 后验均值 M={M_POST}（校正在输出端评估）")
    print("[eval] horizon | 校正 OFF | 校正 ON | persistence")
    for k in range(kp1):
        n0 = np.mean([nmse_db(e_raw[i, k], ref[i, k]) for i in range(len(ref))])
        n1 = np.mean([nmse_db(e_cor[i, k], ref[i, k]) for i in range(len(ref))])
        if k == 0:
            print(f"[eval] k={k} | {n0:8.2f} | {n1:8.2f} |     —   (k=0 persistence 无定义)")
        else:
            np_ = np.mean([nmse_db(ref[i, 0], ref[i, k]) for i in range(len(ref))])
            print(f"[eval] k={k} | {n0:8.2f} | {n1:8.2f} | {np_:8.2f}")
    # 测量一致性：导频位置残差能量下降（校正 ON 应显著更低）
    y0 = unpack_cond(Cev, kp1)[0][:, 0].cpu().numpy()
    y0 = y0[:, 0] + 1j * y0[:, 1]
    m0b = unpack_cond(Cev, kp1)[1][:, 0, 0].cpu().numpy().astype(bool)
    res0 = np.mean(np.abs((y0 - e_raw[:, 0]) * m0b) ** 2)
    res1 = np.mean(np.abs((y0 - e_cor[:, 0]) * m0b) ** 2)
    print(f"[eval] 导频残差能量: OFF {10*np.log10(res0):.2f} dB → ON {10*np.log10(res1):.2f} dB")


if __name__ == "__main__":
    main()
