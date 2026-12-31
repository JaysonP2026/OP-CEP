# -*- coding: utf-8 -*-
"""
avf_baseline.py — AVF（MeanFlow 一步生成信道估计）基线复现骨架（W2–3 交付物）

对应 v1.2.1：§3.1 生成骨干（随机源单步、1-NFE）、mask 双通道条件、SNR 训练随机化。
本脚本为**估计基线**（静态单时隙，不含预测/物理注入/校正模块），用于：
  1) 验证训练管线（数据→模型→损失→评估）端到端可跑；
  2) 复现 AVF 量级的 1-NFE NMSE 与延迟，作为后续 OP-CEP 的主基线数字。

MeanFlow 训练目标（Geng et al. 2025 恒等式）：
  u_tgt = v - (t-r)·du/dt，du/dt = ∂_t u + v·∇_x u（JVP 计算，stop-grad）
  loss = ||u_θ(x_t, r, t | c) - sg(u_tgt)||²；推理 x1 = x0 + u_θ(x0, 0, 1 | c)（1-NFE）。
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
from tdl_channel import random_pilot_mask, pilot_observe, nmse_db  # noqa: E402

# ------------------------------------------------------------ 数据（静态时隙，向量化）
NC = 64          # 子载波数（SISO-OFDM 起步规模，v1.2.1 §4.1）
SCS = 30e3


def gen_batch_channels(B: int, rng: np.random.Generator) -> np.ndarray:
    """稀疏多径静态信道，单位平均功率。返回 (B, Nc) 复数。"""
    L = rng.integers(4, 9, B)                                # 每样本 4–8 径
    Lmax = L.max()
    tau = np.clip(rng.exponential(0.3e-6, (B, Lmax)), 0, 2e-6)
    decay = 10 ** (-3.0 * np.arange(Lmax) / 10.0)
    pw = decay * rng.uniform(0.5, 1.5, (B, Lmax))
    pw *= (np.arange(Lmax)[None, :] < L[:, None])            # 掩掉多余径
    pw /= pw.sum(1, keepdims=True)
    g = (rng.normal(size=(B, Lmax)) + 1j * rng.normal(size=(B, Lmax))) / np.sqrt(2)
    g *= np.sqrt(pw)
    k = np.arange(NC)
    Phi = np.exp(-1j * 2 * np.pi * SCS * k[None, :, None] * tau[:, None, :])
    # Phi: (B, Nc, Lmax)；h = Phi @ g
    h = np.einsum("bnl,bl->bn", Phi, g)
    h /= np.sqrt(np.mean(np.abs(h) ** 2, axis=1, keepdims=True))
    return h


def make_dataset(n: int, rng: np.random.Generator, train: bool):
    """返回 h(2,Nc)、y(2,Nc)、mask(1,Nc) 的 float32 数组；训练时密度/SNR 随机化。"""
    h = gen_batch_channels(n, rng)
    y = np.zeros_like(h)
    mask = np.zeros((n, NC), dtype=bool)
    for i in range(n):
        d = rng.uniform(1 / 16, 1 / 2) if train else 0.25
        snr = rng.uniform(0, 30) if train else None
        mask[i] = random_pilot_mask(NC, d, rng)
        if train:
            y[i], _ = pilot_observe(h[i], mask[i], snr, rng)
    out = dict(
        h=np.stack([h.real, h.imag], 1).astype(np.float32),
        y=np.stack([y.real, y.imag], 1).astype(np.float32),
        mask=mask[:, None, :].astype(np.float32),
        h_complex=h,
    )
    return out


# ------------------------------------------------------------ 模型：条件 1D U-Net + 双时间嵌入
def time_embed(t: torch.Tensor, dim: int) -> torch.Tensor:
    half = dim // 2
    freqs = torch.exp(-np.log(10000) * torch.arange(half, device=t.device) / half)
    args = t[..., None] * freqs
    return torch.cat([args.sin(), args.cos()], -1)


class Block(nn.Module):
    def __init__(self, cin, cout, tdim):
        super().__init__()
        self.conv1 = nn.Conv1d(cin, cout, 3, padding=1)
        self.conv2 = nn.Conv1d(cout, cout, 3, padding=1)
        def _groups(c):
            return 8 if c % 8 == 0 else (4 if c % 4 == 0 else 1)
        self.norm1 = nn.GroupNorm(_groups(cin), cin)
        self.norm2 = nn.GroupNorm(_groups(cout), cout)
        self.tproj = nn.Linear(tdim, cout)
        self.skip = nn.Conv1d(cin, cout, 1) if cin != cout else nn.Identity()

    def forward(self, x, temb):
        h = self.conv1(F.silu(self.norm1(x)))
        h = h + self.tproj(temb)[:, :, None]
        h = self.conv2(F.silu(self.norm2(h)))
        return h + self.skip(x)


class UNet1D(nn.Module):
    """输入通道：x_t(2) + y(2) + mask(1) = 5；输出 2 通道速度场 u(x, r, t)。"""

    def __init__(self, ch=(64, 128, 256), tdim=256):
        super().__init__()
        self.tdim = tdim
        self.tmlp = nn.Sequential(nn.Linear(tdim, tdim), nn.SiLU(), nn.Linear(tdim, tdim))
        c0, c1, c2 = ch
        self.enc0 = Block(5, c0, tdim)
        self.enc1 = Block(c0, c1, tdim)
        self.enc2 = Block(c1, c2, tdim)
        self.mid = Block(c2, c2, tdim)
        self.dec1 = Block(c2 + c1, c1, tdim)
        self.dec0 = Block(c1 + c0, c0, tdim)
        self.out = nn.Conv1d(c0, 2, 1)
        self.down = nn.AvgPool1d(2)

    def forward(self, x, r, t, cond):
        # cond: (B, 3, Nc) = [y_re, y_im, mask]
        temb = self.tmlp(time_embed(t, self.tdim) + time_embed(r, self.tdim))
        h0 = self.enc0(torch.cat([x, cond], 1), temb)          # (B,c0,64)
        h1 = self.enc1(self.down(h0), temb)                    # (B,c1,32)
        h2 = self.enc2(self.down(h1), temb)                    # (B,c2,16)
        m = self.mid(h2, temb)
        u1 = F.interpolate(m, scale_factor=2, mode="nearest")
        u1 = self.dec1(torch.cat([u1, h1], 1), temb)
        u0 = F.interpolate(u1, scale_factor=2, mode="nearest")
        u0 = self.dec0(torch.cat([u0, h0], 1), temb)
        return self.out(u0)


# ------------------------------------------------------------ MeanFlow 训练
def meanflow_loss(model, x1, cond, gen, fm_prob=0.25, end_prob=0.25,
                  x0_mean=None, x0_std=None):
    """MeanFlow 目标 + 自适应加权 + (t,r) 混合采样。

    (t,r) 采样配比：end_prob 比例取端点对 (0,1)（直接训练 1-NFE 映射），
    fm_prob 比例取 t=r（标准 FM，稳定瞬时速度场），其余均匀。
    x0_mean/x0_std：物理注入源先验（v1.2.1 §3.2），None 时退回 N(0, 1/2·I)。
    """
    B = x1.shape[0]
    dev = x1.device
    t = torch.rand(B, device=dev, generator=gen)
    r = torch.rand(B, device=dev, generator=gen)
    t, r = torch.maximum(t, r), torch.minimum(t, r)            # t >= r
    pick = torch.rand(B, device=dev, generator=gen)
    same = pick < fm_prob                                      # FM 模式
    endp = (pick >= fm_prob) & (pick < fm_prob + end_prob)     # 端点对模式
    r = torch.where(same, t, r)
    t = torch.where(endp, torch.ones_like(t), t)
    r = torch.where(endp, torch.zeros_like(r), r)
    noise = torch.randn(x1.shape, device=dev, generator=gen) / np.sqrt(2)
    if x0_mean is None:
        x0 = noise
    else:
        std = 0.5 if x0_std is None else x0_std
        x0 = x0_mean + std * noise                             # 物理先验中心化源分布
    tb = t[:, None, None]
    x_t = (1 - tb) * x0 + tb * x1
    v = x1 - x0

    def u_fn(x, t_):
        return model(x, r, t_, cond)

    u, dudt = torch.func.jvp(u_fn, (x_t, t), (v, torch.ones_like(t)))
    u_tgt = v - (t - r)[:, None, None] * dudt
    err = (u - u_tgt.detach()) ** 2
    # 自适应加权：抑制早期 du/dt 垃圾目标造成的损失尖峰
    w = 1.0 / (u_tgt.detach() ** 2).mean(dim=(1, 2), keepdim=True) + 1e-3
    return (err * w).mean()


@torch.no_grad()
def one_step_sample(model, cond, gen, steps=1, use_avg=True):
    """1-NFE；多步时 use_avg=True 走 MeanFlow 子区间平均速度，False 走瞬时速度 Euler。"""
    B = cond.shape[0]
    x = torch.randn(B, 2, NC, device=cond.device, generator=gen) / np.sqrt(2)
    if steps == 1:
        r = torch.zeros(B, device=cond.device)
        t = torch.ones(B, device=cond.device)
        return x + model(x, r, t, cond)
    grid = torch.linspace(0, 1, steps + 1, device=cond.device)
    for i in range(steps):
        s = grid[i].expand(B)
        if use_avg:
            s2 = grid[i + 1].expand(B)
            x = x + (grid[i + 1] - grid[i]) * model(x, s, s2, cond)
        else:
            x = x + (grid[i + 1] - grid[i]) * model(x, s, s, cond)
    return x


# ------------------------------------------------------------ 主流程
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=6000)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--n_train", type=int, default=60000)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--warmup", type=int, default=500)
    ap.add_argument("--fm_prob", type=float, default=0.25,
                    help="t=r（标准 FM）样本比例；1.0=纯 FM 诊断模式")
    ap.add_argument("--end_prob", type=float, default=0.25,
                    help="端点对 (0,1) 样本比例（直训 1-NFE 映射）")
    ap.add_argument("--init_from", type=str, default="",
                    help="从已有 checkpoint 继续训练")
    ap.add_argument("--ema_decay", type=float, default=0.999,
                    help="EMA 衰减率；0=关闭")
    ap.add_argument("--ckpt", type=str, default="checkpoints/avf_smoke.pt")
    args = ap.parse_args()

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[env] device={dev}, torch={torch.__version__}")
    rng = np.random.default_rng(0)
    gen = torch.Generator(device=dev).manual_seed(0)

    t0 = time.time()
    data = make_dataset(args.n_train, rng, train=True)
    print(f"[data] {args.n_train} 样本生成 {time.time()-t0:.1f}s "
          f"(h: {data['h'].shape}, y: {data['y'].shape})")
    H = torch.from_numpy(data["h"]).to(dev)
    Y = torch.from_numpy(data["y"]).to(dev)
    M = torch.from_numpy(data["mask"]).to(dev)

    model = UNet1D().to(dev)
    if args.init_from and Path(args.init_from).exists():
        model.load_state_dict(torch.load(args.init_from, map_location=dev)["model"])
        print(f"[model] 继续训练自 {args.init_from}")
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[model] UNet1D 参数量 = {n_params/1e6:.2f}M  fm_prob={args.fm_prob} end_prob={args.end_prob}")
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    warm = torch.optim.lr_scheduler.LinearLR(opt, 1e-2, 1.0, args.warmup)
    cos = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.steps - args.warmup)
    sched = torch.optim.lr_scheduler.SequentialLR(opt, [warm, cos], [args.warmup])
    ema = AveragedModel(model, avg_fn=get_ema_multi_avg_fn(args.ema_decay)) \
        if args.ema_decay > 0 else None

    for step in range(1, args.steps + 1):
        idx = torch.randint(0, args.n_train, (args.batch,), device=dev, generator=gen)
        cond = torch.cat([Y[idx], M[idx]], 1)
        loss = meanflow_loss(model, H[idx], cond, gen,
                             fm_prob=args.fm_prob, end_prob=args.end_prob)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step(); sched.step()
        if ema is not None:
            ema.update_parameters(model)
        if step % 500 == 0:
            print(f"[train] step {step:5d}/{args.steps}  loss={loss.item():.4f}")

    eval_model = ema.module if ema is not None else model
    Path(args.ckpt).parent.mkdir(parents=True, exist_ok=True)
    torch.save(dict(model=eval_model.state_dict(), nc=NC), args.ckpt)
    print(f"[ckpt] saved ({'EMA' if ema is not None else 'raw'}) -> {args.ckpt}")

    # ---------------- 评估：NMSE vs SNR（密度 1/4），对照 LS/LMMSE 参考值
    model = eval_model
    model.eval()
    fm_only = args.fm_prob >= 1.0
    step_cfgs = [20] if fm_only else [1, 2, 4]
    use_avg = not fm_only
    print(f"[eval] 配置: steps={step_cfgs}, use_avg={use_avg}")
    print("[eval] SNR(dB) | NMSE(dB) 逐配置   (LS/LMMSE 参考: 30dB 时 -16.5/-34.9)")
    for snr in [0, 10, 20, 30]:
        n_eval = 500
        h = gen_batch_channels(n_eval, rng)
        conds, refs = [], []
        for i in range(n_eval):
            mask = random_pilot_mask(NC, 0.25, rng)
            y, _ = pilot_observe(h[i], mask, snr, rng)
            c = np.concatenate([np.stack([y.real, y.imag]), mask[None].astype(np.float32)])
            conds.append(c); refs.append(h[i])
        conds = torch.from_numpy(np.stack(conds)).float().to(dev)
        refs = np.stack(refs)
        row = []
        for steps in step_cfgs:
            est = one_step_sample(model, conds, gen, steps=steps, use_avg=use_avg)
            est = est.cpu().numpy()
            est = est[:, 0] + 1j * est[:, 1]
            row.append(np.mean([nmse_db(est[i], refs[i]) for i in range(n_eval)]))
        print(f"[eval] {snr:6d} | " + " | ".join(f"{v:8.2f}" for v in row))

    # ---------------- 延迟：单样本 1-NFE
    c1 = conds[:1]
    for _ in range(10):
        one_step_sample(model, c1, gen, 1)                    # warmup
    torch.cuda.synchronize() if dev == "cuda" else None
    t0 = time.perf_counter()
    reps = 200
    for _ in range(reps):
        one_step_sample(model, c1, gen, 1)
    torch.cuda.synchronize() if dev == "cuda" else None
    print(f"[latency] 1-NFE 单样本 = {(time.perf_counter()-t0)/reps*1e3:.2f} ms")


if __name__ == "__main__":
    main()
