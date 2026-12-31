# -*- coding: utf-8 -*-
"""
opcep_temporal.py — OP-CEP 时序条件模块（估计-预测联合，W4 冒烟测试）

对应 v1.2.1 §3.1/§3.2：在单个 MeanFlow 一步生成模型中联合输出
x = [h_t; h_{t+1}; ...; h_{t+K}]（(K+1)×2×Nc），条件 = 历史窗 + 当前导频（mask 双通道）。
本脚本验证：时序条件编码器 + 联合向量生成 端到端可训练，且预测步 NMSE 显著优于
"沿用旧信道"（genie persistence，即信道老化下界）。

复用 avf_baseline 的 Block/time_embed/meanflow_loss（模型签名一致：(x,r,t,cond)→u）。
"""

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "data_pipeline"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from tdl_channel import Scenario, generate_sequence, random_pilot_mask, pilot_observe, nmse_db  # noqa: E402
from avf_baseline import Block, time_embed, meanflow_loss  # noqa: E402
from physics_prior import physics_prior, physics_prior_fast  # noqa: E402

NC = 64
W_HIST = 4          # 历史窗长
K_PRED = 3          # 预测步数（60 km/h @ 3.5GHz 时 K_max=4 以内）


def _lmmse_exp_pdp(y, mask, noise_var, nc=NC, scs=30e3, tau_rms=0.3e-6):
    """指数 PDP 假定统计的 LMMSE（因果历史用；与 opcep_active_pilot.lmmse_exp_pdp 同式，
    此处本地复制以避免循环导入）。"""
    k = np.arange(nc)
    dk = np.subtract.outer(k, k)
    R = 1.0 / (1 + 1j * 2 * np.pi * scs * tau_rms * dk)
    idx = np.where(mask)[0]
    R_pp = R[np.ix_(idx, idx)] + noise_var * np.eye(len(idx))
    return R[:, idx] @ np.linalg.solve(R_pp, y[idx])


# ------------------------------------------------------------ 数据：时变序列 → 滑窗样本
def gen_temporal_dataset(n_seqs: int, n_slots: int, rng: np.random.Generator,
                         train: bool, win_per_seq: int = 8, speed: float = 60.0,
                         physics: bool = False, scen_kw: dict | None = None,
                         causal_hist: bool = False):
    """生成序列并切多窗。返回 tgt/cond/hist/ref；physics=True 时附 μ_phy 源先验。

    scen_kw：覆盖 Scenario 的跨场景参数（fc/n_paths/tau_scale 等，§3.4 适配实验用）。
    causal_hist=True：GRU 历史改为因果 LMMSE 估计（过去槽导频观测经指数-PDP LMMSE），
    与复审 🔴1 修复口径一致；需要历史观测，与 physics 分支共享同一组 Yh。
    """
    tgts, conds, hists, refs, mus = [], [], [], [], []
    W_obs = max(W_HIST, 8)                                   # 物理先验需要更长历史窗
    kw = dict(mode="sparse_paths", fc=3.5e9, speed_kmh=speed,
              nc=NC, scs=30e3, n_slots=n_slots, slot_dur=0.5e-3, n_paths=6)
    if scen_kw:
        kw.update(scen_kw)
    for i in range(n_seqs):
        sc = Scenario(seed=int(rng.integers(1e9)), **kw)
        H = generate_sequence(sc)["H"]                     # (n_slots, Nc)
        for _ in range(win_per_seq):
            s = int(rng.integers(W_obs, n_slots - K_PRED))
            hist = H[s - W_HIST:s]                              # (W, Nc) 给 GRU
            tgt = H[s:s + K_PRED + 1]                           # (K+1, Nc)
            d = rng.uniform(1 / 16, 1 / 2) if train else 0.25
            snr = rng.uniform(0, 30) if train else 20.0
            mask = random_pilot_mask(NC, d, rng)
            y, _ = pilot_observe(H[s], mask, snr, rng)
            tgt_ri = np.stack([tgt.real, tgt.imag], 1).reshape((K_PRED + 1) * 2, NC)
            ymask = np.concatenate([np.stack([y.real, y.imag]),
                                    mask[None].astype(np.float32)])     # (3, Nc)
            cond = np.tile(ymask, (K_PRED + 1, 1))                     # ((K+1)*3, Nc)
            tgts.append(tgt_ri); conds.append(cond)
            refs.append(tgt)
            if physics or causal_hist:
                # 历史观测：历史窗共享固定导频图样（向量化 physics_prior_fast）
                Yh = np.zeros((W_obs, NC), dtype=np.complex128)
                nvh = np.zeros(W_obs)
                mh = random_pilot_mask(NC, d, rng)
                for j in range(W_obs):
                    Yh[j], nvh[j] = pilot_observe(H[s - W_obs + j], mh, snr, rng)
            if causal_hist:
                # 因果历史：过去 W_HIST 槽的 LMMSE 估计（指数 PDP 假定统计）
                hist = np.stack([_lmmse_exp_pdp(Yh[W_obs - W_HIST + j], mh,
                                                nvh[W_obs - W_HIST + j])
                                 for j in range(W_HIST)])
            hists.append(np.concatenate([hist.real, hist.imag], -1))   # (W, 2Nc)
            if physics:
                mu, q, gated = physics_prior_fast(Yh, mh, K_PRED, NC, 30e3)
                mus.append(np.stack([mu.real, mu.imag], 1).reshape((K_PRED + 1) * 2, NC))
    out = dict(tgt=np.stack(tgts).astype(np.float32),
               cond=np.stack(conds).astype(np.float32),
               hist=np.stack(hists).astype(np.float32),
               ref=np.stack(refs))
    if physics:
        out["mu"] = np.stack(mus).astype(np.float32)
    return out


# ------------------------------------------------------------ 模型：联合向量 U-Net + GRU 历史编码器
class TemporalUNet(nn.Module):
    """输入：x ((K+1)*2, Nc) + cond ((K+1)*3, Nc)；历史 (W, 2Nc) 经 GRU 汇入时间嵌入。"""

    def __init__(self, k_pred=K_PRED, nc=NC, ch=(64, 128, 256), tdim=256, hist_dim=128):
        super().__init__()
        self.kp1 = k_pred + 1
        in_ch = self.kp1 * 5
        out_ch = self.kp1 * 2
        self.tdim = tdim
        self.tmlp = nn.Sequential(nn.Linear(tdim, tdim), nn.SiLU(), nn.Linear(tdim, tdim))
        self.gru = nn.GRU(2 * nc, hist_dim, batch_first=True)
        self.hproj = nn.Linear(hist_dim, tdim)
        c0, c1, c2 = ch
        self.enc0 = Block(in_ch, c0, tdim)
        self.enc1 = Block(c0, c1, tdim)
        self.enc2 = Block(c1, c2, tdim)
        self.mid = Block(c2, c2, tdim)
        self.dec1 = Block(c2 + c1, c1, tdim)
        self.dec0 = Block(c1 + c0, c0, tdim)
        self.out = nn.Conv1d(c0, out_ch, 1)
        self.down = nn.AvgPool1d(2)

    def encode_hist(self, hist):
        """历史窗编码（在 JVP 外计算——cuDNN RNN 不支持 functorch 包装张量）。"""
        _, h_n = self.gru(hist)                                # h_n: (1, B, hist_dim)
        return self.hproj(h_n.squeeze(0))                      # (B, tdim)

    def forward(self, x, r, t, cond, hemb):
        temb = self.tmlp(time_embed(t, self.tdim) + time_embed(r, self.tdim))
        temb = temb + hemb
        h0 = self.enc0(torch.cat([x, cond], 1), temb)
        h1 = self.enc1(self.down(h0), temb)
        h2 = self.enc2(self.down(h1), temb)
        m = self.mid(h2, temb)
        u1 = F.interpolate(m, scale_factor=2, mode="nearest")
        u1 = self.dec1(torch.cat([u1, h1], 1), temb)
        u0 = F.interpolate(u1, scale_factor=2, mode="nearest")
        u0 = self.dec0(torch.cat([u0, h0], 1), temb)
        return self.out(u0)


@torch.no_grad()
def sample_1nfe(model, cond, hist, gen, x0_mean=None, x0_std=0.5):
    B = cond.shape[0]
    hemb = model.encode_hist(hist)
    noise = torch.randn(B, model.kp1 * 2, NC, device=cond.device, generator=gen) / np.sqrt(2)
    x = noise if x0_mean is None else x0_mean + x0_std * noise
    r = torch.zeros(B, device=cond.device)
    t = torch.ones(B, device=cond.device)
    return x + model(x, r, t, cond, hemb)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--n_train", type=int, default=30000)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--init_from", type=str, default="")
    ap.add_argument("--physics", action="store_true",
                    help="启用物理注入源先验（μ_phy 中心化 x0）")
    ap.add_argument("--x0_std", type=float, default=0.5,
                    help="物理先验下源分布扰动幅度 σ_0")
    ap.add_argument("--ckpt", type=str, default="checkpoints/opcep_temporal_smoke.pt")
    args = ap.parse_args()

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    rng = np.random.default_rng(7)
    gen = torch.Generator(device=dev).manual_seed(7)
    print(f"[env] device={dev}")

    t0 = time.time()
    data = gen_temporal_dataset(args.n_train // 8, 32, rng, train=True, win_per_seq=8,
                                physics=args.physics)
    print(f"[data] {len(data['tgt'])} 样本 {time.time()-t0:.1f}s  tgt{data['tgt'].shape}"
          f"{'  +μ_phy' if args.physics else ''}")
    T = torch.from_numpy(data["tgt"]).to(dev)
    C = torch.from_numpy(data["cond"]).to(dev)
    Hi = torch.from_numpy(data["hist"]).to(dev)
    MU = torch.from_numpy(data["mu"]).to(dev) if args.physics else None

    model = TemporalUNet().to(dev)
    if args.init_from and Path(args.init_from).exists():
        model.load_state_dict(torch.load(args.init_from, map_location=dev)["model"])
        print(f"[model] 继续训练自 {args.init_from}")
    print(f"[model] TemporalUNet 参数量 = {sum(p.numel() for p in model.parameters())/1e6:.2f}M")
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    warm = torch.optim.lr_scheduler.LinearLR(opt, 1e-2, 1.0, 300)
    cos = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.steps - 300)
    sched = torch.optim.lr_scheduler.SequentialLR(opt, [warm, cos], [300])

    n = len(T)
    for step in range(1, args.steps + 1):
        idx = torch.randint(0, n, (args.batch,), device=dev, generator=gen)
        cond = torch.cat([C[idx], ], 1)
        hemb = model.encode_hist(Hi[idx])                    # JVP 外计算（梯度正常回传）
        x0m = MU[idx] if MU is not None else None
        loss = meanflow_loss(
            lambda x, r_, t_, c_: model(x, r_, t_, c_, hemb),
            T[idx], cond, gen, fm_prob=0.25, end_prob=0.25,
            x0_mean=x0m, x0_std=args.x0_std)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step(); sched.step()
        if step % 500 == 0:
            print(f"[train] step {step:5d}/{args.steps}  loss={loss.item():.4f}")

    Path(args.ckpt).parent.mkdir(parents=True, exist_ok=True)
    torch.save(dict(model=model.state_dict()), args.ckpt)
    print(f"[ckpt] saved -> {args.ckpt}")

    # ---------------- 评估：逐预测步 NMSE vs genie persistence（老化下界）
    model.eval()
    ev = gen_temporal_dataset(120, 32, rng, train=False, physics=args.physics)
    Cev = torch.from_numpy(ev["cond"]).float().to(dev)
    Hev = torch.from_numpy(ev["hist"]).float().to(dev)
    MUev = torch.from_numpy(ev["mu"]).float().to(dev) if args.physics else None
    ref = ev["ref"]                                           # (N, K+1, Nc) 复数
    M_POST = 8                                                # 后验均值样本数（论文方法本体）
    ests = []
    for _ in range(M_POST):
        e = sample_1nfe(model, Cev, Hev, gen, x0_mean=MUev,
                        x0_std=args.x0_std).cpu().numpy()     # (N, (K+1)*2, Nc)
        e = e.reshape(len(e), K_PRED + 1, 2, NC)
        ests.append(e[:, :, 0] + 1j * e[:, :, 1])
    ests = np.stack(ests)                                     # (M, N, K+1, Nc)
    est1, estm = ests[0], ests.mean(0)
    print(f"[eval] SNR=20, 密度=1/4, N={len(ref)}, 后验均值 M={M_POST}")
    print("[eval] horizon | 单样本 NMSE | 后验均值 NMSE | genie persistence(老化下界)")
    for k in range(K_PRED + 1):
        nm1 = np.mean([nmse_db(est1[i, k], ref[i, k]) for i in range(len(ref))])
        nmm = np.mean([nmse_db(estm[i, k], ref[i, k]) for i in range(len(ref))])
        nm_pers = np.mean([nmse_db(ref[i, 0], ref[i, k]) for i in range(len(ref))])
        tag = " (估计)" if k == 0 else f" (预测+{k})"
        print(f"[eval] k={k}{tag:9s} | {nm1:9.2f} | {nmm:11.2f} | {nm_pers:10.2f}")


if __name__ == "__main__":
    main()
