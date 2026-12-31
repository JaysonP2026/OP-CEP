# -*- coding: utf-8 -*-
"""
opcep_adapt.py — 免真值跨场景适配（v1.2.1 §3.4）

- 场景 A（训练域）：3.5 GHz / 60 km/h / 6 径 / τ 扩展 0.3 μs（opcep_corr_smoke.pt 已训好）；
- 场景 B（适配目标，HRF 风格）：510 MHz / 40 km/h / 10 径 / τ 扩展 1.0 μs；
- 适配：冻结主干，LoRA（rank=8，B 零初始化起步无操作），
  损失只用观测重构 ||(y − x̂_corr)·mask||² + β·||ΔLoRA||²——**全程不用场景 B 信道真值**；
  μ_phy 也由场景 B 观测计算（粗估计器不需要真值）；
- 对照：零样本 vs LoRA 适配后（后验均值 M=8 逐 horizon NMSE），报告适配墙钟时间。
"""

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "data_pipeline"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from tdl_channel import nmse_db  # noqa: E402
from opcep_temporal import TemporalUNet, gen_temporal_dataset, NC, K_PRED  # noqa: E402
from opcep_correct import CorrNet, build_resid, mask_channels, unpack_cond  # noqa: E402

KP1 = K_PRED + 1
SCEN_B = dict(fc=510e6, speed_kmh=40.0, n_paths=10, tau_scale=1.0e-6)   # HRF 风格
SCEN_C = dict(fc=5.9e9, speed_kmh=120.0, n_paths=4, tau_scale=0.15e-6)  # V2X 高速（K_max≈1）


# ------------------------------------------------------------ LoRA
class LoRAConv1d(nn.Module):
    def __init__(self, base: nn.Conv1d, rank: int = 8):
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad_(False)
        self.A = nn.Conv1d(base.in_channels, rank, base.kernel_size,
                           padding=base.padding, bias=False)
        self.B = nn.Conv1d(rank, base.out_channels, 1, bias=False)
        nn.init.zeros_(self.B.weight)                        # 零初始化 → 起步无操作

    def forward(self, x):
        return self.base(x) + self.B(self.A(x))


def inject_lora(model: nn.Module, rank: int = 8) -> int:
    """把 Block 内的 conv1/conv2 替换为 LoRA 包装。返回 LoRA 参数数。"""
    from avf_baseline import Block
    n = 0
    for m in model.modules():
        if isinstance(m, Block):
            m.conv1 = LoRAConv1d(m.conv1, rank)
            m.conv2 = LoRAConv1d(m.conv2, rank)
    for p in model.parameters():
        if p.requires_grad:
            n += p.numel()
    return n


@torch.no_grad()
def posterior_mean(model, corr, C, H, MU, gen, m=8, x0_std=0.5):
    hemb = model.encode_hist(H)
    outs = []
    for _ in range(m):
        noise = torch.randn(len(C), KP1 * 2, NC, device=C.device, generator=gen) / np.sqrt(2)
        x0 = MU + x0_std * noise
        x = x0 + model(x0, torch.zeros(len(C), device=C.device),
                       torch.ones(len(C), device=C.device), C, hemb)
        x = x + corr(x, build_resid(x, C, KP1), mask_channels(C, KP1))
        outs.append(x.cpu().numpy())
    a = np.stack(outs).mean(0).reshape(len(C), KP1, 2, NC)
    return a[:, :, 0] + 1j * a[:, :, 1]


def eval_nmse(model, corr, ds, gen, dev, m=8):
    C = torch.from_numpy(ds["cond"]).float().to(dev)
    H = torch.from_numpy(ds["hist"]).float().to(dev)
    MU = torch.from_numpy(ds["mu"]).float().to(dev)
    est = posterior_mean(model, corr, C, H, MU, gen, m=m)
    ref = ds["ref"]
    return [np.mean([nmse_db(est[i, k], ref[i, k]) for i in range(len(ref))])
            for k in range(KP1)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=str, default="checkpoints/opcep_corr_smoke.pt")
    ap.add_argument("--n_adapt", type=int, default=8000, help="适配用场景 B 样本数")
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--beta", type=float, default=1e-3, help="||ΔLoRA||² 正则权重")
    ap.add_argument("--lam_anchor", type=float, default=1.0, help="自蒸馏锚定权重")
    ap.add_argument("--x0_std", type=float, default=0.5)
    ap.add_argument("--tag", type=str, default="", help="工件文件名后缀（空=adaptation.json）")
    args = ap.parse_args()

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    rng = np.random.default_rng(33)
    gen = torch.Generator(device=dev).manual_seed(33)
    ckpt = torch.load(args.ckpt, map_location=dev)
    model = TemporalUNet().to(dev); model.load_state_dict(ckpt["model"])
    corr = CorrNet(KP1, NC).to(dev); corr.load_state_dict(ckpt["corr"]); corr.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    model.eval()                                             # LoRA 注入后内部模块仍前向

    t0 = time.time()
    # ---------------- 零样本扫描：选退化最大的目标场景
    print("[scan] 零样本 NMSE（后验均值 M=8）：")
    scans = {}
    for name, kw in [("B: HRF 510MHz/40kmh/10径/τ=1μs", SCEN_B),
                     ("C: V2X 5.9GHz/120kmh/4径/τ=0.15μs", SCEN_C)]:
        ds = gen_temporal_dataset(120, 32, rng, train=False, physics=True, scen_kw=kw)
        n0 = eval_nmse(model, corr, ds, gen, dev)
        scans[name] = (kw, n0)
        print(f"[scan] {name}: k=0..3 = {np.round(n0, 2)}")
    tgt_name = max(scans, key=lambda k: scans[k][1][0])      # k=0 NMSE 最高=退化最大者
    tgt_kw, n0 = scans[tgt_name]
    print(f"[scan] 选退化最大场景 -> {tgt_name}")

    ds_ad = gen_temporal_dataset(args.n_adapt // 8, 32, rng, train=True,
                                 win_per_seq=8, physics=True, scen_kw=tgt_kw)
    ds_te = gen_temporal_dataset(120, 32, rng, train=False, physics=True, scen_kw=tgt_kw)
    ds_src = gen_temporal_dataset(120, 32, rng, train=False, physics=True)  # 训练域 A
    src0 = eval_nmse(model, corr, ds_src, gen, dev)
    print(f"[data] 适配 {len(ds_ad['tgt'])} / 测试 {len(ds_te['tgt'])}，{time.time()-t0:.1f}s")
    print(f"[src] 源场景 A 适配前 NMSE: {np.round(src0, 2)}")

    # ---------------- LoRA 适配（免真值：观测重构 + 冻结模型自蒸馏锚定）
    import copy
    model_frozen = copy.deepcopy(model)                      # 锚定用零样本模型
    for p in model_frozen.parameters():
        p.requires_grad_(False)
    model_frozen.eval()
    n_lora = inject_lora(model, rank=8)
    model.to(dev)                                            # LoRA 层在注入后才创建，需上 GPU
    print(f"[adapt] LoRA 可训练参数 = {n_lora/1e3:.1f}K（主干冻结）")
    lora_params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.Adam(lora_params, lr=args.lr)
    C = torch.from_numpy(ds_ad["cond"]).float().to(dev)
    H = torch.from_numpy(ds_ad["hist"]).float().to(dev)
    MU = torch.from_numpy(ds_ad["mu"]).float().to(dev)
    n = len(C)
    t_start = time.time()
    for step in range(1, args.steps + 1):
        idx = torch.randint(0, n, (args.batch,), device=dev, generator=gen)
        cond, mu = C[idx], MU[idx]
        hemb = model.encode_hist(H[idx])
        noise = torch.randn(len(idx), KP1 * 2, NC, device=dev, generator=gen) / np.sqrt(2)
        x0 = mu + args.x0_std * noise
        z0 = torch.zeros(len(idx), device=dev)
        o1 = torch.ones(len(idx), device=dev)
        x = x0 + model(x0, z0, o1, cond, hemb)
        x = x + corr(x, build_resid(x, cond, KP1), mask_channels(cond, KP1))
        with torch.no_grad():                                # 自蒸馏锚定：冻结模型同输入输出
            hemb_f = model_frozen.encode_hist(H[idx])
            xf = x0 + model_frozen(x0, z0, o1, cond, hemb_f)
            xf = xf + corr(xf, build_resid(xf, cond, KP1), mask_channels(cond, KP1))
        # 免真值损失：导频观测重构 + 非导频/未来时隙锚定先验
        y, m = unpack_cond(cond, KP1)
        xr = x.reshape(len(idx), KP1, 2, NC)
        l_obs = (((y[:, 0] - xr[:, 0]) * m[:, 0]) ** 2).mean()
        l_anchor = ((x - xf) ** 2).mean()
        loss = l_obs + args.lam_anchor * l_anchor
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if step % 100 == 0:
            print(f"[adapt] step {step:4d}/{args.steps}  l_obs={l_obs.item():.5f}  "
                  f"l_anchor={l_anchor.item():.5f}")
    t_adapt = time.time() - t_start
    print(f"[adapt] 适配完成，墙钟 {t_adapt:.1f}s（{args.steps} 步）")

    # ---------------- 适配后评估
    n1 = eval_nmse(model, corr, ds_te, gen, dev)
    src1 = eval_nmse(model, corr, ds_src, gen, dev)
    print(f"[src] 源场景 A 适配后 NMSE: {np.round(src1, 2)}")
    print(f"[eval] 目标场景逐 horizon NMSE（后验均值 M=8）：")
    print("[eval] horizon | 零样本 | LoRA 适配后")
    for k in range(KP1):
        print(f"[eval] k={k} | {n0[k]:8.2f} | {n1[k]:8.2f}")

    # ---------------- 工件落盘（评审 P0：适配数字可追溯）
    import json
    out = {
        "ckpt": args.ckpt, "steps": args.steps, "lr": args.lr,
        "lam_anchor": args.lam_anchor, "x0_std": args.x0_std,
        "lora_rank": 8, "lora_params": int(n_lora),
        "wall_clock_s": round(t_adapt, 1),
        "zero_shot_scan": {name: [float(x) for x in v[1]] for name, v in scans.items()},
        "target_scenario": tgt_name,
        "target_nmse_zero_shot": [float(x) for x in n0],
        "target_nmse_adapted": [float(x) for x in n1],
        "source_nmse_before": [float(x) for x in src0],
        "source_nmse_after": [float(x) for x in src1],
    }
    outdir = Path(__file__).resolve().parent.parent / "results"
    outdir.mkdir(exist_ok=True)
    fname = f"adaptation_{args.tag}.json" if args.tag else "adaptation.json"
    with open(outdir / fname, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print(f"[save] {outdir / fname}")


if __name__ == "__main__":
    main()
