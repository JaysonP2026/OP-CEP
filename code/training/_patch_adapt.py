# -*- coding: utf-8 -*-
"""给 opcep_adapt.py 打补丁：源场景保持性评估 + --tag 工件后缀。"""
p = 'training/opcep_adapt.py'
s = open(p, encoding='utf-8').read()

s = s.replace(
    'ap.add_argument("--x0_std", type=float, default=0.5)',
    'ap.add_argument("--x0_std", type=float, default=0.5)\n'
    '    ap.add_argument("--tag", type=str, default="", help="工件文件名后缀（空=adaptation.json）")')

old = (
    "    ds_ad = gen_temporal_dataset(args.n_adapt // 8, 32, rng, train=True,\n"
    "                                 win_per_seq=8, physics=True, scen_kw=tgt_kw)\n"
    "    ds_te = gen_temporal_dataset(120, 32, rng, train=False, physics=True, scen_kw=tgt_kw)\n"
    "    print(f\"[data] 适配 {len(ds_ad['tgt'])} / 测试 {len(ds_te['tgt'])}，{time.time()-t0:.1f}s\")"
)
new = (
    "    ds_ad = gen_temporal_dataset(args.n_adapt // 8, 32, rng, train=True,\n"
    "                                 win_per_seq=8, physics=True, scen_kw=tgt_kw)\n"
    "    ds_te = gen_temporal_dataset(120, 32, rng, train=False, physics=True, scen_kw=tgt_kw)\n"
    "    ds_src = gen_temporal_dataset(120, 32, rng, train=False, physics=True)  # 训练域 A\n"
    "    src0 = eval_nmse(model, corr, ds_src, gen, dev)\n"
    "    print(f\"[data] 适配 {len(ds_ad['tgt'])} / 测试 {len(ds_te['tgt'])}，{time.time()-t0:.1f}s\")\n"
    "    print(f\"[src] 源场景 A 适配前 NMSE: {np.round(src0, 2)}\")"
)
assert old in s
s = s.replace(old, new)

old = (
    "    n1 = eval_nmse(model, corr, ds_te, gen, dev)\n"
    "    print(f\"[eval] 目标场景逐 horizon NMSE（后验均值 M=8）：\")"
)
new = (
    "    n1 = eval_nmse(model, corr, ds_te, gen, dev)\n"
    "    src1 = eval_nmse(model, corr, ds_src, gen, dev)\n"
    "    print(f\"[src] 源场景 A 适配后 NMSE: {np.round(src1, 2)}\")\n"
    "    print(f\"[eval] 目标场景逐 horizon NMSE（后验均值 M=8）：\")"
)
assert old in s
s = s.replace(old, new)

old = (
    '        "target_nmse_adapted": [float(x) for x in n1],\n'
    '    }'
)
new = (
    '        "target_nmse_adapted": [float(x) for x in n1],\n'
    '        "source_nmse_before": [float(x) for x in src0],\n'
    '        "source_nmse_after": [float(x) for x in src1],\n'
    '    }'
)
assert old in s
s = s.replace(old, new)

old = (
    '    with open(outdir / "adaptation.json", "w", encoding="utf-8") as f:\n'
    '        json.dump(out, f, ensure_ascii=False, indent=1)\n'
    '    print(f"[save] {outdir / \'adaptation.json\'}")'
)
new = (
    '    fname = f"adaptation_{args.tag}.json" if args.tag else "adaptation.json"\n'
    '    with open(outdir / fname, "w", encoding="utf-8") as f:\n'
    '        json.dump(out, f, ensure_ascii=False, indent=1)\n'
    '    print(f"[save] {outdir / fname}")'
)
assert old in s
s = s.replace(old, new)

open(p, 'w', encoding='utf-8').write(s)
print('patched OK')
