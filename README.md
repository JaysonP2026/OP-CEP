OP-CEP supplementary materials
==============================

Directory layout
----------------
code/training/        Training and evaluation code (PyTorch)
code/data_pipeline/   Channel simulator (sparse-path / Jakes-TDL) and smoke test
results/              Raw experiment outputs (JSON) and figure PNGs behind each table/figure
checkpoints/          Trained model weights (.pt)

Script-to-experiment map (code/training/)
-----------------------------------------
opcep_temporal.py        Main OP-CEP model training (Table: main results)
opcep_correct.py         Learnable measurement-correction module
opcep_calibrate.py       Split-conformal calibration (Tables: calibration, conditional PICP)
opcep_sweeps.py          SNR / pilot-density sweeps (Figure: sweeps)
opcep_adapt.py           Label-free LoRA deployment adaptation (Table: adaptation/anchor)
_patch_adapt.py          Patch for the adaptation run
opcep_active_pilot.py    Posterior-driven active piloting (Table: active pilot)
opcep_energy_latency.py  Energy/latency measurement (Table: efficiency)
opcep_eval_residual.py   Residual / pilot-residual diagnostics
opcep_robustness.py      Zero-shot Jakes-TDL robustness check
physics_prior.py         Physics-prior front end (matching pursuit + ridge LS + lag-1 Doppler)
physics_prior_test.py    Front-end unit test
avf_baseline.py          AVF-CE baseline reproduction
avf_ce_main.py           AVF-CE main run
mfcsi_main.py            MeanFlow-CSI baseline reproduction

Notes
-----
- results/*.json are the raw numbers behind the tables and figures in the paper.
- checkpoints/opcep_full.pt (+_s1/_s2) are the three seeds of the main model;
  opcep_causal.pt is the matched causal-history retraining.
