# Additional measurements (revision, round 2)

Scripts used for the additional measurements on the Jetson Nano (JetPack 4.6, TensorRT 8.0.1) in the second revision.
They follow the measurement loops of the original scripts (Dr05_infer_rt_e2e.py, Dr07_infer_pt_e2e.py, Dr07_infer_pt_acc.py, Dr02_prepGPU2CPU.py).
Paths assume the working folder /home/jetson/onnx2trt-env.

| Script | Purpose |
|---|---|
| `Dr13_sessions_all.py`, `run_sessions_all.sh` | E2E latency of all 12 configurations (PyTorch/hybrid x base/k3/dsc x FP32/FP16) in repeated sessions |
| `run_bench.sh` (uses `Dr13_sessions_all.py ... bench`) | PyTorch E2E latency with `torch.backends.cudnn.benchmark` = False / True (Appendix B) |
| `Dr12_dsc_fp16_builds.py`, `run_dsc_builds.sh` | Independent FP16 builds of LN-dsc, each measured as a hybrid FP16 ACNN-dsc model (Section 5.1) |
| `Dr07_pt_acc_variants.py` | PyTorch FP32/FP16 accuracy of the three ACNN variants on the 1,200 test images (Appendix A) |
| `Dr02_prepCPU_th.py`, `run_th1.sh` | CPU-only FP32 stepwise preprocessing with default OpenCV threads and with OpenCV restricted to one thread (Table 3) |
