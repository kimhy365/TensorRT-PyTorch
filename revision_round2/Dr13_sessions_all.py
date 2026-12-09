""" R3-3: session-to-session variation of the E2E latency for all 12 configurations (Jetson Nano)
  python3 Dr13_sessions_all.py <fw> <variant> <prec> <session> [bench]
     fw      : pt (PyTorch, as in Dr07_infer_pt_e2e.py) | hy (hybrid TensorRT-PyTorch, as in Dr05_infer_rt_e2e.py)
     variant : base | k3 | dsc
     prec    : 32 | 16
     session : s1, s2, ...
  The measurement loops are those of Dr07_infer_pt_e2e.py (pt, N=1004) and Dr05_infer_rt_e2e.py (hy, N=2004).
  Statistics are computed from the last 1000 runs; all times are saved to rev2_sessions/e2e_<fw>_<variant>_<prec>_<session>.npy
"""
import os
import sys
import time
import gc
from glob import glob

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from Dr09_model_info import ClassifierNet, ClassifierNetV2, ClassifierNetVf

fw, variant, prec, session = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4]
BENCH = len(sys.argv) > 5 and sys.argv[5] == 'bench'     # optional: torch.backends.cudnn.benchmark = True
torch.backends.cudnn.benchmark = BENCH
USE_FP16 = (prec == 16)
ROOT = '/home/jetson/onnx2trt-env'
OUT_DIR = ROOT + '/rev2_sessions'
os.makedirs(OUT_DIR, exist_ok=True)
device = 'cuda:0'
BATCH_SIZE = 1
INV255 = 1 / 255.0
roi_size, in_size = 64, 96
tag = '{}_{}_{}_{}{}'.format(fw, variant, prec, session, '_bench' if BENCH else '')
img_paths = glob(ROOT + '/datasets/images/train/*.jpg')   # a distinct image for each run

if fw == 'pt':
    # ---------------------------------------------------------------- PyTorch (Dr07_infer_pt_e2e.py)
    if variant == 'base':
        acnn = ClassifierNet()
    elif variant == 'k3':
        acnn = ClassifierNetV2()
    else:
        acnn = ClassifierNetVf(); acnn.in_size = 96
    acnn.eval()
    for param in acnn.parameters():
        param.requires_grad = False
    acnn.to(device)
    if USE_FP16:
        acnn.half()
        acnn.theta = torch.zeros(BATCH_SIZE, 2, 3, dtype=torch.float16, device=device)
    else:
        acnn.theta = torch.zeros(BATCH_SIZE, 2, 3, dtype=torch.float32, device=device)
    acnn.theta[:, 0, 0] = roi_size / 640
    acnn.theta[:, 1, 1] = roi_size / 480

    N = 1004
    img_paths = img_paths[:N]
    times = np.zeros(N, dtype=np.float64)
    gc.collect()
    for i in range(N):
        img = cv2.imread(img_paths[i], cv2.IMREAD_COLOR)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = torch.from_numpy(img)
        img = img.to(device)
        if USE_FP16:
            img = img.half().div(255.0).permute(2, 0, 1).unsqueeze(0)
        else:
            img = img.float().div(255.0).permute(2, 0, 1).unsqueeze(0)
        out = acnn(img)
        torch.cuda.synchronize()
        t4 = time.perf_counter()
        prob = torch.max(out) * 100
        cls_id = torch.argmax(out).item()
        times[i] = (t4 - t0) * 1000

else:
    # ---------------------------------------------------------------- hybrid (Dr05_infer_rt_e2e.py)
    from torch2trt import TRTModule
    LN = {('base', 16): 'ln_base_trt_fp16.pth', ('base', 32): 'ln_base_trt_fp32.pth',
          ('k3', 16): 'ln_best_trt_fp16.pth',   ('k3', 32): 'ln_best_trt_fp32.pth',
          ('dsc', 16): 'ln_trt_dict_fp16.pth',  ('dsc', 32): 'ln_trt_dict.pth'}
    CN = {16: 'cn_trt_dict_fp16.pth', 32: 'cn_trt_dict.pth'}
    ln_trt = TRTModule(); ln_trt.load_state_dict(torch.load(ROOT + '/' + LN[(variant, prec)])); ln_trt.eval()
    cn_trt = TRTModule(); cn_trt.load_state_dict(torch.load(ROOT + '/' + CN[prec])); cn_trt.eval()
    if USE_FP16:
        theta = torch.zeros(BATCH_SIZE, 2, 3, dtype=torch.float16, device=device)
    else:
        theta = torch.zeros(BATCH_SIZE, 2, 3, dtype=torch.float32, device=device)
    theta[:, 0, 0] = roi_size / 640
    theta[:, 1, 1] = roi_size / 480

    N = 2004
    img_paths = img_paths[:N]
    times = np.zeros(N, dtype=np.float64)
    gc.collect()
    for i in range(N):
        img = cv2.imread(img_paths[i], cv2.IMREAD_COLOR)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = torch.from_numpy(img)
        img = img.to(device)
        if USE_FP16:
            img = img.half().mul_(INV255).permute(2, 0, 1).unsqueeze(0)
        else:
            img = img.float().mul_(INV255).permute(2, 0, 1).unsqueeze(0)
        theta[:, :, 2] = ln_trt(img)
        grid = F.affine_grid(theta, [BATCH_SIZE, 3, in_size, in_size], align_corners=False)
        roi = F.grid_sample(img, grid, align_corners=False)
        out = cn_trt(roi)
        cls_id = torch.argmax(out).item()
        torch.cuda.synchronize()
        t4 = time.perf_counter()
        times[i] = (t4 - t0) * 1000

np.save('{}/e2e_{}.npy'.format(OUT_DIR, tag), times)
last = times[-1000:]
print('[{}] P50={:.2f} ms, mean={:.2f} ms, P95={:.2f} ms, P99={:.2f} ms, max={:.2f} ms'.format(
    tag, np.median(last), last.mean(), np.percentile(last, 95), np.percentile(last, 99), last.max()))
