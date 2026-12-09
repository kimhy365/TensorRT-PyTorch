""" R3-3: repeated sessions of the paper's FP16 engines (LN-dsc, LN-k3) and independent FP16 builds of LN-dsc (Jetson Nano, TensorRT 8.0.1, torch2trt 0.5.0)
One build per process, so each build starts from a fresh TensorRT logger and builder.

  python3 Dr12_dsc_fp16_builds.py orig_s1   # LN-dsc engine used in the paper (ln_trt_dict_fp16.pth), measure only
  python3 Dr12_dsc_fp16_builds.py k3_s1     # LN-k3 engine used in the paper (ln_best_trt_fp16.pth), measure only
  python3 Dr12_dsc_fp16_builds.py 1         # new LN-dsc build #1: build + save + measure
  ...
  (see run_dsc_builds.sh)

For each engine:
  - build log (verbose)       -> printed to stdout (captured by tee in run_dsc_builds.sh)
  - hybrid FP16 E2E latency   -> same loop as Dr05_infer_rt_e2e.py (N=2004 train images),
                                 all times saved to e2e_dsc_fp16_<tag>.npy
  - accuracy (1,200 test images) with the same engine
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
import tensorrt as trt
from torch2trt import torch2trt, TRTModule
from myutils import load_model, load_label
from si02_model_ver9 import ClassifierNet, LocalizerNet, ClassifierNetV2, LocalizerNetV2, \
    LocalizerNet3Dsconv, OnlyClassifierNet, ClassifierNetVf   # needed to unpickle the checkpoints

tag = sys.argv[1] if len(sys.argv) > 1 else 'orig'
ROOT = '/home/jetson/onnx2trt-env'
ACNN_PATH = ROOT + '/2024_0926_0613_64_best_classifier.pth'   # LN-dsc + CN
CN_TRT_PATH = ROOT + '/cn_trt_dict_fp16.pth'                    # CN FP16 engine used in the paper
ORIG_LN_PATH = ROOT + '/ln_trt_dict_fp16.pth'                   # LN-dsc FP16 engine used in the paper
K3_LN_PATH = ROOT + '/ln_best_trt_fp16.pth'                     # LN-k3 FP16 engine used in the paper
OUT_DIR = ROOT + '/rev2_builds'
os.makedirs(OUT_DIR, exist_ok=True)

device = 'cuda:0'
classnames = {0: 'p1069', 1: 'p1071', 2: 'p3707', 3: 'p3709'}
INV255 = 1 / 255.0
torch.set_printoptions(sci_mode=False)

# ---------------------------------------------------------------- build (or load the original)
if tag.startswith('orig'):
    ln_path = ORIG_LN_PATH
    print('[{}] using the original LN-dsc engine: {}'.format(tag, ln_path))
elif tag.startswith('k3'):
    ln_path = K3_LN_PATH
    print('[{}] using the original LN-k3 engine: {}'.format(tag, ln_path))
else:
    ln_path = '{}/ln_dsc_fp16_b{}.pth'.format(OUT_DIR, tag)
    acnn = load_model(ACNN_PATH, device=device, half=True)       # eval, requires_grad=False, .half()
    ln = acnn.localizer
    dummy_img = torch.rand(1, 3, 480, 640).half().to(device)
    print('[{}] building LN-dsc FP16 engine (default builder settings, fp16_mode=True)'.format(tag))
    t0 = time.time()
    ln_trt_built = torch2trt(ln, [dummy_img], fp16_mode=True, log_level=trt.Logger.VERBOSE)
    print('[{}] build time: {:.1f} s'.format(tag, time.time() - t0))
    torch.save(ln_trt_built.state_dict(), ln_path)
    print('[{}] saved: {}'.format(tag, ln_path))
    del ln_trt_built, acnn, ln
    gc.collect()
    torch.cuda.empty_cache()

ln_trt = TRTModule()
ln_trt.load_state_dict(torch.load(ln_path))
ln_trt.eval()
cn_trt = TRTModule()
cn_trt.load_state_dict(torch.load(CN_TRT_PATH))
cn_trt.eval()

roi_size, in_size = 64, 96
theta = torch.zeros(1, 2, 3, dtype=torch.float16, device=device)
theta[:, 0, 0] = roi_size / 640
theta[:, 1, 1] = roi_size / 480


def infer(img_bgr):
    img = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    img = torch.from_numpy(img).to(device)
    img = img.half().mul_(INV255).permute(2, 0, 1).unsqueeze(0)
    theta[:, :, 2] = ln_trt(img)
    grid = F.affine_grid(theta, [1, 3, in_size, in_size], align_corners=False)
    roi = F.grid_sample(img, grid, align_corners=False)
    out = cn_trt(roi)
    return torch.argmax(out).item()


# ---------------------------------------------------------------- E2E latency (as in Dr05_infer_rt_e2e.py)
N = 2004
img_paths = glob(ROOT + '/datasets/images/train/*.jpg')[:N]
times = np.zeros(N, dtype=np.float64)
gc.collect()
for i in range(N):                       # no torch.no_grad(), as in Dr05_infer_rt_e2e.py
    img = cv2.imread(img_paths[i], cv2.IMREAD_COLOR)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    cls_id = infer(img)
    torch.cuda.synchronize()
    times[i] = (time.perf_counter() - t0) * 1000
np.save('{}/e2e_fp16_{}.npy'.format(OUT_DIR, tag), times)
last = times[-1000:]
print('[{}] E2E (last 1000 runs): P50={:.2f} ms, mean={:.2f} ms, P95={:.2f} ms, P99={:.2f} ms'.format(
    tag, np.median(last), last.mean(), np.percentile(last, 95), np.percentile(last, 99)))

# ---------------------------------------------------------------- accuracy (1,200 test images)
test_paths = sorted(glob(ROOT + '/datasets/images/test/*.jpg'), key=os.path.basename)
errors = []
with torch.no_grad():
    for p in test_paths:
        gt_cls, _, _ = load_label(p.replace('images', 'labels').replace('.jpg', '.txt'), resolution=None)
        if infer(cv2.imread(p, cv2.IMREAD_COLOR)) != gt_cls:
            errors.append(os.path.basename(p))
acc = 100.0 * (len(test_paths) - len(errors)) / len(test_paths)
print('[{}] accuracy: {:.2f}% ({} errors / {}) {}'.format(tag, acc, len(errors), len(test_paths), errors))
