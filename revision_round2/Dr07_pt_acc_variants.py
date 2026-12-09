# PyTorch FP32/FP16 accuracy of ACNN-base, ACNN-k3, ACNN-dsc on the 1,200 test images (Jetson Nano)
# Same composition as the hybrid models: LN of each variant + ROI sampler (64) + CN of ACNN-dsc.
# Based on Dr07_infer_pt_acc.py. Run: python3 Dr07_pt_acc_variants.py | tee Dr11_acc_pt_variants.txt
import os
from glob import glob
import cv2
import torch
from myutils import load_model, load_label
from si02_model_ver9 import ClassifierNet, LocalizerNet, ClassifierNetV2, LocalizerNetV2, \
    LocalizerNet3Dsconv, OnlyClassifierNet, ClassifierNetVf   # needed to unpickle the checkpoints

classnames = {0: 'p1069', 1: 'p1071', 2: 'p3707', 3: 'p3709'}
device = 'cuda:0'
ROOT = '/home/jetson/onnx2trt-env'
ACNN_PATH = ROOT + '/2024_0926_0613_64_best_classifier.pth'    # LN-dsc + CN
LN_PATHS = {
    'ACNN-base': ROOT + '/2024_0913_2055_base_localizer.pth',  # LN-base
    'ACNN-k3':   ROOT + '/2024_0912_1544_best_localizer.pth',  # LN-k3 (best)
    'ACNN-dsc':  None,                                         # LN-dsc (own)
}
roi_size = 64

img_paths = sorted(glob(os.path.join(ROOT, 'datasets/images/test', '*.jpg')), key=os.path.basename)
print('test images:', len(img_paths))


def build(variant, fp16):
    acnn = load_model(ACNN_PATH, device='cpu', half=False)
    if LN_PATHS[variant] is not None:
        acnn.localizer = load_model(LN_PATHS[variant], device='cpu', half=False).localizer
    acnn.eval()
    for p in acnn.parameters():
        p.requires_grad = False
    acnn.to(device)
    dtype = torch.float16 if fp16 else torch.float32
    if fp16:
        acnn.half()
    acnn.theta = torch.zeros(1, 2, 3, dtype=dtype, device=device)
    acnn.theta[:, 0, 0] = roi_size / 640
    acnn.theta[:, 1, 1] = roi_size / 480
    return acnn


summary = []
with torch.no_grad():
    for variant in ['ACNN-base', 'ACNN-k3', 'ACNN-dsc']:
        for fp16 in [False, True]:
            acnn = build(variant, fp16)
            tag = '{} PyTorch {}'.format(variant, 'FP16' if fp16 else 'FP32')
            print('\n===', tag)
            errors = []
            for img_path in img_paths:
                lbl_path = img_path.replace('images', 'labels').replace('.jpg', '.txt')
                gt_cls, _, _ = load_label(lbl_path, resolution=None)
                img = cv2.cvtColor(cv2.imread(img_path, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
                img = torch.from_numpy(img).permute(2, 0, 1).cuda()
                img = (img.half() if fp16 else img.float()).div(255.0).unsqueeze(0)
                out = acnn(img)
                cls_id = torch.argmax(out).item()
                if cls_id != gt_cls:
                    errors.append(os.path.basename(img_path))
                    print('  {} -> {} ({:.1f}%)'.format(os.path.basename(img_path),
                                                       classnames[cls_id], torch.max(out).item() * 100))
            acc = 100.0 * (len(img_paths) - len(errors)) / len(img_paths)
            print('Error 개수 : {}   Accuracy : {:.2f}%'.format(len(errors), acc))
            summary.append((tag, len(errors), acc))
            del acnn
            torch.cuda.empty_cache()

print('\n=== Summary')
for tag, n, acc in summary:
    print('{:28s} errors={:3d}  accuracy={:.2f}%'.format(tag, n, acc))
