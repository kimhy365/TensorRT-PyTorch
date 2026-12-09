#!/bin/bash
# R3-2: PyTorch E2E latency with the default cuDNN setting and with torch.backends.cudnn.benchmark=True,
# measured alternately in the same session (3 models x FP32/FP16 x default/bench = 12 runs)
cd /home/jetson/onnx2trt-env
mkdir -p rev2_sessions
for v in base k3 dsc; do
  for p in 32 16; do
    for mode in default bench; do
      python3 Dr13_sessions_all.py pt $v $p b1 $mode 2>&1 | grep -v "WARNING\|logger\|runner or refitter\|retrieved with" | tee -a rev2_sessions/log_bench.txt
      sleep 5
    done
  done
done
echo "===== summary"
grep "P50" rev2_sessions/log_bench.txt
