#!/bin/bash
# 3 sessions x 12 configurations (PyTorch/hybrid x base/k3/dsc x FP32/FP16), one process each
cd /home/jetson/onnx2trt-env
mkdir -p rev2_sessions
for s in s1 s2 s3; do
  for fw in pt hy; do
    for v in base k3 dsc; do
      for p in 32 16; do
        python3 Dr13_sessions_all.py $fw $v $p $s 2>&1 | grep -v "WARNING\|logger\|runner or refitter\|retrieved with" | tee -a rev2_sessions/log_sessions.txt
        sleep 5
      done
    done
  done
done
grep "P50" rev2_sessions/log_sessions.txt | sort
