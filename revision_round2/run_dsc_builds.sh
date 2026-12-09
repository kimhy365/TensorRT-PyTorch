#!/bin/bash
# R3-3 (Jetson Nano, MAXN, after `sudo jetson_clocks`). Each run is a separate process (= session).
#  sessions : ACNN-k3 hybrid FP16 with the paper's engines, 3 times
#  original : ACNN-dsc hybrid FP16 with the paper's engines, once
#  builds   : ACNN-dsc hybrid FP16 with 5 new, independent LN-dsc FP16 builds
cd /home/jetson/onnx2trt-env
mkdir -p rev2_builds
for tag in k3_s1 k3_s2 k3_s3 orig 1 2 3 4 5; do
    python3 Dr12_dsc_fp16_builds.py $tag 2>&1 | tee rev2_builds/log_${tag}.txt
    sleep 10
done
grep -h "E2E\|accuracy" rev2_builds/log_*.txt
