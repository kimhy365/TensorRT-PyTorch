#!/bin/bash
# R3-4: CPU-only FP32 stepwise preprocessing, default vs OpenCV 1 thread, alternately (3 times each)
cd /home/jetson/onnx2trt-env
mkdir -p rev2_th1
for r in 1 2 3; do
  for mode in default th1; do
    echo "##### run $r $mode" | tee -a rev2_th1/log_th1.txt
    python3 Dr02_prepCPU_th.py $mode > rev2_th1/out_${mode}_${r}.txt 2>&1
    grep -A4 "Median" rev2_th1/out_${mode}_${r}.txt | tee -a rev2_th1/log_th1.txt
    sleep 5
  done
done
