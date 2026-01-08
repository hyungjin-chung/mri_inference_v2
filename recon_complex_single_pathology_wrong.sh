#!/bin/bash

export CUDA_VISIBLE_DEVICES=0


strings=(
    "bone-fracture/contusion/dislocation" 
    "bone- subchondral edema" 
    "joint bodies" 
    "joint effusion" 
    "lcl complex - low-mod grade sprain" 
)

# x4, correct pathology
for item in "${strings[@]}"; do
    echo ${item}
    for cfg_scale in 1.0 2.0 3.0; do
        echo cfg scale = ${cfg_scale}
        for eta in 0.8; do
            echo eta = ${eta}
            python recon_complex_single_pathology_wrong.py \
                --use_clip \
                --cfg_scale ${cfg_scale} \
                --eta ${eta} \
                --gt_pathology "${item}" \
                --acc_factor 4 \
                --center_fraction 0.08
        done
    done
done