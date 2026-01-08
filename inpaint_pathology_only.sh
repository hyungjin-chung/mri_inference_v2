#!/bin/bash

export CUDA_VISIBLE_DEVICES=0

anatomy="brain"

strings=(
    "enlarged ventricles" 
)

for item in "${strings[@]}"; do
    echo ${item}
    for cfg_scale in 0.0 3.0 5.0; do
        echo cfg scale = ${cfg_scale}
        for eta in 0.8; do
            echo eta = ${eta}
            python inpaint_pathology_only.py \
                --use_clip \
                --cfg_scale ${cfg_scale} \
                --eta ${eta} \
                --pathology "${item}" \
                --anatomy "${anatomy}" \
                --load_dir_meta "/media/harry/tomo/fastmri/brain/meta/metadata_val_including_bbox.csv"
        done
    done
done