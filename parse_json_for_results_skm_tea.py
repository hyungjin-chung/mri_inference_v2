import json
import numpy as np
from pathlib import Path

root = Path("/media/harry/ExtDrive/PycharmProjects/MRI_inference_results/result_clip_skm_tea")
etc = "recon_complex_multi/uniform1d/acc_8/clip/stage2"

file_path_uncond = root / etc / "cfg0.0/eta0.8/summary.json"
file_path_cond = root / etc / "cfg2.0/eta0.8/summary.json"

with open(file_path_uncond, 'r') as file:
    data_uncond = json.load(file)

with open(file_path_cond, 'r') as file:
    data_cond = json.load(file)

# Collect the differences
differences = []
for entry_uncond, entry_cond in zip(data_uncond, data_cond):
    filename = f"{entry_uncond['volume']}_{entry_uncond['slice_number']}"
    psnr_uncond = entry_uncond['psnr']
    psnr_cond = entry_cond['psnr']
    diff = psnr_cond - psnr_uncond
    differences.append((filename, diff))

# Sort by difference (descending) and pick top 5
top5 = sorted(differences, key=lambda x: x[1], reverse=True)[:5]

for idx, (filename, diff) in enumerate(top5, start=1):
    print(f"Rank {idx}: {filename}, PSNR Difference = {diff:.4f}")
