import json
import numpy as np
from pathlib import Path

root = Path(f"./result_clip/result_clip/recon_complex_multi")

anatomy = "brain"
mask_type = "uniform1d"
acc_factor = 4

# /uniform1d/acc_4/clip/stage5/cfg0.0/eta0.8/summary.json

# Load the JSON file
# for cfg in [0.0, 1.0, 2.0, 3.0]:
#     print(f"CFG: {cfg}")
#     file_path = root / mask_type / f"acc_{acc_factor}/clip/stage5/cfg{cfg}/eta0.8/summary.json"
#     with open(file_path, 'r') as file:
#         data = json.load(file)

#     # Calculate the average PSNR
#     psnr_list = []
#     ssim_list = []
#     lpips_list = []
#     for entry in data:
#         if entry['anatomy'] == anatomy:
#             psnr = entry['psnr']
#             psnr_list.append(psnr)
#             ssim = entry['ssim'] * 100
#             ssim_list.append(ssim)
#             lpips = entry['lpips'] * 100
#             lpips_list.append(lpips)
        
#     psnr_avg = np.mean(psnr_list)
#     print(f"PSNR mean: {psnr_avg:.2f}")
#     psnr_std = np.std(psnr_list)
#     print(f"     std : {psnr_std:.2f}")
#     ssim_avg = np.mean(ssim_list)
#     print(f"SSIM mean: {ssim_avg:.2f}")
#     ssim_std = np.std(ssim_list)
#     print(f"     std : {ssim_std:.2f}")
#     lpips_avg = np.mean(lpips_list)
#     print(f"LPIPS mean: {lpips_avg:.2f}")
#     lpips_std = np.std(lpips_list)
#     print(f"      std : {lpips_std:.2f}")



uncond_file_path = root / mask_type / f"acc_{acc_factor}/clip/stage5/cfg0.0/eta0.8/summary.json"
with open(uncond_file_path, 'r') as file:
    uncond_data = json.load(file)
    
cond_file_path = root / mask_type / f"acc_{acc_factor}/clip/stage5/cfg3.0/eta0.8/summary.json"
with open(cond_file_path, 'r') as file:
    cond_data = json.load(file)


differences = []
for uncond_entry, cond_entry in zip(uncond_data, cond_data):
    if (uncond_entry['anatomy'] == anatomy 
        and cond_entry['anatomy'] == anatomy
        and uncond_entry['ssim'] >= 0.8):
        diff = cond_entry['ssim'] - uncond_entry['ssim']
        differences.append((uncond_entry, cond_entry, diff))

# Sort by difference in descending order
differences.sort(key=lambda x: x[2], reverse=True)

# Take the top 5
top_5 = differences[:20]

# Print or process results
for i, (uncond_entry, cond_entry, diff) in enumerate(top_5, start=1):
    print(f"{i}. volume: {uncond_entry['volume']}, slice: {uncond_entry['slice_number']} Uncond SSIM: {uncond_entry['ssim']}, Cond SSIM: {cond_entry['ssim']}, Diff: {diff}")