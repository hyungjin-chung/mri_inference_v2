import json
import numpy as np
from pathlib import Path

root = Path(f"/media/harry/ExtDrive/PycharmProjects/MRI_inference_results/mri/mri_zip/result_clip_knee_10volume_drop/recon_complex_multi/uniform1d/acc_4/clip")

for stage in [1, 2, 3, 4]:
    print(f"Stage {stage}")
    for cfg in [1.0, 2.0, 3.0]:
        print(f"CFG: {cfg}")
        file_path = root / f"stage{stage}" / f"cfg{cfg}" / f"eta0.8/summary.json"
        with open(file_path, 'r') as file:
            data = json.load(file)

        # Calculate the average PSNR
        psnr_list = []
        ssim_list = []
        for entry in data:
            psnr = entry['psnr']
            psnr_list.append(psnr)
            ssim = entry['ssim'] * 100
            ssim_list.append(ssim)
            
        psnr_avg = np.mean(psnr_list)
        print(f"PSNR mean: {psnr_avg:.2f}")
        ssim_avg = np.mean(ssim_list)
        print(f"SSIM mean: {ssim_avg:.2f}")