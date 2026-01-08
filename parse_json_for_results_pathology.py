import json
import numpy as np
from pathlib import Path

root = Path(f"/media/harry/ExtDrive/PycharmProjects/MRI_inference_results/mri/mri_zip")
etc = "recon_complex_multi/uniform1d/acc_4/clip/stage5"

# exp_types = [
#     "result_clip_correct_pathology",
#     "result_clip_wrong_pathology",
#     "result_clip_only_pathology",
# ]
exp_types = [
    "result_clip_wrong_only_pathology",
]

for exp_type in exp_types:
    print(f"{exp_type}")
    for cfg in [0.0, 1.0, 2.0, 3.0]:
        print(f"CFG: {cfg}")
        file_path = root / exp_type / etc / f"cfg{cfg}/eta0.8" / "summary.json"
        with open(file_path, 'r') as file:
            data = json.load(file)

        # Calculate the average PSNR
        psnr_list = []
        ssim_list = []
        for entry in data:
            pathology = entry['pathology'].lower().rstrip()
            if "meniscus tear" in pathology:
                psnr = entry['psnr']
                psnr_list.append(psnr)
            
        psnr_avg = np.mean(psnr_list)
        print(f"PSNR mean: {psnr_avg:.2f}")