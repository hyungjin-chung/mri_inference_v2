import json

acc_factor = 8
cfg = 3.0

# Load the JSON file
file_path = f"./result_dohun/mri_meta_clip/acc{acc_factor}_clip/cfg{cfg}/summary.json"
with open(file_path, 'r') as file:
    data = json.load(file)

# Calculate the average PSNR
total_psnr = sum(entry['psnr'] for entry in data)
average_psnr = total_psnr / len(data)

print(f"PSNR: {average_psnr:.2f}")
