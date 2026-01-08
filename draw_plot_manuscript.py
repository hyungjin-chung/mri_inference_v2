import matplotlib.pyplot as plt
from pathlib import Path

c0 = (100/255, 13/255, 85/255)
c1 = (217/255, 22/255, 86/255)

plt.rcParams['font.size'] = 16
plt.rcParams['axes.labelsize'] = 18
plt.rcParams['legend.fontsize'] = 18
plt.rcParams['xtick.labelsize'] = 12
plt.rcParams['ytick.labelsize'] = 12

"""
Knee uniform1d, SSIM
"""

save_dir = Path("./manuscript_plots")
save_dir.mkdir(parents=True, exist_ok=True)

# Data for plotting
cfg_scales = [0.0, 1.0, 2.0, 3.0]
# dds_sota_x4_mean = 86.50
# dds_sota_x8_mean = 80.07
# uniform_x4_mean = [87.02, 87.35, 87.96, 88.30]
# uniform_x8_mean = [81.97, 82.71, 83.32, 83.51]
dds_sota_x4_mean = 30.41
dds_sota_x8_mean = 28.10
uniform_x4_mean = [30.52, 30.66, 30.83, 30.92]
uniform_x8_mean = [28.15, 28.32, 28.45, 28.47]

# Plotting function for PSNR
std_mul = 0.1
plt.figure(figsize=(8, 5))
line_uniform_x4, = plt.plot(cfg_scales, uniform_x4_mean, label='uniform1d x4 (Ours)', marker='o', color=c0)
plt.axhline(y=dds_sota_x4_mean, color=line_uniform_x4.get_color(), linestyle='--', label=r'uniform1d x4 (DDS$^\dagger)$')
line_uniform_x8, = plt.plot(cfg_scales, uniform_x8_mean, label='uniform1d x8 (Ours)', marker='o', color=c1)
plt.axhline(y=dds_sota_x8_mean, color=line_uniform_x8.get_color(), linestyle='--', label=r'uniform1d x8 (DDS$^\dagger)$')

plt.xlabel('CFG Scale')
plt.ylabel('PSNR')
plt.legend()
plt.grid(True)
# plt.savefig(str(save_dir / "knee_uniform1d_ssim.pdf"), format='pdf')
plt.savefig(str(save_dir / "knee_uniform1d_psnr.pdf"), format='pdf')
plt.savefig(str(save_dir / "knee_uniform1d_psnr.png"))
plt.close()


"""
Brain
"""

# Data for plotting
cfg_scales = [0.0, 1.0, 2.0, 3.0]
# dds_sota_x4_mean = 90.41
# dds_sota_x8_mean = 86.70
# uniform_x4_mean = [90.37, 90.85, 91.53, 91.76]
# uniform_x8_mean = [86.75, 87.47, 87.60, 86.76]

dds_sota_x4_mean = 32.11
dds_sota_x8_mean = 29.50
uniform_x4_mean = [32.15, 32.57, 32.58, 32.47]
uniform_x8_mean = [29.59, 29.71, 29.75, 29.66]

# Plotting function for PSNR
std_mul = 0.1
plt.figure(figsize=(8, 5))
line_uniform_x4, = plt.plot(cfg_scales, uniform_x4_mean, label='uniform1d x4 (Ours)', marker='o', color=c0)
plt.axhline(y=dds_sota_x4_mean, color=line_uniform_x4.get_color(), linestyle='--', label=r'uniform1d x4 (DDS$^\dagger)$')
line_uniform_x8, = plt.plot(cfg_scales, uniform_x8_mean, label='uniform1d x8 (Ours)', marker='o', color=c1)
plt.axhline(y=dds_sota_x8_mean, color=line_uniform_x8.get_color(), linestyle='--', label=r'uniform1d x8 (DDS$^\dagger)$')

plt.xlabel('CFG Scale')
plt.ylabel('PSNR')
plt.legend()
plt.grid(True)
# plt.savefig(str(save_dir / "brain_uniform1d_ssim.pdf"), format='pdf')
plt.savefig(str(save_dir / "brain_uniform1d_psnr.pdf"), format='pdf')
plt.savefig(str(save_dir / "brain_uniform1d_psnr.png"))
plt.close()