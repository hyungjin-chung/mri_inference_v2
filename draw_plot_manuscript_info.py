import matplotlib.pyplot as plt
from pathlib import Path

c0 = (100/255, 13/255, 85/255)
c1 = (217/255, 22/255, 86/255)
c2 = (235/255, 91/255, 0)
c3 = (255/255, 178/255, 0)

plt.rcParams['font.size'] = 14
plt.rcParams['axes.labelsize'] = 18
plt.rcParams['legend.fontsize'] = 14
plt.rcParams['xtick.labelsize'] = 12
plt.rcParams['ytick.labelsize'] = 12

"""
Varying information
"""

save_dir = Path("./manuscript_plots")
save_dir.mkdir(parents=True, exist_ok=True)

# Data for plotting
cfg_scales = [0.0, 1.0, 2.0, 3.0]
stage4 = [30.53, 30.88, 31.28, 31.25]
stage3 = [30.53, 30.87, 31.02, 30.94]
stage2 = [30.53, 30.54, 30.67, 30.92]
stage1 = [30.53, 30.54, 30.59, 30.66]

# Plotting function for PSNR
plt.figure(figsize=(8, 5))
plt.plot(cfg_scales, stage4, label='All metadata', marker='o', color=c0)
plt.plot(cfg_scales, stage3, label='- MR params', marker='o', color=c1)
plt.plot(cfg_scales, stage2, label='- contrast', marker='o', color=c2)
plt.plot(cfg_scales, stage1, label='- slice', marker='o', color=c3)

plt.xlabel('CFG Scale')
plt.ylabel('PSNR')
plt.legend()
plt.grid(True)
plt.savefig(str(save_dir / "varying_information.pdf"), format='pdf')
plt.savefig(str(save_dir / "varying_information.png"))
plt.close()
