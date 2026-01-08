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
stage2 = [27.77, 27.79, 27.84, 27.86]
stage1 = [27.77, 27.78, 27.80, 27.79]

# Plotting function for PSNR
plt.figure(figsize=(8, 5))
plt.plot(cfg_scales, stage2, label='w    patient demographic', marker='o', color=c0)
plt.plot(cfg_scales, stage1, label='w/o patient demographic', marker='o', color=c1)

plt.xlabel('CFG Scale')
plt.ylabel('PSNR')
plt.legend()
plt.grid(True)
plt.savefig(str(save_dir / "skm_tea.pdf"), format='pdf')
plt.savefig(str(save_dir / "skm_tea.png"))
plt.close()
