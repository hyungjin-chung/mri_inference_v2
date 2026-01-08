import matplotlib.pyplot as plt
from pathlib import Path

c0 = (100/255, 13/255, 85/255)
c1 = (217/255, 22/255, 86/255)
c2 = (235/255, 91/255, 0)
c3 = (255/255, 178/255, 0)

plt.rcParams['font.size'] = 18
plt.rcParams['axes.labelsize'] = 18
plt.rcParams['legend.fontsize'] = 18
plt.rcParams['xtick.labelsize'] = 12
plt.rcParams['ytick.labelsize'] = 12

"""
Knee pathology
"""

save_dir = Path("./manuscript_plots")
save_dir.mkdir(parents=True, exist_ok=True)

# Joint Effusion
cfg_scales = [0.0, 1.0, 2.0, 3.0]
correct_all = [29.50, 29.74, 29.89, 30.04]
wrong_all = [29.50, 29.65, 29.85, 29.98]
correct = [29.50, 29.58, 29.63, 29.77]
wrong = [29.50, 29.57, 29.60, 29.74]

plt.figure(figsize=(30, 10))
plt.subplot(2, 4, 1)
plt.plot(cfg_scales, correct_all, label='Correct pathology + all', marker='o', color=c0)
plt.plot(cfg_scales, wrong_all, label='Wrong pathology + all', marker='o', color=c0, linestyle='--')
plt.plot(cfg_scales, correct, label='Correct pathology', marker='o', color=c1)
plt.plot(cfg_scales, wrong, label='Wrong pathology', marker='o', color=c1, linestyle='--')

# plt.xlabel('CFG Scale')
plt.ylabel('(KNEE)\nPSNR')
plt.title('Joint Effusion')
plt.legend()
plt.grid(True)

# Meniscus Tear
cfg_scales = [0.0, 1.0, 2.0, 3.0]
correct_all = [29.47, 29.68, 29.96, 30.95]
wrong_all = [29.47, 29.62, 29.95, 29.93]
correct = [29.47, 29.52, 29.69, 29.57]
wrong = [29.47, 29.52, 29.55, 29.52]

plt.subplot(2, 4, 2)
plt.plot(cfg_scales, correct_all, label='Correct pathology + all', marker='o', color=c0)
plt.plot(cfg_scales, wrong_all, label='Wrong pathology + all', marker='o', color=c0, linestyle='--')
plt.plot(cfg_scales, correct, label='Correct pathology', marker='o', color=c1)
plt.plot(cfg_scales, wrong, label='Wrong pathology', marker='o', color=c1, linestyle='--')

# plt.xlabel('CFG Scale')
# plt.ylabel('PSNR')
plt.title('Meniscus Tear')
# plt.legend()
plt.grid(True)

# Cartilage - Partial Thickness loss/defect
cfg_scales = [0.0, 1.0, 2.0, 3.0]
correct_all = [29.06, 29.81, 29.73, 30.20]
wrong_all = [29.06, 29.65, 29.80, 29.73]
correct = [29.06, 29.30, 29.61, 29.54]
wrong = [29.06, 29.17, 29.30, 29.26]

plt.subplot(2, 4, 3)
plt.plot(cfg_scales, correct_all, label='Correct pathology + all', marker='o', color=c0)
plt.plot(cfg_scales, wrong_all, label='Wrong pathology + all', marker='o', color=c0, linestyle='--')
plt.plot(cfg_scales, correct, label='Correct pathology', marker='o', color=c1)
plt.plot(cfg_scales, wrong, label='Wrong pathology', marker='o', color=c1, linestyle='--')

# plt.xlabel('CFG Scale')
# plt.ylabel('PSNR')
plt.title('Cartilage - Partial Thickness loss/defect')
# plt.legend()
plt.grid(True)

# Bone-Fracture/Contusion/Dislocation
cfg_scales = [0.0, 1.0, 2.0, 3.0]
correct_all = [30.17, 30.50, 30.63, 30.75]
wrong_all = [30.17, 30.46, 30.21, 30.72]
correct = [30.17, 30.24, 30.49, 30.39]
wrong = [30.17, 30.17, 30.36, 30.17]

plt.subplot(2, 4, 4)
plt.plot(cfg_scales, correct_all, label='Correct pathology + all', marker='o', color=c0)
plt.plot(cfg_scales, wrong_all, label='Wrong pathology + all', marker='o', color=c0, linestyle='--')
plt.plot(cfg_scales, correct, label='Correct pathology', marker='o', color=c1)
plt.plot(cfg_scales, wrong, label='Wrong pathology', marker='o', color=c1, linestyle='--')

# plt.xlabel('CFG Scale')
# plt.ylabel('PSNR')
plt.title('Bone - Fracture/Contusion/Dislocation')
# plt.legend()
plt.grid(True)

"""
Brain
"""

# Nonspecific (white matter) lesion
cfg_scales = [0.0, 1.0, 2.0, 3.0]
correct_all = [32.86, 33.09, 33.23, 33.07]
wrong_all = [32.86, 32.98, 33.16, 33.02]
correct = [32.86, 32.99, 33.02, 32.98]
wrong = [32.86, 32.95, 32.89, 32.93]

plt.subplot(2, 4, 5)
plt.plot(cfg_scales, correct_all, label='Correct pathology + all', marker='o', color=c0)
plt.plot(cfg_scales, wrong_all, label='Wrong pathology + all', marker='o', color=c0, linestyle='--')
plt.plot(cfg_scales, correct, label='Correct pathology', marker='o', color=c1)
plt.plot(cfg_scales, wrong, label='Wrong pathology', marker='o', color=c1, linestyle='--')

plt.xlabel('CFG Scale')
plt.ylabel('(BRAIN)\nPSNR')
plt.title('Nonspecific (white matter) lesion')
# plt.legend()
plt.grid(True)

# Posttreatment Change
cfg_scales = [0.0, 1.0, 2.0, 3.0]
correct_all = [33.83, 34.30, 34.32, 34.15]
wrong_all = [33.83, 34.26, 34.1630, 33.92]
correct = [33.83, 34.21, 34.23, 34.07]
wrong = [33.83, 33.89, 34.10, 33.91]

plt.subplot(2, 4, 6)
plt.plot(cfg_scales, correct_all, label='Correct pathology + all', marker='o', color=c0)
plt.plot(cfg_scales, wrong_all, label='Wrong pathology + all', marker='o', color=c0, linestyle='--')
plt.plot(cfg_scales, correct, label='Correct pathology', marker='o', color=c1)
plt.plot(cfg_scales, wrong, label='Wrong pathology', marker='o', color=c1, linestyle='--')

plt.xlabel('CFG Scale')
# plt.ylabel('PSNR')
plt.title('Posttreatment change')
# plt.legend()
plt.grid(True)


# Craniotomy
cfg_scales = [0.0, 1.0, 2.0, 3.0]
correct_all = [33.57, 33.88, 33.94, 33.73]
wrong_all = [33.57, 33.80, 33.90, 33.67]
correct = [33.57, 33.62, 33.64, 33.60]
wrong = [33.57, 33.58, 33.67, 33.59]

plt.subplot(2, 4, 7)
plt.plot(cfg_scales, correct_all, label='Correct pathology + all', marker='o', color=c0)
plt.plot(cfg_scales, wrong_all, label='Wrong pathology + all', marker='o', color=c0, linestyle='--')
plt.plot(cfg_scales, correct, label='Correct pathology', marker='o', color=c1)
plt.plot(cfg_scales, wrong, label='Wrong pathology', marker='o', color=c1, linestyle='--')

plt.xlabel('CFG Scale')
# plt.ylabel('PSNR')
plt.title('Craniotomy')
# plt.legend()
plt.grid(True)

# Possible artifact
cfg_scales = [0.0, 1.0, 2.0, 3.0]
correct_all = [31.96, 32.28, 32.36, 32.23]
wrong_all = [31.96, 32.28, 32.33, 32.15]
correct = [31.96, 32.08, 32.11, 32.16]
wrong = [31.96, 32.06, 32.08, 32.07]

plt.subplot(2, 4, 8)
plt.plot(cfg_scales, correct_all, label='Correct pathology + all', marker='o', color=c0)
plt.plot(cfg_scales, wrong_all, label='Wrong pathology + all', marker='o', color=c0, linestyle='--')
plt.plot(cfg_scales, correct, label='Correct pathology', marker='o', color=c1)
plt.plot(cfg_scales, wrong, label='Wrong pathology', marker='o', color=c1, linestyle='--')

plt.xlabel('CFG Scale')
# plt.ylabel('PSNR')
plt.title('Possible artifact')
# plt.legend()
plt.grid(True)
plt.savefig(str(save_dir / "pathology_plot.pdf"), format='pdf')
plt.savefig(str(save_dir / "pathology_plot.png"))
