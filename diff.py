import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path


vol = "file1000033"
mask = "uniform1d"
factor = 4
pathology = "bone-fracture"
text_encoder = "clip"
eta = 0.8

root = Path(f"./result/pathology_only/{vol}/{mask}/acc_{factor}/{pathology}/{text_encoder}/acc_{factor}")
save_root = Path(f"./diff/{pathology}")
save_root.mkdir(exist_ok=True, parents=True)

uncond_root = root / "cfg0.0" / f"eta{eta}" / "recon"
cond_root = root / "cfg3.0" / f"eta{eta}" / "recon"

uncond_files = sorted(list(uncond_root.glob("*.npy")))
cond_files = sorted(list(cond_root.glob("*.npy")))

import ipdb; ipdb.set_trace()

for i, (uncond_file, cond_file) in enumerate(zip(uncond_files, cond_files)):
    uncond_img = np.load(uncond_file)
    cond_img = np.load(cond_file)
    
    diff = cond_img - uncond_img
    plt.imsave(save_root / f"{i}.png", diff, cmap="gray")
    
    # fig, axs = plt.subplots(1, 3, figsize=(15, 5))
    # axs[0].imshow(uncond_img, cmap="gray")
    # axs[0].axis("off")
    # axs[0].set_title("Unconditional")
    
    # axs[1].imshow(cond_img, cmap="gray")
    # axs[1].axis("off")
    # axs[1].set_title("Conditional")
    
    # axs[1].imshow(diff, cmap="gray")
    # axs[1].axis("off")
    # axs[1].set_title("Conditional")
    
    # plt.show()
    # plt.savefig(f"./result/pathology_only/{vol}/{mask}/acc_{factor}/{text_encoder}/acc_{factor}/comparison_{i}.png")
    # plt.close()

