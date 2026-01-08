import argparse
import os
import matplotlib.pyplot as plt

import numpy as np
import torch
import random
import pandas as pd

from PIL import Image
from tqdm.auto import tqdm
from transformers import CLIPTokenizer, CLIPTextModel, T5Tokenizer, T5EncoderModel
from dataset_mri import MRIDataset
import diffusers
from diffusers import (
    DDPMScheduler,
    UNet2DConditionModel,
    DDIMScheduler,
)
from pipeline_mri import MRIDiffusionPipeline
from utils import row_to_text_string_pathology_only, save_image, extract_metadata, plot_bounding_box
from pathlib import Path
from skimage.metrics import peak_signal_noise_ratio

from mri.utils import fft2, ifft2, clear, get_mask, normalize_np, real_to_nchw_comp
from mri.mri import SinglecoilMRI_comp


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

def inference():

    parser = argparse.ArgumentParser(description="MRI-Inference-Argument")
    parser.add_argument('--pretrained_model_name_or_path', type=str, default="./MRI_checkpoint", help="directory of checkpoint")
    parser.add_argument('--use_clip', action="store_true", help="Use clip model as text encoder")
    parser.add_argument('--config_dir', type=str, default="./MRI_checkpoint")
    parser.add_argument('--num_timesteps', type=int, default=100, help="Number of timesteps for inference")
    parser.add_argument('--cfg_scale', type=float, default=1.0, help="CFG scale")
    parser.add_argument('--load_dir_img', type=str, 
                        default="/media/harry/tomo/fastmri/knee_mvue_320_val", 
                        help="The directory for loading GT MRI images")
    parser.add_argument('--load_dir_meta', type=str, 
                        default="/media/harry/tomo/fastmri/knee/meta/metadata_val.csv", 
                        help="file path for loading metadata of MRI")
    parser.add_argument('--vol', type=str, 
                        default="file1000033")
    parser.add_argument('--save_dir', type=str, 
                        default="./result/pathology_only_wrong", help="The directory for saving generated images")
    parser.add_argument('--seed', type=int, default=42, help="Seed for reproducible outputs")
    parser.add_argument('--eta', type=float, default=0.0, help="DDIM eta")
    # MRI-related args
    parser.add_argument('--mask_type', type=str, 
                        default="uniform1d", help="masking type in the Fourier domain")
    parser.add_argument('--acc_factor', type=int, 
                        default=4, help="severity of undersampling")
    parser.add_argument('--center_fraction', type=float, 
                        default=0.08, help="severity of undersampling")
    # pathology
    parser.add_argument('--gt_pathology', type=str, default="joint effusion")
    parser.add_argument('--annotations_path', type=str,
                        default="/media/harry/ExtDrive/PycharmProjects/fastmri-plus/Annotations/knee.csv")
    
    args = parser.parse_args()
    pathology_list=[
        "bone-fracture/contusion/dislocation",
        "bone- subchondral edema",
        "joint bodies",
        "joint effusion",
        "lcl complex - low-mod grade sprain",
    ]
    # filtered_list = [item for item in pathology_list if item != args.gt_pathology]
    # Randomly sample one from the filtered list
    # wrong_pathology = random.choice(filtered_list)
    pathology_index = pathology_list.index(args.gt_pathology)
    if pathology_index == len(pathology_list) - 1:
        wrong_pathology = pathology_list[0]
    else:
        wrong_pathology = pathology_list[pathology_index + 1]
    # wrong_pathology = random.choice(filtered_list)
    print(f"wrong pathology to be used (excluding {args.gt_pathology}): {wrong_pathology}")

    set_seed(args.seed)
    
    text_encoder_str = "clip" if args.use_clip else "t5"
    
    # if pathololgy string contains /, switch to _
    if "/" in args.gt_pathology:
        gt_pathology_str = args.gt_pathology.replace("/", "_")
    else:
        gt_pathology_str = args.gt_pathology
        
    # do the same for wrong pathology
    if "/" in wrong_pathology:
        wrong_pathology_str = wrong_pathology.replace("/", "_")
    else:
        wrong_pathology_str = wrong_pathology
    
    
    args.save_dir = Path(args.save_dir) / f"{args.vol}" / f"{args.mask_type}" / f"acc_{args.acc_factor}"  \
        / f"{gt_pathology_str}_to_{wrong_pathology_str}" \
        / text_encoder_str / f"acc_{args.acc_factor}" / f"cfg{args.cfg_scale}" / f"eta{args.eta}"
    args.save_dir.mkdir(exist_ok=True, parents=True)
    
    for type in ["input", "label", "recon", "progress"]:
        Path(args.save_dir / type).mkdir(exist_ok=True, parents=True)

    device = torch.device("cuda" if torch.cuda.is_available else "cpu")
    if not args.use_clip:
        tokenizer = T5Tokenizer.from_pretrained(args.pretrained_model_name_or_path, subfolder="tokenizer_1")
        text_encoder = T5EncoderModel.from_pretrained(args.pretrained_model_name_or_path, subfolder="text_encoder_1")
        unet = UNet2DConditionModel.from_pretrained(args.pretrained_model_name_or_path, subfolder="unet_1")
    else:
        tokenizer = CLIPTokenizer.from_pretrained(args.pretrained_model_name_or_path, subfolder="tokenizer_2")
        text_encoder = CLIPTextModel.from_pretrained(args.pretrained_model_name_or_path, subfolder="text_encoder_2")
        unet = UNet2DConditionModel.from_pretrained(args.pretrained_model_name_or_path, subfolder="unet_2")
    
    noise_scheduler = DDPMScheduler.from_pretrained(args.pretrained_model_name_or_path, subfolder="scheduler")
    text_encoder.eval()
    unet.eval()

    if args.use_clip:
        config_path = os.path.join(args.config_dir, "model_index_clip.json")
    else:
        config_path = os.path.join(args.config_dir, "model_index_t5.json")
        
    load_dir_img = Path(args.load_dir_img) / f"{args.vol}" / "slice"

    pipeline = MRIDiffusionPipeline(
                text_encoder=text_encoder,
                tokenizer=tokenizer,
                unet=unet,
                scheduler=noise_scheduler,
                use_clip=args.use_clip,
                config_path=config_path,
            )
    pipeline = pipeline.to(device)
    pipeline.scheduler = DDIMScheduler.from_config(pipeline.scheduler.config)
    pipeline.scheduler.set_timesteps(num_inference_steps=args.num_timesteps)
    # When use T5 as an text encoder, use enable_model_cpu_offload for reducing GPU VRAM
    # if not args.use_clip:
    #     pipeline.enable_model_cpu_offload()
        
    df = pd.read_csv(args.load_dir_meta)
    
    dataset = MRIDataset(
        args.load_dir_meta, 
        train=False, 
        pathology=args.gt_pathology,
        complex=True,
    )
    
     # Define forward operator
    mask = get_mask(
        torch.zeros([1, 1, 320, 320]), 320, 1, 
        type=args.mask_type,
        acc_factor=args.acc_factor, 
        center_fraction=args.center_fraction
    )
    mask = mask.to(device)
    A_funcs = SinglecoilMRI_comp(320, mask)
    
    psnr_list = []
    pbar = tqdm(range(20), desc="Inference")
    for i in pbar:
        save_dir_i = args.save_dir / "progress" / f"{i:04d}"
        save_dir_i.mkdir(exist_ok=True, parents=True)
        
        data = dataset[i]
        img = data["image"]
        save_path = data["save_path"]
        filename = data["filename"]
        slice_number = data["slice_number"]
        
        # 0. extract bb for pathology
        df_bb = pd.read_csv(args.annotations_path, index_col=None, header=0)
        labels_for_file = df_bb.loc[df_bb['file'] == filename]
        labels_for_file['label'].unique()
        labels_for_slice = labels_for_file.loc[labels_for_file['slice'] == slice_number].values.tolist()
        
        # 1. extract metadata
        slice_metadata = extract_metadata(df, filename, slice_number)
        
        if args.cfg_scale == 0:
            prompt = ""
        else:
            # swap the correct pathology with the wrong one if given
            prompt = row_to_text_string_pathology_only(slice_metadata, wrong_pathology=wrong_pathology)
        prompts = [prompt]
        print(f"prompt: {prompt}")
        
        # 2. load image
        x = img.unsqueeze(0).to(device)
        y = A_funcs.A(x)
        ATy = A_funcs.AT(y)
        
        # vis
        x_sv = np.flipud(np.abs(clear(x.clone())))
        x_sv = (np.maximum(x_sv, 0) / x_sv.max()) * 255
        x_sv = Image.fromarray(np.uint8(x_sv))
        x_sv = plot_bounding_box(x_sv, labels_for_slice)
        
        plt.imsave(str(args.save_dir / "input" / f"{save_path}.png"), np.flipud(np.abs(clear(ATy))), cmap='gray')
        plt.imsave(str(args.save_dir / "input" / f"mask_{save_path}.png"), np.abs(clear(mask)), cmap='gray')
        plt.imsave(str(args.save_dir / "label" / f"{save_path}.png"), x_sv, cmap='gray')
        
        recon = pipeline.ddnm(
            prompt=prompts, 
            guidance_scale=args.cfg_scale, 
            num_inference_steps=args.num_timesteps, 
            eta=args.eta,
            A_funcs=A_funcs,
            y=y,
            save_dir=save_dir_i,
        )
        recon = real_to_nchw_comp(recon)
        
        # Metric computation
        x = normalize_np(np.abs(clear(x)))
        recon = normalize_np(np.abs(clear(recon)))
        psnr = peak_signal_noise_ratio(x, recon)
        psnr_list.append(psnr)
        # vis
        recon_sv = np.flipud(recon)
        recon_sv = recon_sv * 255
        recon_sv = Image.fromarray(np.uint8(recon_sv))
        recon_sv = plot_bounding_box(recon_sv, labels_for_slice)
        plt.imsave(str(args.save_dir / "recon" / f"{save_path}_BB.png"), recon_sv, cmap='gray')
        plt.imsave(str(args.save_dir / "recon" / f"{save_path}.png"), recon, cmap='gray')
        
        
        # update the tqdm bar with the PSNR value for this slice
        pbar.set_postfix({"PSNR": psnr})
        
    # write summary
    psnr_avg = sum(psnr_list) / len(psnr_list)
    with open(args.save_dir / "summary.txt", "w") as f:
        f.write(f"PSNR: {psnr_avg:04f}\n")

if __name__=='__main__':
    inference()