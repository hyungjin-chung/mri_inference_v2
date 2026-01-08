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
from utils import row_to_text_string, user_input_to_text_string, save_image, extract_metadata, plot_bounding_box
from pathlib import Path
from skimage.metrics import peak_signal_noise_ratio

from mri.utils import fft2, ifft2, clear, get_mask, normalize_np, real_to_nchw_comp, ifft2_m
from mri.mri import MulticoilMRI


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
                        default="/media/harry/tmp1/fastmri_brain/brain_mvue_320_val", 
                        help="The directory for loading GT MRI images")
    parser.add_argument('--load_dir_meta', type=str, 
                        default="/media/harry/tomo/fastmri/brain/meta/metadata_val.csv", 
                        help="file path for loading metadata of MRI")
    parser.add_argument('--vol', type=str, 
                        default="file1000033")
    parser.add_argument('--save_dir', type=str, 
                        default="./vis/manuscript", help="The directory for saving generated images")
    parser.add_argument('--seed', type=int, default=42, help="Seed for reproducible outputs")
    parser.add_argument('--eta', type=float, default=0.0, help="DDIM eta")
    # MRI-related args
    parser.add_argument('--mask_type', type=str, 
                        default="uniform1d", help="masking type in the Fourier domain")
    parser.add_argument('--acc_factor', type=int, 
                        default=4, help="severity of undersampling")
    parser.add_argument('--center_fraction', type=float, 
                        default=0.08, help="severity of undersampling")
    parser.add_argument('--gamma', type=float, 
                        default=5.0, help="regularization weight inversely proportional to proximal step size")
    parser.add_argument('--CG_iter', type=int, 
                        default=3, help="Num CG iter per timestep. Default is 5")
    # pathology
    parser.add_argument('--pathology', type=str, default="craniotomy")
    parser.add_argument('--annotations_path', type=str,
                        default="/media/harry/ExtDrive/PycharmProjects/fastmri-plus/Annotations/brain.csv")
    
    args = parser.parse_args()

    set_seed(args.seed)
    
    text_encoder_str = "clip"
    args.save_dir = Path(args.save_dir) / f"{args.mask_type}" / f"acc_{args.acc_factor}" / f"{args.pathology}"
    args.save_dir.mkdir(exist_ok=True, parents=True)
    
    for type in ["input", "input_coil", "label", "xt"]:
        Path(args.save_dir / type).mkdir(exist_ok=True, parents=True)

    device = torch.device("cuda" if torch.cuda.is_available else "cpu")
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
        anatomy_cls="brain",
        pathology=args.pathology,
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
    
    psnr_list = []
    pbar = tqdm(range(20), desc="Inference")
    for i in pbar:
        data = dataset[i]
        if data is None:
            continue
        img = data["image"]
        save_path = data["save_path"]
        filename = data["filename"]
        slice_number = data["slice_number"]
        save_dir_i = args.save_dir / "xt" / save_path
        save_dir_i.mkdir(exist_ok=True, parents=True)
        
        mps = np.load(Path(args.load_dir_img) / "mps" / filename / f"{slice_number:03d}.npy")
        N_coil, h, w = mps.shape
        mps = torch.tensor(mps).view(1, N_coil, h, w).to(device)
        
        A_funcs = MulticoilMRI(320, mask, mps)
        
        # 1. extract metadata
        slice_metadata = extract_metadata(df, filename, slice_number)
        
        if args.cfg_scale == 0:
            prompt = ""
        else:
            prompt = row_to_text_string(slice_metadata, p=1.0)
        prompts = [prompt]
        
        # 0. extract bb for pathology
        df_bb = pd.read_csv(args.annotations_path, index_col=None, header=0)
        labels_for_file = df_bb.loc[df_bb['file'] == filename]
        labels_for_file['label'].unique()
        labels_for_slice = labels_for_file.loc[labels_for_file['slice'] == slice_number].values.tolist()
        
        # 2. load image
        x = img.unsqueeze(0).to(device)
        y = A_funcs.A(x)
        ifft2_y = ifft2_m(y)
        for iidx in range(ifft2_y.shape[1]):
            ifft2_y_c = np.abs(clear(ifft2_y[:, iidx, :, :].squeeze()))
            plt.imsave(str(args.save_dir / "input_coil" / f"{save_path}_{iidx:04d}.png"), ifft2_y_c, cmap='gray')
        
        ATy = A_funcs.AT(y)
        
        # vis
        x_sv = np.flipud(np.abs(clear(x.clone())))
        x_sv = (np.maximum(x_sv, 0) / x_sv.max()) * 255
        x_sv = Image.fromarray(np.uint8(x_sv))
        x_sv = plot_bounding_box(x_sv, labels_for_slice)
        
        x_real = torch.real(x)
        x_imag = torch.imag(x)
        
        ATy_real = torch.real(ATy)
        ATy_imag = torch.imag(ATy)
        
        plt.imsave(str(args.save_dir / "input" / f"{save_path}.png"), np.abs(clear(ATy)), cmap='gray')
        plt.imsave(str(args.save_dir / "input" / f"{save_path}_real.png"), clear(ATy_real), cmap='gray')
        plt.imsave(str(args.save_dir / "input" / f"{save_path}_imag.png"), clear(ATy_imag), cmap='gray')
        
        plt.imsave(str(args.save_dir / "label" / f"{save_path}.png"), np.abs(clear(x)), cmap='gray')
        plt.imsave(str(args.save_dir / "label" / f"{save_path}_BB.png"), x_sv, cmap='gray')
        plt.imsave(str(args.save_dir / "label" / f"{save_path}_real.png"), clear(x_real), cmap='gray')
        plt.imsave(str(args.save_dir / "label" / f"{save_path}_imag.png"), clear(x_imag), cmap='gray')
        
        # xt_list = pipeline.vis(x)
        # for iidx, xt in enumerate(xt_list):
        #     xt_real = torch.real(xt)
        #     xt_imag = torch.imag(xt)
        #     plt.imsave(str(args.save_dir / "xt" / save_path / f"{iidx:04d}.png"), np.abs(clear(xt)), cmap='gray')
        #     plt.imsave(str(args.save_dir / "xt" / save_path / f"{iidx:04d}_real.png"), clear(xt_real), cmap='gray')
        #     plt.imsave(str(args.save_dir / "xt" / save_path / f"{iidx:04d}_imag.png"), clear(xt_imag), cmap='gray')
    

if __name__=='__main__':
    inference()