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
from utils import row_to_text_string, save_image, extract_metadata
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
    parser.add_argument('--load_dir_img', type=str, 
                        default="/media/harry/tomo/fastmri/knee_mvue_320_val", 
                        help="The directory for loading GT MRI images")
    parser.add_argument('--load_dir_meta', type=str, 
                        default="/media/harry/tomo/fastmri/knee/meta/metadata_val.csv", 
                        help="file path for loading metadata of MRI")
    parser.add_argument('--vol', type=str, 
                        default="file1000033")
    parser.add_argument('--save_dir', type=str, 
                        default="./result/diffusion_classifier_pathology", 
                        help="The directory for saving generated images")
    parser.add_argument('--seed', type=int, default=42, help="Seed for reproducible outputs")
    parser.add_argument('--eta', type=float, default=0.0, help="DDIM eta")
    # pathology
    parser.add_argument('--pathology', type=str, default="joint effusion")
    
    args = parser.parse_args()

    set_seed(args.seed)
    
    if "/" in args.pathology:
        pathology_str = args.pathology.replace("/", "_")
    else:
        pathology_str = args.pathology
    
    text_encoder_str = "clip" if args.use_clip else "t5"
    args.save_dir = Path(args.save_dir) / f"{pathology_str}"
    args.save_dir.mkdir(exist_ok=True, parents=True)

    device = torch.device("cuda" if torch.cuda.is_available else "cpu")
    tokenizer = CLIPTokenizer.from_pretrained(args.pretrained_model_name_or_path, subfolder="tokenizer_2")
    text_encoder = CLIPTextModel.from_pretrained(args.pretrained_model_name_or_path, subfolder="text_encoder_2")
    unet = UNet2DConditionModel.from_pretrained(args.pretrained_model_name_or_path, subfolder="unet_2")
    noise_scheduler = DDPMScheduler.from_pretrained(args.pretrained_model_name_or_path, subfolder="scheduler")
    text_encoder.eval()
    unet.eval()

    config_path = os.path.join(args.config_dir, "model_index_clip.json")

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
        
    df = pd.read_csv(args.load_dir_meta)
    dataset = MRIDataset(
        args.load_dir_meta, 
        train=False, 
        pathology=args.pathology,
        complex=True,
    )
    
    psnr_list = []
    pbar = tqdm(range(20), desc="Inference")
    for i in pbar:
        data = dataset[i]
        img = data["image"]
        save_path = data["save_path"]
        filename = data["filename"]
        slice_number = data["slice_number"]
        # 1. extract metadata
        slice_metadata = extract_metadata(df, filename, slice_number)
        
        prompt_class = row_to_text_string(slice_metadata)
        prompts_class = [prompt_class]
        
        slice_metadata["pathology"] = np.nan
        prompt_base = row_to_text_string(slice_metadata)
        prompts_base = [prompt_base]
        
        # 2. load image
        x = img.unsqueeze(0).to(device)
        plt.imsave(str(args.save_dir / f"{save_path}.png"), np.abs(clear(x)), cmap='gray')

        neg_log_base_errors, neg_log_class_errors = pipeline.diffusion_classifier(
            x,
            prompt_base=prompts_base,
            prompt_class=prompts_class,
            num_inference_steps=args.num_timesteps, 
        )
        import ipdb; ipdb.set_trace()
        
        base_prob_unnorm = torch.exp(sum(neg_log_base_errors))
        class_prob_unnorm = torch.exp(sum(neg_log_class_errors))
        
        prob = base_prob_unnorm / (base_prob_unnorm + class_prob_unnorm)
        
        # write summary
        with open(args.save_dir / f"{save_path}_prob.txt", "w") as f:
            f.write(f"prob: {prob:04f}\n")

if __name__=='__main__':
    inference()