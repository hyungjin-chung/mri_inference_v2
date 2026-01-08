import argparse
import os
import matplotlib.pyplot as plt

import pandas as pd
import numpy as np
import torch
import random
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
from utils import row_to_text_string, user_input_to_text_string, save_image
from pathlib import Path


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

def inference():

    parser = argparse.ArgumentParser(description="MRI-Inference-Argument")
    parser.add_argument('--pretrained_model_name_or_path', type=str, default="./MRI_checkpoint", help="directory of checkpoint")
    parser.add_argument('--use_clip', action="store_true", help="Use clip model as text encoder")
    parser.add_argument('--config_dir', type=str, default="./MRI_checkpoint")
    parser.add_argument('--num_timesteps', type=int, default=50, help="Number of timesteps for inference")
    parser.add_argument('--cfg_scale', type=float, default=1.0, help="CFG scale")
    parser.add_argument('--load_dir_meta', type=str, 
                        default="/media/harry/tomo/fastmri/knee/meta/metadata_val.csv",)
    parser.add_argument('--save_dir', type=str, default="./result", help="The directory for saving generated images")
    parser.add_argument('--seed', type=int, default=42, help="Seed for reproducible outputs")
    args = parser.parse_args()

    set_seed(args.seed)
    
    text_encoder_str = "clip" if args.use_clip else "t5"
    save_dir = Path(args.save_dir) / text_encoder_str / f"cfg{args.cfg_scale}"
    save_dir.mkdir(exist_ok=True, parents=True)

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
    pipeline.scheduler.eta = 0.0
    # When use T5 as an text encoder, use enable_model_cpu_offload for reducing GPU VRAM
    if not args.use_clip:
        pipeline.enable_model_cpu_offload()
        
    df = pd.read_csv(args.load_dir_meta)
    dataset = MRIDataset(args.load_dir_meta, train=False)

    # anatomy = "knee"
    # slice_num = 35
    # contrast = "PD"
    # pathology = None
    # sequence = "TurboSpinEcho"
    # TR = 2600
    # TE = 27
    # TI = 100
    # flip_angle = 140
    
    pbar = tqdm(range(20), desc="Inference")
    for i in pbar:
        data = dataset[i]
        img = data["image"]
        save_path = data["save_path"]
        filename = data["filename"]
        slice_number = data["slice_number"]
        # 1. extract metadata
        slice_metadata = extract_metadata(df, filename, slice_number)
        
        if args.cfg_scale == 0:
            prompt = ""
        else:
            prompt = row_to_text_string(slice_metadata, p=1.0)
        print(f"prompt: {prompt}")
        prompts = [prompt]

        generated_mri_complex = pipeline(
            prompt=prompts,
            guidance_scale=args.cfg_scale,
        )["images"]

        real = generated_mri_complex[0, :, :]
        imag = generated_mri_complex[1, :, :]
        generated_mri_abs = np.sqrt(real ** 2 + imag ** 2)

        save_image(generated_mri_abs, os.path.join(args.save_dir, f"{save_path}.png"))

if __name__=='__main__':
    inference()