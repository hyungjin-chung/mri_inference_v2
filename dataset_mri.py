import os
import pandas as pd
import numpy as np
import random
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader
from tqdm.auto import tqdm
import torch
from utils import calculate_mean_std, calculate_quantiles, row_to_text_string


class MRIDataset:
    def __init__(self, metadata_file, train=True, anatomy_cls="knee", pathology=None, complex=False):
        """
        Args:
            metadata_file (str): Path to the CSV file containing the metadata.
            train (bool): If True, the dataset is used for training.
            pathology (str or None): Pathology to filter for. If None, all images are used.
            anatomy_cls (str): Anatomy to use. "knee" or "brain".
        """
        self.metadata = pd.read_csv(metadata_file)
        self.train = train
        self.complex = complex
        self.anatomy_cls = anatomy_cls

        #  Filter by pathology if specified
        if pathology:
            self.metadata['pathology'] = self.metadata['pathology'].str.strip()  # Strip whitespace
            self.metadata = self.metadata[self.metadata['pathology'].str.contains(pathology, case=False, na=False)]
        
        # Keep only valid rows where file exists
        valid_rows = []
        for idx, row in self.metadata.iterrows():
            anatomy = row['anatomy']
            filename = row['filename']
            slice_number = row['slice']
            if anatomy_cls == "knee":
                file_path = os.path.join(f"/media/harry/tomo/fastmri/{anatomy}_mvue_320_val", "slice", filename, f"{slice_number:03d}.npy")
            elif anatomy_cls == "brain":
                file_path = os.path.join(f"/media/harry/tmp1/fastmri_brain/{anatomy}_mvue_320_val", "slice", filename, f"{slice_number:03d}.npy")

            if os.path.exists(file_path):
                valid_rows.append(row)

        self.metadata = pd.DataFrame(valid_rows).reset_index(drop=True)

        # If not training, limit the dataset to a smaller subset
        if not train:
            total_samples = len(self.metadata)
            indices = np.linspace(0, total_samples - 1, num=20, dtype=int)
            self.metadata = self.metadata.iloc[indices].reset_index(drop=True)

    def get_item_from_index(self, idx):
        row = self.metadata.iloc[idx]
        anatomy = row['anatomy']
        filename = row['filename']
        slice_number = row['slice']

        if self.train:
            text = row_to_text_string(row)
        else:
            text = row_to_text_string(row, p=1.0)

        if self.anatomy_cls == "knee":
            file_path = os.path.join(f"/media/harry/tomo/fastmri/{anatomy}_mvue_320_val", "slice", filename, f"{slice_number:03d}.npy")
        else:
            file_path = os.path.join(f"/media/harry/tmp1/fastmri_brain/{anatomy}_mvue_320_val", "slice", filename, f"{slice_number:03d}.npy")

        if not self.train:
            save_path = f"{anatomy}_{filename}_{slice_number}"
        
        if os.path.exists(file_path):
            image_data = np.load(file_path)
            if self.complex:
                img = torch.from_numpy(image_data).unsqueeze(0)
            else:
                img = np.abs(image_data)
                img = (img - 0.5) * 2  # Normalize image
                img = torch.from_numpy(img).float()
                img = img.unsqueeze(0)  # Add channel dimension
        else:
            raise FileNotFoundError(f"File not found: {file_path}")

        if self.train:
            return img, text
        else:
            return img, text, save_path, filename, slice_number

    def __getitem__(self, idx):
        try:
            if self.train:
                img, text = self.get_item_from_index(idx)
            else:
                img, text, save_path, filename, slice_number = self.get_item_from_index(idx)

            # Ensure the image size is (1, 320, 320)
            if img.shape != (1, 320, 320):
                raise ValueError(f"Not supported Image size: {img.shape}")

            if self.train:
                # Drop text with 10% probability for unconditional generation
                if random.random() < 0.1:
                    text = ""

            if self.train:
                return {"image": img, "prompt": text}
            else:
                return {"image": img, "prompt": text, "save_path": save_path, "filename": filename, "slice_number": slice_number}
        except:
            return None

    def __len__(self):
        return len(self.metadata)
    
    
class MRIMaskedDataset:
    def __init__(self, metadata_file, anatomy="knee", train=False, pathology=None):
        """
        Args:
            metadata_file (str): Path to the CSV file containing metadata, including bbox information (x, y, width, height).
            train (bool): If True, the dataset is used for training.
            pathology (str or None): Pathology to filter for. If None, all images are used.
        """
        self.metadata = pd.read_csv(metadata_file)
        self.train = train
        self.anatomy = anatomy

        # Filter by pathology if specified
        if pathology:
            self.metadata['pathology'] = self.metadata['pathology'].str.strip()  # Strip whitespace
            self.metadata = self.metadata[self.metadata['pathology'].str.contains(pathology, case=False, na=False)]
        
        
        # Keep only valid rows where file exists
        valid_rows = []
        for idx, row in self.metadata.iterrows():
            anatomy = row['anatomy']
            filename = row['filename']
            slice_number = row['slice']
            if self.anatomy == "knee":
                file_path = os.path.join(f"/media/harry/tomo/fastmri/{anatomy}_mvue_320_val", "slice", filename, f"{slice_number:03d}.npy")
            elif self.anatomy == "brain":
                file_path = os.path.join(f"/media/harry/tmp1/fastmri_brain/{anatomy}_mvue_320_val", "slice", filename, f"{slice_number:03d}.npy")

            if os.path.exists(file_path):
                valid_rows.append(row)

        self.metadata = pd.DataFrame(valid_rows).reset_index(drop=True)

        # If not training, limit the dataset to a smaller subset
        if not train:
            total_samples = len(self.metadata)
            indices = np.linspace(0, total_samples - 1, num=20, dtype=int)
            self.metadata = self.metadata.iloc[indices].reset_index(drop=True)

    def get_item_from_index(self, idx):
        row = self.metadata.iloc[idx]
        anatomy = row['anatomy']
        filename = row['filename']
        slice_number = row['slice']
        bbox_x, bbox_y, bbox_width, bbox_height = row['x'], row['y'], row['width'], row['height']

        if self.train:
            text = row_to_text_string(row)
        else:
            text = row_to_text_string(row, p=1.0)

        if self.anatomy == "knee":
            file_path = os.path.join(f"/media/harry/tomo/fastmri/{anatomy}_mvue_320_val", "slice", filename, f"{slice_number:03d}.npy")
        else:
            file_path = os.path.join(f"/media/harry/tmp1/fastmri_brain/{anatomy}_mvue_320_val", "slice", filename, f"{slice_number:03d}.npy")

        if not self.train:
            save_path = f"{anatomy}_{filename}_{slice_number}"
        
        if os.path.exists(file_path):
            image_data = np.load(file_path)
            img = torch.from_numpy(image_data)
            img = img.unsqueeze(0)  # Add channel dimension

            # Create mask with 0s inside bbox and 1s outside
            mask = torch.ones((320, 320), dtype=torch.float32)
            x1, y1 = int(bbox_x), int(bbox_y)
            x2, y2 = x1 + int(bbox_width), y1 + int(bbox_height)
            mask[y1:y2, x1:x2] = 0  # Apply bbox
            """
            IMPORTANT: we have to flip mask upside down to match the image
            """
            mask = torch.flipud(mask)
            mask = mask.unsqueeze(0)  # Add channel dimension

        else:
            raise FileNotFoundError(f"File not found: {file_path}")

        if self.train:
            return img, mask, text
        else:
            return img, mask, text, save_path, filename, slice_number

    def __getitem__(self, idx):
        if self.train:
            img, mask, text = self.get_item_from_index(idx)
        else:
            img, mask, text, save_path, filename, slice_number = self.get_item_from_index(idx)

        # Ensure the image and mask size is (1, 320, 320)
        if img.shape != (1, 320, 320) or mask.shape != (1, 320, 320):
            raise ValueError(f"Unsupported Image/Mask size: {img.shape}, {mask.shape}")

        if self.train:
            # Drop text with 10% probability for unconditional generation
            if random.random() < 0.1:
                text = ""

        if self.train:
            return {"image": img, "mask": mask, "prompt": text}
        else:
            return {"image": img, "mask": mask, "prompt": text, "save_path": save_path, "filename": filename, "slice_number": slice_number}

    def __len__(self):
        return len(self.metadata)


# metadata_file = "../fastmri-plus/knee/meta/metadata_train.csv"
# dataset = MRIDataset(metadata_file, train=False)
# for i in range(len(dataset)):
#     data = dataset[i]
#     img = data["image"]
#     save_path = data["save_path"]
#     img = img.squeeze().numpy()
#     print(img.shape, save_path, data["prompt"])
#     plt.imsave(os.path.join("./sample", f"{save_path}.png"), img, cmap="gray")


# quantiles = calculate_quantiles(dataset)
# print(quantiles)

# # Accessing a sample
# total_min = 1000
# total_max = 0
# avg_min = 0
# avg_max = 0
# mean = 0
# std = 0

# for i in tqdm(range(len(dataset))):
#     data = dataset[i]
#     image = data["image"]
#     min_val = image.min()
#     max_val = image.max()

#     mean += np.mean(image)
#     std += np.

#     if total_min > min_val:
#         total_min = min_val
    
#     if total_max < max_val:
#         total_max = max_val

#     avg_min += min_val
#     avg_max += max_val

#     del image
#     del data



# print(avg_min / len(dataset))
# print(avg_max / len(dataset))
# print(total_min, total_max)

