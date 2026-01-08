import matplotlib.pyplot as plt
import pandas as pd
import random
import os
import numpy as np
import torch

from PIL import ImageDraw, Image


def plot_bounding_box(image, labels):
    plotted_image = ImageDraw.Draw(image)
    for label in labels:
        _, _, _, x0, y0, w, h, label_txt = label
        x1 = x0 + w
        y1 = y0 + h
        plotted_image.rectangle(((x0,y0), (x1,y1)), outline="white")
        plotted_image.text((x0, max(0, y0 - 10)), label_txt, fill= "white")
    return np.array(image)


# extract the row from the dataframe that matches the filename and slice number
def extract_metadata(df, filename, slice_number):
    # Filter the dataframe for the given filename and slice number
    metadata = df[(df['filename'] == filename) & (df['slice'] == slice_number)]
    
    # If no matching records found
    if metadata.empty:
        return f"No data found for filename: {filename}, slice: {slice_number}"
    
    # Return the first matching row as a dictionary or a pandas Series
    return metadata.iloc[0]

# Convert CSV row into text string with appropriate format
def row_to_text_string(row, p=0.5, wrong_pathology=None):
    # Extract fields
    anatomy = row['anatomy']
    slice_number = row['slice']
    contrast = row['contrast']
    pathology = row['pathology']
   
    # Core string that always appears
    text = f"{anatomy}, Slice {slice_number}, {contrast}"
   
    if not pd.isna(pathology):
        # Split pathologies and count occurrences
        pathologies = pathology.split(', ')
        pathology_counts = {}
        for path in pathologies:
            pathology_counts[path] = pathology_counts.get(path, 0) + 1
       
        # Format as "N count pathology"
        numbered_pathologies = [f"{count} {path}" for path, count in pathology_counts.items()]
        if wrong_pathology is None:
            text += f", Pathology: {', '.join(numbered_pathologies)}"
        else:
            text += f", Pathology: 1 {wrong_pathology}"
   
    # 50% chance to include the sequence and imaging parameters
    if random.random() < p:
        sequence = row['sequence']
        TR = row['TR']
        TE = row['TE']
        TI = row['TI']
        flip_angle = row['flip_angle']
       
        text += (f", Sequence: {sequence}, TR: {TR}, TE: {TE}, TI: {TI}, "
                 f"Flip angle: {flip_angle}")
   
    return text


# Convert CSV row into text string with appropriate format
def row_to_text_string_pathology_only(row, wrong_pathology=None):
    # Extract fields
    pathology = row['pathology']
    # Split pathologies and count occurrences
    pathologies = pathology.split(', ')
    pathology_counts = {}
    for path in pathologies:
        pathology_counts[path] = pathology_counts.get(path, 0) + 1
    
    # Format as "N count pathology"
    numbered_pathologies = [f"{count} {path}" for path, count in pathology_counts.items()]
   
    # Core string that always appears
    if wrong_pathology is None:
        text = f"Pathology: {', '.join(numbered_pathologies)}"
    else:
        text = f"Pathology: 1 {wrong_pathology}"
    return text

# Convert user_input to text_string with appropriate format
def user_input_to_text_string(anatomy, slice_number, contrast, pathology=None, sequence=None, TR=None, TE=None, TI=None, flip_angle=None):

    text = f"{anatomy}, Slice {slice_number}, {contrast}"
    
    if pathology is not None:
        text += f", Pathology: {pathology}"
    
    if sequence is not None and TR is not None and TE is not None and TI is not None and flip_angle is not None:      
        text += (f", {sequence}, TR: {TR}, TE: {TE}, TI: {TI}, "
                 f"Flip angle: {flip_angle}")
    
    return text

def save_image(image, path):
    plt.imsave(path, image, cmap="gray")

def calculate_mean_std(dataset, batch_size=32):
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=4)

    sum_images = 0.0
    sum_squared_images = 0.0
    num_pixels = 0

    for i, data in tqdm(enumerate(dataloader), total=len(dataloader)):
        images = data["image"]
        images = images.view(images.shape[0], -1)  # Flatten the images (batch_size, num_pixels)
        sum_images += images.sum(dim=1).sum()  # Sum of all pixel values
        sum_squared_images += (images ** 2).sum(dim=1).sum()  # Sum of all squared pixel values
        num_pixels += images.shape[0] * images.shape[1]  # Total number of pixels processed

    # Calculate mean and variance
    mean = sum_images / num_pixels
    variance = (sum_squared_images / num_pixels) - (mean ** 2)
    std_dev = np.sqrt(variance)

    return mean, std_dev

def calculate_quantiles(dataset, batch_size=32, quantiles=[0.01, 0.99]):
    # Create a DataLoader to load data in batches
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=4)

    # List to store all pixel values
    all_pixels = []

    # Loop through all batches in the dataset
    for i, data in tqdm(enumerate(dataloader), total=len(dataloader)):
        images = data["image"]
        for img in images:
            all_pixels.extend(img.numpy())  # Accumulate pixel values

    # Convert list to NumPy array
    all_pixels = np.array(all_pixels)

    # Calculate quantiles using NumPy
    quantile_values = np.quantile(all_pixels, quantiles)

    return quantile_values


def set_all_seeds(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.backends.cudnn.deterministic = True