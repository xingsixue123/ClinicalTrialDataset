from config import CSV_FOLDER, PKL_FOLDER
import os
from datetime import datetime
from xml.etree import ElementTree as ET
import pickle
import re
import pandas as pd
from tqdm import tqdm

import torch
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

os.environ["OMP_NUM_THREADS"] = "16"
os.environ["MKL_NUM_THREADS"] = "16"
torch.set_num_threads(16)

from preprocess.collect_features import load_dict

def load_files(file_dir):
    
    names = []
    
    for name in os.listdir(file_dir):
        if name.endswith('.pkl'):
            names.append(name)
            
    return names

def stack_features():
    
    file_names = load_files(f"{PKL_FOLDER}")
    
    features_dict = {}
    
    for name in file_names:
        file_path = f"{PKL_FOLDER}/{name}"
        file_dict = load_dict(file_path)
        
        for id, data in file_dict.items():
            features_dict[id].append(data)
    
    csv_path = f"{CSV_FOLDER}/features.csv"
    
    print(features_dict)

if __name__ == "__main__":
    
    stack_features()