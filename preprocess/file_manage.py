import os
import pickle
import json
import pandas as pd

def reset_files(paths):
    for file_path in paths:

        if os.path.isfile(file_path):
            os.remove(file_path)

        with open(file_path, 'w') as f:
            f.write("")


def load_pkls(file_dir):
    names = [name for name in os.listdir(file_dir) if name.endswith(
        '.pkl') and not name.startswith('full')]
    return names


def save_dict(data, file_path, append=False):
    if not append or os.path.getsize(file_path) == 0:
        old_data = data
    else:
        with open(file_path, 'rb') as f:
            old_data = pickle.load(f)
        old_data.update(data)

    with open(file_path, 'wb') as f:
        pickle.dump(old_data, f)


def load_dict(file_path):
    with open(file_path, 'rb') as f:
        return pickle.load(f)


def save_json(data, file_path):
    with open(file_path, 'w', encoding='UTF-8') as f:
        json.dump(data, f)


def load_json(file_path):
    with open(file_path, 'r', encoding='UTF-8') as f:
        return json.load(f)

def load_csv(file_path):
    return pd.read_csv(file_path)

def printPkl(file):
    f = load_dict(file)
    
    df = pd.DataFrame.from_dict(f, orient="index")

    print(df)

