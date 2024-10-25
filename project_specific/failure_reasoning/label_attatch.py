
import pandas as pd
from tqdm import tqdm

from config import CSV_FOLDER, LABEL_FILE
from preprocess.file_manage import load_csv


def label():

    df = load_csv(f"{CSV_FOLDER}/full_features.csv")

    label_dict = {}

    outcome2label = {}

    with open(LABEL_FILE, 'r') as fin:
        lines = fin.readlines()

        for line in lines:
            outcome, label = line.strip().split('\t')
            outcome = outcome.split(',')[-1].strip()
            outcome2label[outcome] = label

    print(outcome2label)

    for i, row in tqdm(df.iterrows(), total=df.shape[0]):
        if i > 50:
            break

        nctid = row['nctid']
        outcome = row['reason']
        
        print(nctid, outcome)

        if outcome in outcome2label.keys():
            label_dict[nctid] = int(outcome2label[outcome])
        else:
            label_dict[nctid] = -1

    return label_dict


if __name__ == "__main__":
    print(label())
