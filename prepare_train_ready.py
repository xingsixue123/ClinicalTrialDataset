import os
import argparse
import pandas as pd
import torch
import tqdm
from torch.utils.data import Dataset

from config import CSV_FOLDER, OUTPUT_FOLDER, CRITERIA_EMB_PADDING_SIZE

EMBS_FOLDER = f"{OUTPUT_FOLDER}/embs"

class ClinicalDataset(Dataset):
    def __init__(self, drug_embs, smiles_embs, disease_embs, icd10_embs,
                 country_embs, state_embs, city_embs, misc_embs,
                 criteria_embs, inclusion_embs, inclusion_masks,
                 exclusion_embs, exclusion_masks, labels):
        self.drug_embs = drug_embs
        self.smiles_embs = smiles_embs
        self.disease_embs = disease_embs
        self.icd10_embs = icd10_embs
        self.country_embs = country_embs
        self.state_embs = state_embs
        self.city_embs = city_embs
        self.misc_embs = misc_embs
        self.criteria_embs = criteria_embs
        self.inclusion_embs = inclusion_embs
        self.inclusion_masks = inclusion_masks
        self.exclusion_embs = exclusion_embs
        self.exclusion_masks = exclusion_masks
        self.labels = labels

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return {
            'drug_embs': self.drug_embs[idx],
            'smiles_embs': self.smiles_embs[idx],
            'disease_embs': self.disease_embs[idx],
            'icd10_embs': self.icd10_embs[idx],
            'country_embs': self.country_embs[idx],
            'state_embs': self.state_embs[idx],
            'city_embs': self.city_embs[idx],
            'misc_embs': self.misc_embs[idx],
            'criteria_embs': self.criteria_embs[idx],
            'inclusion_embs': self.inclusion_embs[idx],
            'inclusion_masks': self.inclusion_masks[idx],
            'exclusion_embs': self.exclusion_embs[idx],
            'exclusion_masks': self.exclusion_masks[idx],
            'label': self.labels[idx]
        }

def resolve_emb_path(base_name: str, suffix: str) -> str:
    return f"{EMBS_FOLDER}/{base_name}_{suffix}"

def load_with_fallback(base_name: str, default_base: str, suffix: str, desc: str):
    path = resolve_emb_path(base_name, suffix)
    if os.path.exists(path):
        print(f"Loaded {desc} from: {path}")
        return torch.load(path), True
    fallback_path = resolve_emb_path(default_base, suffix)
    if os.path.exists(fallback_path):
        print(f"Fallback: Loaded {desc} from: {fallback_path}")
        return torch.load(fallback_path), True
    print(f"{desc} not found at: {path} or fallback: {fallback_path}")
    return None, False

def main(target_file, default_file):
    target_base = target_file.split('.')[0]
    default_base = default_file.split('.')[0]

    drug_embs_dict, do_drug_emb_exist = load_with_fallback(target_base, default_base, "drug_emb_dict.pt", "Drug embeddings")
    smiles_embs_dict, do_smiles_emb_exist = load_with_fallback(target_base, default_base, "smiles_emb_dict.pt", "SMILES embeddings")
    disease_embs_dict, do_disease_emb_exist = load_with_fallback(target_base, default_base, "disease_emb_dict.pt", "Disease embeddings")
    icd10_embs_dict, do_icd10_emb_exist = load_with_fallback(target_base, default_base, "icd10_emb_dict.pt", "ICD10 embeddings")
    country_embs_dict, do_country_emb_exist = load_with_fallback(target_base, default_base, "countries_emb_dict.pt", "Country embeddings")
    state_embs_dict, do_state_emb_exist = load_with_fallback(target_base, default_base, "states_emb_dict.pt", "State embeddings")
    city_embs_dict, do_city_emb_exist = load_with_fallback(target_base, default_base, "cities_emb_dict.pt", "City embeddings")
    misc_embs_dict, do_misc_emb_exist = load_with_fallback(target_base, default_base, "misc_emb_dict.pt", "Misc embeddings")
    criteria_embs_paragraph_level_dict, do_criteria_paragraph_level_emb_exist = load_with_fallback(target_base, default_base, "criteria_emb_paragraph_level_dict.pt", "Criteria paragraph embeddings")
    criteria_embs_sentence_level_dict, do_criteria_sentence_level_emb_exist = load_with_fallback(target_base, default_base, "criteria_emb_sentence_level_dict.pt", "Criteria sentence embeddings")

    if not any([do_drug_emb_exist, do_smiles_emb_exist, do_disease_emb_exist, do_icd10_emb_exist,
                do_country_emb_exist, do_state_emb_exist, do_city_emb_exist, do_misc_emb_exist,
                do_criteria_paragraph_level_emb_exist, do_criteria_sentence_level_emb_exist]):
        raise ValueError("No embeddings found in either target or fallback locations.")

    df = pd.read_csv(f"{OUTPUT_FOLDER}/{target_file}", sep="|")

    drug_embs_list, smiles_embs_list, disease_embs_list = [], [], []
    icd10_embs_list, country_embs_list, state_embs_list, city_embs_list = [], [], [], []
    misc_embs_list, criteria_embs_list = [], []
    inclusion_embs_list, inclusion_masks_list = [], []
    exclusion_embs_list, exclusion_masks_list = [], []
    Y = []

    for i, row in tqdm.tqdm(df.iterrows(), total=len(df), desc="Processing rows"):
        nctid = row.get("nctid")
        if not nctid:
            print(f"Missing nctid in row {i}")
            continue

        if do_drug_emb_exist: drug_embs_list.append(drug_embs_dict[nctid].cpu())
        if do_smiles_emb_exist: smiles_embs_list.append(smiles_embs_dict[nctid].cpu())
        if do_disease_emb_exist: disease_embs_list.append(disease_embs_dict[nctid].cpu())
        if do_icd10_emb_exist: icd10_embs_list.append(icd10_embs_dict[nctid].cpu())
        if do_country_emb_exist: country_embs_list.append(country_embs_dict[nctid].cpu())
        if do_state_emb_exist: state_embs_list.append(state_embs_dict[nctid].cpu())
        if do_city_emb_exist: city_embs_list.append(city_embs_dict[nctid].cpu())
        if do_misc_emb_exist: misc_embs_list.append(misc_embs_dict[nctid].cpu())
        if do_criteria_paragraph_level_emb_exist: criteria_embs_list.append(criteria_embs_paragraph_level_dict[nctid].cpu())
        if do_criteria_sentence_level_emb_exist:
            inclusion_embs_list.append(criteria_embs_sentence_level_dict[nctid]["inclusion"].cpu())
            inclusion_masks_list.append(criteria_embs_sentence_level_dict[nctid]["inclusion_mask"].cpu())
            exclusion_embs_list.append(criteria_embs_sentence_level_dict[nctid]["exclusion"].cpu())
            exclusion_masks_list.append(criteria_embs_sentence_level_dict[nctid]["exclusion_mask"].cpu())

        Y.append(row["label"])

    stack = lambda l: torch.stack(l) if l else None
    drug_embs = stack(drug_embs_list)
    smiles_embs = stack(smiles_embs_list)
    disease_embs = stack(disease_embs_list)
    icd10_embs = stack(icd10_embs_list)
    country_embs = stack(country_embs_list)
    state_embs = stack(state_embs_list)
    city_embs = stack(city_embs_list)
    misc_embs = stack(misc_embs_list)
    criteria_embs = stack(criteria_embs_list)
    inclusion_embs = stack(inclusion_embs_list)
    inclusion_masks = stack(inclusion_masks_list)
    exclusion_embs = stack(exclusion_embs_list)
    exclusion_masks = stack(exclusion_masks_list)
    Y = torch.tensor(Y, dtype=torch.int16)

    feature_tensors = [e for e in [drug_embs, smiles_embs, disease_embs, icd10_embs,
                                   country_embs, state_embs, city_embs, misc_embs, criteria_embs] if e is not None]
    X = torch.cat(feature_tensors, dim=1)

    clinical_dataset = ClinicalDataset(
        drug_embs, smiles_embs, disease_embs, icd10_embs,
        country_embs, state_embs, city_embs, misc_embs,
        criteria_embs, inclusion_embs, inclusion_masks,
        exclusion_embs, exclusion_masks, Y
    )

    out_dir = f"{OUTPUT_FOLDER}/train_ready/{target_base}"
    os.makedirs(out_dir, exist_ok=True)

    torch.save(X, f"{out_dir}/X.pt")
    torch.save(Y, f"{out_dir}/Y.pt")
    torch.save(clinical_dataset, f"{out_dir}/clinical_dataset.pt")

    print(f"Train ready data saved at {out_dir}")


    
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Prepare training data from embeddings.")
    parser.add_argument("--target_file", required=True, help="Target CSV file name (e.g., inefficacy.csv)")
    parser.add_argument("--default_file", default="output.csv", help="Default fallback CSV file name (default: output.csv)")
    args = parser.parse_args()
    main(args.target_file, args.default_file)

