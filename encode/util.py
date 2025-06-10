import numpy
import pubchempy as pcp
from tqdm import tqdm 
import torch 
torch.manual_seed(0)
from torch import nn 
import torch.nn.functional as F
from config import CSV_FOLDER, OUTPUT_FOLDER, JSON_FOLDER, PKL_FOLDER, COUNTRY_EMB_SIZE, STATE_EMB_SIZE, CITY_EMB_SIZE, DISEASE_ICD_EMB_SIZE
from encode.onehot import age2vec, onehot_encoder
import pandas as pd
from rapidfuzz import process, fuzz
import torch
from transformers import AutoTokenizer, AutoModel
import ast
import time
import json
import pickle as pkl


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model_name = "dmis-lab/biobert-base-cased-v1.2"
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModel.from_pretrained(model_name)
model.to(device)




class ProjectionLayerManager:
    def __init__(self):
        self.layers = {
            COUNTRY_EMB_SIZE: nn.Linear(model.config.hidden_size, COUNTRY_EMB_SIZE).to(device),
            STATE_EMB_SIZE: nn.Linear(model.config.hidden_size, STATE_EMB_SIZE).to(device),
            CITY_EMB_SIZE: nn.Linear(model.config.hidden_size, CITY_EMB_SIZE).to(device),
        }

    def get_layer(self, output_length):
        return self.layers[output_length]



# Global instance
projection_manager = ProjectionLayerManager()

def biobert_encoder(output_length, sentence):
    
    assert output_length in projection_manager.layers or output_length == 768, \
        f"Unsupported output_length: {output_length}"

    inputs = tokenizer(sentence, return_tensors="pt", truncation=True, padding=True, max_length=512)
    inputs = {k: v.to(device) for k, v in inputs.items()}

    with torch.no_grad():
        outputs = model(**inputs)
    cls_embedding = outputs.last_hidden_state[:, 0, :]  # shape: (1, 768)

    if output_length == 768:
        result = cls_embedding.squeeze(0)

    else:
        projection_layer = projection_manager.get_layer(output_length)
        result = projection_layer(cls_embedding).squeeze(0)

    result = result.detach().cpu()

    return result
    




def load_smiles_dict():
    
    drug2smiles = json.load(open(f"{JSON_FOLDER}/drug2smiles.json", "r"))
    return drug2smiles


def get_smiles_str(drug_name, use_pubchem=False):
    """
    Function to get the SMILES representation of a drug given its name.
    """
    # compounds = pcp.get_compounds(drug_name, 'name')
    # if compounds:
    #     return compounds[0].isomeric_smiles
    # return None
    
    drug2smiles = load_smiles_dict()
    
    smiles = drug2smiles.get(drug_name.strip().lower())
    if smiles:
        return smiles
    else:
        if use_pubchem:
            compounds = pcp.get_compounds(drug_name, 'name')
            if compounds:
                return compounds[0].isomeric_smiles
            return None




def generate_smiles_embeddings(target_file, use_pubchem=False): # default: "output.csv"
    """
    Generate SMILES embeddings for a list of drug names.
    """
    df = pd.read_csv(f"{OUTPUT_FOLDER}/{target_file}", sep="|")
    #df = df.head(100)  # !!! For testing purposes

    valid_embs = 0
    
    smiles_emb_dict = {}
    for i, row in tqdm(df.iterrows(), total=len(df), desc="Generating SMILES embeddings"):

        smiles_emb_list = []
        drugs = ast.literal_eval(row["drug"]) if isinstance(row["drug"], str) else row["drug"]
        for drug in drugs:
            
            success = False
            attempts = 0
            while not success and attempts < 3:  # Retry up to 3 times
                try:
                    smiles_str = get_smiles_str(drug, use_pubchem=use_pubchem)
                    if smiles_str:
                        emb = biobert_encoder(768, smiles_str)
                        smiles_emb_list.append(emb)
                    success = True
                    # if use_pubchem:
                    #     print(f"Successfully got SMILES for {drug}: {smiles_str}")
                except Exception as e:
                    #print(f"Error getting SMILES for {drug}: {e}")
                    attempts += 1
                    if attempts < 3:
                        time.sleep(1)  
                    else:
                        print(f"Failed to get SMILES for {drug} after 3 attempts.")
                
            # time.sleep(0.1)  # Additional sleep to avoid hitting PubChem API rate limits if needed

        if smiles_emb_list:
            # Stack and apply max pooling across the 0th dimension (drugs)
            pooled_emb = torch.stack(smiles_emb_list, dim=0).max(dim=0).values
            valid_embs += 1
        else:
            # Return a fallback tensor of 0.5s
            pooled_emb = torch.full((768,), 0.5, dtype=torch.float32)
            
        
        smiles_emb_dict[row["nctid"]] = pooled_emb
        
    save_path = f"{OUTPUT_FOLDER}/embs/{target_file.split('.')[0]}_smiles_emb_dict.pt"
    torch.save(smiles_emb_dict, save_path)
    
    print(f"Valid SMILES embeddings: {valid_embs} out of {len(df)}, else returned 0.5s tensors.")
        
    return




def get_icd10_emb(disease_name, emb_size, icd10_data, score_threshold=90):
    """
    Find the most similar ICD-10 description and return its embedding as a torch tensor (shape = 50,).
    If similarity is below the threshold, return array of 0.5.
    """

    if emb_size not in DISEASE_ICD_EMB_SIZE:
        raise ValueError(f"Unsupported embedding size: {emb_size}. Supported sizes are: {DISEASE_ICD_EMB_SIZE}")



    # Build list of descriptions
    descriptions = icd10_data['desc'].tolist()

    # Fast exact or substring match
    dn = disease_name.lower()
    for desc in descriptions:
        dl = desc.lower()
        if dn in dl or dl in dn:
            
            row = icd10_data[icd10_data['desc'] == desc].iloc[0]
            emb = row[[f'V{i}' for i in range(1, emb_size + 1)]].values.astype(float)
            emb =  torch.tensor(emb, dtype=torch.float32) / 100.0  # Normalize to [-1, 1] range

            return emb

    # Candidates to try fuzzy matching
    candidates = [disease_name, disease_name + ", unspecified"]

    # Fuzzy match the best candidate
    best_match = None
    best_score = -1
    for candidate in candidates:
        match = process.extractOne(candidate, descriptions, scorer=fuzz.token_sort_ratio)
        if match and match[1] > best_score:
            best_match = match
            best_score = match[1]

    # Return embedding if threshold is satisfied
    if best_match and best_score >= score_threshold:
        best_desc = best_match[0]
        row = icd10_data[icd10_data['desc'] == best_desc].iloc[0]
        emb = row[[f'V{i}' for i in range(1, emb_size + 1)]].values.astype(float)
        emb =  torch.tensor(emb, dtype=torch.float32)/100.0  # Normalize to [-1, 1] range

        return emb
    
    else:
        return None


ICD_50_PATH = f"{CSV_FOLDER}/icd-10-cm-2022-0050.csv"
ICD_100_PATH = f"{CSV_FOLDER}/icd-10-cm-2022-0100.csv"
ICD_1000_PATH = f"{CSV_FOLDER}/icd-10-cm-2022-1000.csv"

def generate_icd10_embeddings(target_file, emb_size=50): # default: "output.csv"
    """
    Generate embedding dict for a list of disease names.
    """
    
    if emb_size not in DISEASE_ICD_EMB_SIZE:
        raise ValueError(f"Unsupported embedding size: {emb_size}. Supported sizes are: {DISEASE_ICD_EMB_SIZE}")
    if emb_size == 50:
        ICD_PATH = ICD_50_PATH
    elif emb_size == 100:
        ICD_PATH = ICD_100_PATH
    elif emb_size == 1000:
        ICD_PATH = ICD_1000_PATH
    
    # Load the CSV
    icd10_data = pd.read_csv(ICD_PATH)
   
    
    df = pd.read_csv(f"{OUTPUT_FOLDER}/{target_file}", sep="|")
    
    #df = df.head(10)  # !!! For testing purposes
    
    valid_embs = 0
    
    icd_emb_dict = {}
    for i, row in tqdm(df.iterrows(), total=len(df), desc="Generating ICD-10 embeddings"):

        icd_emb_list = []
        diseases = ast.literal_eval(row["condition"]) if isinstance(row["condition"], str) else row["condition"]
        for disease in diseases:
            icd_emb = get_icd10_emb(disease, emb_size, icd10_data)
        
            if icd_emb is not None and isinstance(icd_emb, torch.Tensor):
                icd_emb_list.append(icd_emb)

        if icd_emb_list:
            # Stack and apply max pooling across the 0th dimension (diseases)
            pooled_emb = torch.stack(icd_emb_list, dim=0).max(dim=0).values
            valid_embs += 1
        else:
            # Return a fallback tensor of 0.5s
            pooled_emb = torch.full((emb_size,), 0.5, dtype=torch.float32)
        
        # print(len(icd_emb_list), "diseases found for nctid:", row["nctid"])
        # print("Pooled embedding:", pooled_emb)
        # breakpoint()
        
        icd_emb_dict[row["nctid"]] = pooled_emb
        
    save_path = f"{OUTPUT_FOLDER}/embs/{target_file.split('.')[0]}_icd10_emb_dict.pt"
    torch.save(icd_emb_dict, save_path)
    
    print(f"Valid ICD-10 embeddings: {valid_embs} out of {len(df)}, else returned 0.5s tensors.")
        
    return 
        

def generate_drug_embeddings(target_file): # default: "output.csv"
    """
    Generate drug embeddings for a list of drug names.
    """
    df = pd.read_csv(f"{OUTPUT_FOLDER}/{target_file}", sep="|")
    
    #df = df.head(10)  # !!! For testing purposes
    
    valid_embs = 0
    
    drug_emb_dict = {}
    
    for i, row in tqdm(df.iterrows(), total=len(df), desc="Generating Drug embeddings"):

        drug_emb_list = []
        drugs = ast.literal_eval(row["drug"]) if isinstance(row["drug"], str) else row["drug"]
        
        # print(len(drugs), drugs)
        
        for drug in drugs:
            
            # print(drug)
            # breakpoint()

            if drug is not None and isinstance(drug, str):
                emb = biobert_encoder(768, drug)
                drug_emb_list.append(emb)
                

        if drug_emb_list:
            # Stack and apply max pooling across the 0th dimension (drugs)
            pooled_emb = torch.stack(drug_emb_list, dim=0).max(dim=0).values
            valid_embs += 1
        else:
            # Return a fallback tensor of 0.5s
            pooled_emb = torch.full((768,), 0.5, dtype=torch.float32)
        
        drug_emb_dict[row["nctid"]] = pooled_emb
        

    
    save_path = f"{OUTPUT_FOLDER}/embs/{target_file.split('.')[0]}_drug_emb_dict.pt"
    torch.save(drug_emb_dict, save_path)
    
    
    print(f"Valid Drug embeddings: {valid_embs} out of {len(df)}, else returned 0.5s tensors.")
        
    return

def generate_disease_embeddings(target_file): # default: "output.csv"
    """
    Generate disease embeddings for a list of disease names.
    """
    df = pd.read_csv(f"{OUTPUT_FOLDER}/{target_file}", sep="|")
    
    #df = df.head(30)  # !!! For testing purposes
    
    valid_embs = 0
    
    disease_emb_dict = {}
    for i, row in tqdm(df.iterrows(), total=len(df), desc="Generating Disease embeddings"):

        disease_emb_list = []
        diseases = ast.literal_eval(row["condition"]) if isinstance(row["condition"], str) else row["condition"]
        
        for disease in diseases:
            
            if disease is not None and isinstance(disease, str):
                emb = biobert_encoder(768, disease)
                disease_emb_list.append(emb)
                

        if disease_emb_list:
            # Stack and apply max pooling across the 0th dimension (diseases)
            pooled_emb = torch.stack(disease_emb_list, dim=0).max(dim=0).values
            valid_embs += 1
        else:
            # Return a fallback tensor of 0.5s
            pooled_emb = torch.full((768,), 0.5, dtype=torch.float32)
        
        disease_emb_dict[row["nctid"]] = pooled_emb
        
       
    save_path = f"{OUTPUT_FOLDER}/embs/{target_file.split('.')[0]}_disease_emb_dict.pt"
    torch.save(disease_emb_dict, save_path)
    
    print(f"Valid Disease embeddings: {valid_embs} out of {len(df)}, else returned 0.5s tensors.")
        
    return

def generate_location_embeddings(target_file, country_emb_size = COUNTRY_EMB_SIZE, state_emb_size = STATE_EMB_SIZE, city_emb_size = CITY_EMB_SIZE): # default: "output.csv"
    """
    Generate location embeddings for a list of locations.
    """
    df = pd.read_csv(f"{OUTPUT_FOLDER}/{target_file}", sep="|")
    
    #df = df.head(10)  # !!! For testing purposes
    #df = df.iloc[20240:]
    
    valid_country_embs = 0
    valid_state_embs = 0
    valid_city_embs = 0
    
    countries_emb_dict = {}
    states_emb_dict = {}
    cities_emb_dict = {}
    
    for i, row in tqdm(df.iterrows(), total=len(df), desc="Generating Location embeddings"):

        
        countries = ast.literal_eval(row["countries"]) if isinstance(row["countries"], str) else row["countries"]
        states = ast.literal_eval(row["states"]) if isinstance(row["states"], str) else row["states"]
        cities = ast.literal_eval(row["cities"]) if isinstance(row["cities"], str) else row["cities"]
        
        # make list into string
        country_str = ", ".join(countries)
        state_str = ", ".join(states)
        city_str = ", ".join(cities)
        
        # print(f"nctid: {row['nctid']}, length of countries: {len(country_str)}, length of states: {len(state_str)}, length of cities: {len(city_str)}")
        # breakpoint()
        
        #print(f"Country: {country_str},\nState: {state_str},\nCity: {city_str}")
        
        if country_str and isinstance(country_str, str) and country_str.strip():
            country_emb = biobert_encoder(country_emb_size, country_str)
            valid_country_embs += 1
        else:
            country_emb = torch.full((country_emb_size,), 0.5, dtype=torch.float32)
        
        if state_str and isinstance(state_str, str) and state_str.strip():
            state_emb = biobert_encoder(state_emb_size, state_str)
            valid_state_embs += 1
        else:
            state_emb = torch.full((state_emb_size,), 0.5, dtype=torch.float32)
            
        if city_str and isinstance(city_str, str) and city_str.strip():
            city_emb = biobert_encoder(city_emb_size, city_str)
            valid_city_embs += 1
        else:
            city_emb = torch.full((city_emb_size,), 0.5, dtype=torch.float32)
        
            

        countries_emb_dict[row["nctid"]] = country_emb
        states_emb_dict[row["nctid"]] = state_emb
        cities_emb_dict[row["nctid"]] = city_emb
        
        



        
    save_path = f"{OUTPUT_FOLDER}/embs/{target_file.split('.')[0]}_countries_emb_dict.pt"
    torch.save(countries_emb_dict, save_path)
    save_path = f"{OUTPUT_FOLDER}/embs/{target_file.split('.')[0]}_states_emb_dict.pt"
    torch.save(states_emb_dict, save_path)
    save_path = f"{OUTPUT_FOLDER}/embs/{target_file.split('.')[0]}_cities_emb_dict.pt"
    torch.save(cities_emb_dict, save_path)
    
    print(f"Valid Country embeddings: {valid_country_embs} out of {len(df)}, else returned 0.5s tensors.")
    print(f"Valid State embeddings: {valid_state_embs} out of {len(df)}, else returned 0.5s tensors.")
    print(f"Valid City embeddings: {valid_city_embs} out of {len(df)}, else returned 0.5s tensors.")
    
    
def generate_misc_feature_embeddings(target_file):
    """
    Generate all minor feature embeddings for a list of clinical trial data.
    """
    
    df = pd.read_csv(f"{OUTPUT_FOLDER}/{target_file}", sep="|")
    # df = df.head(10)  # !!! For testing purposes
    
    unique_gender_list = sorted({g for val in df["gender"] if val for g in (ast.literal_eval(val) if isinstance(val, str) else val)})
    unique_phase_list = sorted({p for val in df["phase"] if val for p in (ast.literal_eval(val) if isinstance(val, str) else val)})
    
    age0_max = df["age"].apply(lambda x: ast.literal_eval(x)[0] if isinstance(x, str) else x[0]).max()
    age0_min = df["age"].apply(lambda x: ast.literal_eval(x)[0] if isinstance(x, str) else x[0]).min()
    age1_max = df["age"].apply(lambda x: ast.literal_eval(x)[1] if isinstance(x, str) else x[1]).max()
    age1_min = df["age"].apply(lambda x: ast.literal_eval(x)[1] if isinstance(x, str) else x[1]).min()
    age2_max = df["age"].apply(lambda x: ast.literal_eval(x)[2] if isinstance(x, str) else x[2]).max()
    age2_min = df["age"].apply(lambda x: ast.literal_eval(x)[2] if isinstance(x, str) else x[2]).min()
    
    print(f"Unique gender list: {unique_gender_list}")
    print(f"Unique phase list: {unique_phase_list}")
    
    
    minor_features_emb_dict = {}
    for i, row in tqdm(df.iterrows(), total=len(df), desc="Generating Disease embeddings"):
        
        ages = ast.literal_eval(row["age"]) if isinstance(row["age"], str) else row["age"]
        genders = ast.literal_eval(row["gender"]) if isinstance(row["gender"], str) else row["gender"]
        phases = ast.literal_eval(row["phase"]) if isinstance(row["phase"], str) else row["phase"]
        
        # normalize ages: [age0(min), age1(max), age2(span)]
        ages_norm = [
            (ages[0] - age0_min) / (age0_max - age0_min) if age0_max != age0_min else -1,
            (ages[1] - age1_min) / (age1_max - age1_min) if age1_max != age1_min else -1,
            (ages[2] - age2_min) / (age2_max - age2_min) if age2_max != age2_min else -1
        ]
        
       
        age_onehot_vecs = age2vec(ages)
        age_emb = torch.cat((torch.tensor(age_onehot_vecs[0] + age_onehot_vecs[1] + age_onehot_vecs[2], dtype=torch.float32), torch.tensor(ages_norm, dtype=torch.float32)), dim=0)
        gender_emb = torch.tensor(onehot_encoder(unique_gender_list, genders), dtype=torch.float32)
        phase_emb = torch.tensor(onehot_encoder(unique_phase_list, phases), dtype=torch.float32)

        # print(f"Age: {ages}, Age Embedding: {age_emb}")
        # print(f"Gender: {genders}, Gender Embedding: {gender_emb}")
        # print(f"Phase: {phases}, Phase Embedding: {phase_emb}")        
        
        misc_emb = torch.cat((age_emb, gender_emb, phase_emb), dim=0)
        minor_features_emb_dict[row["nctid"]] = misc_emb
    
    save_path = f"{OUTPUT_FOLDER}/embs/{target_file.split('.')[0]}_misc_emb_dict.pt"
    torch.save(minor_features_emb_dict, save_path)
    print(f"Generated minor feature embeddings for {len(minor_features_emb_dict)} trials.")





def generate_criteria_embeddings(target_file): # Paragraph-level embeddings. Looking for sentence-level embeddings, see criteria2embedding in protocol_encode.py
    """
    Generate criteria embeddings for a list of clinical trial data.
    """
    
    df = pd.read_csv(f"{OUTPUT_FOLDER}/{target_file}", sep="|")
    criteria_dict = pkl.load(open(f"{OUTPUT_FOLDER}/{target_file.split('.')[0]}_criteria.pkl", "rb"))
    
    #df = df.head(30)  # !!! For testing purposes
    
    valid_embs = 0
    
    criteria_emb_dict = {}
    for i, row in tqdm(df.iterrows(), total=len(df), desc="Generating Criteria embeddings"):
    
        nctid = row["nctid"]
        criteria = criteria_dict.get(nctid, "")
        
        if criteria:
            emb = biobert_encoder(768, criteria)
            valid_embs += 1
        else:
            emb = torch.full((768,), 0.5, dtype=torch.float32)
            
        criteria_emb_dict[nctid] = emb
    
    save_path = f"{OUTPUT_FOLDER}/embs/{target_file.split('.')[0]}_criteria_emb_paragraph_level_dict.pt"
    torch.save(criteria_emb_dict, save_path)
    
    print(f"Valid Criteria embeddings: {valid_embs} out of {len(df)}, else returned 0.5s tensors.")
