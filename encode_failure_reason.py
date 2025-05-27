from config import CSV_FOLDER, OUTPUT_FOLDER, CRITERIA_EMB_PADDING_SIZE
from encode.protocol_encode import save_sentence_bert_dict_pkl as criteria_emb
from encode.protocol_encode import get_criteria, split_protocol, criteria2embedding, get_trial_sentence_ids
from encode.util import  generate_icd10_embeddings, generate_smiles_embeddings, generate_drug_embeddings,\
     generate_disease_embeddings, generate_location_embeddings, generate_misc_feature_embeddings
import os
if not os.path.exists(f"{OUTPUT_FOLDER}/embs"):
    os.makedirs(f"{OUTPUT_FOLDER}/embs")


target_file = "failure_reason.csv"

# Criteria encoding
# Criteria encoding: Criteria Sentence Embedding
get_criteria(target_file = target_file)
criteria_emb(target_file = target_file)
# Criteria encoding:: Criteria Embedding
get_trial_sentence_ids(target_file=target_file)
criteria2embedding(padding_size=CRITERIA_EMB_PADDING_SIZE, target_file=target_file)


# ICD-10 encoding
generate_icd10_embeddings(target_file=target_file)

# SMILES encoding
generate_smiles_embeddings(target_file=target_file)

# Drug encoding
generate_drug_embeddings(target_file=target_file)

# Disease encoding
generate_disease_embeddings(target_file=target_file)

# Location encoding
generate_location_embeddings(target_file=target_file)

# Misc feature encoding
generate_misc_feature_embeddings(target_file=target_file)





