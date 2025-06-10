from preprocess.file_manage import load_dict, save_json, load_json
from config import OUTPUT_FOLDER, XML_FOLDER
import os
import pandas as pd
import pickle as pkl

ENCODE_FOLDER = OUTPUT_FOLDER + "/protocol_encode"
if not os.path.exists(ENCODE_FOLDER):
    os.makedirs(ENCODE_FOLDER)

from tqdm import tqdm 
import torch 
torch.manual_seed(0)
from torch import nn 
import torch.nn.functional as F

import torch
from transformers import AutoTokenizer, AutoModel
import gc

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
import os
os.environ["OMP_NUM_THREADS"] = "16"
os.environ["MKL_NUM_THREADS"] = "16"
torch.set_num_threads(16)

def clean_protocol(protocol):
	protocol = protocol.lower()
	protocol_split = protocol.split('\r\n\r\n')
	protocol_split = [sentence.replace('\r\n', '') for sentence in protocol_split]
 
	filter_out_empty_fn = lambda x: len(x.strip())>0
	strip_fn = lambda x:x.strip()
	protocol_split = list(filter(filter_out_empty_fn, protocol_split))	
	protocol_split = list(map(strip_fn, protocol_split))
	return protocol_split 

def get_all_protocols(target_file = "output.csv"): # default: output.csv

	target_file = f"{target_file.split('.')[0]}_criteria.pkl"
	target_path = f"{OUTPUT_FOLDER}/{target_file}"

	df = load_dict(target_path)
 
	# df = {k: v for k, v in df.items() if k in list(df.keys())[:5]}  ### !!! for testing, remove this line for full data

	protocols = list(df.values())

	return protocols
    

def split_protocol(protocol):
	protocol_split = clean_protocol(protocol)
	inclusion_idx, exclusion_idx = len(protocol_split), len(protocol_split)	
	for idx, sentence in enumerate(protocol_split):
		if "inclusion" in sentence:
			inclusion_idx = idx
			break
	for idx, sentence in enumerate(protocol_split):
		if "exclusion" in sentence:
			exclusion_idx = idx 
			break 		
	if inclusion_idx + 1 < exclusion_idx + 1 < len(protocol_split):
		inclusion_criteria = protocol_split[inclusion_idx:exclusion_idx]
		exclusion_criteria = protocol_split[exclusion_idx:]
		if not (len(inclusion_criteria) > 0 and len(exclusion_criteria) > 0):
			print(len(inclusion_criteria), len(exclusion_criteria), len(protocol_split))
			exit()
		return inclusion_criteria, exclusion_criteria ## list, list 
	else:
		return protocol_split, 

def collect_cleaned_sentence_set(target_file = "output.csv"):
	protocol_lst = get_all_protocols(target_file=target_file) 
	cleaned_sentence_lst = []
	for protocol in protocol_lst:
		result = split_protocol(protocol)
		cleaned_sentence_lst.extend(result[0])
		if len(result)==2:
			cleaned_sentence_lst.extend(result[1])
	
	cleaned_sentence_lst.extend('')
 
	print(len(cleaned_sentence_lst), len(set(cleaned_sentence_lst)))
	# breakpoint()  ### for testing

	return set(cleaned_sentence_lst)

# Function to obtain sentence embeddings
def get_sentence_embedding(sentence, tokenizer, model):
    # Encode the input string
    inputs = tokenizer(sentence, return_tensors="pt", truncation=True, padding=True, max_length=512)
    
    # Get the output from BioBERT
    with torch.no_grad():  # Disable gradient calculation for inference
        outputs = model(**inputs)
    
    # Obtain the embeddings for the [CLS] token
    # The [CLS] token is used in BERT-like models to represent the entire sentence
    cls_embedding = outputs.last_hidden_state[:, 0, :].squeeze()
    
    return cls_embedding

def save_sentence2idx(cleaned_sentence_set, target_file="output.csv"):
	print("save sentence2idx")
	sentence2idx = {sentence: index for index, sentence in enumerate(cleaned_sentence_set)}

	file_name = f"{target_file.split('.')[0]}_sentence2id.json"

	save_json(sentence2idx, f"{ENCODE_FOLDER}/{file_name}")


def save_sentence2embedding(cleaned_sentence_set, target_file="output.csv"):
    print("save sentence2embedding")

    model_name = "dmis-lab/biobert-base-cased-v1.2"
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name)

    # Convert cleaned_sentence_set to a list to preserve order
    cleaned_sentence_list = list(cleaned_sentence_set)

    sentence_emb_dict = {}
    for idx, sentence in enumerate(tqdm(cleaned_sentence_list)):
        embedding = get_sentence_embedding(sentence, tokenizer, model)
        sentence_emb_dict[idx] = embedding.cpu()  # move to CPU to avoid CUDA serialization issues

    del tokenizer, model
    print(f"collect garbage: {gc.collect()}")

    file_name = f"{target_file.split('.')[0]}_sentence_emb_dict.pt"
    torch.save(sentence_emb_dict, f'{ENCODE_FOLDER}/{file_name}')



def save_sentence_bert_dict_pkl(target_file = "output.csv"):
	print("collect cleaned sentence set")
	cleaned_sentence_set = collect_cleaned_sentence_set(target_file=target_file)


	# for sentence in cleaned_sentence_set:  ### for testing
	# 	print(sentence)
	# 	breakpoint()
	
	save_sentence2idx(cleaned_sentence_set, target_file=target_file)
	save_sentence2embedding(cleaned_sentence_set, target_file=target_file)




def protocol2feature(protocol, sentence_2_vec): # ->inclusion_sentence_embedding list, exclusion_sentence_embedding list
    
	result = split_protocol(protocol)
	inclusion_criteria, exclusion_criteria = result[0], result[-1]
	inclusion_feature = [sentence_2_vec[sentence].view(1,-1) for sentence in inclusion_criteria if sentence in sentence_2_vec]
	exclusion_feature = [sentence_2_vec[sentence].view(1,-1) for sentence in exclusion_criteria if sentence in sentence_2_vec]
	if inclusion_feature == []:
		inclusion_feature = torch.zeros(1,768)
	else:
		inclusion_feature = torch.cat(inclusion_feature, 0)
	if exclusion_feature == []:
		exclusion_feature = torch.zeros(1,768)
	else:
		exclusion_feature = torch.cat(exclusion_feature, 0)
	return inclusion_feature, exclusion_feature 


class Protocol_Embedding(nn.Sequential):
	def __init__(self, output_dim, highway_num, device ):
		super(Protocol_Embedding, self).__init__()	
		self.input_dim = 768  
		self.output_dim = output_dim 
		self.highway_num = highway_num 
		self.fc = nn.Linear(self.input_dim*2, output_dim)
		self.f = F.relu
		self.device = device 
		self = self.to(device)

	def forward_single(self, inclusion_feature, exclusion_feature):
		## inclusion_feature, exclusion_feature: xxx,768 
		inclusion_feature = inclusion_feature.to(self.device)
		exclusion_feature = exclusion_feature.to(self.device)
		inclusion_vec = torch.mean(inclusion_feature, 0)
		inclusion_vec = inclusion_vec.view(1,-1)
		exclusion_vec = torch.mean(exclusion_feature, 0)
		exclusion_vec = exclusion_vec.view(1,-1)
		return inclusion_vec, exclusion_vec 

	def forward(self, in_ex_feature):
		result = [self.forward_single(in_mat, ex_mat) for in_mat, ex_mat in in_ex_feature]
		inclusion_mat = [in_vec for in_vec, ex_vec in result]
		inclusion_mat = torch.cat(inclusion_mat, 0)  #### 32,768
		exclusion_mat = [ex_vec for in_vec, ex_vec in result]
		exclusion_mat = torch.cat(exclusion_mat, 0)  #### 32,768 
		protocol_mat = torch.cat([inclusion_mat, exclusion_mat], 1)
		output = self.f(self.fc(protocol_mat))
		return output 

	@property
	def embedding_size(self):
		return self.output_dim




def find_folder_starting_with(parent_folder, prefix):
    for name in os.listdir(parent_folder):
        full_path = os.path.join(parent_folder, name)
        if name.startswith(prefix) and os.path.isdir(full_path):
            return full_path  
    return None

import xml.etree.ElementTree as ET

def extract_criteria_text(xml_content):
    root = ET.fromstring(xml_content)
    criteria = root.find(".//eligibility/criteria/textblock")
    if criteria is not None:
        return criteria.text.strip()
    return None

def get_criteria(target_file = "output.csv"):

	target_path = f"{OUTPUT_FOLDER}/{target_file}"
	df = pd.read_csv(target_path, sep="|")

	id_list = list(df['nctid'])
	criteria_dict = {}

	ctr = 0

	for id in tqdm(id_list, desc="getting criteria from xml"):
		parent_folder = os.path.join(XML_FOLDER, "trials")
		matched_folder = find_folder_starting_with(parent_folder, id[:7])

		if matched_folder:
			
			xml_file_path = os.path.join(matched_folder, f"{id}.xml")

			# find the XML file 
			if os.path.exists(xml_file_path):
       
				with open(xml_file_path, 'r', encoding='utf-8') as f:
					xml_content = f.read()
					criteria_text = extract_criteria_text(xml_content)
					if criteria_text:
						criteria_dict[id] = criteria_text
						ctr += 1

					else:
						print(f"No criteria found in {xml_file_path}")
						criteria_dict[id] = ""
      
			else:
				criteria_dict[id] = ""
				print(f"File not found: {xml_file_path}")



	print(f"Total {ctr} criteria available.")
	print(f"Total {len(id_list)} trials in the dataset.")  

	save_path = f"{OUTPUT_FOLDER}/{target_file.split('.')[0]}_criteria.pkl"

	with open(save_path, 'wb') as f:
		pkl.dump(criteria_dict, f)
    
    
    

def partition_criteria(criteria):
    lines = [line.strip() for line in criteria.lower().split('\n') if line.strip()]

    inclusion_criteria, exclusion_criteria = [], []
    
    # Use a flag to indicate whether we are currently reading inclusion or exclusion criteria
    reading_inclusion = False
    reading_exclusion = False
    
    for line in lines:
        # Check if the line is an inclusion or exclusion header
        if 'inclusion criteria' in line:
            reading_inclusion = True
            reading_exclusion = False
            continue
        elif 'exclusion criteria' in line:
            reading_inclusion = False
            reading_exclusion = True
            continue
        
        if reading_inclusion:
            inclusion_criteria.append(line)
        elif reading_exclusion:
            exclusion_criteria.append(line)
    
    return inclusion_criteria, exclusion_criteria

def wrapper_get_sentence_embedding():
    model_name = "dmis-lab/biobert-base-cased-v1.2"
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = AutoModel.from_pretrained(model_name).to(device)

    def get_sentence_embedding(sentence):
        # Encode the input string
        inputs = tokenizer(sentence, return_tensors="pt", truncation=True, padding=True, max_length=512)
        
        # Send inputs to the same device as model
        inputs = {k: v.to(device) for k, v in inputs.items()}

        # Get the output from BioBERT
        with torch.no_grad():  # Disable gradient calculation for inference
            outputs = model(**inputs)
        
        # Obtain the embeddings for the [CLS] token
        # The [CLS] token is used in BERT-like models to represent the entire sentence
        cls_embedding = outputs.last_hidden_state[:, 0, :].squeeze().to('cpu')
        
        return cls_embedding

    return get_sentence_embedding





def load_sentence_2_vec(target_file=f"{ENCODE_FOLDER}/output.csv"):
    	# sentence_2_vec = pickle.load(open('data/sentence2embedding.pkl', 'rb'))

	sentence_emb = torch.load(f"{ENCODE_FOLDER}/{target_file.split('.')[0]}_sentence_emb_dict.pt")
	data = load_json(f"{ENCODE_FOLDER}/{target_file.split('.')[0]}_sentence2id.json")

	sentence_2_vec = {sentence: sentence_emb[idx] for sentence, idx in data.items()}

	return sentence_2_vec


def pad_sentences(criteria_embs, padding_size): 
	"""
	Pad the sentences in the criteria_dict to a fixed size.
	Args:
		criteria_embs (list of torch.Tensor): Sentence embeddings list for a Single trial's inclusion/exclusion criteria.
		padding_size (int): The size to which each sentence should be padded.
	"""
 
	if criteria_embs == []: # size = 0
    		
		padded_emb = torch.zeros(padding_size, len(criteria_embs))
		mask = torch.zeros(padding_size)
  
	elif len(criteria_embs) >= padding_size: # size >= padding_size
		
		criteria_embs = criteria_embs[:padding_size]
		padded_emb = torch.stack(criteria_embs, dim=0)
		mask = torch.ones(padding_size)
  
	else: # size < padding_size

		criteria_embs = torch.stack(criteria_embs, dim=0)
		num_padding = padding_size - criteria_embs.size(0)
		padding = torch.zeros(num_padding, criteria_embs.size(1))
		padded_emb= torch.cat([criteria_embs, padding], dim=0)
		# 1 for actual data, 0 for padding
		mask = torch.cat([torch.ones(criteria_embs.size(0)), torch.zeros(num_padding)], dim=0)
 
	return padded_emb, mask


def criteria2embedding(padding_size, target_file="output.csv"): #sentence-level embeddings. Paragraph-level embeddings see generate_criteria_embeddings in util.py
	"""
	Generate criteria embeddings for a list of clinical trial data.
	"""

	#df = pd.read_csv(f"{OUTPUT_FOLDER}/{target_file}", sep="|")
	trial_sentence_ids_dict = torch.load(f"{ENCODE_FOLDER}/{target_file.split('.')[0]}_trial_sentence_ids_dict.pt")
	sentence_emb = torch.load(f"{ENCODE_FOLDER}/{target_file.split('.')[0]}_sentence_emb_dict.pt")

	# trial_sentence_ids_dict = {k: trial_sentence_ids_dict[k] for k in list(trial_sentence_ids_dict.keys())[:50]}  ### !!! for testing, remove this line for full data

	# check num of trials exceed padding size
	num_exceeding_inclusions = sum(
		len(trial_sentence_ids_dict[nctid]['inclusion']) > padding_size
		for nctid in trial_sentence_ids_dict
	)
	num_exceeding_exclusions = sum(
		len(trial_sentence_ids_dict[nctid]['exclusion']) > padding_size
		for nctid in trial_sentence_ids_dict
	)

	# Print warnings if any trial exceeds the padding size
	if num_exceeding_inclusions > 0 or num_exceeding_exclusions > 0:
		
		print(f"Warning: {num_exceeding_inclusions} trials out of {len(trial_sentence_ids_dict)} have inclusion sentences exceeding padding size {padding_size}.")
		print(f"Warning: {num_exceeding_exclusions} trials out of {len(trial_sentence_ids_dict)} have exclusion sentences exceeding padding size {padding_size}.")
		print("You may want to increase the padding size or handle these cases differently.")

	trial_sentence_embs_dict = {}
	#for nctid in trial_sentence_ids_dict:
	for nctid in tqdm(trial_sentence_ids_dict.keys(), total=len(trial_sentence_ids_dict), desc="Processing trial sentences id to embeddings"):
	
		
		
		incl_ids = trial_sentence_ids_dict[nctid]['inclusion']
		excl_ids = trial_sentence_ids_dict[nctid]['exclusion']

		# ID list to emb list
		incl_embs = [sentence_emb[idx] for idx in incl_ids if idx in sentence_emb]
		excl_embs = [sentence_emb[idx] for idx in excl_ids if idx in sentence_emb]

		# Pad the embeddings to a fixed size
		padded_incl_embs, incl_mask = pad_sentences(incl_embs, padding_size)
		padded_excl_embs, excl_mask = pad_sentences(excl_embs, padding_size)

		trial_sentence_embs_dict[nctid] = {
			'inclusion': padded_incl_embs,
			'exclusion': padded_excl_embs,
			'inclusion_mask': incl_mask,
			'exclusion_mask': excl_mask
		}

	torch.save(trial_sentence_embs_dict, f"{OUTPUT_FOLDER}/embs/{target_file.split('.')[0]}_criteria_emb_sentence_level_dict.pt")


    
def get_trial_sentence_ids(target_file="output.csv"):
    """
    Extracts trial sentence IDs(sentence2id.json) from the criteria and saves them in a dictionary.
    """
    
    df = pd.read_csv(f"{OUTPUT_FOLDER}/{target_file}", sep="|")
    sentence2id = load_json(f"{ENCODE_FOLDER}/{target_file.split('.')[0]}_sentence2id.json")
    criteria_dict = pkl.load(open(f"{OUTPUT_FOLDER}/{target_file.split('.')[0]}_criteria.pkl", "rb"))
    
    trial_sentence_ids_dict = {}
   
    print(f"Processing trial_sentence_ids_dict ...")  
    
    for i, row in df.iterrows():
        
        nctid = row['nctid']
        criteria = criteria_dict.get(nctid, "")
        
        incl_id_list = []
        excl_id_list = []
        result = split_protocol(criteria)
        inclusion_criteria_list, exclusion_criteria_list =  result[0], result[-1]
        
        for sentence in inclusion_criteria_list:
            # find in sentence2id
            if sentence in sentence2id:
                incl_id_list.append(sentence2id[sentence])
            else:
                print(f"Sentence {sentence} Not found")
        for sentence in exclusion_criteria_list:
            # find in sentence2id
            if sentence in sentence2id:
                excl_id_list.append(sentence2id[sentence])
            else:
                print(f"Sentence {sentence} Not found")
                
        
        trial_sentence_ids_dict[nctid] = {
			'inclusion': incl_id_list,
			'exclusion': excl_id_list
		}


    torch.save(trial_sentence_ids_dict, f"{ENCODE_FOLDER}/{target_file.split('.')[0]}_trial_sentence_ids_dict.pt")
    
    


if __name__ == "__main__":
	# protocols = get_all_protocols()
	# split_protocols(protocols)
	save_sentence_bert_dict_pkl() 

