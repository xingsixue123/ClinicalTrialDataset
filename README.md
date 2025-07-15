# ClinicalTrialDataset

## Setup

- Run the setup file
  - ```./env_setup.sh```
  - If permission denined, do:
    - ```chmod +x env_setup.sh```
    - ```chmod +x config.sh```

<!-- to be solved: some extra env dependencies -->
- Activate conda

### Download the data

- Run the downlad file
  - ```./download_data.sh```
  - 'y' if message appears.

### Processing the data (example task: failure reason prediction)

- ```python -m process```
  - Creates feature df under /data/csv/full_features.csv.

- ```python -m process -l failure_reason.csv```
  - Creates failure_reason.csv, with Labels assigned

- ```python encode.py --targetfile failure_reason.csv```
  - failure_reason.csv, the Target Dataframe to encode
  - Creates feature embeddings under /output/embs



### Other Instructions

#### Running the full code

- For run all the code below at once:
  - ```python -m process -f <output_name.csv>```

#### Running only the specific case

- ```python -m process -h```
  - It will show what available options are present.

- ```python -m process```
  - It will produce feature extraction file under data/csv/full_features.csv.

- ```python -m process -l <output_name.csv>```
  - It will produce csv file named as defined.
  - Label is saved under label_defualt.txt
    - You can change this directly, or to other file using config.sh
  - If no name is input, then it will create "output.csv" by default.

- ```python -m process -e <output_name.csv>```
  - It will create one-hot encoded files under output/bin folder.
  - Then it creates sentence embedding files from the criteria.
  - Takes time to produce.


```python encode.py --targetfile output.csv --icd10 --icd-emb-size 50```
```python encode.py --targetfile output.csv --icd10 --icd-emb-size 100```
```python encode.py --targetfile output.csv --icd10 --icd-emb-size 1000```

```python encode.py.py --targetfile output.csv --smiles```
```python encode.py.py --targetfile output.csv --smiles --use-pubchem```

```python encode.py.py --targetfile output.csv --criteria```
```python encode.py.py --targetfile output.csv --criteria --criteria-type paragraph```

clinicaldataset defalut df with label
python -m process -l default.csv label_default.txt


if label_default df constructed and emb generated, no need to reconstruct before emb stack
python prepare_train_ready.py --target_file inefficacy.csv --default_file failure_reason.csv
python prepare_train_ready.py --target_file inefficacy.csv 
