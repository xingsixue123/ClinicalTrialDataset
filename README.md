# ClinicalTrialDataset

## Setup

1. **Run the setup file:**
   ```bash
   ./env_setup.sh
   ```
   - If permission denied, run:
     ```bash
     chmod +x env_setup.sh
     chmod +x config.sh
     ```

2. **Activate conda.**

## Download the Data

- Run the download file:
  ```bash
  ./download_data.sh
  ```
  - Press 'y' if a confirmation message appears.

## Processing the Data (Example Task: Default Multilabel Classification)

1. To create a feature DataFrame:
   ```bash
   python -m process
   ```
   - This creates a feature DataFrame under `/data/csv/default.csv`.

2. To create `failure_reason.csv` with labels assigned:
   ```bash
   python -m process -l default.csv
   ```

3. To encode the target DataFrame:
   ```bash
   python encode.py --targetfile default.csv
   ```
   - This generates feature embeddings under `/output/embs`.

4. To prepare train-ready tensors:
   ```bash
   python prepare_train_ready.py --target_file default.csv --default_file default.csv
   ```

## Other Instructions

- To view available options:
  ```bash
  python -m process -h
  ```

- To produce a feature extraction file:
  ```bash
  python -m process
  ```
  - This will create the file under `data/csv/full_features.csv`.

- To produce a CSV file with a defined name:
  ```bash
  python -m process -l <output_name.csv>
  ```
  - The label is saved under `label_default.txt`.
    - You can change this directly or use another file by modifying `config.sh`.
  - If no name is provided, it will create "output.csv" by default.

- To create one-hot encoded files:
  ```bash
  python -m process -e <output_name.csv>
  ```
  - This generates one-hot encoded files under the `output/bin` folder.
  - It will also create sentence embedding files based on the criteria.
  - Note: This process may take some time.

## Ways to Encode ICD Embeddings

```bash
python encode.py --targetfile output.csv --icd10 --icd-emb-size 50
python encode.py --targetfile output.csv --icd10 --icd-emb-size 100
python encode.py --targetfile output.csv --icd10 --icd-emb-size 1000
```

## SMILES Embeddings

Get SMILES embeddings from local or enable online search:
```bash
python encode.py --targetfile output.csv --smiles
python encode.py --targetfile output.csv --smiles --use-pubchem
```

## Criteria Embedding

For embedding criteria (sentence-wise, paragraph-wise, or both by default):
```bash
python encode.py --targetfile output.csv --criteria
python encode.py --targetfile output.csv --criteria --criteria-type paragraph
```

## Clinical Dataset Default DataFrame with Label

To generate a DataFrame with labels:
```bash
python -m process -l default.csv label_default.txt
```

If the `label_default` DataFrame is constructed and embeddings are generated, there is no need to reconstruct before stacking the embeddings:
```bash
python prepare_train_ready.py --target_file inefficacy.csv --default_file failure_reason.csv
python prepare_train_ready.py --target_file inefficacy.csv
```

