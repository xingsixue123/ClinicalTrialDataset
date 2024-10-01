# ClinicalTrialDataset

## Setup

- Run "./env_setup.sh"
    - If permission denined, do "chmod +x env_setup.sh" & "chmod +x config.sh"

## Data management
### Download the data

- Run "./download_data.sh"

### Preprocessing

- Run "python -m preprocess.collect_features"
- Run "python -m preprocess.stack_features"

