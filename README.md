# ClinicalTrialDataset

## Setup

- Run the setup file
  - ```./env_setup.sh```
  - If permission denined, do:
    - ```chmod +x env_setup.sh```
    - ```chmod +x config.sh```

## Data management

### Download the data

- Run the downlad file
  - ```./download_data.sh```
  - 'y' if message appears.

### Processing the data

- Activate conda

- ```python -m process -h```
  - It will show what available options are present.

- ```python -m process```
  - It will produce feature extraction file under data/csv/full_features.csv.

- ```python -m process -e```
  - It will create one-hot encoded files under pkl/bin folder.
  - Takes time to produce.

- ```python -m process -t [FR] --pass```
  - It will produce csv file, but for the specific ('FR') use.
  - ```--pass``` indicate that we already created full_features.csv.
    - Without ```--pass```, it will run preprocess before creating specific csv.

### Progress

#### Oct. 8th

- Automate processing
  - Environment setup (installing dependancies) done by "./env_setup.sh".
  - External config variables saved under "config.sh"
  - Downloading data & setting directory done by "./download_data.sh".

- Manage-focus files

  - Function for file management all saved under "preprocess/file_manage.py" and easily accesable with "from preprocess.file_manage import ..."
  - Common variables saved under "config.py", accesable with "from config import ..."
  - "config.py" gets common variable from "config.sh".

- Collecting Features

  - Data of 511501 xml succesfully downloaded, unzipped.
  - Feature collection of each data (age, date, location(city, state, country), stop reason, str(gender, phase, location(hospital), condition, intervension)) succesfully parsed, saved under 'data/pkl'.
  - Unique appearence of reason/city/state/country/gender/phase saved under 'data/json'.

- Feature stacking
  - Total of 11 features, 12 including 12 was stacked and saved under 'data/pkl/full_features.pkl':
    - nctid(id): Id
    - date: [start, end, duration]
    - age: [min, max, span]
    - reason: reason
    - gender: gender
    - phase: phase
    - locations: hospital name
    - condition: condition
    - intervention: intervention
    - countries: [country1, country2, ...]
    - states: [state1, state2, ...]
    - cities: [city1, city2, ...]

- One-hot encoding
  - Currently in progress

#### Oct. 10th

- One-hot encoding
  - age & duration was manually seperated, saved to data/pkl/bin
  - gender & phase saved accordingly
  - cities have 66,153 length bin vector.
  - states have 16,863 length.
  - countries have 223 length.
  - For contry/state/city, data was seperated as a chunck size of 2*14, parsed each, saved to the same sized chunk.
