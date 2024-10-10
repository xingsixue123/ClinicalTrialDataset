from tqdm import tqdm
import time

import os
import torch
os.environ["OMP_NUM_THREADS"] = "16"
os.environ["MKL_NUM_THREADS"] = "16"
torch.set_num_threads(16)

from config import PKL_FOLDER, JSON_FOLDER
from preprocess.file_manage import save_dict, load_dict, load_json, reset_files, printPkl, splitPkl, clearPklTemp, load_pkls


def dur2vec(duration):
    return (
        [1, 0, 0, 0, 0, 0] if duration == -1 else
        [0, 1, 0, 0, 0, 0] if 0 <= duration <= 500 else
        [0, 0, 1, 0, 0, 0] if duration <= 1000 else
        [0, 0, 0, 1, 0, 0] if duration <= 2000 else
        [0, 0, 0, 0, 1, 0] if duration <= 5000 else
        [0, 0, 0, 0, 0, 1] if duration >= 5001 else
        [0, 0, 0, 0, 0, 0]
    )


def age2vec(ages):
    def min_age_bucket(min_age):
        return (
            [1, 0, 0, 0, 0, 0] if min_age == -1 else
            [0, 1, 0, 0, 0, 0] if 0 <= min_age <= 17 else
            [0, 0, 1, 0, 0, 0] if min_age == 18 else
            [0, 0, 0, 1, 0, 0] if 19 <= min_age <= 39 else
            [0, 0, 0, 0, 1, 0] if 40 <= min_age <= 59 else
            [0, 0, 0, 0, 0, 1] if min_age >= 60 else
            [0, 0, 0, 0, 0, 0]
        )

    def max_age_bucket(max_age):
        return (
            [1, 0, 0, 0, 0, 0] if max_age == -1 else
            [0, 1, 0, 0, 0, 0] if 0 <= max_age <= 18 else
            [0, 0, 1, 0, 0, 0] if 19 <= max_age <= 39 else
            [0, 0, 0, 1, 0, 0] if 40 <= max_age <= 59 else
            [0, 0, 0, 0, 1, 0] if 60 <= max_age <= 79 else
            [0, 0, 0, 0, 0, 1] if max_age >= 80 else
            [0, 0, 0, 0, 0, 0]
        )

    def age_span_bucket(age_span):
        return (
            [1, 0, 0, 0, 0, 0] if age_span == -1 else
            [0, 1, 0, 0, 0, 0] if 0 <= age_span <= 19 else
            [0, 0, 1, 0, 0, 0] if 20 <= age_span <= 39 else
            [0, 0, 0, 1, 0, 0] if 40 <= age_span <= 59 else
            [0, 0, 0, 0, 1, 0] if 60 <= age_span <= 79 else
            [0, 0, 0, 0, 0, 1] if age_span >= 80 else
            [0, 0, 0, 0, 0, 0]
        )

    return min_age_bucket(ages[0]), max_age_bucket(ages[1]), age_span_bucket(ages[2])


def match2vec(element, source_file):
    ls = load_json(source_file)
    ls = [s for s in ls if s not in ["N/A"]]

    return [1 if s in element else 0 for s in ls]


def encode_features(batch_size=2**13):

    splitPkl(f"{PKL_FOLDER}/full_features.pkl", split_size = 2**14)

    splited_file_names = load_pkls(f"{PKL_FOLDER}/temp")
    splited_paths = [
        f"{PKL_FOLDER}/temp/{name}" for name in splited_file_names]

    file_names = ["gender.pkl", "duration.pkl", "min_age.pkl",
                  "max_age.pkl", "age_span.pkl", "phase.pkl", "reason.pkl"]
    # "city.pkl", "state.pkl", "country.pkl"
    file_paths = [f"{PKL_FOLDER}/bin/{name}" for name in file_names]

    reset_files(file_paths)

    min_age_vecs = {}
    max_age_vecs = {}
    age_span_vecs = {}
    duration_vecs = {}
    gender_vecs = {}
    phase_vecs = {}
    reason_vecs = {}
    city_vecs = {}
    state_vecs = {}
    country_vecs = {}

    for i, split_file in enumerate(splited_paths):

        split_dict = load_dict(split_file)

        print(f"Running splited file {i}...")

        file_names = [
            f"cities/city_{i}.pkl", f"states/state_{i}.pkl", f"countries/country_{i}.pkl"]
        file_paths = [f"{PKL_FOLDER}/bin/{name}" for name in file_names]

        reset_files(file_paths)

        for j, (nctid, data) in tqdm(enumerate(split_dict.items()), total=len(split_dict)):

            # columns = ['nctid', 'date', 'age', 'reason', 'gender', 'phase',
            # 'locations', 'condition', 'intervention', 'countries', 'states', 'cities']

            duration_vecs[nctid] = dur2vec(data[0][2])
            min_age_vecs[nctid], max_age_vecs[nctid], age_span_vecs[nctid] = age2vec(
                data[1])
            gender_vecs[nctid] = match2vec(
                data[3], f"{JSON_FOLDER}/gender.json")
            phase_vecs[nctid] = match2vec(data[4], f"{JSON_FOLDER}/phase.json")
            reason_vecs[nctid] = match2vec(
                data[2], f"{JSON_FOLDER}/reason.json")
            
            city_vecs[nctid] = match2vec(
                data[10], f"{JSON_FOLDER}/cities.json")
            state_vecs[nctid] = match2vec(
                data[9], f"{JSON_FOLDER}/states.json")
            country_vecs[nctid] = match2vec(
                data[8], f"{JSON_FOLDER}/countries.json")

            if (j + 1) % batch_size == 0 or (j + 1) == len(split_dict):
                save_dict(duration_vecs,
                          f"{PKL_FOLDER}/bin/duration.pkl", True)
                save_dict(min_age_vecs, f"{PKL_FOLDER}/bin/min_age.pkl", True)
                save_dict(max_age_vecs, f"{PKL_FOLDER}/bin/max_age.pkl", True)
                save_dict(age_span_vecs,
                          f"{PKL_FOLDER}/bin/age_span.pkl", True)
                save_dict(gender_vecs, f"{PKL_FOLDER}/bin/gender.pkl", True)
                save_dict(phase_vecs, f"{PKL_FOLDER}/bin/phase.pkl", True)
                save_dict(reason_vecs, f"{PKL_FOLDER}/bin/reason.pkl", True)

                # Too big for merge-saving, must split
                save_dict(
                    city_vecs, f"{PKL_FOLDER}/bin/cities/city_{i}.pkl", True)
                save_dict(
                    state_vecs, f"{PKL_FOLDER}/bin/states/state_{i}.pkl", True)
                save_dict(country_vecs,
                          f"{PKL_FOLDER}/bin/countries/country_{i}.pkl", True)

                duration_vecs.clear()
                min_age_vecs.clear()
                max_age_vecs.clear()
                age_span_vecs.clear()
                gender_vecs.clear()
                phase_vecs.clear()
                reason_vecs.clear()
                city_vecs.clear()
                state_vecs.clear()
                country_vecs.clear()

    clearPklTemp()


if __name__ == "__main__":

    st = time.time()
    encode_features()
    ed = time.time()

    print("Total time:", ed-st)

    # printPkl(f"{PKL_FOLDER}/bin/city.pkl")
    # printPkl(f"{PKL_FOLDER}/bin/state.pkl")
    # printPkl(f"{PKL_FOLDER}/bin/country.pkl")
