from tqdm import tqdm

from config import PKL_FOLDER, JSON_FOLDER
from preprocess.file_manage import save_dict, load_dict, load_json, reset_files, printPkl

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


def gen2vec(gender):
    ls = load_json(f"{JSON_FOLDER}/gender.json")
    ls = [g for g in ls if g != "N/A"]
    
    return [1 if gender == g else 0 for g in ls]

def pha2vec(phase):
    ls = load_json(f"{JSON_FOLDER}/phase.json")
    ls = [p for p in ls if p != "N/A"]
    
    return [1 if phase == p else 0 for p in ls]
    

def encode_features(batch_size=2**13):
    full_dict = load_dict(f"{PKL_FOLDER}/full_features.pkl")

    file_names = ["gender.pkl", "duration.pkl", "min_age.pkl", "max_age.pkl", "age_span.pkl", "phase.pkl"]
    file_paths = [f"{PKL_FOLDER}/bin/{name}" for name in file_names]

    reset_files(file_paths)

    min_age_vecs = {}
    max_age_vecs = {}
    age_span_vecs = {}
    duration_vecs = {}
    gender_vecs = {}
    phase_vecs = {}

    for i, (nctid, data) in tqdm(enumerate(full_dict.items()), total=len(full_dict)):

        duration_vecs[nctid] = dur2vec(data[0][2])
        min_age_vecs[nctid], max_age_vecs[nctid], age_span_vecs[nctid] = age2vec(
            data[1])
        gender_vecs[nctid] = gen2vec(data[3])
        phase_vecs[nctid] = pha2vec(data[4])

        if (i + 1) % batch_size == 0 or (i + 1) == len(full_dict):
            save_dict(duration_vecs, f"{PKL_FOLDER}/bin/duration.pkl", True)
            save_dict(min_age_vecs, f"{PKL_FOLDER}/bin/min_age.pkl", True)
            save_dict(max_age_vecs, f"{PKL_FOLDER}/bin/max_age.pkl", True)
            save_dict(age_span_vecs, f"{PKL_FOLDER}/bin/age_span.pkl", True)
            save_dict(gender_vecs, f"{PKL_FOLDER}/bin/gender.pkl", True)
            save_dict(phase_vecs, f"{PKL_FOLDER}/bin/phase.pkl", True)

            duration_vecs.clear()
            min_age_vecs.clear()
            max_age_vecs.clear()
            age_span_vecs.clear()
            gender_vecs.clear()
            phase_vecs.clear()

if __name__ == "__main__":

    encode_features()
    
    printPkl(f"{PKL_FOLDER}/bin/phase.pkl")
    print(f"{JSON_FOLDER}/phase.json")
