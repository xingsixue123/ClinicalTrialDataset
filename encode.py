import os
import argparse
from config import CSV_FOLDER, OUTPUT_FOLDER, CRITERIA_EMB_PADDING_SIZE
from encode.protocol_encode import (
    save_sentence_bert_dict_pkl as criteria_emb,
    get_criteria,
    split_protocol,
    criteria2embedding,
    get_trial_sentence_ids,
)
from encode.util import (
    generate_icd10_embeddings,
    generate_smiles_embeddings,
    generate_drug_embeddings,
    generate_disease_embeddings,
    generate_location_embeddings,
    generate_misc_feature_embeddings,
    generate_criteria_embeddings,
)


def main():
    parser = argparse.ArgumentParser(description="Generate various embeddings for clinical trial data.")
    parser.add_argument("--targetfile", type=str, required=True, help="Name of the target CSV file.")
    parser.add_argument("--criteria", action="store_true", help="Generate criteria sentence embeddings.")
    parser.add_argument("--icd10", action="store_true", help="Generate ICD-10 code embeddings.")
    parser.add_argument("--smiles", action="store_true", help="Generate SMILES embeddings.")
    parser.add_argument("--drug", action="store_true", help="Generate drug name embeddings.")
    parser.add_argument("--disease", action="store_true", help="Generate disease name embeddings.")
    parser.add_argument("--location", action="store_true", help="Generate location embeddings.")
    parser.add_argument("--misc", action="store_true", help="Generate miscellaneous feature embeddings.")
    parser.add_argument("--icd-emb-size", type=int, default=50, help="Embedding size for ICD-10 codes. Default is 50.")
    parser.add_argument("--use-pubchem", action="store_true", help="Use online PubChem search for SMILES embeddings.")
    parser.add_argument(
        "--criteria-type",
        choices=["sentence", "paragraph", "both"],
        default="both",
        help="Type of criteria embeddings: 'sentence', 'paragraph', or 'both' (default)."
    )

    args = parser.parse_args()

    # If only targetfile is passed, enable all feature flags by default
    if not any([args.criteria, args.icd10, args.smiles, args.drug, args.disease, args.location, args.misc]):
        args.criteria = args.icd10 = args.smiles = args.drug = args.disease = args.location = args.misc = True

    # Ensure output directory exists
    emb_dir = os.path.join(OUTPUT_FOLDER, "embs")
    os.makedirs(emb_dir, exist_ok=True)

    if args.criteria:
        print(f"[INFO] Generating criteria embeddings (type: {args.criteria_type})...")
        if args.criteria_type in ["sentence", "both"]:
            print("[INFO] -> Generating sentence-level embeddings...")
            get_criteria(target_file=args.targetfile)
            criteria_emb(target_file=args.targetfile)
            get_trial_sentence_ids(target_file=args.targetfile)
            criteria2embedding(padding_size=CRITERIA_EMB_PADDING_SIZE, target_file=args.targetfile)
        if args.criteria_type in ["paragraph", "both"]:
            print("[INFO] -> Generating paragraph-level embeddings...")
            generate_criteria_embeddings(target_file=args.targetfile)


    if args.icd10:
        print(f"[INFO] Generating ICD-10 embeddings with size {args.icd_emb_size}...")
        generate_icd10_embeddings(target_file=args.targetfile, emb_size=args.icd_emb_size)

    if args.smiles:
        print(f"[INFO] Generating SMILES embeddings (use_pubchem={args.use_pubchem})...")
        generate_smiles_embeddings(target_file=args.targetfile, use_pubchem=args.use_pubchem)

    if args.drug:
        print("[INFO] Generating drug embeddings...")
        generate_drug_embeddings(target_file=args.targetfile)

    if args.disease:
        print("[INFO] Generating disease embeddings...")
        generate_disease_embeddings(target_file=args.targetfile)

    if args.location:
        print("[INFO] Generating location embeddings...")
        generate_location_embeddings(target_file=args.targetfile)

    if args.misc:
        print("[INFO] Generating miscellaneous feature embeddings...")
        generate_misc_feature_embeddings(target_file=args.targetfile)

    print("[INFO] Embedding generation complete.")


if __name__ == "__main__":
    main()
