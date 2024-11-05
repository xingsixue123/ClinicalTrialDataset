
import sys

from preprocess.execute import execute
from project_specific.failure_reasoning.label_attatch import label_and_drop as fr_label


if __name__ == "__main__":
    if len(sys.argv) > 1:
        if sys.argv[1] in ["-h", "-help"]:
            print("Usage:")
            print("  python -m process               # Run preprocess without encoding")
            print("  python -m process -e            # Run preprocess with automatic encoding")
            print("  python -m process -t [type]     # Create project-specific dataset")
            print("    Types: ")
            print("      1. FR: Failure Reasoning")
            print("  python -m process [-h, -help]   # For help")
            exit()
        if sys.argv[1] in ["-e"]:
            execute(encode= True)
            exit()
        if sys.argv[1] in ["-t"] and len(sys.argv) > 2:
            if sys.argv[2] == "FR":
                execute()
                fr_label()
            else:
                print("Error Occured, type '-h' for help.")
            exit()

    print("Error Occured, type '-h' for help.")
        