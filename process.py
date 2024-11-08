
import sys

from preprocess.execute import execute
from project_specific.failure_reasoning.label_attatch import label_and_drop as fr_label

def show_help():
    print("Usage:")
    print("  python -m process               # Run preprocess without encoding")
    print("  python -m process -e            # Produce one-hot encoding")
    print("  python -m process -t [type]     # Create project-specific dataset")
    print("    Available Types: ")
    print("      1. FR: Failure Reasoning")
    print("      2. CT: Clinical Trial (Not Yet Implemented)")
    print("      3. CD: Clinical Duration (Not Yet Implemented)")
    print("  python -m process [-h, -help]   # For help")


if __name__ == "__main__":
    if len(sys.argv) > 1:
        if sys.argv[1] in ["-h", "-help"]:
            show_help()
            exit()
        elif sys.argv[1] in ["-e"]:
            execute(features= False, encode= True)
            exit()
        elif sys.argv[1] in ["-t"]:
            if len(sys.argv) < 3:
                print("Error: Missing type for '-t' argument. Use '-h' for help.")
            elif sys.argv[2] == "FR":
                if "--pass" not in sys.argv:
                    execute()
                fr_label()
            else:
                print(f"Error: Invalid type '{sys.argv[2]}' for '-t'. Use '-h' for help.")
            exit()
        else:
            print(f"Error: Unknown argument '{sys.argv[1]}'. Use '-h' for help.")
            exit()
    else:
        execute(features=True, encode=False)
        exit()

    print("Error Occured, type '-h' for help.")
        