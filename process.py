
import sys

from preprocess.execute import execute

if __name__ == "__main__":
    if len(sys.argv) > 1:
        if sys.argv[1] in ["-h", "-help"]:
            print("Usage:")
            print("  python -m process               # Run preprocess without encoding")
            print("  python -m process -e            # Run preprocess with automatic encoding")
            print("  python -m process -t [type]     # Create project-specific dataset")
            print("  python -m process [-h, -help]   # For help")
            exit()
        if sys.argv[1] in ["-e"]:
            execute(encode= True)
            exit()
        if sys.argv[1] in ["-t"]:
            execute()
            
            exit()