import os
import subprocess
import time

def run_script(script_name):
    print(f"Running {script_name}...")
    result = subprocess.run(["python", script_name], capture_output=True, text=True)
    if result.returncode != 0:
        print(f"Error running {script_name}:")
        print(result.stderr)
        return False
    print(result.stdout)
    return True

def main():
    # 1. Data Preprocessing
    if not run_script("src/data_preprocessing.py"):
        print("Data preprocessing failed.")
        return

    # 2. Model Training & Recommending
    if not run_script("src/models.py"):
        print("Model training failed.")
        return

    # 3. Model Evaluation
    if not run_script("src/evaluate.py"):
        print("Model evaluation failed.")
        return

    print("All tasks completed successfully.")

if __name__ == "__main__":
    main()
