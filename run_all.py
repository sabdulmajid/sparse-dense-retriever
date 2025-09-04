import subprocess
import os

def run_script(script_name, description):
    print(f"\n{'='*50}")
    print(f"Running {description}")
    print('='*50)
    result = subprocess.run(["python", script_name], capture_output=False)
    if result.returncode != 0:
        print(f"Error running {script_name}")
        return False
    return True

def main():
    if not os.path.exists("datasets/scifact"):
        if not run_script("download_data.py", "Data Download"):
            return
    else:
        print("Dataset already exists, skipping download")
    
    if not run_script("sparse_retrieval.py", "Sparse Retrieval (BM25)"):
        return
    
    if not run_script("dense_retrieval.py", "Dense Retrieval"):
        return
    
    print(f"\n{'='*50}")
    print("Evaluating Sparse Retrieval")
    print('='*50)
    subprocess.run(["python", "evaluations.py", "datasets/scifact/scifact", "results/sparse_results.json"])
    
    print(f"\n{'='*50}")
    print("Evaluating Dense Retrieval")
    print('='*50)
    subprocess.run(["python", "evaluations.py", "datasets/scifact/scifact", "results/dense_results.json"])

if __name__ == "__main__":
    main()