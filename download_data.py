from beir import util

def main():
    dataset = "scifact"
    url = f"https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/{dataset}.zip"
    
    data_path = util.download_and_unzip(url, "datasets")
    print(f"Dataset downloaded and extracted to: {data_path}")

if __name__ == "__main__":
    main()