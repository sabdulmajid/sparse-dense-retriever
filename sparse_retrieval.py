import json
import os
from rank_bm25 import BM25Okapi
from beir.datasets.data_loader import GenericDataLoader
from tqdm import tqdm

def main():
    corpus, queries, _ = GenericDataLoader(data_folder="datasets/scifact/scifact").load(split="test")
    
    doc_ids = list(corpus.keys())
    documents = [corpus[doc_id]["title"] + " " + corpus[doc_id]["text"] for doc_id in doc_ids]
    
    tokenized_docs = [doc.lower().split() for doc in documents]
    
    print("Building BM25 index...")
    bm25 = BM25Okapi(tokenized_docs)
    
    results = {}
    print("Retrieving documents for queries...")
    
    for query_id, query_text in tqdm(queries.items()):
        tokenized_query = query_text.lower().split()
        scores = bm25.get_scores(tokenized_query)
        
        top_indices = scores.argsort()[-100:][::-1]
        
        results[query_id] = {}
        for idx in top_indices:
            results[query_id][doc_ids[idx]] = float(scores[idx])
    
    os.makedirs("results", exist_ok=True)
    with open("results/sparse_results.json", "w") as f:
        json.dump(results, f, indent=2)
    
    print("Sparse retrieval results saved to results/sparse_results.json")

if __name__ == "__main__":
    main()