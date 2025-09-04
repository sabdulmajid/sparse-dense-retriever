import json
import os
import numpy as np
import faiss
import torch
torch.set_num_threads(1)
from sentence_transformers import SentenceTransformer
from beir.datasets.data_loader import GenericDataLoader
from tqdm import tqdm

def main():
    corpus, queries, _ = GenericDataLoader(data_folder="datasets/scifact/scifact").load(split="test")
    
    doc_ids = list(corpus.keys())
    documents = [corpus[doc_id]["title"] + " " + corpus[doc_id]["text"] for doc_id in doc_ids]
    
    model = SentenceTransformer('all-MiniLM-L6-v2')
    
    print("Encoding corpus...")
    corpus_embeddings = model.encode(documents, show_progress_bar=True, convert_to_numpy=True)
    
    print("Building FAISS index...")
    dimension = corpus_embeddings.shape[1]
    index = faiss.IndexFlatIP(dimension)
    
    faiss.normalize_L2(corpus_embeddings)
    index.add(corpus_embeddings.astype('float32'))
    
    results = {}
    print("Retrieving documents for queries...")
    
    for query_id, query_text in tqdm(queries.items()):
        query_embedding = model.encode([query_text], convert_to_numpy=True)
        faiss.normalize_L2(query_embedding)
        
        scores, indices = index.search(query_embedding.astype('float32'), 100)
        
        results[query_id] = {}
        for i, (score, idx) in enumerate(zip(scores[0], indices[0])):
            results[query_id][doc_ids[idx]] = float(score)
    
    os.makedirs("results", exist_ok=True)
    with open("results/dense_results.json", "w") as f:
        json.dump(results, f, indent=2)
    
    print("Dense retrieval results saved to results/dense_results.json")

if __name__ == "__main__":
    main()