# Sparse vs Dense Retrieval Comparison

This project implements and evaluates two fundamental information retrieval methods: sparse retrieval using BM25 and dense retrieval using sentence transformers. Both systems are evaluated on the SciFact dataset from the BEIR benchmark.


## Setup Instructions

1. Create and activate a virtual environment:
   ```bash
   python -m venv .venv
   source .venv/bin/activate  # On macOS/Linux
   ```

2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

3. Run the complete pipeline:
   ```bash
   python run_all.py
   ```

## Individual Components

### Download Dataset
```bash
python download_data.py
```

### Run Sparse Retrieval (BM25)
```bash
python sparse_retrieval.py
```

### Run Dense Retrieval
```bash
python dense_retrieval.py
```

### Evaluate Results
```bash
python evaluations.py datasets/scifact/scifact results/sparse_results.json
python evaluations.py datasets/scifact/scifact results/dense_results.json
```

## Implementation Details

### Sparse Retrieval (BM25)
- Uses the `rank-bm25` library for BM25 scoring
- Tokenizes documents and queries by lowercasing and splitting on whitespace
- Retrieves top 100 documents per query based on BM25 scores

### Dense Retrieval
- Uses `all-MiniLM-L6-v2` sentence transformer model
- Creates dense vector embeddings for corpus and queries
- Uses FAISS for efficient similarity search with cosine similarity
- Retrieves top 100 documents per query based on embedding similarity

## Results

### Performance Comparison

| Metric | Sparse (BM25) | Dense (SentenceTransformer) | Improvement |
|--------|---------------|----------------------------|-------------|
| **NDCG@10** | 0.5597 | **0.6451** | +15.3% |
| **NDCG@100** | 0.5839 | **0.6767** | +15.9% |
| **MAP@10** | 0.5147 | **0.5959** | +15.8% |
| **MAP@100** | 0.5202 | **0.6031** | +15.9% |
| **Recall@10** | 0.6862 | **0.7833** | +14.2% |
| **Recall@100** | 0.7929 | **0.9250** | +16.7% |
| **P@10** | 0.0763 | **0.0883** | +15.7% |
| **P@100** | 0.0089 | **0.0105** | +18.0% |

### Key Findings

**Dense retrieval significantly outperformed sparse retrieval across all metrics:**

1. **Superior Semantic Understanding**: Dense retrieval achieved 15-18% improvements across all metrics, demonstrating its ability to capture semantic relationships beyond exact keyword matching.

2. **Better Recall**: Dense retrieval found 92.5% of relevant documents in the top 100 compared to 79.3% for BM25, showing its effectiveness at not missing relevant documents.

3. **Higher Precision**: Dense retrieval maintained higher precision at both P@10 and P@100, indicating better ranking quality.

### Trade-offs Observed

**Dense Retrieval Advantages:**
- Better semantic matching and paraphrasing handling
- Higher overall retrieval effectiveness
- More robust to vocabulary mismatches

**Dense Retrieval Costs:**
- Higher computational requirements for embedding generation
- Larger memory footprint for storing embeddings
- Longer initial setup time for corpus encoding

**Sparse Retrieval Advantages:**
- Faster query processing after index construction
- Lower memory requirements
- Better interpretability of ranking decisions
