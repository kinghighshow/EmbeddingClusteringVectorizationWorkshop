# Word Embeddings, Clustering & Vectorization Workshop

**Word2Vec vs GloVe on a medical knowledge corpus (MedQuAD)**

| | |
|---|---|
| **Student** | Sultan Akinola Atanda |
| **Student ID** | 9114837 |
| **Program** | Graduate Certificate, Applied AI & Machine Learning, Conestoga College |
| **Submission** | Individual |

## Use case

A **health-FAQ knowledge assistant**: a patient types a question in everyday words (*"my blood sugar is always high"*) and the system must find the right NIH answer, which is written in clinical words (*hyperglycemia, glucose, diabetes*). Word embeddings are the tool for bridging that vocabulary gap. This workshop builds them on a real medical corpus and compares a **predictive** model (Word2Vec) with a **count-based** model (GloVe) for that job.

## Dataset

| | |
|---|---|
| **Name** | MedQuAD: Medical Question Answering Dataset |
| **Content** | 16,359 unique question–answer pairs (after de-duplication) from 12 trusted NIH websites (MedlinePlus, GARD, GHR, NIDDK, NCI, NHLBI, NINDS, CDC and others), in 16 question types (information, symptoms, treatment, inheritance, causes, …) |
| **Size** | ~3.4M raw words → ~1.3M tokens after the normalization pipeline |
| **Original source** | https://github.com/abachaa/MedQuAD |
| **Mirror used** | https://huggingface.co/datasets/keivalya/MedQuad-MedicalQnADataset (columns `qtype`, `Question`, `Answer`) |
| **License** | CC BY 4.0 (original MedQuAD). Some answers from MedlinePlus, ADAM and Genetics Home Reference were withheld from the original release for copyright reasons, so the mirror contains the remaining answers |
| **Citation** | Ben Abacha, A., & Demner-Fushman, D. (2019). *A question-entailment approach to question answering.* BMC Bioinformatics, 20(1), 511 |

A cached copy lives in `data/medquad.parquet`. If it is missing, the notebook downloads it automatically.

## What the notebook covers

1. **Document collection** of MedQuAD Q&A pairs
2. **Tokenizer & normalization pipeline**: Unicode folding, noise removal, sentence and word tokenization (NLTK), stop words (negations kept), WordNet lemmatization, **boilerplate removal** (33k repeated template sentences), and **phrase detection** (`blood_pressure`, `radiation_therapy`, …)
3. **Word2Vec** (predictive): CBOW vs Skip-gram, nearest neighbours, odd-one-out
4. **GloVe** (count-based): **implemented from scratch** in NumPy (sparse co-occurrence matrix + weighted least squares + AdaGrad), plus pretrained Wikipedia GloVe as a general-domain reference
5. **Clustering** of the embedding spaces: t-SNE maps, K-Means and Ward ARI, and a dendrogram linking back to the Brown-corpus example in Part 1
6. **Vectorization for semantic search**: IDF-weighted document vectors, a 1,000-question retrieval benchmark against TF-IDF, a hybrid-weight sweep and a lay-language demo
7. **Word2Vec vs GloVe comparison table** in the context of the use case
8. **Talking points**: coding issues found and how they were fixed

## Key findings

| | Word2Vec CBOW | Word2Vec Skip-gram | GloVe (MedQuAD, from scratch) | GloVe (pretrained Wiki) |
|---|---|---|---|---|
| Related vs unrelated pairs (ROC-AUC) | 1.00 | 1.00 | 1.00 | 0.96 |
| K-Means agreement with 5 medical categories (ARI) | 0.81 | **0.90** | 0.70 | 0.80 |
| Dense semantic-search MRR | 0.08 | **0.16** | 0.04 | 0.12 |
| Understands medical word senses (*seizure, culture, discharge*) | ✅ | ✅ | ✅ | ❌ (raid, traditions, dishonorable) |

*Word2Vec training uses 4 worker threads, so the third decimal can vary slightly between runs.*

* **Skip-gram** is the recommended model for the assistant (query expansion and re-ranking on top of keyword search), and **CBOW** for concept organisation.
* **GloVe** needs a much larger corpus than 1.3M tokens to match Word2Vec on rare clinical terms.
* On questions phrased in the corpus's own words, **TF-IDF is hard to beat**. Embeddings add value on lay-language questions.

## Repository structure

```
├── EmbeddingClusteringVectorizationWorkshop.ipynb        # Part 2: my workshop notebook
├── EmbeddingClusteringVectorizationWorkshop_Fall2025.ipynb  # Part 1: instructor tutorial (unchanged)
├── src/
│   ├── corpus_pipeline.py      # MedicalCorpusPipeline
│   ├── embedding_models.py     # Word2VecTrainer, GloVeModel, PretrainedGloVe
│   ├── embedding_evaluator.py  # EmbeddingEvaluator, SemanticSearchBenchmark
│   └── embedding_visualizer.py # EmbeddingVisualizer (Plotly)
├── data/medquad.parquet
├── requirements.txt
└── README.md
```

## How to run

```bash
git clone https://github.com/kinghighshow/Embeddings-Clustering-Vectorization-Workshop.git
cd Embeddings-Clustering-Vectorization-Workshop
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
jupyter notebook EmbeddingClusteringVectorizationWorkshop.ipynb
```

* NLTK resources (`punkt`, `punkt_tab`, `stopwords`, `wordnet`, `omw-1.4`) download automatically into `./nltk_data` on the first run.
* The pretrained GloVe vectors (`glove-wiki-gigaword-100`, ~128 MB) download once through `gensim.downloader` and are cached in `~/gensim-data`.
* A full run takes about 5 minutes on a laptop CPU, and most of that is the from-scratch GloVe training.
* Charts are interactive Plotly figures in Jupyter or VS Code, with static PNG fallbacks so they also render on GitHub.
