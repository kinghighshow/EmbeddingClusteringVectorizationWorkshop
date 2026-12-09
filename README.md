# Embedding, Clustering and Vectorization Workshop

Sultan Akinola Atanda (9114837), individual submission

Applied AI and Machine Learning, Conestoga College

## About

I compare Word2Vec (CBOW and Skip-gram) and GloVe on a medical Q&A corpus. The idea is a health FAQ search where patients ask questions in everyday words and the system has to match them to answers written in clinical language. I trained Word2Vec with gensim, wrote GloVe myself in NumPy, and also used the pretrained Stanford GloVe as a general-English comparison. The notebook covers preprocessing, both models, clustering the embeddings, a small semantic search test, a comparison table and talking points.

## Dataset

- **MedQuAD** (Medical Question Answering Dataset): about 16k question-answer pairs from NIH websites (MedlinePlus, GARD, Genetics Home Reference, NIDDK, NCI and others), grouped into 16 question types
- Original: https://github.com/abachaa/MedQuAD
- Copy used here: https://huggingface.co/datasets/keivalya/MedQuad-MedicalQnADataset (columns `qtype`, `Question`, `Answer`), saved in `data/medquad.parquet`
- License: CC BY 4.0
- Ben Abacha, A. & Demner-Fushman, D. (2019). A question-entailment approach to question answering. BMC Bioinformatics 20, 511.

## Files

- `EmbeddingClusteringVectorizationWorkshop.ipynb`: my workshop notebook (Part 2)
- `EmbeddingClusteringVectorizationWorkshop_Fall2025.ipynb`: the original tutorial (Part 1)
- `src/`: helper classes (preprocessing, models, evaluation, charts)
- `data/medquad.parquet`: the dataset

## Running it

```
pip install -r requirements.txt
jupyter notebook EmbeddingClusteringVectorizationWorkshop.ipynb
```

The NLTK data and the pretrained GloVe vectors (~128 MB) download automatically the first time. A full run takes about 5 minutes, and most of that is GloVe training.

## Main results

- Skip-gram gave the best results for search and clustering. CBOW was best at separating related from unrelated word pairs.
- My GloVe was the weakest. I think 1.3M tokens isn't enough data for it.
- Pretrained GloVe gets medical meanings wrong (seizure → raid, culture → traditions).
- TF-IDF was hard to beat when the question uses the same words as the answer. Embeddings helped more with plain-language questions.
