import numpy as np
import pandas as pd
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import adjusted_rand_score, roc_auc_score, silhouette_score
from sklearn.preprocessing import normalize


class EmbeddingEvaluator:
    RELATED_PAIRS = [
        ("insulin", "glucose"), ("seizure", "epilepsy"), ("fever", "chill"),
        ("kidney", "renal"), ("chemotherapy", "radiation_therapy"), ("asthma", "wheezing"),
        ("heart", "cardiac"), ("depression", "anxiety"), ("antibiotic", "penicillin"),
        ("tumor", "cancer"), ("liver", "hepatitis"), ("lung", "pneumonia"),
        ("skin", "rash"), ("eye", "vision"), ("bone", "fracture"),
        ("diabetes", "hyperglycemia"), ("stroke", "brain"), ("infection", "bacteria"),
        ("pain", "ache"), ("nausea", "vomiting"), ("anemia", "hemoglobin"),
        ("arthritis", "joint"), ("dementia", "memory"), ("allergy", "allergic"),
        ("surgery", "surgeon"), ("vaccine", "immunization"), ("cough", "sputum"),
        ("hearing", "ear"), ("pregnancy", "fetus"), ("obesity", "weight"),
    ]
    UNRELATED_PAIRS = [
        ("insulin", "fracture"), ("seizure", "rash"), ("fever", "fetus"),
        ("kidney", "vision"), ("chemotherapy", "ear"), ("asthma", "hemoglobin"),
        ("heart", "sputum"), ("depression", "penicillin"), ("antibiotic", "memory"),
        ("tumor", "wheezing"), ("liver", "immunization"), ("lung", "joint"),
        ("skin", "epilepsy"), ("eye", "glucose"), ("bone", "anxiety"),
        ("diabetes", "ear"), ("stroke", "rash"), ("infection", "vision"),
        ("pain", "hemoglobin"), ("nausea", "fracture"), ("anemia", "wheezing"),
        ("arthritis", "fetus"), ("dementia", "sputum"), ("allergy", "fracture"),
        ("surgery", "memory"), ("vaccine", "joint"), ("cough", "glucose"),
        ("hearing", "insulin"), ("pregnancy", "epilepsy"), ("obesity", "ear"),
    ]
    CATEGORIES = {
        "symptom": ["fever", "cough", "nausea", "vomiting", "headache", "fatigue", "dizziness",
                    "rash", "itching", "diarrhea", "chill", "wheezing", "numbness", "swelling"],
        "organ / anatomy": ["heart", "lung", "liver", "kidney", "brain", "stomach", "pancreas",
                            "intestine", "bladder", "spleen", "thyroid", "skin", "bone", "muscle"],
        "treatment / drug": ["chemotherapy", "surgery", "antibiotic", "insulin", "steroid",
                             "vaccine", "dialysis", "transplant", "aspirin", "ibuprofen",
                             "corticosteroid", "antiviral", "radiotherapy", "physiotherapy"],
        "pathogen / infection": ["bacteria", "virus", "fungus", "parasite", "salmonella",
                                 "influenza", "tuberculosis", "hepatitis", "hiv", "malaria",
                                 "streptococcus", "pneumonia", "measles", "herpes"],
        "genetics": ["gene", "mutation", "chromosome", "protein", "genome", "recessive",
                     "dominant", "allele", "dna", "inherited", "variant", "deletion",
                     "enzyme", "carrier"],
    }

    def __init__(self, embeddings):
        self.embeddings = embeddings

    def neighbours(self, probes, topn=5):
        rows = []
        for probe in probes:
            row = {"probe": probe}
            for name, kv in self.embeddings.items():
                row[name] = ", ".join(w for w, _ in kv.most_similar(probe, topn=topn)) if probe in kv else "OOV"
            rows.append(row)
        return pd.DataFrame(rows)

    def similarity_pairs(self):
        rows = []
        for label, pairs in [("related", self.RELATED_PAIRS), ("unrelated", self.UNRELATED_PAIRS)]:
            for a, b in pairs:
                for name, kv in self.embeddings.items():
                    if a in kv and b in kv:
                        rows.append({"model": name, "pair": f"{a} ~ {b}", "type": label,
                                     "cosine": float(kv.similarity(a, b))})
        return pd.DataFrame(rows)

    def similarity_summary(self, pair_frame):
        rows = []
        for name, group in pair_frame.groupby("model", sort=False):
            related = group.loc[group["type"] == "related", "cosine"]
            unrelated = group.loc[group["type"] == "unrelated", "cosine"]
            rows.append({
                "model": name,
                "mean cos (related)": related.mean(),
                "mean cos (unrelated)": unrelated.mean(),
                "separation gap": related.mean() - unrelated.mean(),
                "ROC-AUC": roc_auc_score((group["type"] == "related").astype(int), group["cosine"]),
                "pairs scored": len(group),
            })
        return pd.DataFrame(rows).round(3)

    def category_words(self):
        common = []
        for category, words in self.CATEGORIES.items():
            for word in words:
                if all(word in kv for kv in self.embeddings.values()):
                    common.append((word, category))
        return pd.DataFrame(common, columns=["word", "category"])

    def matrix(self, name, words):
        return normalize(np.vstack([self.embeddings[name][w] for w in words]))

    def clustering_scores(self, seed=42):
        frame = self.category_words()
        truth = frame["category"].astype("category").cat.codes
        k = frame["category"].nunique()
        rows, assignments = [], {}
        for name in self.embeddings:
            X = self.matrix(name, frame["word"])
            kmeans = KMeans(n_clusters=k, n_init=20, random_state=seed).fit_predict(X)
            ward = AgglomerativeClustering(n_clusters=k, linkage="ward").fit_predict(X)
            assignments[name] = kmeans
            rows.append({
                "model": name,
                "K-Means ARI": adjusted_rand_score(truth, kmeans),
                "Hierarchical (Ward) ARI": adjusted_rand_score(truth, ward),
                "silhouette (true categories)": silhouette_score(X, truth, metric="cosine"),
            })
        return pd.DataFrame(rows).round(3), frame.assign(**{f"kmeans_{n}": a for n, a in assignments.items()})


class SemanticSearchBenchmark:
    def __init__(self, pipeline, sample_size=1000, seed=42):
        self.pipeline = pipeline
        docs = pipeline.documents
        answers = docs["Answer"].str.strip()
        self.answer_ids = answers.astype("category").cat.codes.to_numpy()
        self.answer_frame = docs.assign(answer_id=self.answer_ids).drop_duplicates("answer_id").sort_values("answer_id")
        self.answer_tokens = [
            [t for s in self.pipeline.tokenize_document(text) for t in s] for text in self.answer_frame["Answer"]
        ]
        self.answer_tokens = [self.pipeline.phraser[t] for t in self.answer_tokens]
        rng = np.random.default_rng(seed)
        self.query_index = rng.choice(len(docs), size=min(sample_size, len(docs)), replace=False)
        self.queries = docs["Question"].iloc[self.query_index].tolist()
        self.gold = self.answer_ids[self.query_index]
        self.query_tokens = [self.pipeline.tokenize_query(q) for q in self.queries]
        all_tokens = self.answer_tokens
        df = {}
        for tokens in all_tokens:
            for t in set(tokens):
                df[t] = df.get(t, 0) + 1
        n = len(all_tokens)
        self.idf = {t: np.log((1 + n) / (1 + c)) + 1 for t, c in df.items()}

    def _embed(self, kv, token_lists):
        out = np.zeros((len(token_lists), kv.vector_size), dtype=np.float32)
        for row, tokens in enumerate(token_lists):
            known = [t for t in tokens if t in kv]
            if known:
                weights = np.array([self.idf.get(t, 1.0) for t in known])
                out[row] = np.average(np.vstack([kv[t] for t in known]), axis=0, weights=weights)
        return normalize(out)

    def tfidf_scores(self):
        vectorizer = TfidfVectorizer(analyzer=lambda x: x, sublinear_tf=True)
        A = vectorizer.fit_transform(self.answer_tokens)
        Q = vectorizer.transform(self.query_tokens)
        return (Q @ A.T).toarray()

    def embedding_scores(self, kv):
        return self._embed(kv, self.query_tokens) @ self._embed(kv, self.answer_tokens).T

    def _metrics(self, scores):
        gold_scores = scores[np.arange(len(self.gold)), self.gold]
        ranks = 1 + (scores > gold_scores[:, None]).sum(axis=1)
        return {
            "Recall@1": np.mean(ranks <= 1),
            "Recall@5": np.mean(ranks <= 5),
            "Recall@10": np.mean(ranks <= 10),
            "MRR": np.mean(1.0 / ranks),
        }

    def run(self, embeddings, weights=np.round(np.linspace(0, 1, 11), 2)):
        tfidf = self.tfidf_scores()
        rows = [{"retriever": "TF-IDF (sparse baseline)", "model": "TF-IDF", "dense weight": 0.0, **self._metrics(tfidf)}]
        sweep = []
        for name, kv in embeddings.items():
            dense = self.embedding_scores(kv)
            for weight in weights:
                sweep.append({"model": name, "dense weight": weight,
                              **self._metrics((1 - weight) * tfidf + weight * dense)})
            curve = pd.DataFrame([r for r in sweep if r["model"] == name])
            best = curve.loc[curve["MRR"].idxmax()]
            rows.append({"retriever": f"{name} (dense only)", "model": name, "dense weight": 1.0,
                         **curve.iloc[-1][["Recall@1", "Recall@5", "Recall@10", "MRR"]].to_dict()})
            rows.append({"retriever": f"Hybrid TF-IDF + {name}", "model": name, "dense weight": best["dense weight"],
                         **best[["Recall@1", "Recall@5", "Recall@10", "MRR"]].to_dict()})
        return pd.DataFrame(rows).round(3), pd.DataFrame(sweep).round(4)

    def search(self, query, kv, top_k=3, hybrid_weight=0.3):
        tokens = [self.pipeline.tokenize_query(query)]
        vectorizer = TfidfVectorizer(analyzer=lambda x: x, sublinear_tf=True)
        A = vectorizer.fit_transform(self.answer_tokens)
        tfidf = (vectorizer.transform(tokens) @ A.T).toarray()[0]
        dense = (self._embed(kv, tokens) @ self._embed(kv, self.answer_tokens).T)[0]
        score = (1 - hybrid_weight) * tfidf + hybrid_weight * dense
        best = np.argsort(-score)[:top_k]
        hits = self.answer_frame.iloc[best]
        return pd.DataFrame({
            "score": score[best].round(3),
            "matched question": hits["Question"].values,
            "answer preview": hits["Answer"].str.slice(0, 160).values + "...",
        })
