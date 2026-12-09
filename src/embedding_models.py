import time
from collections import Counter

import numpy as np
import scipy.sparse as sp
from gensim.models import KeyedVectors, Word2Vec


class Word2VecTrainer:
    def __init__(self, vector_size=100, window=5, min_count=10, epochs=10, workers=4, seed=42):
        self.params = dict(
            vector_size=vector_size,
            window=window,
            min_count=min_count,
            epochs=epochs,
            workers=workers,
            seed=seed,
        )
        self.models = {}
        self.train_seconds = {}

    def fit(self, sentences, architecture="cbow"):
        start = time.perf_counter()
        model = Word2Vec(
            sentences=sentences,
            sg=1 if architecture == "skipgram" else 0,
            negative=10,
            sample=1e-4,
            **self.params,
        )
        self.train_seconds[architecture] = time.perf_counter() - start
        self.models[architecture] = model
        return model

    def vectors(self, architecture):
        return self.models[architecture].wv

    def save(self, architecture, path):
        self.models[architecture].save(path)


class GloVeModel:
    def __init__(self, vector_size=100, window=10, min_count=10, x_max=100, alpha=0.75,
                 learning_rate=0.05, epochs=30, batch_size=65536, seed=42):
        self.vector_size = vector_size
        self.window = window
        self.min_count = min_count
        self.x_max = x_max
        self.alpha = alpha
        self.learning_rate = learning_rate
        self.epochs = epochs
        self.batch_size = batch_size
        self.rng = np.random.default_rng(seed)
        self.vocab = None
        self.word_to_id = None
        self.cooccurrence = None
        self.loss_history = []
        self.train_seconds = None
        self.wv = None

    def build_vocab(self, sentences):
        counts = Counter(token for sentence in sentences for token in sentence)
        self.vocab = [w for w, c in counts.most_common() if c >= self.min_count]
        self.word_to_id = {w: i for i, w in enumerate(self.vocab)}
        return len(self.vocab)

    def build_cooccurrence(self, sentences):
        ids, sentence_ids = [], []
        for s_idx, sentence in enumerate(sentences):
            mapped = [self.word_to_id[t] for t in sentence if t in self.word_to_id]
            ids.extend(mapped)
            sentence_ids.extend([s_idx] * len(mapped))
        ids = np.asarray(ids, dtype=np.int32)
        sentence_ids = np.asarray(sentence_ids, dtype=np.int32)
        rows, cols, weights = [], [], []
        for distance in range(1, self.window + 1):
            same_sentence = sentence_ids[:-distance] == sentence_ids[distance:]
            left, right = ids[:-distance][same_sentence], ids[distance:][same_sentence]
            weight = np.full(left.shape, 1.0 / distance, dtype=np.float32)
            rows.extend([left, right])
            cols.extend([right, left])
            weights.extend([weight, weight])
        size = len(self.vocab)
        matrix = sp.coo_matrix(
            (np.concatenate(weights), (np.concatenate(rows), np.concatenate(cols))),
            shape=(size, size),
        ).tocsr()
        self.cooccurrence = matrix.tocoo()
        return self.cooccurrence

    def _weighting(self, x):
        return np.minimum((x / self.x_max) ** self.alpha, 1.0)

    def fit(self, sentences):
        start = time.perf_counter()
        self.build_vocab(sentences)
        self.build_cooccurrence(sentences)
        size, dim = len(self.vocab), self.vector_size
        scale = 0.5 / dim
        W = self.rng.uniform(-scale, scale, (size, dim))
        C = self.rng.uniform(-scale, scale, (size, dim))
        bw, bc = np.zeros(size), np.zeros(size)
        gW, gC = np.ones((size, dim)), np.ones((size, dim))
        gbw, gbc = np.ones(size), np.ones(size)
        rows, cols = self.cooccurrence.row, self.cooccurrence.col
        log_x = np.log(self.cooccurrence.data)
        f_x = self._weighting(self.cooccurrence.data)
        n = len(log_x)
        for _ in range(self.epochs):
            order = self.rng.permutation(n)
            epoch_loss = 0.0
            for begin in range(0, n, self.batch_size):
                batch = order[begin:begin + self.batch_size]
                i, j = rows[batch], cols[batch]
                diff = np.einsum("ij,ij->i", W[i], C[j]) + bw[i] + bc[j] - log_x[batch]
                weighted = f_x[batch] * diff
                epoch_loss += 0.5 * np.sum(weighted * diff)
                grad_w = weighted[:, None] * C[j]
                grad_c = weighted[:, None] * W[i]
                W_update = np.zeros_like(W)
                C_update = np.zeros_like(C)
                np.add.at(W_update, i, grad_w)
                np.add.at(C_update, j, grad_c)
                bw_update = np.bincount(i, weighted, minlength=size)
                bc_update = np.bincount(j, weighted, minlength=size)
                W -= self.learning_rate * W_update / np.sqrt(gW)
                C -= self.learning_rate * C_update / np.sqrt(gC)
                bw -= self.learning_rate * bw_update / np.sqrt(gbw)
                bc -= self.learning_rate * bc_update / np.sqrt(gbc)
                gW += W_update ** 2
                gC += C_update ** 2
                gbw += bw_update ** 2
                gbc += bc_update ** 2
            self.loss_history.append(epoch_loss / n)
        self.train_seconds = time.perf_counter() - start
        self.wv = KeyedVectors(vector_size=dim)
        self.wv.add_vectors(self.vocab, (W + C).astype(np.float32))
        return self

    def cooccurrence_stats(self):
        data = self.cooccurrence.data
        size = len(self.vocab)
        return {
            "vocabulary size": size,
            "matrix cells (V x V)": size * size,
            "non-zero cells": len(data),
            "density": len(data) / (size * size),
            "max co-occurrence weight": float(data.max()),
            "median co-occurrence weight": float(np.median(data)),
        }

    def top_cooccurring(self, word, top_n=10):
        idx = self.word_to_id[word]
        mask = self.cooccurrence.row == idx
        partners = self.cooccurrence.col[mask]
        weights = self.cooccurrence.data[mask]
        order = np.argsort(-weights)[:top_n]
        return [(self.vocab[p], round(float(w), 1)) for p, w in zip(partners[order], weights[order])]


class PretrainedGloVe:
    def __init__(self, name="glove-wiki-gigaword-100"):
        self.name = name
        self.wv = None

    def load(self):
        import gensim.downloader as api
        self.wv = api.load(self.name)
        return self.wv

    def coverage(self, vocabulary):
        known = [w for w in vocabulary if w in self.wv.key_to_index]
        return len(known) / max(len(vocabulary), 1), [w for w in vocabulary if w not in self.wv.key_to_index]
