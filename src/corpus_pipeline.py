import os
import re
import unicodedata
from collections import Counter

import nltk
import pandas as pd
from gensim.models.phrases import ENGLISH_CONNECTOR_WORDS, Phraser, Phrases
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import sent_tokenize, word_tokenize


class MedicalCorpusPipeline:
    SOURCE_URL = (
        "https://huggingface.co/datasets/keivalya/MedQuad-MedicalQnADataset/"
        "resolve/refs%2Fconvert%2Fparquet/default/train/0000.parquet"
    )
    NLTK_PACKAGES = {
        "punkt": "tokenizers/punkt",
        "punkt_tab": "tokenizers/punkt_tab",
        "stopwords": "corpora/stopwords",
        "wordnet": "corpora/wordnet",
        "omw-1.4": "corpora/omw-1.4",
    }
    KEEP_WORDS = {"no", "not", "nor", "against", "before", "after", "during", "above", "below"}
    DOMAIN_STOP_WORDS = {
        "may", "also", "called", "often", "usually", "include", "including", "one", "many",
        "sometimes", "however", "known", "well", "like", "much", "every", "within", "would",
    }
    BOILERPLATE_PATTERNS = [
        r"human phenotype ontology provides the following list",
        r"these resources address the diagnosis or management of",
        r"you can find relevant journal articles on",
    ]

    def __init__(self, data_path="data/medquad.parquet", nltk_dir="nltk_data"):
        self.data_path = data_path
        self.nltk_dir = os.path.abspath(nltk_dir)
        self.documents = None
        self.sentences = None
        self.phraser = None
        self.boilerplate = None
        self._prepare_nltk()
        self.stop_words = (set(stopwords.words("english")) | self.DOMAIN_STOP_WORDS) - self.KEEP_WORDS
        self.boilerplate_regex = re.compile("|".join(self.BOILERPLATE_PATTERNS), flags=re.IGNORECASE)
        self.lemmatizer = WordNetLemmatizer()

    def _prepare_nltk(self):
        os.makedirs(self.nltk_dir, exist_ok=True)
        if self.nltk_dir not in nltk.data.path:
            nltk.data.path.append(self.nltk_dir)
        for package, resource in self.NLTK_PACKAGES.items():
            try:
                nltk.data.find(resource)
            except LookupError:
                nltk.download(package, download_dir=self.nltk_dir, quiet=True)

    def load_documents(self):
        if os.path.exists(self.data_path):
            frame = pd.read_parquet(self.data_path)
        else:
            frame = pd.read_parquet(self.SOURCE_URL)
            os.makedirs(os.path.dirname(self.data_path), exist_ok=True)
            frame.to_parquet(self.data_path, index=False)
        frame = frame.dropna(subset=["Question", "Answer"])
        frame = frame.drop_duplicates(subset=["Question", "Answer"]).reset_index(drop=True)
        frame["doc_id"] = frame.index
        frame["text"] = frame["Question"].str.strip() + " " + frame["Answer"].str.strip()
        self.documents = frame
        return frame

    def clean_text(self, text):
        text = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode().lower()
        text = re.sub(r"https?://\S+|www\.\S+", " ", text)
        text = re.sub(r"\(.*?(?:omim|mim|hpo|gene)\b.*?\)", " ", text)
        text = re.sub(r"[^a-z\s\-']", " ", text)
        text = text.replace("-", " ")
        return re.sub(r"\s+", " ", text).strip()

    def normalize_tokens(self, tokens):
        normalized = []
        for token in tokens:
            token = token.strip("'")
            if len(token) < 2 or token in self.stop_words:
                continue
            normalized.append(self.lemmatizer.lemmatize(token))
        return normalized

    def tokenize_document(self, text):
        sentences = []
        for sentence in sent_tokenize(text):
            if self.boilerplate_regex.search(sentence):
                continue
            tokens = self.normalize_tokens(word_tokenize(self.clean_text(sentence)))
            if len(tokens) >= 3:
                sentences.append(tokens)
        return sentences

    def build_sentences(self, template_threshold=50, detect_phrases=True, min_count=30, threshold=0.6):
        if self.documents is None:
            self.load_documents()
        doc_sentences = self.documents["text"].apply(self.tokenize_document)
        sentence_counts = Counter(" ".join(x) for sentences in doc_sentences for x in sentences)
        self.boilerplate = {k: v for k, v in sentence_counts.items() if v >= template_threshold}
        doc_sentences = doc_sentences.apply(
            lambda sentences: [x for x in sentences if " ".join(x) not in self.boilerplate]
        )
        flat = [sentence for sentences in doc_sentences for sentence in sentences]
        if detect_phrases:
            phrases = Phrases(
                flat,
                min_count=min_count,
                threshold=threshold,
                scoring="npmi",
                connector_words=ENGLISH_CONNECTOR_WORDS,
            )
            self.phraser = Phraser(phrases)
            doc_sentences = doc_sentences.apply(lambda s: [self.phraser[x] for x in s])
            flat = [sentence for sentences in doc_sentences for sentence in sentences]
        self.documents["sentences"] = doc_sentences
        self.sentences = flat
        return flat

    def boilerplate_report(self, top_n=8):
        rows = sorted(self.boilerplate.items(), key=lambda kv: -kv[1])[:top_n]
        return pd.DataFrame(rows, columns=["normalized template sentence", "repeats"])

    def tokenize_query(self, text):
        tokens = self.normalize_tokens(word_tokenize(self.clean_text(text)))
        return self.phraser[tokens] if self.phraser is not None else tokens

    def corpus_summary(self):
        tokens = [token for sentence in self.sentences for token in sentence]
        counts = Counter(tokens)
        raw_tokens = self.documents["text"].str.split().str.len().sum()
        return pd.DataFrame(
            {
                "metric": [
                    "documents (Q&A pairs)",
                    "question types",
                    "raw whitespace tokens",
                    "boilerplate sentences removed",
                    "sentences after pipeline",
                    "tokens after pipeline",
                    "unique tokens",
                    "multi-word phrases learned",
                ],
                "value": [
                    len(self.documents),
                    self.documents["qtype"].nunique(),
                    int(raw_tokens),
                    sum(self.boilerplate.values()),
                    len(self.sentences),
                    len(tokens),
                    len(counts),
                    sum(1 for token in counts if "_" in token),
                ],
            }
        )

    def token_frequencies(self, top_n=25, phrases_only=False):
        counts = Counter(token for sentence in self.sentences for token in sentence)
        items = [(t, c) for t, c in counts.most_common() if not phrases_only or "_" in t]
        return pd.DataFrame(items[:top_n], columns=["token", "count"])
