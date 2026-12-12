"""Word representations used by the scorers."""

import numpy as np


class Embedding:
    """Common lookup helpers for the pretrained embeddings."""

    def __init__(self):
        # Count lookup requests and entries with no known word pieces.
        self.missing, self.total = 0, 0

    def vectors(self, words):
        """Return one vector per board entry."""
        return np.array([self.vec(w) for w in words])

    def _average(self, keys):
        """Average the vectors of known pieces of a word or phrase."""
        # Ignore unknown pieces; use a zero vector if none are known.
        vs = [self.kv[k] for k in keys if k in self.kv]

        if not vs:
            self.missing += 1
            return np.zeros(self.dim)

        return np.mean(vs, axis=0)


class GloVe(Embedding):
    """Load the pretrained GloVe vectors through Gensim."""

    def __init__(self, model="glove-wiki-gigaword-100"):
        super().__init__()
        import gensim.downloader as api

        self.kv = api.load(model)
        self.dim = self.kv.vector_size

    def vec(self, word):
        self.total += 1
        text = word.lower().replace("-", " ").strip()
        return self._average(text.split())


class Numberbatch(Embedding):
    """Load the downloaded English vectors, or their faster local cache."""

    def __init__(
        self,
        path="data/numberbatch-en-19.08.txt.gz",
        cache="data/numberbatch.kv",
    ):
        super().__init__()
        import os
        from gensim.models import KeyedVectors

        # Loading the saved Gensim cache is faster than parsing the text again.
        if os.path.exists(cache):
            self.kv = KeyedVectors.load(cache, mmap="r")
        else:
            self.kv = KeyedVectors.load_word2vec_format(
                path, binary=False
            )
            self.kv.save(cache)

        self.dim = self.kv.vector_size

    def vec(self, word):
        self.total += 1
        parts = word.lower().replace("-", " ").split()

        # Try the whole phrase before falling back to its individual words.
        for key in ("_".join(parts), "".join(parts)):
            if key in self.kv:
                return np.asarray(self.kv[key])

        return self._average(parts)


class SentenceBERT(Embedding):
    """Encode words or phrases with a frozen pretrained Sentence-BERT model."""

    def __init__(self, model="sentence-transformers/all-MiniLM-L6-v2"):
        super().__init__()
        from sentence_transformers import SentenceTransformer

        # Use CPU because the Mac MPS backend crashed during our setup.
        self.model = SentenceTransformer(model, device="cpu")
        self.dim = self.model.get_embedding_dimension()

    def vectors(self, words):
        # Batch the entries for speed; each entry still gets its own vector.
        self.total += len(words)
        return self.model.encode(
            list(words),
            convert_to_numpy=True,
            show_progress_bar=False,
        )

    def vec(self, word):
        return self.vectors([word])[0]


EMBEDDINGS = {
    "glove": GloVe,
    "numberbatch": Numberbatch,
    "sbert": SentenceBERT,
}


def get_embedding(name):
    return EMBEDDINGS[name]()


class WordVectors:
    """Compatibility with the original terminal demo's load_glove() call."""

    @staticmethod
    def load_glove():
        return GloVe()
