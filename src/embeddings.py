import numpy as np

class Embedding:

    def __init__(self):
        self.missing, self.total = 0, 0

    def vectors(self, words):
        return np.array([self.vec(w) for w in words])

    def _average(self, keys):
        """
        for two words, if an embedding for it doesnt exist, then average the two embeddings
        e.g. ice cream -> average of ice and cream
        """
        vs = [self.kv[k] for k in keys if k in self.kv]
        if not vs:
            self.missing += 1
            return np.zeros(self.dim)
        return np.mean(vs, axis=0)


class GloVe(Embedding):
    def __init__(self, model="glove-wiki-gigaword-100"):
        super().__init__()
        import gensim.downloader as api

        self.kv = api.load(model)
        self.dim = self.kv.vector_size

    def vec(self, word):
        self.total += 1
        text = word.lower().replace("-", " ").strip()
        return self._average(text.split())  # "ice cream" -> average of ice, cream


class Numberbatch(Embedding):
    def __init__(self, path="data/numberbatch-en-19.08.txt.gz"):
        super().__init__()
        from gensim.models import KeyedVectors

        self.kv = KeyedVectors.load_word2vec_format(path, binary=False)
        self.dim = self.kv.vector_size

    def vec(self, word):
        self.total += 1
        parts = word.lower().replace("-", " ").split()
        #for two words: ice cream, it becomes "ice_cream"
        for key in ("_".join(parts), "".join(parts)):
            if key in self.kv:
                return np.asarray(self.kv[key])
        # otherwise average the pieces
        return self._average([p for p in parts])



class SentenceBERT(Embedding):
    def __init__(self, model="all-MiniLM-L6-v2"):
        super().__init__()
        from sentence_transformers import SentenceTransformer

        self.model = SentenceTransformer(model)
        self.dim = self.model.get_sentence_embedding_dimension()

    def vec(self, word):
        # reads any text, so multi-word answers like "carry on" are never missing
        self.total += 1
        return self.model.encode(word.lower())

    def vectors(self, words):
        # encode all 16 words at once, much faster than one at a time
        self.total += len(words)
        return self.model.encode([w.lower() for w in words])


EMBEDDINGS = {"glove": GloVe, "numberbatch": Numberbatch, "sbert": SentenceBERT}


def get_embedding(name):
    return EMBEDDINGS[name]()