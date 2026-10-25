from encoders.sentence import Sentence

# an encoder has name, dim and encode(texts) -> (vectors (n, dim), content tokens (n,), chunks (n,));
# encode(texts, chunks=True) adds the chunk vectors (n, max chunks, dim) and a chunk mask (n, max chunks)
ENCODERS = {"sentence": Sentence}
