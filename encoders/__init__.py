from encoders.sentence import Sentence

# an encoder has name, dim and encode(texts) -> (vectors (n, dim), content tokens (n,), chunks (n,))
ENCODERS = {"sentence": Sentence}
