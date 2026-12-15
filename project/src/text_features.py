import re

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import FeatureUnion, make_pipeline
from sklearn.preprocessing import FunctionTransformer

DIGIT_LETTERS = str.maketrans({'4': 'a', '3': 'e', '1': 'i', '0': 'o', '5': 's', '7': 't'})


def normalize_text(text):
    text = re.sub(r'\b(?:[A-Za-z] ){2,}[A-Za-z]\b', lambda m: m.group().replace(' ', ''), text)
    return re.sub(r'\b(?=\w*[A-Za-z])(?=\w*[013457])\w+\b', lambda m: m.group().translate(DIGIT_LETTERS), text)


def normalize_all(texts):
    return [normalize_text(t) for t in texts]


def word_vectorizer(config):
    values = dict(config['vectorizer'])
    values['ngram_range'] = tuple(values['ngram_range'])
    return TfidfVectorizer(dtype=np.float32, **values)


def char_vectorizer(config):
    values = config['hardening']['char_vectorizer']
    return TfidfVectorizer(dtype=np.float32, analyzer='char_wb', ngram_range=tuple(values['ngram_range']),
                           max_features=values['max_features'], min_df=values['min_df'], sublinear_tf=True,
                           lowercase=True)


def build_vectorizer(config, characters=False, normalize=False):
    features = FeatureUnion([('words', word_vectorizer(config)), ('characters', char_vectorizer(config))]) \
        if characters else word_vectorizer(config)
    return make_pipeline(FunctionTransformer(normalize_all), features) if normalize else features
