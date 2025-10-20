# Sklearn is a Python library dedicated to A.I.
from sklearn.feature_extraction.text import CountVectorizer

corpus = [input("Digite uma frase: ")]

# turn to a vector
vetorizer = CountVectorizer()
X = vetorizer.fit_transform(corpus)
# the 'fit' learn the vocabulary and the 'transform' turn it into a numeric value
print(vetorizer.get_feature_names_out())
print(X.toarray())

#TD-IDF (give weight for the words)
from sklearn.feature_extraction.text import TfidfVectorizer

vetorizer_tfidf = TfidfVectorizer()
X_tfidf = vetorizer_tfidf.fit_transform(corpus)

print(vetorizer_tfidf.get_feature_names_out())
print(X_tfidf.toarray())