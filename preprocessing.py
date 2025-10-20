# The first step creating a nlp system is preprocessing the data for the computer can read as the best way.
import nltk

''' the nltk library (Natural Language Toolkit). Is one library
dedicated to processing natural language'''
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import WordNetLemmatizer

# First download
#nltk.download('punkt_tab')
#nltk.download('stopwords')
#nltk.download('wordnet')

texto = input("Digite o texto a ser pré-processado: ")

# All the text in lower case
texto = texto.lower()

# Tokenize is divide the text into words or tokens
tokens = word_tokenize(texto)

''' We can tokenize with the library spaCy
import spacy
nlp = spacy.load("pt_core_news_sm")
doc = nlp(texto)
tokens = [token.text for token in doc]
'''

# Remove the pontuation an symbols
tokens = [t for t in tokens if t.isalpha()]

''' You can remove the acentuation with the library re
re.sub(standard, substitute, text)
'''

# Remove the stopwords (common words)
tokens_without_stopwords = [t for t in tokens if t not in stopwords.words('portuguese')]

# Lemmatize is turn the word into your base form
lemattizer = WordNetLemmatizer()
tokens_lemm = [lemattizer.lemmatize(t) for t in tokens_without_stopwords]

print("Final Tokens:", tokens_lemm)
