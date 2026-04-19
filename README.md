# Word2Vec Embedding Demo (Gensim + NLTK)

## 📌 Overview

This project demonstrates how to train a **Word2Vec model** on a small dataset and use it to:

* Generate word embeddings
* Retrieve vectors
* Find similar words

---

## 🧠 What is Word2Vec?

Word2Vec converts words into **dense numerical vectors** such that words used in similar contexts have similar meanings.

---

## 📂 Dataset

```text
hello and welcome dosto
shri love NLP
shri is good boy
```

---

## ⚙️ Installation

```bash
pip install gensim nltk
```

Download tokenizer:

```python
import nltk
nltk.download('punkt')
```

---

## 🚀 Complete Working Code

```python
# Import libraries
from gensim.models import Word2Vec
from nltk.tokenize import word_tokenize
import nltk

# Download tokenizer (run once)
nltk.download('punkt')

# Sentences
A1 = 'hello and welcome dosto'
A2 = 'shri love NLP'
A3 = 'shri is good boy'

# Tokenization (lowercase + split)
corpus = [word_tokenize(sent.lower()) for sent in [A1, A2, A3]]

print("Tokenized Corpus:")
print(corpus)

# Train Word2Vec model
model = Word2Vec(
    sentences=corpus,
    vector_size=50,   # embedding size
    window=2,         # context window
    min_count=1,      # include all words
    workers=1         # threads
)

# Get vector for a word
print("\nVector for 'shri':")
print(model.wv['shri'])

# Vocabulary
print("\nVocabulary:")
print(list(model.wv.index_to_key))

# Most similar words
print("\nMost similar to 'shri':")
print(model.wv.most_similar('shri'))

# Similarity between two words
print("\nSimilarity between 'shri' and 'good':")
print(model.wv.similarity('shri', 'good'))
```

---

## 📊 Sample Output

```
Tokenized Corpus:
[['hello', 'and', 'welcome', 'dosto'],
 ['shri', 'love', 'nlp'],
 ['shri', 'is', 'good', 'boy']]

Vector for 'shri':
[ 0.012, -0.034, ..., 0.089 ]

Vocabulary:
['shri', 'hello', 'and', 'welcome', 'dosto', 'love', 'nlp', 'is', 'good', 'boy']

Most similar to 'shri':
[('love', 0.76), ('good', 0.65)]

Similarity between 'shri' and 'good':
0.65
```

---

## ⚠️ Limitations

* Dataset is extremely small → weak embeddings
* Results may not be meaningful
* Word2Vec needs large corpora for real performance

---

## 📎 Conclusion

You successfully:

1. Tokenized text
2. Trained Word2Vec
3. Extracted embeddings
4. Measured similarity

This is the foundation for real-world NLP systems.

---
