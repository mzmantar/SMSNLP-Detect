import os
import pandas as pd
import re
import nltk

nltk_data_dir = os.path.join(os.getcwd(), "models", "nltk_data")
if nltk_data_dir not in nltk.data.path:
    nltk.data.path.append(nltk_data_dir)

from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from sklearn.model_selection import train_test_split


class DatasetLoader:
    def __init__(self, file_path):
        self.file_path = file_path
        self.df = None
        self.corpus = []
        self.wnl = WordNetLemmatizer()

    def load_csv(self, sep='\t', columns=['label','message']):
        self.df = pd.read_csv(self.file_path, sep=sep, names=columns)
        self.df['label'] = self.df['label'].map({'ham':0,'spam':1})
        return self.df

    def clean_message(self, text):
        text = re.sub(r'[^a-zA-Z]', ' ', text)
        text = text.lower()
        words = text.split()
        # Forcer le chemin local pour les stopwords
        stopwords_local = stopwords.words('english')
        lemmatized_words = [self.wnl.lemmatize(w) for w in words if w not in set(stopwords_local)]
        return ' '.join(lemmatized_words)

    def build_corpus(self):
        if self.df is None:
            raise ValueError("Dataset not loaded yet")
        self.corpus = [self.clean_message(msg) for msg in self.df['message']]
        return self.corpus

    def train_test_split(self, test_size=0.2, random_state=42):
        if self.df is None:
            raise ValueError("Dataset not loaded yet")
        if not self.corpus:
            self.build_corpus()
        X_train, X_test, y_train, y_test = train_test_split(
            self.corpus, self.df['label'],
            test_size=test_size,
            random_state=random_state,
            stratify=self.df['label']
        )
        return X_train, X_test, y_train, y_test