import numpy as np
import sounddevice as sd
import matplotlib.pyplot as plt
import pyautogui
import time
import pickle
import sys
import librosa
from spellcasting import retrieve_spellbook

# tensor flow
#from keras import optimizers
#from tensorflow.keras import layers, regularizers
#from keras.layers import LSTM
#from keras.layers import Dense, Reshape, Dropout
#from keras.models import Sequential
#from tensorflow.keras.utils import to_categorical
#from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
#import keras.ops as ops
#import keras

# scitkit learn
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import confusion_matrix, classification_report, ConfusionMatrixDisplay
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

SR = 16000

class Model():

    def __init__(self, name, dataset_name, sr=SR, duration=2, test_size=0.2):

        # setup some variables
        self.name = name
        self.sr = sr
        self.duration = duration # audio clip length

        # read in data
        X, y = self.load_data(dataset_name)

        # retrieve spells and mask data to include only spells in spellbook
        spellbook = retrieve_spellbook()
        spells = list(spellbook.keys())
        mask = np.isin(y, spells)
        X = X[mask]
        y = y[mask]

        # trim audio
        X = [self.trim_audio(x) for x in X]

        # preprocess data
        X, y = self.preprocess(X, y)

        # split 
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size)

        self.X = X
        self.y = y
        self.X_train = X_train
        self.y_train = y_train
        self.X_test = X_test
        self.y_test = y_test
        self.spells = spells

    def trim_audio(self, audio):

        # Pad/trim to consistent length
        if audio.ndim == 2:
            audio = audio.flatten() 
        target_length = self.sr * self.duration
        if len(audio) < target_length:
            audio = np.pad(audio, (0, target_length - len(audio)))
        else:
            audio = audio[:target_length]
        return audio

    def load_data(self, dataset_name):
        # retrieve data
        with open(f'data/{dataset_name}.pkl', 'rb') as f:
            X, y = pickle.load(f)
        return X, y

    def save_model(self):
        # Save model
        with open(f'models/{self.name}.pkl', 'wb') as f:
            pickle.dump(self, f)

class randomForest(Model):

    def __init__(self, name, dataset_name, n_estimator=100, random_state=42, sr=SR, duration=4, test_size=0.2):

        # parent class init function
        super().__init__(name, dataset_name, sr, duration, test_size)

        # setup model
        self.model = RandomForestClassifier(n_estimators=n_estimator, random_state=random_state)
        self.fit()
        self.evaluate()
        self.save_model()

    def preprocess(self, X, y):

        features_list = []
        for audio in X:
            features, audio = self.extract_features(audio)
            features_list.append(features)
        return features_list, y

    def fit(self):
        self.model.fit(self.X_train, self.y_train)

    def predict(self, audio):
        audio = self.trim_audio(audio)
        features, audio = self.extract_features(audio)
        spell = self.model.predict([features])[0]
        confidence = self.model.predict_proba([features])[0].max()
        return spell, confidence

    def evaluate(self):
        # Evaluate
        accuracy = self.model.score(self.X_test, self.y_test)
        print(f"\nAccuracy: {accuracy*100:.1f}%")

    def extract_features(self, audio):
        
        # Extract MFCCs
        mfccs = librosa.feature.mfcc(y=audio.flatten(), sr=self.sr, n_mfcc=13)
        mfcc_mean = np.mean(mfccs, axis=1)
        mfcc_std = np.std(mfccs, axis=1)
        chroma = np.mean(librosa.feature.chroma_stft(y=audio, sr=self.sr), axis=1)
        spectral_contrast = np.mean(librosa.feature.spectral_contrast(y=audio, sr=self.sr), axis=1)
        
        return np.concatenate([mfcc_mean, mfcc_std, chroma, spectral_contrast]), audio

class CNN(Model):

    def __init__(self):
        return 0

    def preprocess(self):
        return 0

    def fit(self):
        return 0

    def predict(self):
        return 0

    def evaluate(self):
        return 0


