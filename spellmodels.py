import numpy as np
import sounddevice as sd
import matplotlib.pyplot as plt
import pyautogui
import time
import librosa
from keras import optimizers
from tensorflow.keras import layers, regularizers
from keras.layers import LSTM
from keras.layers import Dense, Reshape, Dropout
from keras.models import Sequential
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
import keras.ops as ops
import keras
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import confusion_matrix, classification_report, ConfusionMatrixDisplay
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from spellcasting import retrieve_spellbook
import numpy as np
import pickle
import sys

class Model():

    def init(self, dataset_name, sr=SR, duration=4):

        # setup some variables
        self.sr = sr
        self.duration = duration # audio clip length

        # read in data
        X, y = self.load_data(dataset_name)

        # trim audio
        X = [self.trim_audio(x) for x in X]

        # preprocess data
        self.X, self.y = self.preprocess(X, y)

        # retrieve spells and mask data to include only spells in spellbook
        spellbook = retrieve_spellbook()
        spells = list(spellbook.keys())
        mask = np.isin(y, spells)
        X = X[mask]
        y = y[mask]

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

    def save_mode(self, model_name):
        # Save model
        with open(f'models/{model_name}.pkl', 'wb') as f:
            pickle.dump(self.model, f)

class randomForest(Model):

    def init(self, X, y, sr=SR, duration=4):

        # parent class init function
        super().__init__(name, X, y, sr, duration)

        # setup model

    def preprocess(self):

        self.X = 

        features = []
        for audio in self.X:
            features, audio = 
            features.append

    def fit(self):

    def predict(self):

    def extract_features(audio, sr=SR, feature_duration=4):
        
        # Extract MFCCs
        mfccs = librosa.feature.mfcc(y=audio.flatten(), sr=sr, n_mfcc=13)
        mfcc_mean = np.mean(mfccs, axis=1)
        mfcc_std = np.std(mfccs, axis=1)
        chroma = np.mean(librosa.feature.chroma_stft(y=audio, sr=sr), axis=1)
        spectral_contrast = np.mean(librosa.feature.spectral_contrast(y=audio, sr=sr), axis=1)
        
        return np.concatenate([mfcc_mean, mfcc_std, chroma, spectral_contrast]), audio

class CNN(Model):

    def preprocess(self):

    def fit(self):

    def predict(self):


