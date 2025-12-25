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

        # trim and normalize audio
        X = self.trim_and_normalize_audio(X)

        # preprocess data
        X = self.preprocess_X(X)
        y = self.preprocess_y(y)

        # split 
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size)

        self.X = X
        self.y = y
        self.X_train = X_train
        self.y_train = y_train
        self.X_test = X_test
        self.y_test = y_test
        self.spells = spells

    def trim_and_normalize_audio(self, X):

        X_trimmed = []
        for audio in X:
            # Pad/trim to consistent length
            if audio.ndim == 2:
                audio = audio.flatten() 
            target_length = self.sr * self.duration
            if len(audio) < target_length:
                audio = np.pad(audio, (0, target_length - len(audio)))
            else:
                audio = audio[:target_length]
            audio = audio/np.abs(audio).max()
            X_trimmed.append(audio)

        return X_trimmed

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

    def preprocess_X(self, X):

        features_list = []
        for audio in X:
            features = self.extract_features(audio)
            features_list.append(features)
        return features_list

    def preprocess_y(self, y):
        return y

    def fit(self):
        self.model.fit(self.X_train, self.y_train)

    def predict(self, audio):
        audio = self.trim_and_normalize_audio([audio])
        features = self.preprocess_X(audio)[0]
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
        
        return np.concatenate([mfcc_mean, mfcc_std, chroma, spectral_contrast])

class CNN(Model):

    def __init__(self):
        
        # parent class init function
        super().__init__(name, dataset_name, sr, duration, test_size)

    def preprocess_X(self, X):

        # get the right shape
        X = np.expand_dims(X, axis=-1)

        # convert to spectrogram
        X = self.create_spectrogram_dataset(X)

        return X

    def preprocess_y(self, y):
        return y

    def fit(self):
        return 0

    def predict(self):
        return 0

    def evaluate(self):
        return 0

    def audio_to_spectrogram(self, audio, n_mels=128, n_fft=2048, hop_length=512):
        """
        Convert audio signal to mel spectrogram
        
        audio: 1D array of audio samples
        sr: sample rate
        n_mels: number of mel bands
        """
        # Compute mel spectrogram
        mel_spec = librosa.feature.melspectrogram(
            y=audio, 
            sr=self.sr, 
            n_mels=n_mels,
            n_fft=n_fft,
            hop_length=hop_length
        )
        
        # Convert to log scale (dB)
        log_mel_spec = librosa.power_to_db(mel_spec, ref=np.max)
        
        return log_mel_spec

    def create_spectrogram_dataset(self, X):
        """Convert all audio samples to spectrograms"""
        spectrograms = []
        
        for audio in X:
            # Remove the extra dimension if present
            if audio.ndim > 1:
                audio = audio.squeeze()
            
            spec = audio_to_spectrogram(audio)
            spectrograms.append(spec)
        
        # Stack into array
        spectrograms = np.array(spectrograms)
        
        # Add channel dimension for CNN (like RGB in images)
        # Shape: (num_samples, n_mels, time_steps, 1)
        spectrograms = np.expand_dims(spectrograms, axis=-1)
        
        return spectrograms


