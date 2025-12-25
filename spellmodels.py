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
from keras import optimizers
from tensorflow.keras import layers, regularizers
from keras.layers import LSTM
from keras.layers import Dense, Reshape, Dropout
from keras.models import Sequential
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
import keras.ops as ops
import keras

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

        # split 
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size)

        self.X = X
        self.y = y
        self.X_train = X_train
        self.y_train = y_train
        self.X_test = X_test
        self.y_test = y_test
        self.spells = spells
        self.num_spells = len(spells)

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

    def __init__(self, name, dataset_name, n_estimator=100, random_state=42, sr=SR, duration=2, test_size=0.2):

        # parent class init function
        super().__init__(name, dataset_name, sr, duration, test_size)

        # preprocess data
        self.X = self.preprocess_X(self.X)
        self.X_train = self.preprocess_X(self.X_train)
        self.X_test = self.preprocess_X(self.X_test)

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

    def __init__(self, name, dataset_name, n_neurons=[32, 64, 128], n_dense=128, filter_sizes=[(3,3), (3,3), (3,3)], activations=['relu', 'relu', 'relu'], sr=SR, duration=2, test_size=0.2):
        
        # parent class init function
        super().__init__(name, dataset_name, sr, duration, test_size)

        # preprocess data
        self.X = self.preprocess_X(self.X)
        self.X_train = self.preprocess_X(self.X_train)
        self.X_test = self.preprocess_X(self.X_test)
        
        # preprocess labels
        self.preprocess_y()

        # setup model - can make arbitrary later
        input_shape = self.X_train.shape[1:]
        model = keras.Sequential([
            # First conv block
            layers.Conv2D(n_neurons[0], filter_sizes[0], activation=activations[0], input_shape=input_shape),
            layers.BatchNormalization(),
            layers.MaxPooling2D((2, 2)),
            layers.Dropout(0.25),
            
            # Second conv block
            layers.Conv2D(n_neurons[1], filter_sizes[1], activation=activations[1]),
            layers.BatchNormalization(),
            layers.MaxPooling2D((2, 2)),
            layers.Dropout(0.25),
            
            # Third conv block
            layers.Conv2D(n_neurons[2], filter_sizes[2], activation=activations[2]),
            layers.BatchNormalization(),
            layers.MaxPooling2D((2, 2)),
            layers.Dropout(0.25),
            
            # Flatten and dense layers
            layers.Flatten(),
            layers.Dense(n_dense, activation='relu'),
            layers.Dropout(0.5),
            layers.Dense(self.num_spells, activation='softmax')
        ])

        # Compile
        model.compile(
        optimizer='adam',
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
        )

        self.model = model
        self.fit()
        self.evaluate()
        self.save_model()

    def preprocess_X(self, X):

        # get the right shape
        X = np.expand_dims(X, axis=-1)

        # convert to spectrogram
        X = self.create_spectrogram_dataset(X)

        return X

    def preprocess_y(self):
        # sparse integer representation
        self.label_encoder = LabelEncoder()
        self.y_train_encoded = self.label_encoder.fit_transform(self.y_train)  # fit AND transform
        self.y_test_encoded = self.label_encoder.transform(self.y_test)  

    def fit(self):
        
        # train
        callbacks = [
            EarlyStopping(monitor='val_loss', patience=15, restore_best_weights=True),
            ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=5, min_lr=1e-7)
        ]
        self.history = self.model.fit(
        self.X_train, self.y_train_encoded,
        epochs=100,
        batch_size=32,
        validation_split=0.2,
        callbacks=callbacks,
        verbose=1
        )

    def predict(self, audio):
        
        # process
        audio = self.trim_and_normalize_audio([audio])
        audio = self.preprocess_X(audio)[0]

        # predict
        prediction_probs = self.model.predict(np.array([audio]))
        predicted_class_idx = np.argmax(prediction_probs, axis=1)[0]
        prediction = self.label_encoder.inverse_transform([predicted_class_idx])[0]
        confidence = prediction_probs[0,predicted_class_idx]

        return prediction, confidence


    def evaluate(self):

        self.model.summary()

        test_loss, test_accuracy = self.model.evaluate(self.X_test, self.y_test_encoded)
        print(f"\nTest accuracy: {test_accuracy:.4f}")

        plt.figure(figsize=(12, 4))

        plt.subplot(1, 2, 1)
        plt.plot(self.history.history['loss'], label='train')
        plt.plot(self.history.history['val_loss'], label='val')
        plt.title('Loss')
        plt.legend()

        plt.subplot(1, 2, 2)
        plt.plot(self.history.history['accuracy'], label='train')
        plt.plot(self.history.history['val_accuracy'], label='val')
        plt.title('Accuracy')
        plt.legend()

        plt.show()

        # Get predictions on test data
        y_pred_probs = self.model.predict(self.X_test)
        y_pred = np.argmax(y_pred_probs, axis=1)

        # Create confusion matrix
        cm = confusion_matrix(self.y_test_encoded, y_pred)
        disp = ConfusionMatrixDisplay(cm)
        disp.plot()
        plt.show()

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
            
            spec = self.audio_to_spectrogram(audio)
            spectrograms.append(spec)
        
        # Stack into array
        spectrograms = np.array(spectrograms)
        
        # Add channel dimension for CNN (like RGB in images)
        # Shape: (num_samples, n_mels, time_steps, 1)
        spectrograms = np.expand_dims(spectrograms, axis=-1)
        
        return spectrograms


