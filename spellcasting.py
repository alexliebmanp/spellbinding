
import sounddevice as sd
import numpy as np
import time
import pyautogui
import librosa

SR = 16000
SILENCE_THRESHOLD = 0.02
SILENCE_DURATION = 0.25
sd.default.samplerate = SR
pyautogui.PAUSE = 0
DEBUG  = True

def record_speech(silence_threshold=SILENCE_THRESHOLD, silence_duration=SILENCE_DURATION, samplerate=SR):
    """
    Record speech and return numpy array when done.
    Super simple version.
    """
    if DEBUG:
        print("Listening...")
    
    recording = []
    silence_blocks = 0
    started = False
    finished = False
    blocks_per_second = samplerate // 1024
    max_silence_blocks = int(silence_duration * blocks_per_second)
    
    def callback(indata, frames, time_info, status):
        nonlocal silence_blocks, started, finished
        
        rms = np.sqrt(np.mean(indata**2))
        
        if rms > silence_threshold:
            if not started:
                if DEBUG:
                    print("Recording...")
                started = True
            silence_blocks = 0
            recording.append(indata.copy())
        elif started:
            silence_blocks += 1
            recording.append(indata.copy())
            if silence_blocks > max_silence_blocks:
                finished = True
                raise sd.CallbackStop()
    
    with sd.InputStream(callback=callback, channels=1, samplerate=samplerate, blocksize=1024):
        while not finished:
            time.sleep(0.1)  # Check every 100ms instead of one big sleep
    
    if recording:
        audio = np.concatenate(recording)
        #print(f"Done! {len(audio)/samplerate:.1f}s recorded")
        return audio
    return np.array([])

def cast_spell(spell, spellbook, delay= 0):
    """
    Execute keyboard sequence.
    """
    key_sequence = spellbook[spell]
    for key in key_sequence:
        pyautogui.press(key)
        #time.sleep(delay)

def retrieve_spellbook():
    """
    Create dictionary mapping spells to keyboard sequences from spellbook.txt with entries of the form

    'name': 'key1', 'key2'

    """
    """
    Load spell commands from a text file.
    
    Format: 'spellname': 'key1', 'key2'
    
    Returns:
        Dictionary mapping spell names to list of keys
        e.g., {'lumos': ['f1', '1'], 'stupefy': ['f1', '2']}
    """
    spellbook = {}
    
    with open('spellbook.txt', 'r') as f:
        for line_num, line in enumerate(f, 1):
            line = line.strip()
            
            # Skip empty lines and comments
            if not line or line.startswith('#'):
                continue
            
            try:
                # Split on first colon
                spell_part, keys_part = line.split(':', 1)
                
                # Extract spell name (remove quotes and whitespace)
                spell_name = spell_part.strip().strip("'\"")
                
                # Extract keys (split by comma, remove quotes and whitespace)
                keys = [k.strip().strip("'\"") for k in keys_part.split(',')]
                
                spellbook[spell_name] = keys
                
            except ValueError:
                print(f"Warning: Skipping invalid line {line_num}: {line}")
    
    return spellbook

def extract_features(audio, sr=SR, feature_duration=4):
    """Extract MFCC features from audio."""
    # Pad/trim to consistent length
    if audio.ndim == 2:
        audio = audio.flatten() 
    target_length = sr * feature_duration
    if len(audio) < target_length:
        audio = np.pad(audio, (0, target_length - len(audio)))
    else:
        audio = audio[:target_length]
    
    # Extract MFCCs
    mfccs = librosa.feature.mfcc(y=audio.flatten(), sr=sr, n_mfcc=13)
    mfcc_mean = np.mean(mfccs, axis=1)
    mfcc_std = np.std(mfccs, axis=1)
    chroma = np.mean(librosa.feature.chroma_stft(y=audio, sr=sr), axis=1)
    spectral_contrast = np.mean(librosa.feature.spectral_contrast(y=audio, sr=sr), axis=1)
    
    return np.concatenate([mfcc_mean, mfcc_std, chroma, spectral_contrast]), audio

def recognize_spell(audio, model):
    """
    recognize spell given a model
    """
    features, audio = extract_features(audio)
    spell = model.predict([features])[0]
    confidence = model.predict_proba([features])[0].max()
    return spell, confidence

def collect_training_data(spell_names, samples_per_spell=50):
    """Collect training data for each spell."""
    
    X = []
    y = []
    spellaudio = []
    
    for spell in spell_names:
        print(f"\n=== Recording '{spell}' ===")
        print(f"Say '{spell}' {samples_per_spell} times")
        
        for i in range(samples_per_spell):

            print(f"\n{i+1}/{samples_per_spell} - Say '{spell}':")
            accepted = False
            while not accepted:

                audio = record_speech(silence_threshold=SILENCE_THRESHOLD, silence_duration=SILENCE_DURATION)
                sd.play(audio, SR)

                accept_or_reject = input('Accept?') # y or n
                if accept_or_reject == 'y':
                    print('accepted')
                    accepted = True
                    features, audio = extract_features(audio)
                    X.append(features)
                    y.append(spell)
                    spellaudio.append(audio)
                else:
                    print("try again")
    
    return np.array(X), np.array(y), np.array(spellaudio)

def augment_audio(audio, sr=SR):
    """
    Apply random augmentations to audio.
    Returns a list of augmented versions.
    """
    augmented_samples = []
    
    # Original
    augmented_samples.append(audio)
    
    # Time stretch variations
    augmented_samples.append(librosa.effects.time_stretch(audio, rate=0.9))
    augmented_samples.append(librosa.effects.time_stretch(audio, rate=1.1))
    
    # Pitch shift variations
    augmented_samples.append(librosa.effects.pitch_shift(audio, sr=sr, n_steps=1))
    augmented_samples.append(librosa.effects.pitch_shift(audio, sr=sr, n_steps=-1))
    augmented_samples.append(librosa.effects.pitch_shift(audio, sr=sr, n_steps=2))
    augmented_samples.append(librosa.effects.pitch_shift(audio, sr=sr, n_steps=-2))
    
    # Add noise variations
    for noise_level in [0.003, 0.005, 0.008]:
        noise = np.random.randn(len(audio))
        augmented_samples.append(audio + noise_level * noise)
    
    # Volume variations
    augmented_samples.append(audio * 0.8)  # Quieter
    augmented_samples.append(audio * 1.2)  # Louder
    
    # Combinations
    temp = librosa.effects.time_stretch(audio, rate=0.95)
    temp = librosa.effects.pitch_shift(temp, sr=sr, n_steps=1)
    augmented_samples.append(temp + 0.004 * np.random.randn(len(temp)))
    
    return augmented_samples