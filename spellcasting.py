
import sounddevice as sd
import numpy as np
import time
import pyautogui
import librosa
import pickle

SR = 16000
SILENCE_THRESHOLD = 0.02
SILENCE_DURATION = 0.25
MIN_AUDIO_LENGTH = 0.5
sd.default.samplerate = SR
pyautogui.PAUSE = 0
pyautogui.FAILSAFE = False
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
        if key!='':
            pyautogui.press(key)
            #time.sleep(delay)
        else:
            print(f'{spell} not registered in spellbook')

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

def collect_training_data(spell_names, dataset_name, samples_per_spell=50, check_audio=False):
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

                if check_audio:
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

                else:
                    if len(audio)/SR > MIN_AUDIO_LENGTH:
                        features, audio = extract_features(audio)
                        X.append(features)
                        y.append(spell)
                        spellaudio.append(audio)
                        accepted = True

                # Save data
                with open(f'data/{dataset_name}.pkl', 'wb') as f:
                    pickle.dump([X, y], f)
                with open(f'data/{dataset_name}_audio.pkl', 'wb') as f:
                    pickle.dump([spellaudio, y], f)
    
    return np.array(X), np.array(y), np.array(spellaudio)

def label_audio_files(audio_files, model, dataset_name):
    """
    Interactive labeling of audio files.
    
    Args:
        audio_files: List of audio numpy arrays
        model: Trained classifier
        dataset_name: name to use for saving labeled audio
    
    Returns:
        labeled_audio, labels
    """

    spell_list = list(retrieve_spellbook().keys())

    # Start with existing data if provided
    labeled_audio = []
    features_list = []
    labels = []
    
    print(f"\n{'='*60}")
    print("INTERACTIVE AUDIO LABELING")
    print(f"{'='*60}")
    print(f"\nAvailable spells: {', '.join(spell_list)}")
    print("\nCommands:")
    print("  'y' or Enter = Accept prediction")
    print("  'n' = Reject and provide correct label")
    print("  'p' = Play audio again")
    print("  's' = Skip this sample")
    print("  'q' = Quit and save")
    print(f"{'='*60}\n")
    
    for i, audio in enumerate(audio_files):
        print(f"\n--- Sample {i+1}/{len(audio_files)} ---")
        
        # Play audio
        #print("Playing audio...")
        sd.play(audio, 16000)
        sd.wait()
        
        # Get model prediction
        features, audio_padded = extract_features(audio)
        predicted_spell = model.predict([features])[0]
        confidence = model.predict_proba([features])[0].max()
        
        while True:
            choice = input(f"\nAccept '{predicted_spell}'? (y/n/p/s/q): ").strip().lower()
            
            if choice in ['y', '']:
                # Accept prediction
                labeled_audio.append(audio_padded)
                labels.append(predicted_spell)
                features_list.append(features)
                #print(f"✓ Labeled as '{predicted_spell}'")
                break
            
            elif choice == 'n':
                # Reject - ask for correct label
                #print(f"\nAvailable spells:")
                #for j, spell in enumerate(spell_list, 1):
                #    print(f"  {j}. {spell}")
                
                while True:
                    correct = input("Enter spell name or number: ").strip()
        
                    # Check if it's a valid spell name
                    if correct in spell_list:
                        correct_spell = correct
                        break
                    else:
                        #print("Invalid spell! Try again.")
                        pass
                
                labeled_audio.append(audio_padded)
                labels.append(correct_spell)
                features_list.append(features)
                print(f"✓ Labeled as '{correct_spell}'")
                break
            
            elif choice == 'p':
                # Play again
                #print("Playing audio...")
                sd.play(audio, 16000)
                sd.wait()
            
            elif choice == 's':
                # Skip
                #print("⊗ Skipped")
                break
            
            elif choice == 'q':
                # Quit
                #print("\nQuitting...")
                return labeled_audio, labels
            
            else:
                pass
                #print("Invalid choice!")

        with open(f'data/{dataset_name}.pkl', 'wb') as f:
            pickle.dump([features_list, labels], f)
        with open(f'data/{dataset_name}_audio.pkl', 'wb') as f:
            pickle.dump([labeled_audio, labels], f)
    
    print(f"\n✓ Labeled {len(labels)} samples total")
    return labeled_audio, labels