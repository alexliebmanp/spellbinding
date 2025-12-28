import sounddevice as sd
import numpy as np
import time
import pyautogui
from spellcasting import record_speech, retrieve_spellbook, cast_spell, recognize_spell
import sys
import pickle

print("Spell casting ready!")
print("Game should be in focus...")

SR = 16000
SILENCE_THRESHOLD = 0.02
SILENCE_DURATION = 0.25
CONFIDENCE_THRESHOLD = 0.95
MIN_AUDIO_LENGTH = 0.5
DEBUG = True # print things
SAVEDATA = False # save audio and features for future analysis

# load model from command line input
model_name = sys.argv[1]
with open(f'models/{model_name}.pkl', 'rb') as f:
    model = pickle.load(f)

if SAVEDATA:
    dataset_name = sys.argv[2]

spellbook = retrieve_spellbook()
audio_files = []
while True:

    # Record
    audio = record_speech(silence_threshold=SILENCE_THRESHOLD, silence_duration=SILENCE_DURATION)
    
    if len(audio)/SR > MIN_AUDIO_LENGTH:
        # Recognize
        spell, confidence = recognize_spell(audio, model)
        
        if confidence > CONFIDENCE_THRESHOLD:  # Only if confident
            cast_spell(spell, spellbook)
            if DEBUG:
                print(f"Recognized: {spell} ({confidence:.2f})")
                #print(f"✨ Casting {spell}!")
                
        else:
            if DEBUG:
                #print(f"Unsure: {spell} ({confidence:.2f}) - ignoring")
                print(f"⚠️  Unclear (confidence {confidence:.2f} < {CONFIDENCE_THRESHOLD:.2f})")

        if SAVEDATA:
            audio_files.append(audio)
            with open(f'data/{dataset_name}.pkl', 'wb') as f:
                pickle.dump(audio_files, f)
