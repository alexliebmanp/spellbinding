import sounddevice as sd
import numpy as np
import time
import pyautogui
from spellcasting import record_speech, retrieve_spellbook, cast_spell, recognize_spell
import sys
import pickle

print("Spell casting ready!")
print("Game should be in focus...")

SILENCE_THRESHOLD = 0.02
SILENCE_DURATION = 0.25
CONFIDENCE_THRESHOLD = 0.95
DEBUG = True # print things

# load model from command line input
model_name = sys.argv[1]
with open(f'models/{model_name}.pkl', 'rb') as f:
    model = pickle.load(f)

spellbook = retrieve_spellbook()
while True:
    # Record
    audio = record_speech(silence_threshold=SILENCE_THRESHOLD, silence_duration=SILENCE_DURATION)
    
    if len(audio) > 0:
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
