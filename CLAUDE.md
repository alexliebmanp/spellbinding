# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

Spellbinding is a real-time voice-actuated spell casting system for Hogwarts Legacy. It uses a Random Forest classifier on audio features (MFCC, chroma, spectral contrast) to recognize spoken spell names and converts them to keyboard inputs via PyAutoGUI.

Training data is stored externally: https://drive.google.com/drive/u/0/folders/12F-I5NPzRxb1sKFC5h2eCF-XEcwfUxqM

## Commands

```bash
# Collect training data (records 50 samples per spell)
python collect_data.py <dataset_name>

# Train model
python training.py <model_name> <dataset_name>

# Run spell casting
python main.py <model_name>

# Example workflow
python collect_data.py my_spells
python training.py mymodel my_spells
python main.py mymodel
```

## Architecture

### Core Files
- **main.py** - Main runtime loop: listens for audio, predicts spells, executes keyboard macros
- **spellcasting.py** - Core module with audio recording, feature extraction, ML prediction, and spell execution
- **training.py** - Trains RandomForestClassifier on extracted audio features
- **collect_data.py** - Interactive data collection with verification prompts
- **spellbook.txt** - Spell-to-keyboard mapping configuration

### Data Flow
```
Audio Input → Silence Detection → Feature Extraction → Random Forest → Keyboard Output
                                  (MFCC/chroma/spectral)
```

### Key Constants (in main.py and spellcasting.py)
- `SR = 16000` - Sample rate
- `SILENCE_THRESHOLD = 0.02` - RMS threshold for voice activity
- `CONFIDENCE_THRESHOLD = 0.1` - Minimum prediction confidence to execute
- Audio is padded/trimmed to 4 seconds for feature extraction

### Data Storage
- `data/*.pkl` - Training features and labels
- `data/*_audio.pkl` - Raw audio with labels
- `models/*.pkl` - Trained scikit-learn models
- `literature/` - Research papers on streaming audio models (Conformer, RNN-T, Whisper, etc.)

## Spellbook Format

The `spellbook.txt` file maps spell names to key sequences:
```
'spell_name': 'key1', 'key2', ...
```
Lines starting with `#` are ignored (commented out spells).
