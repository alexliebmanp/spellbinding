from spellcasting import collect_training_data, retrieve_spellbook
import pickle
import sys

# take as command line input
dataset_name = sys.argv[1]

# Collect data
spellbook = retrieve_spellbook()
spells = list(spellbook.keys())
X, y, spellaudio = collect_training_data(spells, samples_per_spell=50)
data = [X, y]
spellaudio_data = [spellaudio, y]

# Save data
with open(f'data/{dataset_name}.pkl', 'wb') as f:
    pickle.dump(data, f)
with open(f'data/{dataset_name}_audio.pkl', 'wb') as f:
    pickle.dump(spellaudio_data, f)