from spellcasting import collect_training_data, retrieve_spellbook
import pickle
import sys

# take as command line input
dataset_name, samples_per_spell = sys.argv[1:]

# Collect data
spellbook = retrieve_spellbook()
spells = list(spellbook.keys())
X, y = collect_training_data(spells, dataset_name, samples_per_spell=samples_per_spell)