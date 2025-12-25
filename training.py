from spellcasting import retrieve_spellbook
from spellmodels import randomForest, CNN
import sys

# take command line input
model_name, model_type, dataset_name = sys.argv[1:]

if model_type == 'randomForest':
    model = randomForest(model_name, dataset_name)
if model_type == 'CNN':
    model = CNN(model_name, dataset_name)