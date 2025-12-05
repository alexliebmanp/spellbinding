from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
import numpy as np
import pickle
import sys

# take command line input
model_name, dataset_name = sys.argv[1:]

# retrieve data
with open(f'data/{dataset_name}.pkl', 'rb') as f:
    X, y = pickle.load(f)

#priority_spells = ['accio', 'levioso', 'incendio', 'expelliarmus', 'depulso', 'confringo', 'glacius', 'arresto momentum']
#mask = np.isin(y, priority_spells)
#X = X[mask]
#y = y[mask]

# Train
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)
clf = RandomForestClassifier(n_estimators=100, random_state=42)
clf.fit(X_train, y_train)

# Evaluate
accuracy = clf.score(X_test, y_test)
print(f"\nAccuracy: {accuracy*100:.1f}%")

# Save model
with open(f'models/{model_name}.pkl', 'wb') as f:
    pickle.dump(clf, f)