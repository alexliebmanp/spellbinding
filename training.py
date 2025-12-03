from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
import pickle
import sys

# take command line input
model_name, dataset_name = sys.argv[1:]

# retrieve data
with open(f'data/{dataset_name}.pkl', 'rb') as f:
    X, y = pickle.load(f)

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