import pickle
from sklearn.ensemble import RandomForestClassifier
import pandas as pd

# Load dataset
data = pd.read_csv("C:/Users/nares/Downloads/diabetis.csv")
X = data.drop('Outcome', axis=1)
y = data['Outcome']

# Train model
model = RandomForestClassifier()
model.fit(X, y)

# Save the trained model as a pickle file
with open('diabetes_model.pkl', 'wb') as f:
    pickle.dump(model, f)

print("Model trained and saved as diabetes_model.pkl")

