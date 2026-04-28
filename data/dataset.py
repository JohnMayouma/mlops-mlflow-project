import pandas as pd
from sklearn.model_selection import train_test_split

def load_data():
    # Load the Netflix dataset
    df = pd.read_csv("data/NetFlix_enriched_150k.csv")
    
    # Formulate a classification task: Predict if a title is 'TV-MA' (Mature Audience)
    # This acts as a proxy for recommendation filtering.
    df = df.dropna(subset=['rating', 'type', 'release_year', 'duration'])
    
    # Sample 10,000 rows to ensure SVM and models train quickly
    df = df.sample(10000, random_state=42)
    
    X = df[['type', 'release_year', 'duration']]
    y = (df['rating'] == 'TV-MA').astype(int)
    
    # Convert categorical 'type' to numeric using one-hot encoding
    X = pd.get_dummies(X, columns=['type'], drop_first=True)
    
    return train_test_split(X, y, test_size=0.2, random_state=42)