# Data ingestion & feature engineering pipeline
"""
Data preprocessing module tailored for the UCI Student Success dataset.
"""
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

class DataPreprocessor:
    """Encapsulates data ingestion, feature selection, and scaling for EduRisk."""
    
    def __init__(self, filepath: str = 'data/student_data.csv'):
        self.filepath = filepath
        self.scaler = StandardScaler()

    def load_and_preprocess(self):
        try:
            # Note: UCI dataset uses semicolon (;) delimiter
            df = pd.read_csv(self.filepath, sep=';')
        except Exception as e:
            raise FileNotFoundError(f"Could not load dataset from {self.filepath}: {e}")

        # Drop any missing values
        df = df.dropna()

        # Map target column to binary: 1 for Dropout, 0 for Graduate/Enrolled
        df['dropout'] = df['Target'].apply(lambda x: 1 if str(x).strip() == 'Dropout' else 0)

        # Select relevant features from the UCI dataset
        feature_cols = [
            'Admission grade', 
            'Tuition fees up to date', 
            'Curricular units 1st sem (grade)', 
            'Curricular units 2nd sem (grade)', 
            'Age at enrollment'
        ]
        target_col = 'dropout'

        X = df[feature_cols]
        y = df[target_col]

        # Stratified train-test split
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        
        # Scale numerical features
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)

        return X_train_scaled, X_test_scaled, y_train, y_test