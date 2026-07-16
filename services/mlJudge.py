import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error,r2_score


class DebateRegressionJudge:
    def __init__(self):
        self.model = None 
        
    def extract_NLP_features(self, text):
        """
        Machine Learning models require NUMBERS, not text.
        Convert the raw text into mathematical features.
        """

        # Total number of words and split text 
        if not text:
         text = ""
        words = text.split()
        word_count = len(words)

        # Unique words
        unique_words = len(set(words))

        # Complexity Score = Unique Words / Total Words
        if word_count > 0:
            complexity_score = unique_words / word_count
        else:
            complexity_score = 0

        # simple sentiment calculation
        positive_words = [
            "good", "great", "excellent", "strong", "success",
            "benefit", "positive", "better", "effective", "help"
        ]

        negative_words = [
            "bad", "poor", "failure", "weak", "negative",
            "problem", "harm", "worse", "danger", "risk"
        ]

        sentiment = 0

        for word in words:
            word = word.lower().strip(".,!?")

            if word in positive_words:
                sentiment += 1
            elif word in negative_words:
                sentiment -= 1

        return {
            "word_count": word_count,
            "complexity_score": complexity_score,
            "sentiment": sentiment
        }

    def train_model(self, dataset_path):
        """
        Trains the Regression Model to score debates perfectly based on human data.
        """
        print(f"Loading dataset from {dataset_path}...")
        df=pd.read_csv(dataset_path)#load the dataset
        #data inspection and cleaning
        print(df.head()) 
        print(df.info()) 
        print(df.isnull().sum())
        df.fillna(df.mean(numeric_only=True),inplace=True)
        print(df.duplicated().sum())
        df.drop_duplicates(inplace=True)
        print(df.describe())

        #dividing features and target
        X=df.drop('human_persuasiveness_score',axis=1)
        Y=df['human_persuasiveness_score']
        X_train,X_test,Y_train,Y_test=train_test_split(X,Y,test_size=0.2,random_state=42)
        
        self.model = RandomForestRegressor(random_state=42)

        #training data on model
        self.model.fit(X_train, Y_train)

        #prediction of data
        Y_pred = self.model.predict(X_test)

        #returning mse and r2_scores
        mse = mean_squared_error(Y_test, Y_pred)
        r2 = r2_score(Y_test, Y_pred)

        print("Model Trained!")

        #return mse and r2_score to flask API
        return {"mse": mse, "r2_score": r2} 

    def predict_score(self, text):
        """
        This is called live during the AI debate to judge the LLM's argument.
        """
        if self.model is None:
            raise Exception("Model is not trained yet!")
        
        #extracting features 
        features=self.extract_NLP_features(text) 

        #convert features into the required input shape
        features_vector=[[
            features["word_count"],
            features["complexity_score"],
            features["sentiment"]
        ]]
        
        #doing prediction
        score=self.model.predict(features_vector)
    
        #returning the predicted score
        return float(score[0]) 
