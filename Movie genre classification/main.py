import os
import pandas as pd
import string
import nltk
from nltk.corpus import stopwords
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import classification_report
from tabulate import tabulate

nltk.download('stopwords')
stop_words = set(stopwords.words("english"))

data_folder = "data"
all_data = []

for file in os.listdir(data_folder):
    if file.endswith(".txt"):
        with open(os.path.join(data_folder, file), "r", encoding="utf-8") as f:
            for line in f:
                parts = line.strip().split(":::")
                if len(parts) == 4:
                    _, title, genre, plot = parts
                    if genre and plot:
                        all_data.append([title.strip(), genre.strip(), plot.strip()])

df = pd.DataFrame(all_data, columns=["title", "genre", "plot"])
print("Loaded samples:", len(df))

df = df.sample(10000, random_state=42).reset_index(drop=True)

# Text cleaning function
def clean_text(text):
    text = text.lower()
    text = ''.join([c for c in text if c not in string.punctuation])
    words = text.split()
    words = [word for word in words if word not in stop_words]
    return ' '.join(words)

df["clean_plot"] = df["plot"].apply(clean_text)

# Encode genre
le = LabelEncoder()
y = le.fit_transform(df["genre"])

vectorizer = TfidfVectorizer(max_features=2000)
X = vectorizer.fit_transform(df["clean_plot"])

# Train/test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train model
model = MultinomialNB()
model.fit(X_train, y_train)

# Predict
y_pred = model.predict(X_test)

# Evaluation
print("\nClassification Report:\n")
print(classification_report(y_test, y_pred, target_names=le.classes_))

sample_df = df.sample(10, random_state=42).copy()
sample_df["plot"] = sample_df["plot"].apply(lambda x: x[:150] + "..." if len(x) > 150 else x)

sample_df["predicted_genre"] = le.inverse_transform(model.predict(vectorizer.transform(sample_df["clean_plot"])))

display_df = sample_df[["title", "genre", "predicted_genre", "plot"]].rename(columns={
    "title": "Title",
    "genre": "Actual Genre",
    "predicted_genre": "Predicted Genre",
    "plot": "Plot Summary"
})

print("\nPredictions on Sample Movies:\n")
print(tabulate(display_df, headers="keys", tablefmt="grid"))













