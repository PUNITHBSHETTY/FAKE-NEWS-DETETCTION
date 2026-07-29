import pandas as pd
import re
import nltk
import matplotlib.pyplot as plt

from nltk.corpus import stopwords
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split

# Models
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier

# Evaluation
from sklearn.metrics import accuracy_score

nltk.download("stopwords")

print("="*60)
print("AI POWERED FAKE NEWS DETECTION SYSTEM")
print("="*60)

fake_data = pd.read_csv("DATASET/Fake.csv")
true_data = pd.read_csv("DATASET/True.csv")

fake_data["label"] = 0
true_data["label"] = 1

news_data = pd.concat([fake_data, true_data], ignore_index=True)

news_data = news_data.sample(frac=1, random_state=42).reset_index(drop=True)

print("Dataset Loaded Successfully")
print("Total Records :", len(news_data))

stop_words = set(stopwords.words("english"))

def clean_text(text):
    text = str(text).lower()
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    words = text.split()
    words = [word for word in words if word not in stop_words]
    return " ".join(words)

news_data["clean_text"] = news_data["text"].apply(clean_text)

print("Text Cleaning Completed")

vectorizer = TfidfVectorizer(max_features=5000)

X = vectorizer.fit_transform(news_data["clean_text"])
y = news_data["label"]

print("TF-IDF Completed")

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)

print("Dataset Split Completed")

def evaluate_model(model_name, model):

    print("\n" + "="*50)
    print(model_name)
    print("="*50)

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)

    print("Accuracy :", round(accuracy*100,2), "%")

    return accuracy

logistic_accuracy = evaluate_model(
    "Logistic Regression",
    LogisticRegression(max_iter=1000)
)

knn_accuracy = evaluate_model(
    "KNN",
    KNeighborsClassifier(n_neighbors=5)
)

random_forest_model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

random_forest_accuracy = evaluate_model(
    "Random Forest",
    random_forest_model
)

neural_network_accuracy = evaluate_model(
    "Neural Network",
    MLPClassifier(
        hidden_layer_sizes=(100,),
        max_iter=300,
        random_state=42
    )
)

print("\nAll Models Trained Successfully!")

print("\n")
print("="*65)
print("MODEL COMPARISON")
print("="*65)

print(f"{'Model':30}{'Accuracy'}")
print("-"*65)

print(f"{'Logistic Regression':30}{round(logistic_accuracy*100,2)} %")
print(f"{'KNN':30}{round(knn_accuracy*100,2)} %")
print(f"{'Random Forest':30}{round(random_forest_accuracy*100,2)} %")
print(f"{'Neural Network':30}{round(neural_network_accuracy*100,2)} %")

print("="*65)

results = {
    "Logistic Regression": logistic_accuracy,
    "KNN": knn_accuracy,
    "Random Forest": random_forest_accuracy,
    "Neural Network": neural_network_accuracy
}

best_model = max(results, key=results.get)

print("\n🏆 BEST MODEL :", best_model)
print("Accuracy :", round(results[best_model]*100,2), "%")

# ==========================
# Accuracy Comparison Graph
# ==========================

models = [
    "Logistic\nRegression",
    "KNN",
    "Random\nForest",
    "Neural\nNetwork"
]

accuracy = [
    round(logistic_accuracy * 100, 2),
    round(knn_accuracy * 100, 2),
    round(random_forest_accuracy * 100, 2),
    round(neural_network_accuracy * 100, 2)
]

plt.figure(figsize=(8,5))

bars = plt.bar(models, accuracy)

plt.title("Accuracy Comparison of Machine Learning Models")
plt.xlabel("Models")
plt.ylabel("Accuracy (%)")
plt.ylim(60,100)

for bar, value in zip(bars, accuracy):
    plt.text(
        bar.get_x() + bar.get_width()/2,
        value + 0.3,
        f"{value:.2f}%",
        ha="center"
    )

plt.savefig("accuracy_graph.png", dpi=300, bbox_inches="tight")
plt.show()

print("\nProject Completed Successfully!")

print("\n" + "="*60)
print("PREDICT FAKE OR TRUE NEWS")
print("="*60)

user_news = input("\nEnter a News Article:\n\n")

cleaned_news = clean_text(user_news)

news_vector = vectorizer.transform([cleaned_news])

prediction = random_forest_model.predict(news_vector)

print("\nPrediction Result")
print("-"*30)

if prediction[0] == 0:
    print("❌ FAKE NEWS")
else:
    print("✅ TRUE NEWS")