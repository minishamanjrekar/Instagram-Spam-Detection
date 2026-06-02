import pandas as pd
import nltk
import gradio as gr

from nltk.corpus import stopwords
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

# Download stopwords
nltk.download('stopwords')

# Load dataset
df = pd.read_csv("spam_dataset.csv")

# Text cleaning
def clean_text(text):

    text = str(text).lower()

    words = text.split()

    stop_words = set(stopwords.words('english'))

    words = [
        word for word in words
        if word.isalnum() and word not in stop_words
    ]

    return " ".join(words)

# Preprocess
df["clean_comment"] = df["comment"].apply(clean_text)

# TF-IDF + N-Gram
vectorizer = TfidfVectorizer(
    ngram_range=(1, 2)
)

X = vectorizer.fit_transform(df["clean_comment"])
y = df["label"]

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# Train model
model = LogisticRegression()
model.fit(X_train, y_train)

# Accuracy
pred = model.predict(X_test)
accuracy = accuracy_score(y_test, pred)

print(f"\nModel Accuracy: {accuracy:.2f}\n")

# Prediction function
def detect_spam(comment):

    cleaned = clean_text(comment)

    transformed = vectorizer.transform([cleaned])

    prediction = model.predict(transformed)[0]

    if prediction == "spam":

        return """
🚨 SPAM DETECTED

Possible Reasons:
• Promotional Content
• Scam Message
• Suspicious Marketing
• Bot Activity

Recommendation:
Avoid clicking unknown links.
"""

    else:

        return """
✅ NOT SPAM

Comment appears genuine and safe.
"""

# Gradio UI
interface = gr.Interface(
    fn=detect_spam,
    inputs=gr.Textbox(
        lines=2,
        placeholder="Enter Instagram comment here..."
    ),
    outputs="text",
    title="AI-Powered Instagram Spam Detector",
    description="""
Detect spam Instagram comments using NLP, N-Gram and Machine Learning.
"""
)

# Launch
interface.launch()