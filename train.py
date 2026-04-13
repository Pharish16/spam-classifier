import pandas as pd
import pickle
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB

# =========================
# 1. Load TSV file (FIXED)
# =========================
df = pd.read_csv(
    "data/spam.tsv",
    sep='\t',
    header=None,
    names=['label', 'text'],
    encoding='latin-1'
)

print("Dataset Loaded Successfully!\n")
print(df.head())

# =========================
# 2. Data Cleaning
# =========================
df.dropna(inplace=True)

# Convert labels (ham=0, spam=1)
df['label'] = df['label'].map({'ham': 0, 'spam': 1})

# Remove any invalid rows
df = df[df['label'].isin([0, 1])]

# =========================
# 3. Train Test Split
# =========================
X_train, X_test, y_train, y_test = train_test_split(
    df['text'], df['label'], test_size=0.2, random_state=42
)

# =========================
# 4. Text Vectorization
# =========================
vectorizer = TfidfVectorizer(stop_words='english')
X_train_vec = vectorizer.fit_transform(X_train)

# =========================
# 5. Train Model
# =========================
model = MultinomialNB()
model.fit(X_train_vec, y_train)

# =========================
# 6. Save Model
# =========================
pickle.dump(model, open("models/spam_model.pkl", "wb"))
pickle.dump(vectorizer, open("models/vectorizer.pkl", "wb"))

print("\n✅ Model trained successfully!")
print("📁 Files saved in models/ folder")
