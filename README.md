# Phishing-Email-Detection-Model
import pandas as pd
import re
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
import seaborn as sns
import matplotlib.pyplot as plt

# 1. Load Dataset - Kaggle se "Phishing Email Dataset" download kar lo
# Columns: text, label -> label: 0=Safe, 1=Phishing
def load_data():
    # Example: apna CSV yaha daalo
    df = pd.read_csv("phishing_emails.csv") 
    return df

# 2. Feature Extraction: URLs, Keywords, Text
def extract_features(text):
    features = {}
    
    # URL count
    features['url_count'] = len(re.findall(r'http[s]?://', text))
    
    # Suspicious keywords
    phishing_keywords = ['verify', 'account', 'password', 'login', 'urgent', 'click', 'bank', 'lottery', 'winner']
    features['keyword_count'] = sum(1 for word in phishing_keywords if word in text.lower())
    
    # Exclamation and $ signs
    features['exclamation_count'] = text.count('!')
    features['dollar_count'] = text.count('$')
    
    return features

def main():
    print("=== Phishing Email Detection Model ===")
    df = load_data()
    
    # Extract custom features
    df['url_count'] = df['text'].apply(lambda x: len(re.findall(r'http[s]?://', x)))
    df['keyword_count'] = df['text'].apply(lambda x: sum(1 for word in ['verify','account','password','urgent'] if word in x.lower()))
    
    # Text vectorization using TF-IDF
    tfidf = TfidfVectorizer(stop_words='english', max_features=3000)
    X_text = tfidf.fit_transform(df['text'])
    
    # Combine TF-IDF with custom features
    X_custom = df[['url_count', 'keyword_count']].values
    from scipy.sparse import hstack
    X = hstack([X_text, X_custom])
    
    y = df['label'] # 0 = Safe, 1 = Phishing
    
    # 3. Train-Test Split
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # 4. Train Model
    model = MultinomialNB()
    model.fit(X_train, y_train)
    
    # 5. Predictions
    y_pred = model.predict(X_test)
    
    # 6. Display Accuracy and Confusion Matrix
    accuracy = accuracy_score(y_test, y_pred)
    print(f"\n Model Accuracy: {accuracy*100:.2f}%")
    
    print("\n Classification Report:")
    print(classification_report(y_test, y_pred, target_names=['Safe', 'Phishing']))
    
    cm = confusion_matrix(y_test, y_pred)
    print("\n Confusion Matrix:")
    print(cm)
    
    # Plot confusion matrix
    sns.heatmap(cm, an not=True, fmt='d', cmap='Blues', xticklabels =['Safe','Phishing'], yticklabels =['Safe','Phishing'])
    plt.xlabel('Predicted')
    plt.ylabel('Actual')
    plt.title('Confusion Matrix')
    plt.show()
    
    # 7. Test on new email
    print("\n--- Test New Email ---")
    new_email = input("Enter email text: ")
    new_tfidf = tfidf.transform([new_email])
    new_custom = [[len(re.findall(r'http[s]?://', new_email)), 
                   sum(1 for word in ['verify','account','password','urgent'] if word in new_email.lower())]]
    new_X = hstack([new_tfidf, new_custom])
    prediction = model.predict(new_X)[0]
    
    result = "Phishing ⚠️" if prediction == 1 else "Safe ✅"
    print(f"Prediction: {result}")

if __name__ == "__main__":
    main()
