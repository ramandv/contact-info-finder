import os
import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

class SimpleClassifier:
    def __init__(self, model_path="model_data", threshold=0.75):
        self.model_path = model_path
        self.threshold = threshold
        self.vectorizer = None
        self.classifier = None
        
        self.vectorizer_file = os.path.join(model_path, "vectorizer.joblib")
        self.model_file = os.path.join(model_path, "classifier.joblib")
        
        self._load_or_initialize()

    def _load_or_initialize(self):
        """Loads models if they exist, else initializes empty structures."""
        if os.path.exists(self.vectorizer_file) and os.path.exists(self.model_file):
            self.vectorizer = joblib.load(self.vectorizer_file)
            self.classifier = joblib.load(self.model_file)
        else:
            self.vectorizer = TfidfVectorizer(ngram_range=(1, 2), stop_words='english')
            self.classifier = LogisticRegression(class_weight='balanced', C=10.0)
            # Initialize with dummy data so it can be called cleanly
            self._train_dummy()

    def _train_dummy(self):
        """A tiny dataset to bootstrap the classifier so it predicts something safely."""
        dummy_texts = [
            # Safe / Small Talk
            "hello how are you", "good morning", "what is the time",
            "let's meet at 10:30 am", "the price is 1500 rupees okay",
            "I am doing well", "how was your day", "see you tomorrow",
            "this is nice", "I agree with you", "maybe next time",
            
            # Phone Exchange Intents
            "I need to call you", "share contact detail", "phone no please", "give me your number",
            "you can reach me at eight five double zero nine four triple one",
            "my number is", "call me on this number", "let's talk on phone",
            "send me details on phone", "what is your mobile number",
            
            # Social Media Exchanges
            "what is your instagram", "follow my snapchat", "insta id anuppu",
            "dm me on insta", "connect on linkedin", "facebook profile link",
            "add me on snap", "telegram channel link", "my twitter handle is"
        ]
        
        dummy_labels = [
            "SAFE", "SAFE", "SAFE", "SAFE", "SAFE", "SAFE", "SAFE", "SAFE", "SAFE", "SAFE", "SAFE",
            "PHONE_EXCHANGE", "PHONE_EXCHANGE", "PHONE_EXCHANGE", "PHONE_EXCHANGE", "PHONE_EXCHANGE", "PHONE_EXCHANGE", "PHONE_EXCHANGE", "PHONE_EXCHANGE", "PHONE_EXCHANGE", "PHONE_EXCHANGE",
            "SOCIAL_MEDIA_EXCHANGE", "SOCIAL_MEDIA_EXCHANGE", "SOCIAL_MEDIA_EXCHANGE", "SOCIAL_MEDIA_EXCHANGE", "SOCIAL_MEDIA_EXCHANGE", "SOCIAL_MEDIA_EXCHANGE", "SOCIAL_MEDIA_EXCHANGE", "SOCIAL_MEDIA_EXCHANGE", "SOCIAL_MEDIA_EXCHANGE"
        ]
        
        X = self.vectorizer.fit_transform(dummy_texts)
        self.classifier.fit(X, dummy_labels)
        
        os.makedirs(self.model_path, exist_ok=True)
        joblib.dump(self.vectorizer, self.vectorizer_file)
        joblib.dump(self.classifier, self.model_file)

    def train(self, texts, labels):
        """Allows retraining with new labeled data."""
        X = self.vectorizer.fit_transform(texts)
        self.classifier.fit(X, labels)
        
        os.makedirs(self.model_path, exist_ok=True)
        joblib.dump(self.vectorizer, self.vectorizer_file)
        joblib.dump(self.classifier, self.model_file)

    def predict(self, conversation_text):
        """
        Predicts intent and confidence.
        If max confidence < threshold, returns SAFE (No Exchange).
        """
        X = self.vectorizer.transform([conversation_text])
        probabilities = self.classifier.predict_proba(X)[0]
        
        classes = self.classifier.classes_
        max_idx = probabilities.argmax()
        
        predicted_intent = classes[max_idx]
        confidence = probabilities[max_idx]
        
        # Threshold logic
        # If the highest probability class is not an exchange, or if the confidence is low, we classify as SAFE.
        # Ensure our SAFE confidence numbers reflect being truly unconcerned (< 0.5).
        if confidence < self.threshold or predicted_intent == "SAFE":
            # Map the confidence score to be definitively <= 0.49 for SAFE results
            safe_confidence = min(0.49, 1.0 - float(confidence)) if predicted_intent != "SAFE" else min(0.49, float(confidence))
            return {
                "predicted_intent": "NO_EXCHANGE",  # Normalized safe output
                "confidence": round(safe_confidence, 2)
            }
            
        return {
            "predicted_intent": predicted_intent,
            "confidence": round(float(confidence), 2)
        }
