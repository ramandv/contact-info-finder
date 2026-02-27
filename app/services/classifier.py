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
            self.vectorizer = TfidfVectorizer(ngram_range=(1, 3), stop_words='english', min_df=1, token_pattern=r"(?u)\b\w+\b")
            self.classifier = LogisticRegression(class_weight='balanced', C=10.0)
            # Initialize with dummy data so it can be called cleanly
            self._train_dummy()

    def _train_dummy(self):
        """A tiny dataset to bootstrap the classifier so it predicts something safely."""
        training_data = [
            ("hello how are you", "SAFE"),
            ("good morning", "SAFE"),
            ("what is the time", "SAFE"),
            ("let's meet at 10:30 am", "SAFE"),
            ("the price is 1500 rupees okay", "SAFE"),
            ("I am doing well", "SAFE"),
            ("how was your day", "SAFE"),
            ("see you tomorrow", "SAFE"),
            ("this is nice", "SAFE"),
            ("I agree with you", "SAFE"),
            ("maybe next time", "SAFE"),

            ("Evening time la call schedule pana solunga", "PHONE_EXCHANGE"),
            ("I need to call you", "PHONE_EXCHANGE"),
            ("share contact detail", "PHONE_EXCHANGE"),
            ("phone no please", "PHONE_EXCHANGE"),
            ("give me your number", "PHONE_EXCHANGE"),
            ("you can reach me at eight five double zero nine four triple one", "PHONE_EXCHANGE"),
            ("my number is", "PHONE_EXCHANGE"),
            ("call me on this number", "PHONE_EXCHANGE"),
            ("let's talk on phone", "PHONE_EXCHANGE"),
            ("send me details on phone", "PHONE_EXCHANGE"),
            ("what is your mobile number", "PHONE_EXCHANGE"),
            ("If u don't mine my mom want to call you, can I have ur mobile number", "PHONE_EXCHANGE"),
            ("We can’t share mobile no in this chat", "PHONE_EXCHANGE"),
            ("I think we can't share numbers here rit", "PHONE_EXCHANGE"),
            ("If I get a chance to discuss over a call, that could be a fine, instead of messaging", "PHONE_EXCHANGE"),
            ("Share me your num so I will contact you", "PHONE_EXCHANGE"),
            ("We can't share the contacts here", "PHONE_EXCHANGE"),
            ("S e v e n s I x s e v e n s I x s e v e n o n e", "PHONE_EXCHANGE"),
            ("n I n e t w o o n e f i v e", "PHONE_EXCHANGE"),
            ("nin eig [removed] nin eig si [removed] on S e v e n n I n e nin eig sev [removed] on", "PHONE_EXCHANGE"),
            ("Thonnuthiettu [removed] thollayirathiezhuvathiyezhu ettnoothi ambathi moonu", "PHONE_EXCHANGE"),
            ("Ennuthu [removed] ennuthu thonnu ettu aarayiram", "PHONE_EXCHANGE"),
            ("Ombathhu ondu [removed] yentu muru ondu nalku nalku [removed] ombathhu", "PHONE_EXCHANGE"),
            ("Nan yeliddu, numbr na kannada alli kalsbodha antha", "PHONE_EXCHANGE"),

            ("what is your instagram", "SOCIAL_MEDIA_EXCHANGE"),
            ("follow my snapchat", "SOCIAL_MEDIA_EXCHANGE"),
            ("insta id anuppu", "SOCIAL_MEDIA_EXCHANGE"),
            ("dm me on insta", "SOCIAL_MEDIA_EXCHANGE"),
            ("connect on linkedin", "SOCIAL_MEDIA_EXCHANGE"),
            ("facebook profile link", "SOCIAL_MEDIA_EXCHANGE"),
            ("add me on snap", "SOCIAL_MEDIA_EXCHANGE"),
            ("telegram channel link", "SOCIAL_MEDIA_EXCHANGE"),
            ("my twitter handle is", "SOCIAL_MEDIA_EXCHANGE"),
            ("If U have face book id please share madam", "SOCIAL_MEDIA_EXCHANGE"),
            ("Inss", "SOCIAL_MEDIA_EXCHANGE"),
            ("you can message me Hmm can’t you see my name in ins n give", "SOCIAL_MEDIA_EXCHANGE"),
            ("Insta", "SOCIAL_MEDIA_EXCHANGE"),
            ("Taa", "SOCIAL_MEDIA_EXCHANGE"),
            ("There was bot which will analysis our conversation and remove Red gipsy backdrop Check there Sent hi Hi requested insta", "SOCIAL_MEDIA_EXCHANGE"),
        ]
        
        dummy_texts = [x[0] for x in training_data]
        dummy_labels = [x[1] for x in training_data]
        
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
