from .rule_engine import RuleEngine
from .classifier import SimpleClassifier

class ContactDetector:
    def __init__(self, model_path="model_data", classifier_threshold=0.75):
        """
        Initializes the Hybrid Contact Exchange Detection Module.
        Loads the rule engine and the ML classifier into memory.
        """
        self.rule_engine = RuleEngine()
        self.classifier = SimpleClassifier(model_path=model_path, threshold=classifier_threshold)

    def analyze_conversation(self, conversation_text):
        """
        Stateless inference function.
        Analyzes combined conversation messages (not single message).
        
        Args:
            conversation_text (str): The concatenated string of the conversation.
            
        Returns:
            dict: Structured JSON output with intent, confidence, source, and patterns.
        """
        # --- Layer 1: Rule Engine ---
        # High precision, explicit pattern matching.
        rule_result = self.rule_engine.predict(conversation_text)
        
        if rule_result["rule_triggered"]:
            # If Rule engine detects strong pattern -> classify immediately
            return {
                "intent": rule_result["intent"],
                "confidence": 1.0,  # Rule engine matches are considered 100% confident
                "source": "RULE_ENGINE",
                "detected_patterns": rule_result["matched_patterns"]
            }
            
        # --- Layer 2: Simple Classifier ---
        # Contextual detection for indirect or novel phrasing.
        classifier_result = self.classifier.predict(conversation_text)
        predicted_intent = classifier_result["predicted_intent"]
        confidence = classifier_result["confidence"]
        
        if predicted_intent != "NO_EXCHANGE":
            return {
                "intent": predicted_intent,
                "confidence": confidence,
                "source": "CLASSIFIER",
                "detected_patterns": []
            }
            
        # Fallback if both fail to find an exchange intent
        return {
            "intent": "SAFE",
            "confidence": confidence,
            "source": "CLASSIFIER",
            "detected_patterns": []
        }
