# Contact Info Finder (Hybrid ML + Rule Engine)

A high-speed, CPU-friendly micro-module for detecting obfuscated contact information exchanges in chat streams. It relies on a multi-language rule-based dictionary for precision, backed by a TF-IDF Logistic Regression classifier to smoothly evaluate conversational intent.

Designed for integration into Django / Python backends processing live strings.

## How It Works (The Logic)
The `ContactDetector` evaluates chat text in layers.

### Layer 1: The Rule Engine (`rule_engine.py`)
This evaluates direct and indirect numerical digits across an expansive vocabulary.
1. Match raw direct regex digits (e.g. `9876543210` or `+91-987-654-3210`).
2. Run multi-lingual dictionaries translating spelled-out numbers from Tamil, Hindi, Telugu, Kannada, Malayalam, Bengali, Gujarati, Marathi and English back into math digits (`naalu` -> `4`, `eight` -> `8`). 
3. Interprets SMS shorthands (`fr`, `nin`, `zro`, `dubl`) and Roman Numerals (`i`, `vi`).
4. Compresses heavily spaced obfuscations (`S e v e n` evaluates to `seven`) and removes block artifacts like `[removed]`. 
5. Identifies precise social media phrase mapping (`dm pannunga`, `insta id`).

*If 10 consecutive mapped digits are found, or a mapped phrase triggers, it aggressively returns 1.0 confidence.*

### Layer 2: The Classifier (`classifier.py`)
If the Rule Engine yields nothing, it is passed to a stateless Logistic Regression Classifier configured through `scikit-learn`.
1. Contextual TF-IDF scanning captures edge cases evaluating implicit contact pushes vs general talk.
2. Training data covers sentences like *"If u don't mine my mom want to call you, can I have ur mobile number"* and maps it strictly to `PHONE_EXCHANGE`. 
3. Unrelated topics evaluate to `< 0.5 confidence` and map exactly to `NO_EXCHANGE`.

---

## Requirements
Ensure you are using Python 3.9+. Install dependencies using the provided `requirements.txt`:

```bash
pip install -r requirements.txt
```

**Required Libraries:**
* `scikit-learn` (Machine Learning inference)
* `joblib` (Storage for classifier vectors)

---

## How To Run Tests
A comprehensive test-suite is included to evaluate detection against 30+ highly complicated, masked, mixed language and safe phrases. 

1. Activate your virtual environment: 
```bash
source venv/bin/activate
```
2. Run the standalone tester:
```bash
python3 test_standalone.py
```
This script will test all cases, outputting the exact inference latency in milliseconds (typically `~2.0ms`), the identified Intent, and the Confidence level.

## Django Integration Instructions

This module was written stateless intentionally so that it is multi-threading safe in web servers like Uvicorn or Gunicorn.

1. Drop the `app/services/` folder directly into your Django app framework (e.g. `chat/services/`).
2. Load the detector **once** globally on startup inside your `apps.py`:

```python
# chat/apps.py
import os
from django.apps import AppConfig

class ChatConfig(AppConfig):
    name = 'chat'
    contact_detector = None 

    def ready(self):
        from .services.contact_detector import ContactDetector
        
        # Point to the auto-generated Joblib Models
        current_dir = os.path.dirname(os.path.abspath(__file__))
        model_path = os.path.join(current_dir, 'services', 'model_data')
        
        ChatConfig.contact_detector = ContactDetector(model_path=model_path)
```

3. Call the pre-loaded global object directly within your Django logic:

```python
# chat/views.py
from django.apps import apps

def check_chat(message_string):
    chat_config = apps.get_app_config('chat')
    detector = chat_config.contact_detector
    
    # Fast evaluation returns {intent: "PHONE_EXCHANGE", confidence: 0.81}
    result = detector.analyze_conversation(message_string) 
    return result
```

## Test Set Edge Cases Currently Covered
- Plain 10-digit integers 
- Spaced integers `M y n u m b e r i s 9 8 . . .`
- Number to English phrases `eight five double zero`
- Obfuscated spacing `S e v e n` 
- Roman Numerals / Text message shorthands 
- Regional / Tanglish languages (Tamil, Hindi, Telugu, Kannada, Malayalam, Bengali, Marathi, Gujarati)
- Contextual intent (Rejecting numbers, asking for Social Media instead, etc)

