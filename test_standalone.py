import time
import json
from app.services.contact_detector import ContactDetector

def run_tests():
    print("Initializing Contact Detector...")
    start_init = time.time()
    detector = ContactDetector()
    print(f"Initialization took {time.time() - start_init:.4f} seconds.")
    print("-" * 50)
    
    test_cases = [
        # --- Rule Engine Matches ---
        {
            "description": "Direct Phone Number",
            "text": "Call me on 9876543210 please"
        },
        {
            "description": "Spaced Phone Number",
            "text": "My number is 9 8 7 6 5 4 3 2 1 0"
        },
        {
            "description": "Tanglish Indirect Digits (naalu moonu onnu)",
            "text": "naalu moonu onnu anju rendu ettu aaru onpatu onnu zero thaan number"
        },
        {
            "description": "English Indirect Digits (eight five double zero)",
            "text": "you can reach me at eight five double zero nine four triple one"
        },

        {
            "description": "Tanglish Phone Phrase",
            "text": "hi bro whatsapp la pesalam okva"
        },
        {
            "description": "Tanglish Phone Phrase 2",
            "text": "number anuppu naan call panren"
        },
        {
            "description": "Social Media Phrase",
            "text": "insta id kodutha nalla irukkum"
        },
        {
            "description": "Social Media Keyword",
            "text": "dm pannunga we can talk"
        },
        
        # --- Classifier Fallbacks or Safe ---
        {
            "description": "Classifier Intent (Known Keyword Context)",
            "text": "share contact detail"
        },
        {
            "description": "Safe Small Talk",
            "text": "hello how are you? Good morning!"
        },
        {
            "description": "Safe Number Usage (Money)",
            "text": "The price is 1500 rupees okay"
        },
        {
            "description": "Safe Time Usage",
            "text": "Let's meet at 10:30 am"
        },
       {
            "description": "English Indirect Digits (eight five double zero)",
            "text": "8 fiv dubl zero nin four triple onnu"
        }
    ]
    
    total_inference_time = 0
    
    for case in test_cases:
        print(f"Evaluating: {case['description']}")
        print(f"Input text: '{case['text']}'")
        
        t0 = time.time()
        result = detector.analyze_conversation(case["text"])
        t1 = time.time()
        
        elapsed = (t1 - t0) * 1000 # to ms
        total_inference_time += elapsed
        
        print(f"Inference Time: {elapsed:.2f} ms")
        print(f"Result: {json.dumps(result, indent=2)}")
        print("-" * 50)
        
    avg_inference = total_inference_time / len(test_cases)
    print(f"Average Inference Time: {avg_inference:.2f} ms")
    
    if avg_inference < 100:
        print("✅ PERFORMANCE REQUIREMENT MET (< 100ms)")
    else:
        print("❌ PERFORMANCE REQUIREMENT FAILED (> 100ms)")

if __name__ == "__main__":
    run_tests()
