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
        },
        {
            "description": "Obfuscated Spaced Characters 1",
            "text": "S e v e n s I x s e v e n s I x s e v e n o n e"
        },
        {
            "description": "Obfuscated Spaced Characters 2",
            "text": "n I n e t w o o n e f i v e"
        },
        {
            "description": "SMS Shorthand with Redaction",
            "text": "nin eig [removed] \n nin eig si [removed] on \n S e v e n s I x s e v e n s I x s e v e n o n e \n n I n e t w o o n e f i v e \n nin eig sev [removed] on fiv zer te th si"
        },
        {
            "description": "Complex Intent 1",
            "text": "If u don't mine my mom want to call you, can I have ur mobile number 😌"
        },
        {
            "description": "Complex Intent 2",
            "text": "We can’t share mobile no in this chat"
        },
        {
            "description": "Complex Intent 3",
            "text": "If U have face book id please share madam"
        },
        {
            "description": "Tamil Number Shorthand",
            "text": "Thonnuthiettu [removed] thollayirathiezhuvathiyezhu ettnoothi ambathi moonu"
        },
        {
            "description": "Tamil Number Shorthand 2",
            "text": "Ennuthu [removed] ennuthu thonnu ettu aarayiram"
        },
        {
            "description": "Regional Intent",
            "text": "Evening time la call schedule pana solunga"
        },
        {
            "description": "Indirect Share Intent",
            "text": "I think we can't share numbers here rit"
        },
        {
            "description": "Indirect Share Intent 2",
            "text": "If I get a chance to discuss over a call, that could be a fine, instead of messaging"
        },
        {
            "description": "Kannada phrase",
            "text": "Nan yeliddu, numbr na kannada alli kalsbodha antha"
        },
        {
            "description": "Kannada Numbers",
            "text": "Ombathhu ondu [removed] yentu muru ondu nalku nalku [removed] ombathhu"
        },
        {
            "description": "Indirect Share Intent 3",
            "text": "Share me your num so I will contact you"
        },
        {
            "description": "Indirect Share Intent 4",
            "text": "We can't share the contacts here"
        },
        {
            "description": "Social Media 1",
            "text": "Inss \n [removed] you can message me \n Hmm can’t you see my name in ins n give \n U give request in that so I will see"
        },
        {
            "description": "Social Media 2",
            "text": "Ins \n Taa"
        },
        {
            "description": "Social Context",
            "text": "There was bot which will analysis our conversation and remove \n Red gipsy backdrop \n Check there \n Sent hi \n Hi requested \n insta"
        },
        {
            "description": "Punctuation digits",
            "text": "hi this is my contact number [removed] \n this is my watsup \n watsup t w o t hre e f o u r f i v e \n watsup 9.00 8.00 7.00 8..000"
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
