import re

class RuleEngine:
    def __init__(self):
        self.phone_regex = re.compile(r'(?:(?:\+?91)?[ -]?)?(?:\d[ -]?){10}')
        
        # Word-to-number dictionary mapped to digits/special commands (English + Major Indian Languages)
        self.word_to_num = {
            # English
            'zero': '0', 'one': '1', 'two': '2', 'three': '3', 'four': '4',
            'five': '5', 'six': '6', 'seven': '7', 'eight': '8', 'nine': '9',
            # Tamil
            'sunniam': '0', 'onnu': '1', 'rendu': '2', 'moonu': '3', 'moondru': '3', 'naalu': '4',
            'naangu': '4', 'anju': '5', 'aindhu': '5', 'aaru': '6', 'ezhu': '7', 'ettu': '8', 
            'ombadhu': '9', 'ompadhu': '9', 'onpatu': '9', 'onbadhu': '9',
            # Hindi
            'shunya': '0', 'ek': '1', 'do': '2', 'teen': '3', 'chaar': '4', 'char': '4',
            'paanch': '5', 'panch': '5', 'chey': '6', 'chhe': '6', 'saat': '7', 'sat': '7', 
            'aath': '8', 'ath': '8', 'nau': '9',
            # Telugu
            'sunna': '0', 'okati': '1', 'moodu': '3', 'naalugu': '4', 'nalugu': '4',
            'aidu': '5', 'edu': '7', 'yedu': '7', 'enimidi': '8', 'tommidi': '9',
            # Kannada
            'sonne': '0', 'ondu': '1', 'eradu': '2', 'mooru': '3', 'muru': '3', 'naalku': '4', 'nalku': '4',
            'eelu': '7', 'entu': '8', 'yentu': '8', 'ombattu': '9', 'ombathhu': '9',
            # Malayalam (sharing some with Tamil)
            'poojyam': '0', 'randu': '2', 'moonnu': '3', 'onpathu': '9',
            # Bengali
            'shunno': '0', 'dui': '2', 'tin': '3', 'pach': '5', 'chhoy': '6', 'at': '8', 'noy': '9',
            # Marathi
            'don': '2', 'saha': '6',
            # Gujarati
            'be': '2', 'tran': '3', 'chha': '6', 'nav': '9',
            
            # Complex Tamil Regional
            'thonnuthiettu': '98', 'thollayirathiezhuvathiyezhu': '977',
            'ettnoothi': '8', 'ambathi': '5', 'ennuthu': '8',
            'thonnu': '9', 'aarayiram': '6',
            
            # SMS Shorthand
            'zro': '0', 'zreo': '0', 'zer': '0', 'on': '1', 'to': '2', 'too': '2', 'tw': '2', 'te': '2',
            'thre': '3', 'thr': '3', 'th': '3', 'fre': '4', 'fr': '4', 'fiv': '5', 'fv': '5',
            'sx': '6', 'si': '6', 'svn': '7', 'sev': '7', 'eght': '8', 'eit': '8', 'eig': '8', 'nin': '9', 'nn': '9',
            
            # Roman Numerals (Lower & Upper)
            'i': '1', 'ii': '2', 'iii': '3', 'iv': '4', 'v': '5',
            'vi': '6', 'vii': '7', 'viii': '8', 'ix': '9', 'x': '0',

            # Modifiers
            'double': 'DOUBLE', 'dubl': 'DOUBLE', 'dbl': 'DOUBLE',
            'triple': 'TRIPLE', 'trpl': 'TRIPLE'
        }

        self.phone_phrases = [
            # English / General
            r'whatsapp\s+number', r'call\s+me', r'send\s+number', r'otp',
            
            # Tamil
            r'number\s+anuppu', r'mobile\s+kudunga', r'call\s+pannunga',
            r'whatsapp\s+la\s+pesalam', r'contact\s+share\s+pannunga',
            r'number\s+send\s+pannu', r'missed\s+call\s+kudu',
            
            # Hindi
            r'number\s+bhejo', r'call\s+karo', r'whatsapp\s+pe\s+batao', r'number\s+do',
            r'sampark\s+kare', r'missed\s+call\s+do', r'whatsapp\s+par\s+bhejo',
            
            # Telugu
            r'number\s+pampu', r'call\s+chey', r'whatsapp\s+lo\s+matladudaam',
            r'number\s+ivvu',
            
            # Kannada
            r'number\s+kalisu', r'call\s+madi', r'whatsapp\s+nalli\s+matanadona',
            r'number\s+kodi',
            
            # Malayalam
            r'number\s+ayaku', r'call\s+cheyu', r'whatsappil\s+parayam',
            r'number\s+tharu',
            
            # Bengali
            r'number\s+pathao', r'call\s+koro', r'whatsapp\s+e\s+kotha\s+boli',
            r'number\s+dao',
            
            # Marathi
            r'number\s+pathav', r'call\s+kar', r'whatsapp\s+var\s+bolu',
            
            # Gujarati
            r'number\s+moklo', r'whatsapp\s+par\s+vaat\s+kari'
        ]
        
        self.social_media_phrases = [
            r'insta\s+id', r'snap\s+id', r'telegram\s+id', r'dm\s+pannunga',
            r'follow\s+me\s+on\s+instagram', r'fb\s+id', r'facebook\s+id',
            r'instagram\s+id'
        ]

    def _normalize_text(self, text):
        text = text.lower()
        # Compress formats like s e v e n to seven. This regex repeatedly removes space between single isolated letters.
        while re.search(r'(?<![a-z])([a-z])\s+([a-z])(?![a-z])', text):
            text = re.sub(r'(?<![a-z])([a-z])\s+([a-z])(?![a-z])', r'\1\2', text)
        return re.sub(r'\s+', ' ', text).strip()

    def _detect_indirect_numbers(self, text):
        """
        Detects numbers written in words and returns the original phrase matched.
        """
        # Remove redacted blocks specifically so sequence isn't broken
        text = text.replace('[removed]', '')
        # Remove dots that are trying to break up numbers (e.g. 9.00 -> 900)
        text = re.sub(r'(?<=\d)\.+(?=\d)', '', text)
        
        words = text.split()
        matched_phrases = []
        
        current_phrase = []
        digit_count = 0
        
        i = 0
        while i < len(words):
            word = re.sub(r'[^a-zA-Z0-9]', '', words[i])
            if not word:
                i += 1
                continue
                
            if word.isdigit():
                current_phrase.append(words[i])
                digit_count += len(word)
            elif word in self.word_to_num:
                current_phrase.append(words[i])
                mapped = self.word_to_num[word]
                if mapped in ['DOUBLE', 'TRIPLE']:
                    # We expect the next word to be a digit or mapped number
                    if i + 1 < len(words):
                        next_word_clean = re.sub(r'[^a-zA-Z0-9]', '', words[i+1])
                        if next_word_clean.isdigit():
                            digit_count += (2 if mapped == 'DOUBLE' else 3) * len(next_word_clean)
                        elif next_word_clean in self.word_to_num and self.word_to_num[next_word_clean] not in ['DOUBLE', 'TRIPLE']:
                            digit_count += 2 if mapped == 'DOUBLE' else 3
                        else:
                            # Break sequence
                            if digit_count >= 10:
                                matched_phrases.append(" ".join(current_phrase[:-1]))  # exlcude the double/triple
                            current_phrase = [words[i]]
                            digit_count = 0
                else:
                    digit_count += 1
            else:
                if digit_count >= 10:
                    matched_phrases.append(" ".join(current_phrase))
                current_phrase = []
                digit_count = 0
            i += 1
            
        if digit_count >= 10:
            matched_phrases.append(" ".join(current_phrase))
            
        return matched_phrases

    def predict(self, conversation_text):
        text = self._normalize_text(conversation_text)
        
        matched_patterns = []
        intent = None
        
        # 1. Phone numbers (direct digits)
        phone_matches = self.phone_regex.findall(text)
        valid_phones = [m.strip() for m in phone_matches if len(m.replace(" ", "").replace("-", "")) >= 10]
        if valid_phones:
            matched_patterns.extend(valid_phones)
            intent = "PHONE_EXCHANGE"

        # 2. Indirect numbers
        indirect_numbers = self._detect_indirect_numbers(text)
        if indirect_numbers:
            matched_patterns.extend(indirect_numbers)
            intent = "PHONE_EXCHANGE"

        # 3. Tanglish / Phone phrases
        for pattern in self.phone_phrases:
            matches = re.findall(pattern, text)
            if matches:
                matched_patterns.extend(matches)
                intent = "PHONE_EXCHANGE"

        # 4. Social Media
        for pattern in self.social_media_phrases:
            matches = re.findall(pattern, text)
            if matches:
                matched_patterns.extend(matches)
                if intent != "PHONE_EXCHANGE":
                    intent = "SOCIAL_MEDIA_EXCHANGE"

        if matched_patterns:
            return {
                "rule_triggered": True,
                "intent": intent,
                "matched_patterns": list(set(matched_patterns))
            }
            
        return {
            "rule_triggered": False,
            "intent": None,
            "matched_patterns": []
        }
