import easyocr
import re

def verify_receipt_text(image_path):
    """Basic Approach: Extract text and check against canteen rules."""
    reader = easyocr.Reader(['en'])
    results = reader.readtext(image_path, detail=0)
    text = " ".join(results).lower()

    flags = []
    score = 0 # 0 is Real, 1 is Fake

    # Rule 1: University Identity (Replace with your actual Canteen name)
    if "fast" not in text and "canteen" not in text:
        flags.append("Warning: Canteen name not found on receipt")
        score += 0.4
    
    # Rule 2: Date Check (Matches typical DD/MM/YYYY or similar)
    date_pattern = r'\d{1,2}[/-]\d{1,2}[/-]\d{2,4}'
    if not re.search(date_pattern, text):
        flags.append("Warning: No valid transaction date detected")
        score += 0.3

    # Rule 3: Transaction ID
    if "id" not in text and "ref" not in text:
        flags.append("Critical: Transaction ID missing")
        score += 0.3

    return score, flags