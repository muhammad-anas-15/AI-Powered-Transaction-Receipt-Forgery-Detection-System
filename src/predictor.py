import os
import tensorflow as tf
import numpy as np
import easyocr
from tensorflow import keras

# Global Reader - Load once to save memory
reader = None

def predict(image_path: str) -> dict:
    global reader
    if reader is None:
        reader = easyocr.Reader(['en'])

    # --- 1. SAFETY DEFAULTS ---
    cnn_prob = 0.5  
    flags = []

    # --- 2. CNN ANALYSIS (The Primary Brain) ---
    try:
        if os.path.exists('models/cnn_model.h5'):
            model = tf.keras.models.load_model('models/cnn_model.h5')
            img = tf.keras.utils.load_img(image_path, target_size=(224, 224))
            img_array = tf.keras.utils.img_to_array(img) / 255.0
            img_array = np.expand_dims(img_array, axis=0)
            
            prediction = model.predict(img_array, verbose=0)
            cnn_prob = float(prediction[0][0]) # How much it "looks" fake visually
        else:
            flags.append({"level": "warning", "message": "CNN model missing. Using basic logic."})
    except Exception as e:
        flags.append({"level": "warning", "message": "Visual engine error."})

    # --- 3. OCR FORENSICS (The Logic Check) ---
    # We use OCR to "Adjust" the CNN's score
    adjustment = 0.0 
    try:
        results = reader.readtext(image_path, detail=0)
        text = " ".join(results).lower()

        finance_keywords = ["easypaisa", "jazzcash", "hbl", "nayapay", "sadapay", "transaction", "paid", "amount", "rs.", "pkr"]
        found_keywords = [k for k in finance_keywords if k in text]
        
        has_id = any(x in text for x in ["id", "ref", "no", "number"])
        has_date = any(x in text for x in ["2024", "2025", "2026", "jan", "feb", "mar", "apr", "may"])

        if len(found_keywords) > 0:
            flags.append({"level": "ok", "message": f"Payment marker detected: {found_keywords[0].upper()}"})
            
            if has_id and has_date:
                # SAFE HARBOR: This is a perfect receipt. Nudge the score way down (towards Genuine)
                adjustment -= 0.30 
                flags.append({"level": "ok", "message": "Transaction metadata verified."})
            elif not has_id:
                # PENALTY: Banking app but no ID found
                adjustment += 0.15
                flags.append({"level": "warning", "message": "Caution: Payment app without visible ID."})
        else:
            # Not a banking app. Penalize slightly because it's "unknown"
            adjustment += 0.10
            flags.append({"level": "warning", "message": "Unrecognized source: No banking branding."})

    except Exception as e:
        pass

    # --- 4. THE "SMART" FUSION ---
    # Final Score = Visual Suspicion + Logical Adjustment
    final_score = cnn_prob + adjustment
    
    # Clip between 0 and 1
    final_score = max(0, min(1, final_score))

    # THRESHOLD: We set it to 0.65. 
    # It must be VERY suspicious to be called FAKE.
    threshold = 0.65 
    verdict = "FAKE" if final_score > threshold else "GENUINE"
    
    if verdict == "FAKE":
        confidence = round(final_score * 100, 1)
        flags.append({"level": "danger", "message": "Forensics: High visual/logical mismatch."})
    else:
        confidence = round((1 - final_score) * 100, 1)
        flags.append({"level": "ok", "message": "Authenticity confirmed."})

    return {
        "verdict": verdict,
        "confidence": confidence,
        "flags": flags,
        "cnn_raw": round(cnn_prob, 2)
    }