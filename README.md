# 🚀 AI Receipt Forgery Detection System

An AI-powered **forensic detection system** that identifies **fake EasyPaisa transaction receipts** using advanced image analysis and machine learning.

---

## 🎯 Overview

**The app** is designed to detect forged payment screenshots that scammers use to fake transactions.

It analyzes images at a **pixel level**, detecting subtle inconsistencies caused by editing tools like Photoshop or PixArt.

> 💡 Think of it as a **digital counterfeit detector** for transaction receipts.

---

## 🚨 Problem Statement

Fake transaction screenshots are widely used in scams where:

* Amounts are edited (e.g., Rs. 500 → Rs. 50,000)
* Receiver names are changed
* Dates are manipulated

These edits are **visually perfect**, making them hard to detect manually.

---

## ✅ Solution

This application solves this using:

* 🔬 **Image Forensics**
* 🤖 **Machine Learning (XGBoost)**
* 🧠 **Hybrid AI Decision Pipeline**
* 🌐 **Interactive Dashboard (Streamlit)**

---

## ⚙️ Core Features

* ✅ Detects **REAL vs FAKE receipts**
* 🔍 ROI-based analysis (focus on critical areas)
* 🔥 ELA (Error Level Analysis)
* 🧬 LBP (Texture fingerprinting)
* 📊 DCT (Compression artifacts detection)
* 🤖 XGBoost classification model
* ⚡ Hybrid pipeline with AI fallback (Gemini)
* 🌐 Streamlit web interface
* 📊 Evaluation dashboard

---

## 🧠 System Architecture

### 🔁 Pipeline Flow

1. Upload Image
2. Detect Receipt Card
3. Extract ROIs:

   * Amount
   * Date/Transaction ID
   * Total Amount
   * Receiver
4. Extract Features:

   * LBP (26 features)
   * ELA (1 feature)
   * DCT (3 features)
   * Pixel stats (2 features)
5. Generate **128 Feature Vector**
6. Predict using **XGBoost**
7. Decision:

   * REAL
   * FAKE
   * Uncertain → Gemini AI

---

## 🧪 Forensic Techniques Used

### 🔥 1. ELA (Error Level Analysis)

Detects compression inconsistencies caused by editing.

### 🧬 2. LBP (Local Binary Patterns)

Captures texture differences between real and edited regions.

### 📊 3. DCT (Discrete Cosine Transform)

Analyzes frequency artifacts from JPEG compression.

---

## 🎯 ROI (Region of Interest)

The system focuses only on important areas:

* 💰 Amount
* 📅 Date & Transaction ID
* 🧾 Total Amount
* 👤 Receiver

---

## 📊 Dataset

* Total Images: **157**
* ✅ Real: ~80
* 🚨 Fake: ~77

Includes:

* Original receipts
* Edited forgeries
* Augmented variations

---

## 🧠 Model Details

* Algorithm: **XGBoost**
* Trees: 500
* Feature Size: 128
* Accuracy: **~93%+**

---

## 🌐 Web Application

Run the Streamlit app:

```bash
python src/app.py
```

Features:

* Upload receipt image
* View forensic heatmaps
* ROI visualization
* Confidence score

---

## ⚡ CLI Usage

```bash
python antigravity_detect.py --image path/to/image.jpg
```

Output:

```
Prediction: FAKE
Confidence: 0.91
```

---

## 📊 Evaluation Dashboard

Shows:

* Accuracy
* Precision / Recall
* Confusion Matrix
* Feature Importance

---

## ❌ Why Not CNN?

* Small dataset (157 images)
* Overfitting problem
* Focus on UI instead of manipulation
* Poor real-world performance

✔ Solution → Feature Engineering + XGBoost

---

## 🔮 Future Improvements

* 📈 Larger dataset
* 🧠 Deep learning hybrid model
* 📱 Mobile app integration
* 🌍 Multi-payment app support (JazzCash, etc.)
* 🔐 API deployment

---

## 🧑‍💻 Author

* 🔗 GitHub: https://github.com/muhammad-anas-15

---

## ⭐ Final Note

AeroCheck is not just a project — it's a **real-world fraud detection system** designed to solve a growing problem in digital payments.

---
