import numpy as np
import pickle
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.utils import load_img, img_to_array
import os
import tkinter as tk
from tkinter import filedialog, messagebox
from tkinter import ttk

# -------------------- Load Model and Tokenizer --------------------
model = load_model('models/fake_news_model.keras')
with open('models/tokenizer.pkl', 'rb') as f:
    tokenizer = pickle.load(f)

# -------------------- Prediction Function --------------------
def predict_fake_news(text, image_path):
    if not os.path.exists(image_path):
        messagebox.showerror("Error", f"Image '{image_path}' not found!")
        return None

    # Preprocess image
    img = load_img(image_path, target_size=(224, 224))
    img = img_to_array(img) / 255.0
    img = np.expand_dims(img, axis=0)

    # Preprocess text
    seq = tokenizer.texts_to_sequences([text])
    seq = pad_sequences(seq, maxlen=50)

    # Prediction
    pred = model.predict([img, seq])[0][0]
    return "Fake" if pred > 0.5 else "Real"

# -------------------- GUI Functions --------------------
def browse_image():
    path = filedialog.askopenfilename(filetypes=[("Image Files", "*.jpg *.jpeg *.png")])
    if path:
        image_entry.delete(0, tk.END)
        image_entry.insert(0, path)

def run_prediction():
    text = text_entry.get("1.0", tk.END).strip()
    image_path = image_entry.get().strip()
    if not text or not image_path:
        messagebox.showwarning("Warning", "Please enter news text and select an image.")
        return
    result = predict_fake_news(text, image_path)
    if result:
        result_label.config(text=f"Prediction: {result}")
        if result == "Fake":
            result_label.config(fg="red")
        else:
            result_label.config(fg="green")

# -------------------- Tkinter Window --------------------
root = tk.Tk()
root.title("Fake News Detector")
root.geometry("700x400")
root.configure(bg="#f0f0f0")

# Title
title = tk.Label(root, text="Fake News Detector", font=("Helvetica", 20, "bold"), bg="#f0f0f0")
title.pack(pady=10)

# News text input
text_frame = tk.Frame(root, bg="#f0f0f0")
text_frame.pack(pady=(5, 10))
tk.Label(text_frame, text="Enter news text:", font=("Arial", 12), bg="#f0f0f0").pack(anchor="w")
text_entry = tk.Text(text_frame, height=6, width=80, font=("Arial", 11))
text_entry.pack()

# Image selection
image_frame = tk.Frame(root, bg="#f0f0f0")
image_frame.pack(pady=(5, 10))
tk.Label(image_frame, text="Select image:", font=("Arial", 12), bg="#f0f0f0").pack(anchor="w")
entry_frame = tk.Frame(image_frame, bg="#f0f0f0")
entry_frame.pack()
image_entry = tk.Entry(entry_frame, width=60, font=("Arial", 11))
image_entry.pack(side=tk.LEFT, padx=(0, 5))
browse_button = ttk.Button(entry_frame, text="Browse", command=browse_image)
browse_button.pack(side=tk.LEFT)

# Predict button
predict_button = ttk.Button(root, text="Predict", command=run_prediction)
predict_button.pack(pady=15)

# Result display
result_label = tk.Label(root, text="Prediction: ", font=("Helvetica", 16, "bold"), bg="#f0f0f0")
result_label.pack(pady=10)

root.mainloop()
