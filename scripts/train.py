import pandas as pd
import numpy as np
import os
import pickle
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.preprocessing.image import load_img, img_to_array
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, Dense, Embedding, LSTM, Concatenate
from tensorflow.keras.applications import MobileNetV2

# ---- Set absolute paths ----
BASE_DIR = r"C:\Users\srava\OneDrive\Desktop\fake_news_detector_image"
DATA_DIR = os.path.join(BASE_DIR, "data")
IMAGE_DIR = os.path.join(DATA_DIR, "images")
MODEL_DIR = os.path.join(BASE_DIR, "models")
os.makedirs(MODEL_DIR, exist_ok=True)

NEWS_CSV = os.path.join(DATA_DIR, "news.csv")

# ---- Load dataset ----
df = pd.read_csv(NEWS_CSV)

texts = df['text'].astype(str).values
image_paths = df['image_path'].values
labels = df['label'].values

# ---- Text preprocessing ----
tokenizer = Tokenizer(num_words=5000)
tokenizer.fit_on_texts(texts)
sequences = tokenizer.texts_to_sequences(texts)
text_data = pad_sequences(sequences, maxlen=50)

# ---- Image preprocessing ----
def load_image(img_name):
    full_path = os.path.join(IMAGE_DIR, img_name)
    img = load_img(full_path, target_size=(224, 224))
    img = img_to_array(img) / 255.0
    return img

image_data = np.array([load_image(p) for p in image_paths])

# ---- Image Model ----
image_input = Input(shape=(224, 224, 3))
cnn_base = MobileNetV2(weights="imagenet", include_top=False, pooling="avg")
cnn_out = cnn_base(image_input)

# ---- Text Model ----
text_input = Input(shape=(50,))
embed = Embedding(5000, 64)(text_input)
lstm = LSTM(64)(embed)

# ---- Combine ----
combined = Concatenate()([cnn_out, lstm])
output = Dense(1, activation='sigmoid')(combined)

model = Model(inputs=[image_input, text_input], outputs=output)
model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])

# ---- Train ----
model.fit([image_data, text_data], labels, epochs=5, batch_size=32)

# ---- Save model and tokenizer ----
model_path = os.path.join(MODEL_DIR, "fake_news_model.keras")
model.save(model_path)
print(f"MODEL SAVED: {model_path}")

tokenizer_path = os.path.join(MODEL_DIR, "tokenizer.pkl")
with open(tokenizer_path, 'wb') as f:
    pickle.dump(tokenizer, f)
print(f"TOKENIZER SAVED: {tokenizer_path}")
