import pandas as pd
from tensorflow.keras.preprocessing.image import load_img, img_to_array
from sklearn.model_selection import train_test_split
import numpy as np

# Load CSV
df = pd.read_csv('../data/news.csv')

# Process text
texts = df['text'].values
labels = df['label'].values

# Process images
images = []
for img_path in df['image_path']:
    img = load_img(f'../data/images/{img_path}', target_size=(224,224))
    img = img_to_array(img)/255.0
    images.append(img)
images = np.array(images)

# Train/test split
X_train_img, X_test_img, y_train, y_test, X_train_text, X_test_text = train_test_split(
    images, labels, texts, test_size=0.2, random_state=42
)

# Save preprocessed arrays
np.save('../data/X_train_img.npy', X_train_img)
np.save('../data/X_test_img.npy', X_test_img)
np.save('../data/y_train.npy', y_train)
np.save('../data/y_test.npy', y_test)
np.save('../data/X_train_text.npy', X_train_text)
np.save('../data/X_test_text.npy', X_test_text)
print("Preprocessing Done!")
