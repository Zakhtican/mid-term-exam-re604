# ==============================
# Nama: M Muzammil Aditya Putra
# Nim: 4222301055
# Kelas: B-Pagi
# ==============================
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from skimage.feature import hog
from sklearn.svm import SVC
from sklearn.model_selection import LeaveOneOut, cross_val_predict
from sklearn.metrics import accuracy_score, precision_score, f1_score, confusion_matrix, ConfusionMatrixDisplay

# ==========================================
# 1. Load Dataset EMNIST dari Kaggle CSV
# ==========================================
csv_file_path = 'emnist-letters-train.csv' 

print(f"Membaca data dari {csv_file_path}...")

# Menggunakan parameter 'nrows' untuk membatasi sampel data.
n_samples = 1000 
df = pd.read_csv(csv_file_path, header=None, nrows=n_samples)

# Memisahkan Kolom 0 (Label) dan Kolom 1-784 (Pixel gambar)
y_labels = df.iloc[:, 0].values
X_pixels = df.iloc[:, 1:].values

print(f"Data sukses dimuat. Jumlah sampel yang diambil: {X_pixels.shape[0]}")

# ==========================================
# 2. Reshape dan Ekstraksi Fitur HOG
# ==========================================
print("Mengubah dimensi data & mengekstraksi fitur HOG...")
def extract_hog_features(pixel_data):
    features = []
    for row in pixel_data:
        # Mengubah array flat (784,) kembali ke bentuk matriks citra 2D (28, 28)
        img = row.reshape(28, 28)
        
        # Ekstraksi HOG 
        # Parameter orientations, pixels_per_cell, dan cells_per_block bisa di-tuning
        fd = hog(img, orientations=9, pixels_per_cell=(8, 8),
                 cells_per_block=(2, 2), visualize=False)
        features.append(fd)
    return np.array(features)

X_features = extract_hog_features(X_pixels)
print(f"Dimensi akhir matriks fitur HOG: {X_features.shape}")

# ==========================================
# 3. Inisialisasi Klasifier SVM
# ==========================================
# Parameter Tuning SVM: 
# - kernel='rbf' (Radial Basis Function) bekerja sangat baik untuk klasifikasi nonlinear citra.
# - C=10 memberikan penalti yang cukup agar margin klasifikasi lebih optimal.
svm_classifier = SVC(kernel='rbf', C=10, gamma='scale', random_state=42)

# ==========================================
# 4. Evaluasi Menggunakan LOOCV
# ==========================================
print("Menjalankan Leave-One-Out Cross-Validation (LOOCV)...")
loo = LeaveOneOut()

# n_jobs=-1 digunakan untuk memaksimalkan seluruh core CPU prosesor 
y_pred = cross_val_predict(svm_classifier, X_features, y_labels, cv=loo, n_jobs=-1)

# ==========================================
# 5. Tampilan Metrik Evaluasi & Confusion Matrix
# ==========================================
accuracy = accuracy_score(y_labels, y_pred)
precision = precision_score(y_labels, y_pred, average='weighted', zero_division=0)
f1 = f1_score(y_labels, y_pred, average='weighted')

print("\n================ Hasil Performa ================")
print(f"Accuracy  : {accuracy * 100:.2f}%")
print(f"Precision : {precision * 100:.2f}%")
print(f"F1-Score  : {f1 * 100:.2f}%")
print("================================================")

# Membuat visualisasi Confusion Matrix
cm = confusion_matrix(y_labels, y_pred)
disp = ConfusionMatrixDisplay(confusion_matrix=cm)

fig, ax = plt.subplots(figsize=(12, 10))
disp.plot(ax=ax, cmap=plt.cm.Blues, values_format='d')
plt.title("Confusion Matrix - EMNIST Kaggle CSV (HOG + SVM + LOOCV)")
plt.show()