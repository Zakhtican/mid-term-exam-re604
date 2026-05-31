# ==============================
# Nama: M Muzammil Aditya Putra
# Nim: 4222301055
# Kelas: 6B-Pagi
# ==============================
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from skimage.feature import hog
from sklearn.svm import SVC
from sklearn.model_selection import train_test_split, GridSearchCV, LeaveOneOut, cross_val_predict
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, ConfusionMatrixDisplay

# ==========================================
# 1. Load, Balance, & Shuffle Dataset
# ==========================================
csv_file_path = 'emnist-letters-train.csv' 
print(f"Membaca data dari {csv_file_path}...")

# Mengambil tepat 100 sampel per kelas agar seimbang (Total 2600 data) lalu di-shuffle
df_full = pd.read_csv(csv_file_path, header=None)
df = df_full.groupby(0).head(100).sample(frac=1, random_state=42).reset_index(drop=True)

y_labels = df.iloc[:, 0].values
X_pixels = df.iloc[:, 1:].values

print(f"Data sukses dimuat. Jumlah sampel: {X_pixels.shape[0]}")

# ==========================================
# 2. Visualisasi Sampel Gambar
# ==========================================
print("Menampilkan visualisasi dataset")
fig, axes = plt.subplots(2, 5, figsize=(10, 4))
for i, ax in enumerate(axes.flat):
    # Transpose (.T) diperlukan karena dataset EMNIST aslinya terputar 90 derajat
    img = X_pixels[i].reshape(28, 28).T 
    ax.imshow(img, cmap='gray')
    ax.set_title(f"Label: {y_labels[i]}")
    ax.axis('off')
plt.suptitle("Visualisasi Sampel Huruf EMNIST", fontsize=14)
plt.tight_layout()
plt.show()

# ==========================================
# 3. Ekstraksi Fitur HOG
# ==========================================
print("Mengekstraksi fitur HOG...")
def extract_hog_features(pixel_data):
    features = []
    for row in pixel_data:
        img = row.reshape(28, 28).T # Rotasi gambar sebelum diekstrak
        
        # Tuning parameter HOG (orientation, pixels_per_cell, cells_per_block)
        fd = hog(img, orientations=9, pixels_per_cell=(8, 8),
                 cells_per_block=(2, 2), visualize=False)
        features.append(fd)
    return np.array(features)

X_features = extract_hog_features(X_pixels)
print(f"Dimensi fitur HOG: {X_features.shape}")

# ==========================================
# 4. Split Dataset (80% Train, 20% Test)
# ==========================================
X_train, X_test, y_train, y_test = train_test_split(X_features, y_labels, test_size=0.20, random_state=42)
print(f"Data Latih: {len(X_train)} | Data Uji: {len(X_test)}")

# ==========================================
# 5. Grid Search SVM (Kernel, C, Gamma)
# ==========================================
print("Menjalankan Grid Search SVM untuk mencari parameter terbaik...")
param_grid = {'kernel': ['rbf', 'linear'], 'C': [1, 10], 'gamma': ['scale']}
svm_base = SVC(random_state=42)

# Menggunakan cv=3 pada GridSearch agar komputasi tidak terlalu lama
grid_search = GridSearchCV(svm_base, param_grid, cv=3, n_jobs=-1)
grid_search.fit(X_train, y_train)

best_svm = grid_search.best_estimator_
print(f"Parameter SVM Terbaik: {grid_search.best_params_}")

# ==========================================
# 6. Evaluasi Data Latih (Menggunakan LOOCV)
# ==========================================
print("Mengukur performa Data Latih (80%) menggunakan metode LOOCV...")
loo = LeaveOneOut()
y_train_pred_loocv = cross_val_predict(best_svm, X_train, y_train, cv=loo, n_jobs=-1)

# ==========================================
# 7. Evaluasi Data Uji (20%)
# ==========================================
y_test_pred = best_svm.predict(X_test)

# ==========================================
# 8. Menampilkan Seluruh Metrik Evaluasi
# ==========================================
def print_metrics(y_true, y_pred, dataset_name):
    acc = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, average='weighted', zero_division=0)
    rec = recall_score(y_true, y_pred, average='weighted', zero_division=0)
    f1 = f1_score(y_true, y_pred, average='weighted')
    
    print(f"\n--- Performa {dataset_name} ---")
    print(f"Accuracy  : {acc * 100:.2f}%")
    print(f"Precision : {prec * 100:.2f}%")
    print(f"Recall    : {rec * 100:.2f}%")
    print(f"F1-Score  : {f1 * 100:.2f}%")

print_metrics(y_train, y_train_pred_loocv, "Data Latih 80% (Dengan LOOCV)")
print_metrics(y_test, y_test_pred, "Data Uji 20%")

# Visualisasi Confusion Matrix untuk Data Uji
cm = confusion_matrix(y_test, y_test_pred)
disp = ConfusionMatrixDisplay(confusion_matrix=cm)
fig, ax = plt.subplots(figsize=(12, 10))
disp.plot(ax=ax, cmap=plt.cm.Blues, values_format='d')
plt.title("Confusion Matrix - Data Uji 20%")
plt.show()