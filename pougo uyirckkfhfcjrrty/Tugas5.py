import cv2
import numpy as np

# --- 1. MEMBACA CITRA ---
# Pastikan nama file fotomu adalah 'gambar.jpg' di folder yang sama
nama_file = 'gambar1.jpg' 
img_input = cv2.imread(nama_file)

if img_input is None:
    print(f"Error: File '{nama_file}' tidak ditemukan! Cek nama filenya, rey.")
    exit()

# Fungsi resize agar dashboard pas di layar
def resize_gambar(gambar, width=280):
    h, w = gambar.shape[:2]
    aspek_rasio = h / w
    return cv2.resize(gambar, (width, int(width * aspek_rasio)))

img = resize_gambar(img_input)

# Nama jendela utama (disimpan dalam variabel agar tidak typo)
NAMA_WIN = 'Dashboard Pengolahan Citra'

def nothing(x):
    pass

# Setup Jendela dan Slider
cv2.namedWindow(NAMA_WIN)
cv2.createTrackbar('Terang', NAMA_WIN, 50, 100, nothing)
cv2.createTrackbar('Ambang', NAMA_WIN, 127, 255, nothing)
cv2.createTrackbar('Rotasi', NAMA_WIN, 0, 360, nothing)

print("Program Jalan! Tekan 'q' untuk keluar.")

while True:
    # Ambil nilai slider menggunakan NAMA_WIN yang sama
    val_bright = cv2.getTrackbarPos('Terang', NAMA_WIN) - 50
    val_biner = cv2.getTrackbarPos('Ambang', NAMA_WIN)
    val_rotasi = cv2.getTrackbarPos('Rotasi', NAMA_WIN)

    # --- 2. GRAYSCALE ---
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    gray_3ch = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)

    # --- 3. NEGATIF ---
    negatif = 255 - img

    # --- 4. BINER ---
    _, biner_raw = cv2.threshold(gray, val_biner, 255, cv2.THRESH_BINARY)
    biner = cv2.cvtColor(biner_raw, cv2.COLOR_GRAY2BGR)

    # --- 5. BRIGHTNESS ---
    bright = cv2.convertScaleAbs(img, alpha=1, beta=val_bright)

    # --- 6. ROTASI ---
    (h, w) = img.shape[:2]
    pusat = (w // 2, h // 2)
    M = cv2.getRotationMatrix2D(pusat, val_rotasi, 1.0)
    rotasi = cv2.warpAffine(img, M, (w, h))

    # --- 7. HISTOGRAM ---
    hist_panel = np.zeros((img.shape[0], img.shape[1], 3), dtype=np.uint8)
    warna = [(255, 0, 0), (0, 255, 0), (0, 0, 255)] # B, G, R
    for i, col in enumerate(warna):
        hist = cv2.calcHist([img], [i], None, [256], [0, 256])
        cv2.normalize(hist, hist, 0, hist_panel.shape[0]-10, cv2.NORM_MINMAX)
        points = np.int32(np.column_stack((np.arange(256), hist_panel.shape[0] - hist)))
        for j in range(len(points)-1):
            cv2.line(hist_panel, tuple(points[j]), tuple(points[j+1]), col, 1)
    
    # --- PENGGABUNGAN PANEL ---
    # Baris 1: Asli, Gray, Negatif, Biner
    baris1 = np.hstack([img, gray_3ch, negatif, biner])
    # Baris 2: Brightness, Rotasi, Histogram, Kosong (Blank)
    baris2 = np.hstack([bright, rotasi, hist_panel, np.zeros_like(img)])
    
    dashboard = np.vstack([baris1, baris2])

    # Tambah Label Teks agar rapi
    cv2.putText(dashboard, "ASLI | GRAY | NEGATIF | BINER", (10, 20), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
    cv2.putText(dashboard, "BRIGHT | ROTASI | HISTOGRAM", (10, dashboard.shape[0] - 10), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)

    cv2.imshow(NAMA_WIN, dashboard)

    # Tekan 'q' untuk keluar
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cv2.destroyAllWindows()