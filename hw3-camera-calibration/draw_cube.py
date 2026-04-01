import cv2
import numpy as np
import os
 
# --- 1. AYARLAR ---
INPUT_FILE = "clicked_points.txt"
OUTPUT_FOLDER = "output_final_fixed"
MM_PER_PIXEL = 0.26
 
if not os.path.exists(OUTPUT_FOLDER):
    os.makedirs(OUTPUT_FOLDER)
 
# --- 2. VERİ OKUMA ---
def load_data(filename):
    data_map = {}
    if not os.path.exists(filename): return {}
    with open(filename, "r") as f:
        img_name = None
        for line in f:
            line = line.strip()
            if not line: continue
            if line.startswith("IMG:"):
                img_name = line.split("IMG:")[1].strip()
                if not img_name.startswith("sonuc_"): data_map[img_name] = []
            elif img_name:
                parts = line.split()
                if len(parts) >= 2: data_map[img_name].append([float(parts[0]), float(parts[1])])
    return data_map
 
data = load_data(INPUT_FILE)
 
# --- 3. KRİTİK ADIM: DÜNYA KOORDİNATLARINI İLK RESİMDEN YARAT ---
# Dışarıdan veri girmiyoruz. İlk resmin geometrisini kopyalıyoruz.
 
first_img_name = None
first_img_points = None
# İlk geçerli resmi bul
for name, pts in data.items():
    if len(pts) == 7:
        first_img_name = name
        first_img_points = np.array(pts, dtype=np.float32)
        break
 
if first_img_points is None:
    print("Hata: 7 noktalı veri bulunamadı.")
    exit()
 
print(f"Referans Geometri olarak '{first_img_name}' kullanılıyor.")
 
# Merkez Noktası (Listenin 6. elemanı)
center_pixel = first_img_points[6]
cx_ref, cy_ref = center_pixel[0], center_pixel[1]
 
# 3D Koordinatları Hesapla (Z=0 Düzlemi)
# Formül: (Piksel - MerkezPiksel) * Ölçek
real_points_list = []
for pt in first_img_points:
    # Resim koordinat düzlemini koruyoruz (X sağa, Y aşağı artar)
    # Bu, çakışmaları önler.
    real_x = (pt[0] - cx_ref) * MM_PER_PIXEL
    real_y = (pt[1] - cy_ref) * MM_PER_PIXEL
    real_z = 0.0 # Hepsi masa yüzeyinde
    real_points_list.append([real_x, real_y, real_z])
 
object_points_real = np.array(real_points_list, dtype=np.float32)
 
# Sağlama: Merkez noktası (sonuncu) 0,0,0 olmalı
print("\n--- Oluşturulan Hatasız Dünya Modeli (Son satır 0,0,0 olmalı) ---")
print(object_points_real)
print("---------------------------------------------------------------\n")
 
# --- 4. KALİBRASYON ---
obj_points_list = []
img_points_list = []
valid_images = []
 
for img_name, points in data.items():
    if len(points) == 7:
        img_points_list.append(np.array(points, dtype=np.float32))
        # Hepsine aynı "mükemmel" 3D modeli veriyoruz
        obj_points_list.append(object_points_real)
        valid_images.append(img_name)
 
img_temp = cv2.imread(valid_images[0])
h, w = img_temp.shape[:2]
 
# Kalibrasyonu yap
print("Kamera kalibre ediliyor...")
ret, K, dist, rvecs, tvecs = cv2.calibrateCamera(
    obj_points_list, img_points_list, (w, h), None, None
)
print(f"RMS Hata: {ret:.4f}")
 
# --- 5. KÜP ÇİZİMİ (10 CM) ---
cube_len = 100
# ÖNEMLİ: OpenCV'de Z ekseni kameradan uzaklaştıkça artar.
# Masadan "yukarı" (kameraya doğru) çıkmak için Z NEGATİF olmalıdır.
cube_3d = np.float32([
    [0,0,0], [cube_len,0,0], [cube_len,cube_len,0], [0,cube_len,0],          # Taban (Z=0)
    [0,0,-cube_len], [cube_len,0,-cube_len], [cube_len,cube_len,-cube_len], [0,cube_len,-cube_len] # Tavan (Z=-100)
])
 
def draw_cube_final(img, imgpts):
    imgpts = np.int32(imgpts).reshape(-1, 2)
   
    # 1. MERKEZ NOKTASINI İŞARETLE (Sarı Top) - Bu asla kaymamalı
    origin_pt = tuple(imgpts[0])
    cv2.circle(img, origin_pt, 8, (0, 255, 255), -1) # Sarı dolu daire
    cv2.circle(img, origin_pt, 10, (0, 0, 0), 2)     # Siyah çerçeve
   
    # 2. Taban (Yeşil)
    cv2.drawContours(img, [imgpts[:4]], -1, (0, 255, 0), 3)
   
    # 3. Direkler (Mavi) - Köşeleri birleştir
    for i, j in zip(range(4), range(4, 8)):
        cv2.line(img, tuple(imgpts[i]), tuple(imgpts[j]), (255, 0, 0), 3)
   
    # 4. Tavan (Kırmızı)
    cv2.drawContours(img, [imgpts[4:]], -1, (0, 0, 255), 3)
   
    return img
 
# --- 6. İŞLEM DÖNGÜSÜ ---
print(f"Çizim başlıyor... Sonuçlar: {OUTPUT_FOLDER}")
count = 0
for i, img_name in enumerate(valid_images):
    img = cv2.imread(img_name)
    if img is None: continue
   
    # Pose Estimation
    success, rvec, tvec = cv2.solvePnP(object_points_real, img_points_list[i], K, dist)
   
    if success:
        # İzdüşüm
        projected_points, _ = cv2.projectPoints(cube_3d, rvec, tvec, K, dist)
       
        # Sınır Kontrolü (Uçan çizimler için)
        if np.max(np.abs(projected_points)) < 10000:
            img = draw_cube_final(img, projected_points)
           
            # Bilgi yazısı
            cv2.putText(img, "Sari Nokta = Merkez (0,0,0)", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,255), 2)
           
            cv2.imwrite(os.path.join(OUTPUT_FOLDER, "final_" + img_name), img)
            count += 1
            print(f"-> {img_name} OK")
        else:
             print(f"-> {img_name} HATA: Çizim ekran dışına taştı.")
    else:
        print(f"-> {img_name} PnP Başarısız.")
 
print(f"Tamamlandı. Toplam {count} resim oluşturuldu.")