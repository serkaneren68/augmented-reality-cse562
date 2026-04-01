import cv2
import numpy as np
import glob
import os
 
# --- 1. DÜNYA KOORDİNATLARI ---
object_points_real = np.array([
    [ 433.21,  -132.20, 0.0], # mavi sol üst
    [ 389.59,  -116.75, 0.0], # mavi sağ alt
    [-108.93,    39.11, 0.0], # beyaz kutudaki
    [ 382.80,    71.87, 0.0], # mavi kablo ucu
    [ 659.01,  -715.80, 0.0], # kitap sağ-alt
    [ 353.64,   113.70, 0.0], # yeşil kablo ucu
    [0.0, 0.0, 0.0]           # merkez
], dtype=np.float32)
 
point_names = [
    "#mavi sol üst", "#mavi sağ alt", "#beyaz kutudaki",
    "#mavi kablo ucu", "#kitap sağ-alt", "#yeşil kablo ucu", "merkez"
]
 
# --- AYARLAR ---
SAVE_FILE = "clicked_points.txt"  # Artık TXT dosyası
images = glob.glob('*.jpg')
 
# --- YARDIMCI FONKSİYONLAR (TXT OKUMA/YAZMA) ---
def load_points_from_txt(filename):
    data = {}
    if not os.path.exists(filename):
        return data
   
    current_img = None
    with open(filename, "r") as f:
        lines = f.readlines()
        for line in lines:
            line = line.strip()
            if not line: continue
           
            # Resim başlığı mı? (Örn: IMG:resim1.jpg)
            if line.startswith("IMG:"):
                current_img = line.split("IMG:")[1].strip()
                data[current_img] = []
            else:
                # Koordinat satırı mı? (Örn: 120.5 300.2)
                if current_img:
                    parts = line.split()
                    if len(parts) == 2:
                        data[current_img].append([float(parts[0]), float(parts[1])])
    return data
 
def save_points_to_txt(filename, data):
    with open(filename, "w") as f:
        for img_name, points in data.items():
            f.write(f"IMG:{img_name}\n") # Başlık
            for p in points:
                # Matris formatında x ve y
                f.write(f"{p[0]:.2f} {p[1]:.2f}\n")
            f.write("\n") # Okunabilirlik için boşluk
 
# --- 2. VERİ YÖNETİMİ ---
saved_data = load_points_from_txt(SAVE_FILE)
if saved_data:
    print(f"Bulundu: {SAVE_FILE}. {len(saved_data)} resim için veri yüklendi.")
else:
    print("Kayıt dosyası bulunamadı veya boş, sıfırdan başlanıyor.")
 
# Tıklama değişkenleri
roi_center = None
fine_point = None
 
def select_roi(event, x, y, flags, param):
    global roi_center
    if event == cv2.EVENT_LBUTTONDOWN: roi_center = (x, y)
 
def select_fine(event, x, y, flags, param):
    global fine_point
    if event == cv2.EVENT_LBUTTONDOWN: fine_point = (x, y)
 
# --- 3. ANA DÖNGÜ ---
obj_points_list = []
img_points_list = []
valid_images_count = 0
target_point_count = len(point_names) # Otomatik olarak 7 algılayacak
 
print(f"\nToplam {len(images)} resim bulundu.")
print("Kontroller: 's' -> Atla, 'ESC' -> Çıkış\n")
 
for fname in images:
    img = cv2.imread(fname)
    if img is None: continue
   
    key_name = os.path.basename(fname)
    current_points = []
   
    # --- DURUM KONTROLÜ ---
    # Not: TXT'den yüklerken list of list gelir, numpy array'e çevirmemiz gerekmez şimdilik
    if key_name in saved_data and len(saved_data[key_name]) == target_point_count:
        print(f"[HAZIR] {key_name} verisi TXT dosyasından yüklendi.")
        current_points = saved_data[key_name]
       
        # Hızlı görsel doğrulama
        disp = cv2.resize(img, (800, int(800*img.shape[0]/img.shape[1])))
        scale_disp = 800 / img.shape[1]
        for p in current_points:
            cv2.circle(disp, (int(p[0]*scale_disp), int(p[1]*scale_disp)), 5, (0,255,0), -1)
        cv2.imshow("Islem", disp)
        cv2.waitKey(200)
       
    else:
        # --- TIKLAMA SÜRECİ ---
        print(f"\n>>> İŞLENİYOR: {key_name}")
        h, w = img.shape[:2]
       
        target_w = 1500.0
        scale = target_w / w
        dim = (int(w*scale), int(h*scale))
        img_small = cv2.resize(img, dim)
       
        skipped = False
       
        for i, p_name in enumerate(point_names):
            roi_center = None
            while roi_center is None:
                disp_copy = img_small.copy()
                cv2.putText(disp_copy, f"SEC ({i+1}/{target_point_count}): {p_name}", (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,255), 2)
                cv2.imshow("Genel", disp_copy)
                cv2.setMouseCallback("Genel", select_roi)
                k = cv2.waitKey(10)
                if k == ord('s'): skipped = True; break
                elif k == 27: save_points_to_txt(SAVE_FILE, saved_data); exit()
           
            if skipped: break
           
            # Zoom
            real_cx, real_cy = int(roi_center[0]/scale), int(roi_center[1]/scale)
            crop_s = 1200
            x1, y1 = max(0, real_cx-crop_s//2), max(0, real_cy-crop_s//2)
            x2, y2 = min(w, real_cx+crop_s//2), min(h, real_cy+crop_s//2)
            img_crop = img[y1:y2, x1:x2].copy()
           
            fine_point = None
            cv2.imshow("Zoom", img_crop)
            cv2.setMouseCallback("Zoom", select_fine)
           
            while fine_point is None:
                if cv2.waitKey(10) == ord('s'): skipped = True; break
           
            if skipped: break
           
            gx, gy = fine_point[0]+x1, fine_point[1]+y1
            current_points.append([gx, gy])
           
            sx, sy = int(gx*scale), int(gy*scale)
            cv2.circle(img_small, (sx, sy), 5, (0,0,255), -1)
            cv2.destroyWindow("Zoom")
           
        cv2.destroyWindow("Genel")
       
        if skipped or len(current_points) != target_point_count:
            print(f"{key_name} atlandı.")
            continue
       
        # --- VERİYİ GÜNCELLE VE TXT OLARAK KAYDET ---
        saved_data[key_name] = current_points
        save_points_to_txt(SAVE_FILE, saved_data)
        print(f"-> {key_name} TXT dosyasına yazıldı.")
 
    # Kalibrasyon listesine ekle
    # Önceki kodda burası 5'ti, target_point_count (7) yaptık.
    if len(current_points) == target_point_count:
        img_points_list.append(np.array(current_points, dtype=np.float32))
        obj_points_list.append(object_points_real)
        valid_images_count += 1
 
cv2.destroyAllWindows()
 
if valid_images_count < 3:
    print(f"Yetersiz veri. En az 3 resim gerekli. Şu anki geçerli: {valid_images_count}")
    exit()
 
# --- 4. KALİBRASYON ---
print("\n--- KALİBRASYON HESAPLANIYOR ---")
h, w = cv2.imread(images[0]).shape[:2]
 
ret, K, dist, rvecs, tvecs = cv2.calibrateCamera(
    obj_points_list,
    img_points_list,
    (w, h),
    None,
    None
)
 
print(f"Hata Payı (RMS): {ret}")
print("K Matrisi:\n", K)
print("Distortion:\n", dist)
 
np.savez("camera_params.npz", K=K, dist=dist)
print("Parametreler 'camera_params.npz' dosyasına kaydedildi.")