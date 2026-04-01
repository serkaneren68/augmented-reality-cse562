import numpy as np


def _sample_in_sphere(count: int, radius: float, rng: np.random.Generator) -> np.ndarray:
    """
    Verilen yarıçapta, 3B küre içinde yaklaşık uniform rastgele noktalar üretir.
    """
    # Rastgele yön
    directions = rng.normal(size=(count, 3))
    directions /= np.linalg.norm(directions, axis=1, keepdims=True)

    # Yarıçap içinde rastgele uzaklık (r^(1/3) ile hacimsel uniform)
    radii = (rng.random(count) ** (1.0 / 3.0)) * radius
    return directions * radii[:, None]


def _random_rotation(max_angle_deg: float, rng: np.random.Generator) -> np.ndarray:
    """
    Her eksen için [0, max_angle_deg] aralığında rastgele Euler açıları seçip
    bunlardan 3x3 rotasyon matrisi üretir.
    """
    rx_deg, ry_deg, rz_deg = rng.uniform(0.0, max_angle_deg, size=3)
    rx, ry, rz = np.deg2rad([rx_deg, ry_deg, rz_deg])

    cx, sx = np.cos(rx), np.sin(rx)
    cy, sy = np.cos(ry), np.sin(ry)
    cz, sz = np.cos(rz), np.sin(rz)

    rot_x = np.array([
        [1.0, 0.0, 0.0],
        [0.0,  cx, -sx],
        [0.0,  sx,  cx],
    ])

    rot_y = np.array([
        [ cy, 0.0,  sy],
        [0.0, 1.0, 0.0],
        [-sy, 0.0,  cy],
    ])

    rot_z = np.array([
        [ cz, -sz, 0.0],
        [ sz,  cz, 0.0],
        [0.0,  0.0, 1.0],
    ])

    # Z * Y * X sırası
    return rot_z @ rot_y @ rot_x


def _write_point_cloud(points: np.ndarray, path: str) -> None:
    """
    Noktaları şu formatta kaydeder:
      satır1: N
      satır2: x1 x2 ... xN
      satır3: y1 y2 ... yN
      satır4: z1 z2 ... zN
    """
    n_points = points.shape[0]

    with open(path, "w") as f:
        f.write(f"{n_points}\n")
        f.write(" ".join(f"{v:.6f}" for v in points[:, 0]) + "\n")
        f.write(" ".join(f"{v:.6f}" for v in points[:, 1]) + "\n")
        f.write(" ".join(f"{v:.6f}" for v in points[:, 2]) + "\n")


def generate_point_clouds(
    n_P: int = 80,
    n_Q: int = 120,
    match_ratio: float = 0.6,      # >= 0.5
    seed: int = 0,
    file_P: str = "P.txt",
    file_Q: str = "Q.txt",
    file_RT: str = "RT_groundtruth.txt",
    # ---- şekil / layout kontrolleri ----
    cluster_radius_P: float = 1.0,  # P bulutunun yarıçapı
    cluster_radius_Q: float = 1.0,  # Q bulutu (eşleşmeyen ekler) yarıçapı
    min_T: float = 10.0,            # iki küme merkezi arası min mesafe
    max_T: float = 20.0,            # iki küme merkezi arası max mesafe
    max_deg: float = 60.0,          # her eksen için max dönme (derece)
    center_range: float = 20.0,     # center_P seçimi için [-range, range]
    noise_sigma: float = 0.0        # matched Q noktalarına opsiyonel gürültü
) -> None:
    """
    İki sırasız 3B nokta kümesi P ve Q üretir:

      - P: center_P etrafında küresel dağılımlı
      - Q: center_Q etrafında, bir kısmı tam olarak Q = R*P + T ilişkisinin sonucu,
           geri kalanı da bu Q kümesinin içinde serbest rastgele noktalar.

      - n_P ve n_Q farklı olabilir, satır sıraları karıştırılır (unordered).
      - match_ratio * min(n_P, n_Q) kadar nokta rigid transform ile tam eşleşir.
    """
    if not (0.5 <= match_ratio <= 1.0):
        raise ValueError("match_ratio must be >= 0.5")
    if max_T < min_T or min_T < 0.0:
        raise ValueError("Invalid T range: ensure 0 <= min_T <= max_T")

    rng = np.random.default_rng(seed)

    # Eşleşecek nokta sayısı
    num_matches = int(np.ceil(match_ratio * min(n_P, n_Q)))
    print(f"Exact matches (k): {num_matches}")

    # 1) P kümesi için merkez seçimi
    center_P = rng.uniform(-center_range, center_range, size=3)

    # 2) Rastgele rotasyon matrisi
    R = _random_rotation(max_deg, rng)

    # 3) T vektörü: rastgele yön + [min_T, max_T] arası büyüklük
    direction = rng.normal(size=3)
    direction /= np.linalg.norm(direction)
    distance = rng.uniform(min_T, max_T)
    T = direction * distance

    # Q kümesi merkezi: R*center_P + T olacak şekilde
    center_Q = R @ center_P + T

    # 4) Eşleşen alt küme (P_match & Q_match)
    P_match_offsets = _sample_in_sphere(num_matches, cluster_radius_P, rng)
    P_match = center_P + P_match_offsets

    if noise_sigma > 0.0:
        noise = rng.normal(scale=noise_sigma, size=P_match.shape)
    else:
        noise = 0.0

    Q_match = (R @ P_match.T).T + T + noise

    # 5) P tarafında ekstra noktalar
    remaining_P = n_P - num_matches
    if remaining_P > 0:
        P_extra = _sample_in_sphere(remaining_P, cluster_radius_P, rng) + center_P
        P_full = np.vstack([P_match, P_extra])
    else:
        P_full = P_match.copy()

    # 6) Q tarafında ekstra noktalar (center_Q etrafında)
    remaining_Q = n_Q - num_matches
    if remaining_Q > 0:
        Q_extra = _sample_in_sphere(remaining_Q, cluster_radius_Q, rng) + center_Q
        Q_full = np.vstack([Q_match, Q_extra])
    else:
        Q_full = Q_match.copy()

    # 7) Karıştır (unordered olsun)
    rng.shuffle(P_full)
    rng.shuffle(Q_full)

    # 8) Dosyalara yaz
    _write_point_cloud(P_full, file_P)
    _write_point_cloud(Q_full, file_Q)

    # Ground truth kayıt (R, T ve merkezler)
    with open(file_RT, "w") as f:
        f.write("# R (3x3)\n")
        for row in R:
            f.write(" ".join(f"{val:.6f}" for val in row) + "\n")

        f.write("# T (3)\n")
        f.write(" ".join(f"{val:.6f}" for val in T) + "\n")

        f.write("# centers\n")
        f.write("center_P " + " ".join(f"{val:.6f}" for val in center_P) + "\n")
        f.write("center_Q " + " ".join(f"{val:.6f}" for val in center_Q) + "\n")

    print(f"Saved P: {file_P} (n={n_P})")
    print(f"Saved Q: {file_Q} (m={n_Q})")
    print(f"|T| (center separation) ≈ {np.linalg.norm(T):.3f}")
    print("Done ✅")


if __name__ == "__main__":
    generate_point_clouds(
        n_P=40,
        n_Q=50,
        match_ratio=0.80,
        seed=42,
        file_P="P.txt",
        file_Q="Q.txt",
        file_RT="groundtruth.txt",
        cluster_radius_P=5.0,
        cluster_radius_Q=5.0,
        min_T=10.0,
        max_T=25.0,
        max_deg=60.0,
        center_range=10.0,
        noise_sigma=0.0,
    )
