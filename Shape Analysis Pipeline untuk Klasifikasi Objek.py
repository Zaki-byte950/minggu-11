"""
SHAPE ANALYSIS PIPELINE UNTUK KLASIFIKASI OBJEK
Dataset: Apel, Pisang, Jeruk

FITUR:
1. Region Properties
2. Moments & Hu Moments
3. Chain Codes
4. Polygonal Approximation
5. Fourier Descriptors
6. k-NN Classification
7. Confusion Matrix
8. Accuracy Comparison

Author: Ahmad Zaki
"""

import cv2
import os
import warnings
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import LeaveOneOut, cross_val_score
from sklearn.metrics import confusion_matrix
from scipy.interpolate import interp1d

warnings.filterwarnings('ignore')

# =========================================================
# FOLDER
# =========================================================

OUT_DIR = 'out2'
os.makedirs(OUT_DIR, exist_ok=True)

# =========================================================
# DATASET
# =========================================================

classes = ['apel', 'pisang', 'jeruk']

paths = [
    'apel.jpg',
    'pisang.jpg',
    'jeruk.jpg'
]

# =========================================================
# LOAD + AUGMENTATION
# =========================================================

def load_and_augment(path):

    orig = cv2.imread(path)

    if orig is None:
        raise FileNotFoundError(f'File tidak ditemukan: {path}')

    gray = cv2.cvtColor(orig, cv2.COLOR_BGR2GRAY)

    gray = cv2.resize(gray, (256, 256))

    blur = cv2.GaussianBlur(gray, (7, 7), 0)

    _, bw = cv2.threshold(
        blur,
        0,
        255,
        cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
    )

    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE,
        (7, 7)
    )

    bw = cv2.morphologyEx(bw, cv2.MORPH_CLOSE, kernel)
    bw = cv2.morphologyEx(bw, cv2.MORPH_OPEN, kernel)

    imgs = []

    scales = [0.7, 0.8, 0.9, 1.0, 1.1, 1.2, 0.85, 0.95]
    rotations = [0, 15, 30, 45, -15, -30, 60, -45]

    h, w = bw.shape
    cx, cy = w // 2, h // 2

    for s, r in zip(scales, rotations):

        M = cv2.getRotationMatrix2D((cx, cy), r, s)

        # translasi posisi
        tx = np.random.randint(-15, 15)
        ty = np.random.randint(-15, 15)

        M[:, 2] += [tx, ty]

        aug = cv2.warpAffine(
            bw,
            M,
            (w, h),
            flags=cv2.INTER_NEAREST,
            borderValue=0
        )

        imgs.append(aug)

    return imgs, orig

# =========================================================
# BUILD DATASET
# =========================================================

dataset_imgs = {}
dataset_origs = {}

dataset_raw = []
dataset_labels = []

for cls, path in zip(classes, paths):

    imgs, orig = load_and_augment(path)

    dataset_imgs[cls] = imgs
    dataset_origs[cls] = orig

    for im in imgs:
        dataset_raw.append(im)
        dataset_labels.append(cls)

dataset_labels = np.array(dataset_labels)

print(f"Dataset: {len(dataset_raw)} gambar")
print(f"Kelas: {classes}")

# =========================================================
# FOTO ASLI
# =========================================================

fig, axes = plt.subplots(1, 3, figsize=(12, 4))

fig.suptitle(
    'Foto Asli Dataset',
    fontsize=14,
    fontweight='bold'
)

for ax, cls in zip(axes, classes):

    img = cv2.imread(f'{cls}.jpg')

    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    ax.imshow(rgb)

    ax.set_title(
        cls.capitalize(),
        fontsize=12,
        fontweight='bold'
    )

    ax.set_xticks([])
    ax.set_yticks([])

plt.tight_layout()

plt.savefig(
    f'{OUT_DIR}/00_foto_asli.png',
    dpi=130,
    bbox_inches='tight'
)

plt.close()

print("Saved: 00_foto_asli.png")

# =========================================================
# VISUALISASI DATASET
# =========================================================

fig, axes = plt.subplots(3, 8, figsize=(20, 8))

fig.suptitle(
    'Dataset Buah (Rotasi, Ukuran, Posisi)',
    fontsize=13,
    fontweight='bold'
)

colors = ['#E74C3C', '#F1C40F', '#E67E22']

for r, cls in enumerate(classes):

    for c, img in enumerate(dataset_imgs[cls]):

        ax = axes[r][c]

        ax.imshow(img, cmap='gray')

        ax.set_xticks([])
        ax.set_yticks([])

        ax.set_title(f'S{c+1}', fontsize=8)

        if c == 0:
            ax.set_ylabel(
                cls.capitalize(),
                fontsize=11,
                fontweight='bold',
                color=colors[r]
            )

plt.tight_layout()

plt.savefig(
    f'{OUT_DIR}/01_dataset.png',
    dpi=130,
    bbox_inches='tight'
)

plt.close()

print("Saved: 01_dataset.png")

# =========================================================
# REGION PROPERTIES
# =========================================================

def extract_region_props(img):

    contours, _ = cv2.findContours(
        img,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_NONE
    )

    if not contours:
        return None

    cnt = max(contours, key=cv2.contourArea)

    area = cv2.contourArea(cnt)

    perimeter = cv2.arcLength(cnt, True)

    M = cv2.moments(cnt)

    if M['m00'] == 0:
        return None

    cx = int(M['m10'] / M['m00'])
    cy = int(M['m01'] / M['m00'])

    x, y, w, h = cv2.boundingRect(cnt)

    hull = cv2.convexHull(cnt)

    hull_area = cv2.contourArea(hull)

    aspect_ratio = float(w) / h if h else 0

    extent = area / (w * h) if w * h else 0

    solidity = area / hull_area if hull_area else 0

    return {
        'area': area,
        'perimeter': perimeter,
        'centroid': (cx, cy),
        'bbox': (x, y, w, h),
        'aspect_ratio': aspect_ratio,
        'extent': extent,
        'solidity': solidity,
        'contour': cnt,
        'hull': hull
    }

all_props = [extract_region_props(im) for im in dataset_raw]

# =========================================================
# VISUALISASI CONTOUR
# =========================================================

fig, axes = plt.subplots(3, 8, figsize=(20, 8))

fig.suptitle(
    'Contour, Bounding Box, Centroid, Convex Hull',
    fontsize=13,
    fontweight='bold'
)

for idx in range(24):

    r = idx // 8
    c = idx % 8

    ax = axes[r][c]

    vis = cv2.cvtColor(dataset_raw[idx], cv2.COLOR_GRAY2RGB)

    p = all_props[idx]

    if p:

        cv2.drawContours(
            vis,
            [p['contour']],
            -1,
            (255, 0, 0),
            2
        )

        cv2.drawContours(
            vis,
            [p['hull']],
            -1,
            (255, 255, 0),
            2
        )

        bx, by, bw, bh = p['bbox']

        cv2.rectangle(
            vis,
            (bx, by),
            (bx + bw, by + bh),
            (0, 255, 0),
            2
        )

        cv2.circle(
            vis,
            p['centroid'],
            5,
            (255, 0, 255),
            -1
        )

    ax.imshow(vis)

    ax.set_xticks([])
    ax.set_yticks([])

plt.tight_layout()

plt.savefig(
    f'{OUT_DIR}/02_contours.png',
    dpi=130,
    bbox_inches='tight'
)

plt.close()

print("Saved: 02_contours.png")

# =========================================================
# REGION TABLE
# =========================================================

fig, ax = plt.subplots(figsize=(18, 10))

ax.axis('off')

col_labels = [
    'No',
    'Kelas',
    'Area',
    'Perimeter',
    'Centroid',
    'Aspect Ratio',
    'Extent',
    'Solidity'
]

rows_data = []

for i, (p, lbl) in enumerate(zip(all_props, dataset_labels)):

    rows_data.append([
        str(i + 1),
        lbl,
        f"{p['area']:.0f}",
        f"{p['perimeter']:.1f}",
        f"{p['centroid']}",
        f"{p['aspect_ratio']:.3f}",
        f"{p['extent']:.3f}",
        f"{p['solidity']:.3f}"
    ])

table = ax.table(
    cellText=rows_data,
    colLabels=col_labels,
    loc='center',
    cellLoc='center'
)

table.auto_set_font_size(False)
table.set_fontsize(8)
table.scale(1, 1.5)

plt.title(
    'Tabel Properti Region',
    fontsize=13,
    fontweight='bold'
)

plt.savefig(
    f'{OUT_DIR}/03_region_table.png',
    dpi=130,
    bbox_inches='tight'
)

plt.close()

print("Saved: 03_region_table.png")

# =========================================================
# MOMENTS
# =========================================================

def compute_moments(img):

    contours, _ = cv2.findContours(
        img,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_NONE
    )

    cnt = max(contours, key=cv2.contourArea)

    M = cv2.moments(cnt)

    hu = cv2.HuMoments(M).flatten()

    hu_log = -np.sign(hu) * np.log10(np.abs(hu) + 1e-10)

    return {
        'spatial': {
            'm00': M['m00'],
            'm10': M['m10'],
            'm01': M['m01']
        },

        'central': {
            'mu20': M['mu20'],
            'mu02': M['mu02'],
            'mu11': M['mu11']
        },

        'hu': hu,
        'hu_log': hu_log
    }

all_moments = [compute_moments(im) for im in dataset_raw]

# =========================================================
# HU MOMENTS CHART
# =========================================================

fig, axes = plt.subplots(1, 3, figsize=(14, 5))

fig.suptitle(
    'Hu Moments',
    fontsize=13,
    fontweight='bold'
)

for ci, cls in enumerate(classes):

    idxs = [
        i for i, l in enumerate(dataset_labels)
        if l == cls
    ]

    hu_arr = np.array([
        all_moments[i]['hu_log']
        for i in idxs
    ])

    mean_h = np.mean(hu_arr, axis=0)

    std_h = np.std(hu_arr, axis=0)

    axes[ci].bar(
        range(7),
        mean_h,
        color=colors[ci],
        edgecolor='black'
    )

    axes[ci].errorbar(
        range(7),
        mean_h,
        yerr=std_h,
        fmt='none',
        color='black'
    )

    axes[ci].set_title(cls.capitalize())

    axes[ci].set_xticks(range(7))

    axes[ci].set_xticklabels([
        f'H{i+1}' for i in range(7)
    ])

plt.tight_layout()

plt.savefig(
    f'{OUT_DIR}/04_hu_moments.png',
    dpi=130,
    bbox_inches='tight'
)

plt.close()

print("Saved: 04_hu_moments.png")

# =========================================================
# CHAIN CODE
# =========================================================

def get_chain_code(contour, direction=8):

    pts = contour.reshape(-1, 2)

    dx_map8 = {
        (1,0):0,
        (1,1):1,
        (0,1):2,
        (-1,1):3,
        (-1,0):4,
        (-1,-1):5,
        (0,-1):6,
        (1,-1):7
    }

    dx_map4 = {
        (1,0):0,
        (0,1):1,
        (-1,0):2,
        (0,-1):3
    }

    dm = dx_map8 if direction == 8 else dx_map4

    codes = []

    for i in range(len(pts)-1):

        dx = max(-1, min(1, int(pts[i+1][0]-pts[i][0])))
        dy = max(-1, min(1, int(pts[i+1][1]-pts[i][1])))

        if (dx, dy) in dm:
            codes.append(dm[(dx, dy)])

    return codes

# =========================================================
# CHAIN CODE VISUALIZATION
# =========================================================

fig, axes = plt.subplots(2, 3, figsize=(14, 8))

fig.suptitle(
    'Chain Code Distribution',
    fontsize=13,
    fontweight='bold'
)

for ci, cls in enumerate(classes):

    idx = list(dataset_labels).index(cls)

    cnt = all_props[idx]['contour']

    cc4 = get_chain_code(cnt, 4)
    cc8 = get_chain_code(cnt, 8)

    # 4 direction
    ax4 = axes[0][ci]

    vals4, cnts4 = np.unique(cc4, return_counts=True)

    ax4.bar(vals4, cnts4, color=colors[ci])

    ax4.set_title(f'{cls} - 4 Direction')

    # 8 direction
    ax8 = axes[1][ci]

    vals8, cnts8 = np.unique(cc8, return_counts=True)

    ax8.bar(vals8, cnts8, color=colors[ci])

    ax8.set_title(f'{cls} - 8 Direction')

plt.tight_layout()

plt.savefig(
    f'{OUT_DIR}/05_chain_codes.png',
    dpi=130,
    bbox_inches='tight'
)

plt.close()

print("Saved: 05_chain_codes.png")

# =========================================================
# POLYGONAL APPROXIMATION
# =========================================================

fig, axes = plt.subplots(2, 3, figsize=(14, 8))

fig.suptitle(
    'Polygonal Approximation',
    fontsize=13,
    fontweight='bold'
)

for ei, eps in enumerate([1.0, 3.0]):

    for ci, cls in enumerate(classes):

        idx = list(dataset_labels).index(cls)

        cnt = all_props[idx]['contour']

        approx = cv2.approxPolyDP(
            cnt,
            eps,
            True
        )

        pts = approx.reshape(-1, 2)

        ax = axes[ei][ci]

        ax.imshow(dataset_raw[idx], cmap='gray')

        poly = plt.Polygon(
            pts,
            fill=False,
            edgecolor='red',
            linewidth=2
        )

        ax.add_patch(poly)

        ax.scatter(
            pts[:,0],
            pts[:,1],
            color='blue'
        )

        ax.set_title(
            f'{cls} ε={eps}'
        )

        ax.set_xticks([])
        ax.set_yticks([])

plt.tight_layout()

plt.savefig(
    f'{OUT_DIR}/06_polygonal.png',
    dpi=130,
    bbox_inches='tight'
)

plt.close()

print("Saved: 06_polygonal.png")

# =========================================================
# FOURIER DESCRIPTORS
# =========================================================

def fourier_descriptors(contour, n_desc=None):

    pts = contour.reshape(-1,2).astype(np.float64)

    z = pts[:,0] + 1j * pts[:,1]

    fd = np.fft.fft(z)

    fd[0] = 0

    fd = fd / (np.abs(fd[1]) + 1e-10)

    if n_desc:

        n = len(fd)

        half = n_desc // 2

        mask = np.zeros(n, dtype=complex)

        mask[:half] = fd[:half]

        mask[-half:] = fd[-half:]

        return mask

    return fd

def reconstruct(fd, n_pts=300):

    rec = np.fft.ifft(fd)

    t_old = np.linspace(0, 1, len(rec))

    t_new = np.linspace(0, 1, n_pts)

    fx = interp1d(
        t_old,
        np.real(rec),
        kind='linear'
    )

    fy = interp1d(
        t_old,
        np.imag(rec),
        kind='linear'
    )

    return fx(t_new), fy(t_new)

# =========================================================
# FOURIER RECONSTRUCTION
# =========================================================

fig, axes = plt.subplots(3, 4, figsize=(16, 11))

fig.suptitle(
    'Fourier Descriptor Reconstruction',
    fontsize=13,
    fontweight='bold'
)

for ci, cls in enumerate(classes):

    idx = list(dataset_labels).index(cls)

    cnt = all_props[idx]['contour']

    ax0 = axes[ci][0]

    ax0.imshow(dataset_raw[idx], cmap='gray')

    pts = cnt.reshape(-1, 2)

    ax0.plot(pts[:,0], pts[:,1], 'b-')

    ax0.set_title(f'{cls} Original')

    ax0.set_xticks([])
    ax0.set_yticks([])

    for ni, nd in enumerate([5, 10, 20]):

        ax = axes[ci][ni+1]

        ax.imshow(dataset_raw[idx], cmap='gray', alpha=0.3)

        fd = fourier_descriptors(cnt, nd)

        rx, ry = reconstruct(fd)

        ax.plot(rx, ry, 'r-', linewidth=2)

        ax.set_title(f'{nd} Descriptor')

        ax.set_xticks([])
        ax.set_yticks([])

plt.tight_layout()

plt.savefig(
    f'{OUT_DIR}/07_fourier.png',
    dpi=130,
    bbox_inches='tight'
)

plt.close()

print("Saved: 07_fourier.png")

# =========================================================
# FEATURE EXTRACTION
# =========================================================

def extract_all_features(img):

    p = extract_region_props(img)

    m = compute_moments(img)

    cnt = p['contour']

    fd = fourier_descriptors(cnt)

    fd_norm = np.abs(fd[1:21])

    cc8 = get_chain_code(cnt, 8)

    cc_hist = np.zeros(8)

    for c in cc8:
        cc_hist[c] += 1

    if cc_hist.sum() > 0:
        cc_hist /= cc_hist.sum()

    return {
        'region': np.array([
            p['aspect_ratio'],
            p['extent'],
            p['solidity']
        ]),

        'hu': m['hu_log'],

        'fd': fd_norm,

        'cc': cc_hist
    }

all_feats = [
    extract_all_features(im)
    for im in dataset_raw
]

# =========================================================
# BUILD FEATURE MATRIX
# =========================================================

def build_X(feat_list, keys):

    X = []

    for f in feat_list:

        X.append(
            np.concatenate([f[k] for k in keys])
        )

    return np.array(X)

# =========================================================
# CLASSIFICATION
# =========================================================

y = dataset_labels

combos = {

    'Region Only': ['region'],

    'Hu Moments': ['hu'],

    'Fourier Desc': ['fd'],

    'Chain Code': ['cc'],

    'Region + Hu': ['region', 'hu'],

    'Region + FD': ['region', 'fd'],

    'Hu + FD': ['hu', 'fd'],

    'Hu + CC': ['hu', 'cc'],

    'Semua Fitur': ['region', 'hu', 'fd', 'cc']
}

loo = LeaveOneOut()

results = {}

print("\n=== AKURASI ===")

for name, keys in combos.items():

    X = build_X(all_feats, keys)

    scaler = StandardScaler()

    Xs = scaler.fit_transform(X)

    knn = KNeighborsClassifier(
        n_neighbors=3
    )

    scores = cross_val_score(
        knn,
        Xs,
        y,
        cv=loo,
        scoring='accuracy'
    )

    results[name] = {
        'acc': scores.mean()
    }

    print(f"{name:20s}: {scores.mean():.3f}")

best = max(results, key=lambda k: results[k]['acc'])

print(f"\nFitur terbaik: {best}")

# =========================================================
# CONFUSION MATRIX
# =========================================================

best_keys = combos[best]

Xb = build_X(all_feats, best_keys)

scaler = StandardScaler()

Xbs = scaler.fit_transform(Xb)

y_pred = []

for i in range(len(Xbs)):

    Xtr = np.delete(Xbs, i, 0)
    ytr = np.delete(y, i)

    model = KNeighborsClassifier(n_neighbors=3)

    model.fit(Xtr, ytr)

    pred = model.predict(Xbs[i:i+1])[0]

    y_pred.append(pred)

cm = confusion_matrix(
    y,
    y_pred,
    labels=classes
)

fig, ax = plt.subplots(figsize=(7, 6))

im = ax.imshow(cm, cmap='Blues')

plt.colorbar(im)

ax.set_xticks(range(3))
ax.set_yticks(range(3))

ax.set_xticklabels(classes)
ax.set_yticklabels(classes)

ax.set_xlabel('Prediksi')
ax.set_ylabel('Aktual')

ax.set_title(
    f'Confusion Matrix ({best})',
    fontsize=13,
    fontweight='bold'
)

for i in range(3):
    for j in range(3):

        ax.text(
            j,
            i,
            str(cm[i, j]),
            ha='center',
            va='center',
            fontsize=13,
            fontweight='bold'
        )

plt.tight_layout()

plt.savefig(
    f'{OUT_DIR}/08_confusion_matrix.png',
    dpi=130,
    bbox_inches='tight'
)

plt.close()

print("Saved: 08_confusion_matrix.png")

# =========================================================
# ACCURACY COMPARISON
# =========================================================

fig, ax = plt.subplots(figsize=(12, 6))

names = list(results.keys())

accs = [results[k]['acc'] for k in names]

bars = ax.bar(
    range(len(names)),
    accs,
    color='#4ECDC4',
    edgecolor='black'
)

ax.set_xticks(range(len(names)))

ax.set_xticklabels(
    names,
    rotation=35,
    ha='right'
)

ax.set_ylim(0, 1.1)

ax.set_ylabel('Accuracy')

ax.set_title(
    'Perbandingan Akurasi Fitur',
    fontsize=13,
    fontweight='bold'
)

for b, a in zip(bars, accs):

    ax.text(
        b.get_x() + b.get_width()/2,
        a + 0.02,
        f'{a:.1%}',
        ha='center'
    )

plt.tight_layout()

plt.savefig(
    f'{OUT_DIR}/09_accuracy_comparison.png',
    dpi=130,
    bbox_inches='tight'
)

plt.close()

print("Saved: 09_accuracy_comparison.png")

# =========================================================
# SUMMARY
# =========================================================

summary = []

summary.append("="*60)
summary.append("RINGKASAN HASIL")
summary.append("="*60)
summary.append("")

summary.append("Dataset:")
summary.append("- Apel")
summary.append("- Pisang")
summary.append("- Jeruk")
summary.append("")

summary.append("Augmentasi:")
summary.append("- Rotasi")
summary.append("- Skala")
summary.append("- Translasi")
summary.append("")

summary.append("AKURASI:")
summary.append("")

for k, v in sorted(
    results.items(),
    key=lambda x: -x[1]['acc']
):

    summary.append(
        f"{k:20s}: {v['acc']:.3f}"
    )

summary.append("")
summary.append(f"FITUR TERBAIK: {best}")
summary.append("")

summary.append("REKOMENDASI:")
summary.append("- Hu Moments cocok untuk rotasi")
summary.append("- Fourier Descriptor cocok untuk bentuk kompleks")
summary.append("- Chain Code cocok untuk analisis kontur")
summary.append("- Region Properties cocok untuk objek sederhana")

summary.append("")
summary.append("="*60)

with open(f'{OUT_DIR}/summary.txt', 'w') as f:

    f.write('\n'.join(summary))

print("\n".join(summary))

print("\nDONE")
print(f"Hasil tersimpan di folder: {OUT_DIR}")