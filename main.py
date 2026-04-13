#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
圆片计数器 (Polka Dot Counter)
用于统计打孔后圆片数量的程序
将打孔圆片铺在白色背景上拍照，拖入文件夹后自动统计数量并导出 Excel 报告
"""

import tkinter as tk
from tkinter import ttk, filedialog, messagebox
from pathlib import Path
import threading
import os

import cv2
import numpy as np
from PIL import Image, ImageTk
from openpyxl import Workbook
from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
from datetime import datetime

IMAGE_EXTENSIONS = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.tif', '.webp'}


# ─── 自动校准：从图片中推断圆片半径 ──────────────────────────────────────────

def _cv_imread(image_path):
    """cv2.imread 的中文路径兼容版本"""
    buf = np.frombuffer(Path(image_path).read_bytes(), dtype=np.uint8)
    return cv2.imdecode(buf, cv2.IMREAD_COLOR)


def _cv_imwrite(image_path, img):
    """cv2.imwrite 的中文路径兼容版本"""
    ext = Path(image_path).suffix.lower() or '.jpg'
    params = [cv2.IMWRITE_JPEG_QUALITY, 97] if ext in ('.jpg', '.jpeg') else []
    ok, buf = cv2.imencode(ext, img, params)
    if ok:
        Path(image_path).write_bytes(buf.tobytes())
    return ok


def _resize_for_detection(img, max_long=1200):
    """
    将图片缩小到最长边 ≤ max_long，返回 (缩小图, 缩放比例)。
    检测在小图上进行，速度随分辨率平方降低，结果再按比例还原。
    """
    H, W = img.shape[:2]
    scale = min(max_long / max(W, H), 1.0)
    if scale < 0.99:
        small = cv2.resize(img, (max(int(W * scale), 1), max(int(H * scale), 1)),
                           interpolation=cv2.INTER_AREA)
        return small, scale
    return img, 1.0


def _enhance_for_counter(img_bgr,
                          bg_strength=0.92, white_point=230,
                          brightness=0, contrast=1.0,
                          saturation=1.0, sharpen=0.5):
    """
    自动增强一张图片：去除阴影、还原白色背景。
    直接覆盖原图时调用。参数经过调优，适合打孔圆片拍摄场景。
    """
    src = img_bgr.astype(np.float32)
    H, W = src.shape[:2]

    # 背景估计（快速）
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    LONG = 300
    sc = min(LONG / max(W, H), 1.0)
    sw, sh = max(1, int(W*sc)), max(1, int(H*sc))
    small  = cv2.resize(gray, (sw, sh), interpolation=cv2.INTER_AREA)
    bg_sm  = cv2.GaussianBlur(small, (0, 0), sigmaX=20, sigmaY=20)
    bg     = cv2.resize(bg_sm, (W, H), interpolation=cv2.INTER_LINEAR).astype(np.float32)

    # 对每个通道做加法补偿
    result = src.copy()
    for c in range(3):
        result[:, :, c] = np.clip(result[:, :, c] + (white_point - bg) * bg_strength,
                                  0, 255)

    # 亮度 & 对比度
    if brightness != 0 or contrast != 1.0:
        result = np.clip(result * contrast + brightness, 0, 255)

    result = result.astype(np.uint8)

    # 饱和度
    if saturation != 1.0:
        hsv = cv2.cvtColor(result, cv2.COLOR_BGR2HSV).astype(np.float32)
        hsv[:, :, 1] = np.clip(hsv[:, :, 1] * saturation, 0, 255)
        result = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)

    # 轻微锐化
    if sharpen > 0:
        blur = cv2.GaussianBlur(result, (0, 0), sigmaX=2)
        result = cv2.addWeighted(result, 1 + sharpen, blur, -sharpen, 0)
        result = np.clip(result, 0, 255).astype(np.uint8)

    return result


def auto_calibrate(image_path, uniform_size=False):
    """
    分析一张图片，自动推断圆片的典型半径。

    思路：用宽松参数检测所有可能的圆形轮廓，取半径的众数（最集中的簇）
    作为代表尺寸，避免噪点和边框干扰。

    Returns:
        (median_r, min_r, max_r)  —— 若失败则返回 None
    """
    img = _cv_imread(image_path)
    if img is None:
        return None

    img, scale = _resize_for_detection(img)    # 缩小加速
    approx_max_r = min(img.shape[:2]) // 8
    binary = _get_binary(img, min_r=5, max_r=approx_max_r)
    # 注意：后续算出的 med_r 是在缩小图坐标系中的，返回前要除以 scale 还原

    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL,
                                   cv2.CHAIN_APPROX_SIMPLE)

    img_area = img.shape[0] * img.shape[1]
    radii = []

    for cnt in contours:
        area = cv2.contourArea(cnt)
        # 面积过滤：不能太小（噪点）也不能太大（整个背景）
        if area < 50 or area > img_area * 0.05:
            continue
        perim = cv2.arcLength(cnt, True)
        if perim < 1:
            continue
        circ = 4 * np.pi * area / (perim ** 2)
        if circ < 0.55:          # 宽松圆度阈值
            continue
        _, r = cv2.minEnclosingCircle(cnt)
        radii.append(r)

    if len(radii) < 1:
        return None

    radii = np.array(radii)

    # 只有 1-2 个轮廓时，直接用它们的中位数，无需聚类
    if len(radii) < 3:
        med_r_scaled = float(np.median(radii))
        med_r = max(5, int(med_r_scaled / scale))
        min_r = max(5, int(med_r * 0.60))
        max_r = int(med_r * 1.50)
        return med_r, min_r, max_r

    # 用核密度直方图找最集中的半径簇（而非简单中位数，以过滤异常值）
    hist, edges = np.histogram(radii, bins=min(60, len(radii)))
    peak_bin    = np.argmax(hist)
    peak_r      = (edges[peak_bin] + edges[peak_bin + 1]) / 2

    # 只取在众数半径 ±40% 范围内的样本，再求中位数
    mask    = np.abs(radii - peak_r) / peak_r < 0.40
    if mask.sum() < 1:
        med_r_scaled = float(np.median(radii))
    else:
        med_r_scaled = float(np.median(radii[mask]))
    # 还原回原图坐标系（auto_calibrate 内部缩小了图片）
    med_r = max(5, int(med_r_scaled / scale))
    if uniform_size:
        # 打孔机模式：圆片大小一致，收紧范围
        min_r = max(5, int(med_r * 0.78))
        max_r = int(med_r * 1.25)
    else:
        min_r = max(5, int(med_r * 0.65))
        max_r = int(med_r * 1.40)
    return med_r, min_r, max_r


# ─── 圆形检测核心算法 ─────────────────────────────────────────────────────────

def _get_binary(img, min_r, max_r=80):
    """
    灰度 → 光照补偿 → Otsu 二值化 → 形态学清理

    背景估计策略（快速）：
      先把图片缩到最长边 ≤ 300px 的小图，做 sigma=15 的 Gaussian 模糊，
      再放大回原尺寸作为背景估计——对任何分辨率都在 100ms 内完成。

    双通道融合：灰度 Otsu OR 饱和度阈值，使浅色但有彩色花纹的圆片也能被检出。
    """
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    H, W = gray.shape

    # ── 快速背景估计（缩小 → 模糊 → 放大） ─────────────────────────────────
    LONG = 300
    scale = min(LONG / max(W, H), 1.0)
    sw, sh = max(int(W * scale), 1), max(int(H * scale), 1)
    small   = cv2.resize(gray, (sw, sh), interpolation=cv2.INTER_AREA)
    bg_sm   = cv2.GaussianBlur(small, (0, 0), sigmaX=15, sigmaY=15)
    bg      = cv2.resize(bg_sm, (W, H), interpolation=cv2.INTER_LINEAR).astype(np.float32)

    # 加法补偿：把暗区垫亮（不做除法，避免反色）
    # 系数 0.92 使灰色/阴影背景更彻底地还原为白色
    target     = 230.0
    correction = (target - bg) * 0.92
    normalized = np.clip(gray.astype(np.float32) + correction, 0, 255).astype(np.uint8)

    k       = max(3, int(min_r * 0.3) | 1)
    blurred = cv2.GaussianBlur(normalized, (k, k), 0)
    _, binary_gray = cv2.threshold(blurred, 0, 255,
                                   cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

    # ── 饱和度通道：捕捉浅色但有彩色花纹的圆片 ──────────────────────────────
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    sat = hsv[:, :, 1]
    sat_blur = cv2.GaussianBlur(sat, (k, k), 0)
    # 白色背景饱和度接近 0；有颜色的圆片饱和度明显更高
    sat_thresh = max(20, int(np.percentile(sat_blur, 85)))
    binary_sat = (sat_blur > sat_thresh).astype(np.uint8) * 255

    # 两通道融合（OR）：任一通道认为是前景，就算是
    binary = cv2.bitwise_or(binary_gray, binary_sat)

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN,  kernel, iterations=1)
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel, iterations=2)
    return binary


def _watershed_split(binary, img, expected_area, min_area, max_single_area):
    """
    分水岭分割：对二值图执行分水岭，返回每个种子区域的
    (面积, 轮廓, 中心x, 中心y) 列表。
    大色块按 area/expected_area 决定种子数量，实现粘连分离。
    """
    dist     = cv2.distanceTransform(binary, cv2.DIST_L2, 5)
    sure_fg  = np.zeros_like(binary)
    _, cc_lb = cv2.connectedComponents(binary)
    n_cc     = cc_lb.max()

    for lbl in range(1, n_cc + 1):
        mask       = (cc_lb == lbl).astype(np.uint8)
        blob_area  = cv2.countNonZero(mask)
        local_dist = dist * mask
        local_max  = local_dist.max()
        if local_max == 0 or blob_area < min_area:
            continue

        # 预估这个色块含几个圆片
        n_est = max(1, round(blob_area / expected_area))

        if n_est == 1:
            # 单个圆片：直接用中心区作种子
            thresh = local_max * 0.45
            sure_fg[local_dist >= thresh] = 255
        else:
            # 多个粘连：用更严格阈值，让每个子峰独立成种子
            thresh = local_max * 0.60
            sure_fg[local_dist >= thresh] = 255

    dilate_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    sure_bg  = cv2.dilate(binary, dilate_k, iterations=3)
    unknown  = cv2.subtract(sure_bg, sure_fg)

    _, markers = cv2.connectedComponents(sure_fg)
    markers    = markers + 1
    markers[unknown == 255] = 0
    markers    = cv2.watershed(img, markers)

    results = []
    for lbl in np.unique(markers):
        if lbl <= 1 or lbl == -1:
            continue
        mask = (markers == lbl).astype(np.uint8) * 255
        area = cv2.countNonZero(mask)
        cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL,
                                   cv2.CHAIN_APPROX_SIMPLE)
        if not cnts:
            continue
        cnt      = max(cnts, key=cv2.contourArea)
        M        = cv2.moments(cnt)
        cx = int(M['m10'] / M['m00']) if M['m00'] else mask.shape[1] // 2
        cy = int(M['m01'] / M['m00']) if M['m00'] else mask.shape[0] // 2
        results.append((area, cnt, cx, cy))
    return results


def detect_circles(image_path, min_r, max_r,
                   circularity_thresh=0.50, blob_mode=False, uniform_size=False):
    """
    检测白色背景上的圆片。

    blob_mode=False（圆形模式）:
        分水岭 + 圆度验证，适合机器打孔的规整圆片。

    blob_mode=True（色块模式）:
        直接数连通域，只按面积筛选，完全不管形状。
        原理：背景够白时，每个色块就是一个圆片；
              大色块按面积与典型单圆之比估算数量（处理粘连）。
    """
    img = _cv_imread(image_path)
    if img is None:
        return 0, None

    img, scale   = _resize_for_detection(img)         # 缩小加速
    min_r_s      = max(3, int(min_r * scale))         # 半径随比例缩放
    max_r_s      = max(6, int(max_r * scale))

    binary = _get_binary(img, min_r_s, max_r_s)

    if blob_mode:
        count, annotated, centers_det = _detect_blob_mode(
            img, binary, min_r_s, max_r_s, uniform_size=uniform_size)
        # Scale centers back to original image coordinate space
        centers_orig = [(cx / scale, cy / scale, r / scale)
                        for cx, cy, r in centers_det]
        return count, annotated, centers_orig

    # ── 圆形模式：分水岭 + 圆度 ──────────────────────────────────────────────
    min_area      = np.pi * (min_r_s ** 2) * 0.35
    max_area      = np.pi * (max_r_s ** 2) * 1.8
    expected_area = np.pi * ((min_r_s + max_r_s) / 2) ** 2

    regions   = _watershed_split(binary, img, expected_area, min_area, max_area * 4)
    annotated = img.copy()
    count     = 0

    for area, cnt, cx, cy in regions:
        if area < min_area or area > max_area:
            continue
        perim = cv2.arcLength(cnt, True)
        if perim < 1:
            continue
        circ = 4 * np.pi * area / (perim ** 2)
        if circ < circularity_thresh:
            continue
        (_, _), r = cv2.minEnclosingCircle(cnt)
        if not (min_r_s <= int(r) <= max_r_s):
            continue

        count += 1
        r_draw = int(r)
        cv2.circle(annotated, (cx, cy), r_draw, (0, 210, 0), 2)
        cv2.circle(annotated, (cx, cy), 3,      (0, 0, 255), -1)
        cv2.putText(annotated, str(count),
                    (cx - 8, cy - r_draw - 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 60, 0), 1, cv2.LINE_AA)

    # Circle mode: scale centers back to original space
    centers_orig = [(int(cx / scale), int(cy / scale), int(r / scale))
                    for _, cnt, cx, cy in regions
                    for _, r in [cv2.minEnclosingCircle(cnt)]]
    return count, annotated, []


def _detect_blob_mode(img, binary, min_r, max_r, uniform_size=False):
    """
    色块模式核心。返回 (count, annotated, centers)
      centers: [(cx, cy, r), ...] 在检测图坐标系中
    """
    expected_area = np.pi * ((min_r + max_r) / 2) ** 2

    if uniform_size:
        min_area   = expected_area * 0.35
        max_single = expected_area * 1.50
    else:
        min_area   = expected_area * 0.10
        max_single = expected_area * 1.70

    n_lbl, lbl_map, stats, centroids = cv2.connectedComponentsWithStats(binary)

    annotated = img.copy()
    count     = 0
    centers   = []   # (cx, cy, r) in detection-image pixels

    for lbl in range(1, n_lbl):
        area = int(stats[lbl, cv2.CC_STAT_AREA])
        if area < min_area:
            continue

        if area <= max_single:
            n = 1
        else:
            n = max(1, round(area / expected_area))
            if n > 8:
                continue

        mask = (lbl_map == lbl).astype(np.uint8) * 255
        cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not cnts:
            continue
        cnt = max(cnts, key=cv2.contourArea)

        cx     = int(centroids[lbl][0])
        cy     = int(centroids[lbl][1])
        r_draw = max(5, int(np.sqrt(area / np.pi)))

        cv2.drawContours(annotated, [cnt], -1, (0, 210, 0), 2)
        cv2.circle(annotated, (cx, cy), 3, (0, 0, 255), -1)

        for k in range(n):
            count += 1
            centers.append((cx, cy, r_draw))
            off_x = int((k - (n - 1) / 2) * r_draw * 0.9) if n > 1 else 0
            cv2.putText(annotated, str(count),
                        (cx + off_x - 6, cy - r_draw - 5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 50, 0), 1, cv2.LINE_AA)

    return count, annotated, centers


# ─── 主应用程序 ───────────────────────────────────────────────────────────────


# ─── 主应用程序 ───────────────────────────────────────────────────────────────

class PolkaDotCounter:
    def __init__(self, root):
        self.root = root
        self.root.title("圆片计数器 — Polka Dot Counter")
        self.root.geometry("1300x780")
        self.root.minsize(960, 620)

        # 状态变量
        self.folder_path = tk.StringVar()
        self.min_r       = tk.IntVar(value=20)
        self.max_r       = tk.IntVar(value=80)
        self.circularity = tk.DoubleVar(value=0.65)

        self.image_files      = []       # Path 列表
        self.results          = {}       # filename -> count
        self.annotated_cache  = {}       # filename -> cv2 BGR image
        self.current_idx      = 0
        self._stop_flag       = False
        self._current_cv      = None     # 当前预览的 cv2 图像
        self.blob_mode        = tk.BooleanVar(value=False)  # 色块模式开关

        # 量测工具状态
        self._display_scale   = 1.0      # 预览图缩放比例（canvas像素 / 原图像素）
        self._img_x0          = 0        # 预览图左上角在 canvas 中的 x 偏移
        self._img_y0          = 0        # 预览图左上角在 canvas 中的 y 偏移
        self._measure_mode    = False
        self._m_start         = None     # 拖拽起点 (canvas_x, canvas_y)
        self._m_line_id       = None
        self._m_text_id       = None
        self._last_measured_r = None     # 最近一次量测的半径（原图像素）

        # ── 缩放 / 平移 ─────────────────────────────────────────────────
        self._zoom         = 1.0
        self._pan_img_x    = 0.0   # 当前视口左上角在原图中的 x（像素）
        self._pan_img_y    = 0.0
        self._drag_pan_st  = None  # (start_cx, start_cy, orig_pan_x, orig_pan_y)

        # 左键点击 vs 拖拽判断
        self._btn1_start      = None
        self._btn1_pan_mode   = False
        self._btn1_pan_origin = None

        # ── 手动套索标注 ─────────────────────────────────────────────────
        self._lasso_mode   = tk.StringVar(value='add')
        self._lasso_active = False
        self._lasso_pts    = []    # [(img_x, img_y), ...]
        self._lasso_ids    = []    # canvas item ids（套索叠加层）
        self._marker_ids   = []    # canvas item ids（已标注标记层）
        self._lasso_status = tk.StringVar(value='')
        # _adj[fname] = {'add': [...], 'rm': [...], 'manual_add': int, 'manual_sub': int}
        self._adj           = {}
        self._manual_add_var = tk.StringVar(value='0')
        self._manual_sub_var = tk.StringVar(value='0')
        self._centers_cache = {}   # fname -> [(cx,cy,r)...] 原图坐标系

        self._build_ui()
        self._try_enable_dnd()

    # ── UI 构建 ───────────────────────────────────────────────────────────────

    def _build_ui(self):
        self.root.columnconfigure(0, weight=0, minsize=230)
        self.root.columnconfigure(1, weight=3)
        self.root.columnconfigure(2, weight=0, minsize=290)
        self.root.rowconfigure(0, weight=1)
        self.root.rowconfigure(1, weight=0)

        self._panel_left()
        self._panel_center()
        self._panel_right()
        self._status_bar()

    def _panel_left(self):
        f = ttk.LabelFrame(self.root, text=" 控制面板 ", padding=12)
        f.grid(row=0, column=0, sticky='nsew', padx=(8, 4), pady=(8, 4))
        f.columnconfigure(0, weight=1)
        r = 0

        # 文件夹选择
        ttk.Label(f, text="图片文件夹:").grid(row=r, column=0, sticky='w')
        r += 1
        ttk.Entry(f, textvariable=self.folder_path).grid(
            row=r, column=0, sticky='ew', pady=(2, 4))
        r += 1

        browse_row = ttk.Frame(f)
        browse_row.grid(row=r, column=0, sticky='ew', pady=(0, 4))
        browse_row.columnconfigure(0, weight=1)
        ttk.Button(browse_row, text="浏览文件夹...", command=self._browse).grid(
            row=0, column=0, sticky='ew', padx=(0, 4))
        tk.Button(browse_row, text="❓ 操作说明",
                  command=self._show_help,
                  bg='#5c5f77', fg='white',
                  font=('微软雅黑', 9), relief='flat',
                  padx=6, pady=3, cursor='hand2'
                  ).grid(row=0, column=1, sticky='ew')
        r += 1

        # 拖放区域
        self.drop_zone = tk.Label(
            f, text="或将文件夹拖放至此",
            bg='#ddeeff', fg='#336699',
            relief='groove', bd=2, height=3,
            font=('微软雅黑', 9)
        )
        self.drop_zone.grid(row=r, column=0, sticky='ew', pady=(0, 12))
        r += 1

        ttk.Separator(f).grid(row=r, column=0, sticky='ew', pady=6)
        r += 1

        # 检测参数
        ttk.Label(f, text="检测参数", font=('微软雅黑', 9, 'bold')).grid(
            row=r, column=0, sticky='w', pady=(2, 6))
        r += 1

        for label, var, lo, hi in [
            ("最小半径 (像素)", self.min_r,       5,   200),
            ("最大半径 (像素)", self.max_r,       20,  600),
        ]:
            ttk.Label(f, text=label + ":").grid(row=r, column=0, sticky='w')
            r += 1
            pf = ttk.Frame(f)
            pf.grid(row=r, column=0, sticky='ew', pady=(2, 8))
            pf.columnconfigure(1, weight=1)
            ttk.Entry(pf, textvariable=var, width=5).grid(row=0, column=0, padx=(0, 6))
            ttk.Scale(pf, variable=var, from_=lo, to=hi,
                      orient='horizontal').grid(row=0, column=1, sticky='ew')
            r += 1

        ttk.Label(f, text="圆度阈值 (0.3 ~ 1.0):").grid(row=r, column=0, sticky='w')
        r += 1
        pf = ttk.Frame(f)
        pf.grid(row=r, column=0, sticky='ew', pady=(2, 12))
        pf.columnconfigure(1, weight=1)
        ttk.Entry(pf, textvariable=self.circularity, width=5).grid(row=0, column=0, padx=(0, 6))
        ttk.Scale(pf, variable=self.circularity, from_=0.3, to=1.0,
                  orient='horizontal').grid(row=0, column=1, sticky='ew')
        r += 1

        ttk.Separator(f).grid(row=r, column=0, sticky='ew', pady=6)
        r += 1

        # 检测模式选择
        mode_f = ttk.LabelFrame(f, text=" 检测模式 ", padding=6)
        mode_f.grid(row=r, column=0, sticky='ew', pady=(0, 8))
        mode_f.columnconfigure(0, weight=1)
        r += 1

        ttk.Radiobutton(mode_f, text="圆形模式（规整打孔圆片）",
                        variable=self.blob_mode, value=False).grid(
            row=0, column=0, sticky='w')
        ttk.Radiobutton(mode_f, text="色块模式（任意形状均可）",
                        variable=self.blob_mode, value=True).grid(
            row=1, column=0, sticky='w', pady=(4, 0))
        ttk.Label(mode_f,
                  text="色块模式：背景白净后，\n任何深色区域都算圆片",
                  foreground='#666', font=('微软雅黑', 7)).grid(
            row=2, column=0, sticky='w', pady=(4, 0))

        ttk.Separator(mode_f).grid(row=3, column=0, sticky='ew', pady=(8, 4))
        self.uniform_size = tk.BooleanVar(value=True)
        ttk.Checkbutton(
            mode_f, text="✂ 大小均匀（打孔机）\n  自动过滤尺寸异常的小点",
            variable=self.uniform_size
        ).grid(row=4, column=0, sticky='w')
        ttk.Label(mode_f,
                  text="勾选后：只统计尺寸接近典型圆的色块",
                  foreground='#666', font=('微软雅黑', 7)).grid(
            row=5, column=0, sticky='w', pady=(2, 0))

        # ★ 一键自动处理（最常用，放最上面）
        self.auto_btn = tk.Button(
            f, text="★ 自动校准 + 一键处理全部",
            command=self._auto_start,
            bg='#1a6fc4', fg='white',
            font=('微软雅黑', 10, 'bold'),
            relief='raised', bd=2, pady=6, cursor='hand2'
        )
        self.auto_btn.grid(row=r, column=0, sticky='ew', pady=(0, 2))
        r += 1

        ttk.Label(
            f, text="↑ 无需调参数，放入文件夹直接点这个",
            foreground='#1a6fc4', font=('微软雅黑', 8)
        ).grid(row=r, column=0, sticky='w', pady=(0, 6))
        r += 1

        # 增强当前图片（背景发灰/有阴影时先用这个）
        self.enhance_btn = tk.Button(
            f, text="🌟 增强当前图片（覆盖原文件）",
            command=self._enhance_current,
            bg='#c47a1a', fg='white',
            font=('微软雅黑', 9, 'bold'),
            relief='raised', bd=2, pady=5, cursor='hand2'
        )
        self.enhance_btn.grid(row=r, column=0, sticky='ew', pady=(0, 2))
        r += 1

        ttk.Label(
            f, text="↑ 当前图片背景偏灰/有阴影时点这个，再重新处理",
            foreground='#c47a1a', font=('微软雅黑', 7)
        ).grid(row=r, column=0, sticky='w', pady=(0, 10))
        r += 1

        ttk.Separator(f).grid(row=r, column=0, sticky='ew', pady=4)
        r += 1

        # 手动微调区（折叠提示）
        ttk.Label(
            f, text="手动微调（可选）", font=('微软雅黑', 8, 'bold'),
            foreground='#666'
        ).grid(row=r, column=0, sticky='w', pady=(4, 2))
        r += 1

        ttk.Button(f, text="测试当前图片", command=self._test_single).grid(
            row=r, column=0, sticky='ew', pady=2)
        r += 1

        self.start_btn = ttk.Button(f, text="用当前参数批量处理", command=self._start)
        self.start_btn.grid(row=r, column=0, sticky='ew', pady=2)
        r += 1

        self.stop_btn = ttk.Button(f, text="停止", command=self._stop, state='disabled')
        self.stop_btn.grid(row=r, column=0, sticky='ew', pady=2)
        r += 1

    def _panel_center(self):
        f = ttk.LabelFrame(self.root, text=" 图像预览 ", padding=6)
        f.grid(row=0, column=1, sticky='nsew', padx=4, pady=(8, 4))
        f.rowconfigure(0, weight=1)
        f.columnconfigure(0, weight=1)

        self.canvas = tk.Canvas(f, bg='#1e1e1e', highlightthickness=0)
        self.canvas.grid(row=0, column=0, sticky='nsew')

        self.det_label = ttk.Label(
            f, text="请选择包含图片的文件夹",
            font=('微软雅黑', 10, 'bold')
        )
        self.det_label.grid(row=1, column=0, pady=(4, 0))

        # 坐标 + 量测信息行
        info_row = ttk.Frame(f)
        info_row.grid(row=2, column=0, sticky='ew', pady=(2, 2))
        info_row.columnconfigure(0, weight=1)
        self.coord_label = ttk.Label(info_row, text="", foreground='#666',
                                     font=('Consolas', 8))
        self.coord_label.pack(side='left', padx=8)

        nav = ttk.Frame(f)
        nav.grid(row=3, column=0, pady=(0, 4))
        self.prev_btn = ttk.Button(nav, text="◀ 上一张", width=9,
                                   command=self._prev, state='disabled')
        self.prev_btn.pack(side='left', padx=4)
        self.idx_label = ttk.Label(nav, text="— / —", width=12, anchor='center')
        self.idx_label.pack(side='left')
        self.next_btn = ttk.Button(nav, text="下一张 ▶", width=9,
                                   command=self._next, state='disabled')
        self.next_btn.pack(side='left', padx=4)

        ttk.Separator(nav, orient='vertical').pack(side='left', fill='y', padx=8)

        self.measure_btn = ttk.Button(nav, text="📏 量测模式",
                                      command=self._toggle_measure)
        self.measure_btn.pack(side='left', padx=4)

        self.apply_btn = ttk.Button(nav, text="应用量测结果",
                                    command=self._apply_measure, state='disabled')
        self.apply_btn.pack(side='left', padx=4)

        ttk.Separator(nav, orient='vertical').pack(side='left', fill='y', padx=8)

        # 缩放控制
        self._zoom_var = tk.StringVar(value='100%')
        ttk.Button(nav, text='🔍－', width=4, command=self._zoom_out).pack(side='left', padx=2)
        ttk.Label(nav, textvariable=self._zoom_var, width=6, anchor='center').pack(side='left')
        ttk.Button(nav, text='🔍＋', width=4, command=self._zoom_in).pack(side='left', padx=2)
        ttk.Button(nav, text='还原', width=4, command=self._zoom_reset).pack(side='left', padx=4)

        # 套索标注工具栏
        lasso_row = ttk.Frame(f)
        lasso_row.grid(row=4, column=0, sticky='ew', pady=(0, 4))

        self._anno_btn = tk.Button(
            lasso_row, text='✏ 手动标注  OFF',
            command=self._toggle_lasso,
            bg='#555', fg='white', font=('微软雅黑', 9, 'bold'),
            relief='flat', padx=8, pady=3, cursor='hand2'
        )
        self._anno_btn.pack(side='left', padx=(6, 8))

        ttk.Radiobutton(lasso_row, text='＋ 加一',
                        variable=self._lasso_mode, value='add').pack(side='left', padx=4)
        ttk.Radiobutton(lasso_row, text='－ 减一',
                        variable=self._lasso_mode, value='remove').pack(side='left', padx=4)

        ttk.Separator(lasso_row, orient='vertical').pack(side='left', fill='y', padx=8)
        ttk.Label(lasso_row, textvariable=self._lasso_status,
                  foreground='#0055bb', font=('微软雅黑', 8)).pack(side='left')

        manual_row = ttk.Frame(f)
        manual_row.grid(row=5, column=0, sticky='ew', pady=(2, 4))
        ttk.Label(manual_row, text='手填数目：', font=('微软雅黑', 8)).pack(
            side='left', padx=(6, 4))
        ttk.Label(manual_row, text='额外 ＋', font=('微软雅黑', 8)).pack(side='left')
        self._spin_manual_add = tk.Spinbox(
            manual_row, from_=0, to=9999, width=5,
            textvariable=self._manual_add_var, font=('微软雅黑', 9))
        self._spin_manual_add.pack(side='left', padx=(0, 8))
        ttk.Label(manual_row, text='额外 －', font=('微软雅黑', 8)).pack(side='left')
        self._spin_manual_sub = tk.Spinbox(
            manual_row, from_=0, to=9999, width=5,
            textvariable=self._manual_sub_var, font=('微软雅黑', 9))
        self._spin_manual_sub.pack(side='left', padx=(0, 8))
        ttk.Button(manual_row, text='应用手填', width=10,
                   command=self._apply_manual_nums).pack(side='left', padx=4)
        ttk.Label(
            manual_row,
            text='（在自动结果上再增减；与套索标注可同时使用）',
            font=('微软雅黑', 7), foreground='#666'
        ).pack(side='left', padx=4)

        self._spin_manual_add.bind('<Return>', self._apply_manual_nums)
        self._spin_manual_sub.bind('<Return>', self._apply_manual_nums)

        self.canvas.bind('<Configure>',       lambda _: self._refresh_canvas())
        self.canvas.bind('<Motion>',          self._on_mouse_move)
        self.canvas.bind('<ButtonPress-1>',   self._on_btn1_press)
        self.canvas.bind('<B1-Motion>',       self._on_btn1_drag)
        self.canvas.bind('<ButtonRelease-1>', self._on_btn1_release)
        self.canvas.bind('<MouseWheel>',      self._on_wheel)   # Windows 双指滑动
        self.canvas.bind('<Button-4>',        self._on_wheel)   # Linux up
        self.canvas.bind('<Button-5>',        self._on_wheel)   # Linux down
        # 右键拖拽作为备用平移（有鼠标时用）
        self.canvas.bind('<ButtonPress-3>',   self._on_pan_start)
        self.canvas.bind('<B3-Motion>',       self._on_pan_drag)
        self.canvas.bind('<ButtonRelease-3>', self._on_pan_end)
        self.root.bind('<KeyPress>',          self._on_keypress)
        self.canvas.focus_set()

    def _panel_right(self):
        f = ttk.LabelFrame(self.root, text=" 统计结果 ", padding=10)
        f.grid(row=0, column=2, sticky='nsew', padx=(4, 8), pady=(8, 4))
        f.rowconfigure(0, weight=1)
        f.columnconfigure(0, weight=1)

        self.tree = ttk.Treeview(
            f, columns=('file', 'count'), show='headings', selectmode='browse'
        )
        self.tree.heading('file',  text='文件名')
        self.tree.heading('count', text='数量')
        self.tree.column('file',  width=175, anchor='w')
        self.tree.column('count', width=70,  anchor='center')

        sb = ttk.Scrollbar(f, orient='vertical', command=self.tree.yview)
        self.tree.configure(yscrollcommand=sb.set)
        self.tree.grid(row=0, column=0, sticky='nsew')
        sb.grid(row=0, column=1, sticky='ns')
        self.tree.bind('<<TreeviewSelect>>', self._on_tree_select)

        self.total_var = tk.StringVar(value="总计: 0 个")
        ttk.Label(
            f, textvariable=self.total_var,
            font=('微软雅黑', 11, 'bold'), foreground='#0055bb'
        ).grid(row=1, column=0, columnspan=2, pady=(10, 4))

        self.export_btn = ttk.Button(
            f, text="导出 Excel 报告", command=self._export, state='disabled'
        )
        self.export_btn.grid(row=2, column=0, columnspan=2, sticky='ew', pady=3)

        self.delete_btn = tk.Button(
            f, text="🗑 删除选中图片（从文件夹移除）",
            command=self._delete_selected,
            bg='#c0392b', fg='white',
            font=('微软雅黑', 9), relief='flat', pady=4, cursor='hand2'
        )
        self.delete_btn.grid(row=3, column=0, columnspan=2, sticky='ew', pady=(0, 3))

        ttk.Button(f, text="清空结果", command=self._clear).grid(
            row=4, column=0, columnspan=2, sticky='ew')

        # 右键菜单
        self._tree_menu = tk.Menu(self.root, tearoff=0)
        self._tree_menu.add_command(label="🌟 增强此图片", command=self._enhance_selected_from_tree)
        self._tree_menu.add_command(label="🗑 删除此图片", command=self._delete_selected)
        self._tree_menu.add_separator()
        self._tree_menu.add_command(label="取消")
        self.tree.bind('<Button-3>', self._show_tree_menu)

    def _status_bar(self):
        f = ttk.Frame(self.root)
        f.grid(row=1, column=0, columnspan=3, sticky='ew', padx=8, pady=(0, 8))
        f.columnconfigure(0, weight=1)

        self.status = tk.StringVar(value="就绪 — 请选择图片文件夹")
        ttk.Label(f, textvariable=self.status, anchor='w').grid(
            row=0, column=0, sticky='ew')
        self.progress = ttk.Progressbar(f, mode='determinate', maximum=100)
        self.progress.grid(row=1, column=0, sticky='ew', pady=(3, 0))

    # ── 拖放支持 ──────────────────────────────────────────────────────────────

    def _try_enable_dnd(self):
        try:
            from tkinterdnd2 import DND_FILES
            self.drop_zone.drop_target_register(DND_FILES)
            self.drop_zone.dnd_bind('<<Drop>>', self._on_drop)
            self.drop_zone.config(text="将文件夹拖放至此\n（或使用上方按钮）")
        except Exception:
            self.drop_zone.config(
                text="使用上方按钮选择文件夹\n（安装 tkinterdnd2 可启用拖放）",
                fg='#999999'
            )

    def _on_drop(self, event):
        path = event.data.strip('{}').strip('"')
        if Path(path).is_dir():
            self.folder_path.set(path)
            self._load_folder(path)
        else:
            messagebox.showwarning("提示", "请拖入文件夹，而不是单个文件")

    # ── 文件夹加载 ────────────────────────────────────────────────────────────

    def _browse(self):
        path = filedialog.askdirectory(title="选择包含圆片照片的文件夹")
        if path:
            self.folder_path.set(path)
            self._load_folder(path)

    def _show_help(self):
        """弹出操作说明窗口"""
        dlg = tk.Toplevel(self.root)
        dlg.title("操作说明")
        dlg.geometry("680x780")
        dlg.resizable(False, False)
        dlg.grab_set()

        BG, FG, ACC, HEAD = '#1e1e2e', '#cdd6f4', '#89b4fa', '#f38ba8'
        dlg.configure(bg=BG)

        tk.Label(dlg, text="圆片计数器 · 操作说明",
                 bg=BG, fg=ACC, font=('微软雅黑', 14, 'bold')).pack(pady=(16, 2))
        tk.Label(dlg, text="快捷键 / 触控板 / 功能全览",
                 bg=BG, fg='#888', font=('微软雅黑', 9)).pack(pady=(0, 10))

        outer = tk.Frame(dlg, bg=BG)
        outer.pack(fill='both', expand=True, padx=20, pady=(0, 8))
        cv = tk.Canvas(outer, bg=BG, highlightthickness=0)
        sb = ttk.Scrollbar(outer, orient='vertical', command=cv.yview)
        cv.configure(yscrollcommand=sb.set)
        sb.pack(side='right', fill='y')
        cv.pack(side='left', fill='both', expand=True)
        inner = tk.Frame(cv, bg=BG)
        wid = cv.create_window((0, 0), window=inner, anchor='nw')
        inner.bind('<Configure>', lambda e: cv.configure(scrollregion=cv.bbox('all')))
        cv.bind('<Configure>', lambda e: cv.itemconfig(wid, width=e.width))
        cv.bind('<MouseWheel>', lambda e: cv.yview_scroll(-1 if e.delta > 0 else 1, 'units'))

        def sec(title):
            tk.Label(inner, text=f'  {title}', bg='#313244', fg=HEAD,
                     font=('微软雅黑', 10, 'bold'), anchor='w').pack(fill='x', pady=(12, 2))

        def kv(key, desc):
            row = tk.Frame(inner, bg=BG)
            row.pack(fill='x', pady=2, padx=2)
            tk.Label(row, text=key, bg='#2a2a3e', fg=ACC,
                     font=('Consolas', 9), width=26, anchor='w',
                     padx=6, pady=2).pack(side='left')
            tk.Label(row, text=desc, bg=BG, fg=FG,
                     font=('微软雅黑', 9), anchor='w',
                     wraplength=380).pack(side='left', padx=8)

        def tip(text, color='#a6e3a1'):
            tk.Label(inner, text=f'    ✓  {text}', bg=BG, fg=color,
                     font=('微软雅黑', 9), anchor='w').pack(fill='x', padx=4, pady=1)

        def note(text):
            tk.Label(inner, text=f'    ※  {text}', bg=BG, fg='#6c7086',
                     font=('微软雅黑', 8), anchor='w').pack(fill='x', padx=4)

        # ── 基本流程 ──
        sec('📂  基本使用流程')
        kv('① 选择文件夹', '点击「浏览文件夹」或将文件夹拖入左侧拖放区')
        kv('② 一键处理',   '点蓝色大按钮「★ 自动校准 + 一键处理全部」')
        kv('③ 修正偏差',   '有偏差时用套索加/减、手填数目，或先增强图片再重跑')
        kv('④ 导出报告',   '点「导出 Excel 报告」生成 .xlsx 表格')

        # ── 缩放与平移 ──
        sec('🔍  缩放 / 平移')
        kv('双指上下滑动（触控板）', '缩放图像，以鼠标位置为中心')
        kv('单指拖拽（非套索模式）', '平移画面')
        kv('方向键  ← → ↑ ↓',      '平移画面')
        kv('键盘  +  /  −',         '放大 / 缩小')
        kv('导航栏  🔍＋ 🔍－ 还原', '点击缩放，「还原」回 100%')
        note('放大后更容易精准点击套索顶点')

        # ── 手动套索标注 ──
        sec('✏  手动套索标注')
        kv('Space（在画布外按）',    '开启标注模式，按钮变蓝')
        kv('点击「✏ 手动标注」按钮', '同上')
        tk.Label(inner, text='   加计数（选「＋加一」）',
                 bg=BG, fg='#a6e3a1', font=('微软雅黑', 9, 'bold')).pack(anchor='w', padx=4, pady=(6,0))
        kv('  单指点击', '逐个添加套索多边形顶点')
        kv('  Space 或点击首个顶点附近', '闭合确认 → 计数 +1，画黄色圆圈')
        note('适合：程序漏检了某个圆，手动补标')
        tk.Label(inner, text='   减计数（选「－减一」）',
                 bg=BG, fg='#f38ba8', font=('微软雅黑', 9, 'bold')).pack(anchor='w', padx=4, pady=(8,0))
        kv('  单指点击', '圈出要取消的区域')
        kv('  Space 或点击首个顶点附近', '闭合确认 → 移除套索内误检圆，画红叉')
        note('适合：把噪点/污渍误识别为圆，圈掉它')
        kv('Esc',        '取消当前套索，不修改计数')
        kv('Ctrl + Z',   '撤销套索最后一个顶点')

        sec('🔢  手填数目（批量加减）')
        kv('额外 ＋ / 额外 －', '在自动结果上直接加/减总个数，改好后点「应用手填」或按回车')
        note('与套索可同时使用。有效计数 = 自动 − 套索减 + 套索加 + 手填加 − 手填减')

        # ── 图像增强 ──
        sec('🌟  图像增强（背景偏灰 / 有阴影时）')
        kv('🌟 增强当前图片',  '弹出调参窗，实时预览，调好后「✅ 保存并重新检测」')
        kv('背景补偿强度',     '消除阴影，推荐 90-100')
        kv('目标白度',         '让背景更白，推荐 230-250')
        kv('对比度',           '让浅色圆片更突出')
        note('增强会覆盖原图，重要照片请提前备份')

        # ── 检测参数 ──
        sec('⚙  检测参数')
        kv('✂ 大小均匀（打孔机）', '过滤尺寸异常小点（默认已勾，推荐保持）')
        kv('色块模式',             '推荐：任何深色色块都算圆，适合真实照片')
        kv('圆形模式',             '严格检测圆形轮廓，适合极规整的圆片')
        kv('📏 量测模式',          '在画面拖拽测量圆的半径，再点「应用」填参数')

        # ── 统计列表 ──
        sec('📋  统计列表操作')
        kv('点击列表行',       '跳转到该图片')
        kv('右键点击列表行',   '弹出菜单：增强此图 / 删除此图')
        kv('🗑 删除选中图片',  '从文件夹永久删除（不可撤销）')
        kv('清空结果',         '清除检测结果，不删除文件')

        # ── 拍照建议 ──
        sec('📸  拍照建议（提高识别率）')
        for t in ['用纯白 A4 纸铺底',
                  '手机从正上方俯拍，不要斜着拍',
                  '光线均匀，避免强烈阴影（阴天散射光最佳）',
                  '圆片之间尽量不要重叠',
                  '每张照片建议放 50～150 个圆片',
                  '背景偏灰时先点「🌟 增强当前图片」再计数']:
            tip(t)

        tk.Button(dlg, text='关 闭', command=dlg.destroy,
                  bg=ACC, fg='#1e1e2e', font=('微软雅黑', 10, 'bold'),
                  relief='flat', padx=24, pady=6, cursor='hand2'
                  ).pack(pady=(4, 14))

    def _load_folder(self, path):
        p = Path(path)
        files = sorted(
            f for f in p.iterdir() if f.suffix.lower() in IMAGE_EXTENSIONS
        )
        self.image_files = files
        self.current_idx = 0
        self.results.clear()
        self.annotated_cache.clear()
        self._update_tree()
        self.progress.configure(value=0)

        if files:
            self._show_image_raw(files[0])
            self._update_nav()
            self.prev_btn.config(state='disabled')
            self.next_btn.config(state='normal' if len(files) > 1 else 'disabled')
            self.status.set(
                f"已加载 {len(files)} 张图片  ·  文件夹: {p.name}"
                "  —  点击「开始批量处理」"
            )
        else:
            self._current_cv = None
            self.canvas.delete('all')
            self.det_label.config(text="文件夹中未找到图片")
            self.status.set("文件夹中没有支持的图片格式")

    # ── 图像显示 ──────────────────────────────────────────────────────────────

    def _show_image_cv(self, cv_img):
        self._current_cv = cv_img
        self._refresh_canvas()

    def _show_image_raw(self, path):
        img = _cv_imread(path)
        if img is not None:
            self._show_image_cv(img)

    def _refresh_canvas(self):
        if self._current_cv is None:
            return
        H, W = self._current_cv.shape[:2]
        cw = self.canvas.winfo_width()  or 600
        ch = self.canvas.winfo_height() or 400

        # 基础缩放（zoom=1 时让整图恰好放入 canvas）
        base_scale = min(cw / W, ch / H, 1.0)
        eff_scale  = base_scale * self._zoom

        # 视口尺寸（原图像素）
        vp_w = cw / eff_scale
        vp_h = ch / eff_scale

        # 约束 pan，不超出原图范围
        self._pan_img_x = float(np.clip(self._pan_img_x, 0, max(0.0, W - vp_w)))
        self._pan_img_y = float(np.clip(self._pan_img_y, 0, max(0.0, H - vp_h)))

        # 裁剪区域（原图坐标）
        ix0 = int(self._pan_img_x)
        iy0 = int(self._pan_img_y)
        ix1 = min(W, int(self._pan_img_x + vp_w) + 2)
        iy1 = min(H, int(self._pan_img_y + vp_h) + 2)
        if ix1 <= ix0 or iy1 <= iy0:
            return
        crop = self._current_cv[iy0:iy1, ix0:ix1]

        # 目标显示尺寸
        out_w = min(cw, int((ix1 - ix0) * eff_scale))
        out_h = min(ch, int((iy1 - iy0) * eff_scale))
        out_w, out_h = max(1, out_w), max(1, out_h)

        # 居中偏移（zoom=1 时图像小于 canvas 时居中）
        self._img_x0 = (cw - out_w) // 2
        self._img_y0 = (ch - out_h) // 2
        self._display_scale = eff_scale

        rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
        pil = Image.fromarray(rgb).resize((out_w, out_h), Image.LANCZOS)
        self._tk_img = ImageTk.PhotoImage(pil)

        self.canvas.delete('all')
        self.canvas.create_image(self._img_x0, self._img_y0,
                                 anchor='nw', image=self._tk_img)
        # 重绘叠加层
        self._draw_lasso_overlay()
        self._draw_manual_markers()

    # ── 坐标转换 ──────────────────────────────────────────────────────────────

    def _canvas_to_img(self, cx, cy):
        """Canvas 坐标 → 原图坐标（含 pan 偏移）"""
        ix = (cx - self._img_x0) / self._display_scale + self._pan_img_x
        iy = (cy - self._img_y0) / self._display_scale + self._pan_img_y
        return ix, iy

    def _img_to_canvas(self, ix, iy):
        """原图坐标 → Canvas 坐标"""
        cx = (ix - self._pan_img_x) * self._display_scale + self._img_x0
        cy = (iy - self._pan_img_y) * self._display_scale + self._img_y0
        return cx, cy

    def _update_nav(self):
        total = len(self.image_files)
        if total:
            self.idx_label.config(text=f"{self.current_idx + 1} / {total}")
        else:
            self.idx_label.config(text="— / —")
        self.prev_btn.config(state='normal' if self.current_idx > 0 else 'disabled')
        self.next_btn.config(
            state='normal' if self.current_idx < total - 1 else 'disabled'
        )

    def _show_current(self):
        if not self.image_files:
            return
        f = self.image_files[self.current_idx]
        # 切换图片时重置 pan（保留 zoom）
        self._pan_img_x = 0.0
        self._pan_img_y = 0.0
        if f.name in self.annotated_cache:
            self._show_image_cv(self.annotated_cache[f.name])
            self._update_det_label()
        else:
            self._show_image_raw(f)
            self.det_label.config(text=f"{f.name}  （未检测）")
        self._sync_manual_spinboxes()
        self._update_nav()

    def _prev(self):
        if self.current_idx > 0:
            self.current_idx -= 1
            self._show_current()

    def _next(self):
        if self.current_idx < len(self.image_files) - 1:
            self.current_idx += 1
            self._show_current()

    # ── 缩放 / 平移 ───────────────────────────────────────────────────────────

    def _zoom_in(self):
        self._zoom = min(8.0, self._zoom * 1.4)
        self._zoom_var.set(f'{int(self._zoom * 100)}%')
        self._refresh_canvas()

    def _zoom_out(self):
        self._zoom = max(1.0, self._zoom / 1.4)
        self._zoom_var.set(f'{int(self._zoom * 100)}%')
        if self._zoom == 1.0:
            self._pan_img_x = self._pan_img_y = 0.0
        self._refresh_canvas()

    def _zoom_reset(self):
        self._zoom = 1.0
        self._pan_img_x = self._pan_img_y = 0.0
        self._zoom_var.set('100%')
        self._refresh_canvas()

    def _on_wheel(self, event):
        # Windows: event.delta  Linux: event.num
        up = (event.delta > 0) if hasattr(event, 'delta') and event.delta != 0 \
             else (event.num == 4)
        factor = 1.25 if up else (1 / 1.25)
        old_zoom = self._zoom
        self._zoom = float(np.clip(self._zoom * factor, 1.0, 8.0))
        if self._zoom != old_zoom:
            # 以鼠标为中心缩放
            ix, iy = self._canvas_to_img(event.x, event.y)
            self._refresh_canvas()
            ncx, ncy = self._img_to_canvas(ix, iy)
            self._pan_img_x += (event.x - ncx) / self._display_scale
            self._pan_img_y += (event.y - ncy) / self._display_scale
            self._zoom_var.set(f'{int(self._zoom * 100)}%')
            self._refresh_canvas()

    def _on_pan_start(self, event):
        if self._lasso_active:
            return
        self._drag_pan_st = (event.x, event.y, self._pan_img_x, self._pan_img_y)

    def _on_pan_drag(self, event):
        if self._drag_pan_st is None or self._lasso_active:
            return
        sx, sy, px0, py0 = self._drag_pan_st
        self._pan_img_x = px0 - (event.x - sx) / self._display_scale
        self._pan_img_y = py0 - (event.y - sy) / self._display_scale
        self._refresh_canvas()

    def _on_pan_end(self, event):
        self._drag_pan_st = None

    # ── 统一鼠标左键入口（套索 vs 平移） ────────────────────────────────────

    def _on_btn1_press(self, event):
        self.canvas.focus_set()
        self._btn1_start    = (event.x, event.y)
        self._btn1_pan_mode = False   # 还不知道是点击还是拖拽

    def _on_btn1_drag(self, event):
        if self._lasso_active:
            return   # 套索模式下拖拽不平移
        if self._btn1_start is None:
            return
        dx = event.x - self._btn1_start[0]
        dy = event.y - self._btn1_start[1]
        if not self._btn1_pan_mode and (abs(dx) + abs(dy)) > 6:
            self._btn1_pan_mode = True   # 超过阈值，进入平移模式
            self._btn1_pan_origin = (self._btn1_start[0], self._btn1_start[1],
                                     self._pan_img_x, self._pan_img_y)
        if self._btn1_pan_mode:
            sx, sy, px0, py0 = self._btn1_pan_origin
            self._pan_img_x = px0 - (event.x - sx) / self._display_scale
            self._pan_img_y = py0 - (event.y - sy) / self._display_scale
            self._refresh_canvas()

    def _on_btn1_release(self, event):
        if self._btn1_pan_mode:
            self._btn1_pan_mode = False
            self._btn1_start    = None
            return
        # 没有拖拽 → 视为"点击"
        if self._lasso_active:
            self._lasso_add_point(event)
        else:
            self._on_measure_press(event)
            self._on_measure_release(event)
        self._btn1_start = None

    def _on_btn1_drag_measure(self, event):
        """量测工具的拖拽（非平移模式时调用）"""
        if not self._btn1_pan_mode:
            self._on_measure_drag(event)

    # ── 键盘 ──────────────────────────────────────────────────────────────────

    def _on_keypress(self, event):
        step = max(8, int(60 / self._zoom))   # 方向键每次移动的像素数（原图坐标）
        key  = event.keysym
        if key == 'Left':
            self._pan_img_x -= step;  self._refresh_canvas()
        elif key == 'Right':
            self._pan_img_x += step;  self._refresh_canvas()
        elif key == 'Up':
            self._pan_img_y -= step;  self._refresh_canvas()
        elif key == 'Down':
            self._pan_img_y += step;  self._refresh_canvas()
        elif key in ('plus', 'equal', 'KP_Add'):
            self._zoom_in()
        elif key in ('minus', 'KP_Subtract'):
            self._zoom_out()
        elif key == 'space':
            if self._lasso_active:
                self._lasso_confirm()
            else:
                self._toggle_lasso()
        elif key == 'Escape':
            self._lasso_cancel()
        elif key == 'z' and (event.state & 0x4):   # Ctrl+Z 撤销最后一个套索顶点
            if self._lasso_active and self._lasso_pts:
                self._lasso_pts.pop()
                self._draw_lasso_overlay()

    # ── 套索工具 ──────────────────────────────────────────────────────────────

    def _toggle_lasso(self):
        if self._lasso_active:
            self._lasso_cancel()
        else:
            if not self.image_files:
                return
            self._lasso_active = True
            self._lasso_pts = []
            self._anno_btn.config(text='✏ 手动标注  ON', bg='#1a6fc4')
            mode = '＋加计数' if self._lasso_mode.get() == 'add' else '－减计数'
            self._lasso_status.set(
                f'[{mode}] 点击添加顶点 · Space/双击确认 · Esc取消 · Ctrl+Z撤销')

    def _lasso_add_point(self, event):
        ix, iy = self._canvas_to_img(event.x, event.y)
        # 双击：关闭并确认
        if (self._lasso_pts and
                abs(ix - self._lasso_pts[0][0]) < 15 / self._display_scale and
                abs(iy - self._lasso_pts[0][1]) < 15 / self._display_scale):
            self._lasso_confirm()
            return
        self._lasso_pts.append((ix, iy))
        self._draw_lasso_overlay()

    def _lasso_cancel(self):
        self._lasso_active = False
        self._lasso_pts = []
        self._clear_canvas_ids(self._lasso_ids)
        self._lasso_ids = []
        self._anno_btn.config(text='✏ 手动标注  OFF', bg='#555')
        self._lasso_status.set('')

    def _lasso_confirm(self):
        if len(self._lasso_pts) < 3:
            self._lasso_cancel()
            return
        if not self.image_files:
            self._lasso_cancel()
            return

        fname = self.image_files[self.current_idx].name
        self._adj_for(fname)

        mode = self._lasso_mode.get()
        # pointPolygonTest 需要 (N,1,2) 形状
        poly = np.array(self._lasso_pts, dtype=np.float32).reshape(-1, 1, 2)

        if mode == 'add':
            cx = float(np.mean([p[0] for p in self._lasso_pts]))
            cy = float(np.mean([p[1] for p in self._lasso_pts]))
            self._adj[fname]['add'].append((cx, cy))
            msg = f'＋ 已手动添加1个  '
        else:
            removed = 0
            centers = self._centers_cache.get(fname, [])
            if centers:
                # 有圆心数据：找套索内的自动检测圆并标记移除
                already = {(round(x), round(y)) for x, y in self._adj[fname]['rm']}
                for cx, cy, r in centers:
                    key = (round(cx), round(cy))
                    if key not in already:
                        dist = cv2.pointPolygonTest(poly, (float(cx), float(cy)), False)
                        if dist >= 0:
                            self._adj[fname]['rm'].append((cx, cy))
                            already.add(key)
                            removed += 1
            if removed == 0:
                # 兜底：无圆心数据（圆形模式）或套索未套中任何圆心，
                # 使用套索中心点作为手动移除标记，直接减 1
                cx = float(np.mean([p[0] for p in self._lasso_pts]))
                cy = float(np.mean([p[1] for p in self._lasso_pts]))
                self._adj[fname]['rm'].append((cx, cy))
                removed = 1
            msg = f'－ 已移除 {removed} 个  '

        self._lasso_active = False
        self._lasso_pts = []
        self._clear_canvas_ids(self._lasso_ids)
        self._lasso_ids = []
        self._anno_btn.config(text='✏ 手动标注  ON', bg='#1a6fc4')

        eff = self._get_effective_count(fname)
        adj = self._adj[fname]
        ma = int(adj.get('manual_add', 0) or 0)
        ms = int(adj.get('manual_sub', 0) or 0)
        self._lasso_status.set(
            f'{msg}有效计数: {eff}  (自动:{self.results.get(fname,0)} '
            f'+{len(adj["add"])} -{len(adj["rm"])} 手填+{ma}-{ms})'
        )
        self._update_tree()
        self._update_det_label()
        self._draw_manual_markers()

    def _draw_lasso_overlay(self):
        self._clear_canvas_ids(self._lasso_ids)
        self._lasso_ids = []
        if not self._lasso_pts:
            return
        color = '#00dd44' if self._lasso_mode.get() == 'add' else '#ff4444'
        cpts  = [self._img_to_canvas(ix, iy) for ix, iy in self._lasso_pts]
        # 顶点圆点
        for cx, cy in cpts:
            iid = self.canvas.create_oval(cx-5, cy-5, cx+5, cy+5,
                                          fill=color, outline='white', width=1)
            self._lasso_ids.append(iid)
        # 连线
        for i in range(len(cpts) - 1):
            x1, y1 = cpts[i]; x2, y2 = cpts[i + 1]
            iid = self.canvas.create_line(x1, y1, x2, y2,
                                          fill=color, width=2, dash=(5, 3))
            self._lasso_ids.append(iid)
        # 闭合预示线（灰色虚线）
        if len(cpts) >= 3:
            x1, y1 = cpts[-1]; x2, y2 = cpts[0]
            iid = self.canvas.create_line(x1, y1, x2, y2,
                                          fill='#aaa', width=1, dash=(3, 5))
            self._lasso_ids.append(iid)

    def _draw_manual_markers(self):
        self._clear_canvas_ids(self._marker_ids)
        self._marker_ids = []
        if not self.image_files:
            return
        fname = self.image_files[self.current_idx].name
        adj   = self._adj.get(fname) or {'add': [], 'rm': []}
        # 手动增加的：黄色圆圈 + "+"
        for ix, iy in adj['add']:
            cx, cy = self._img_to_canvas(ix, iy)
            r = 14
            iid = self.canvas.create_oval(cx-r, cy-r, cx+r, cy+r,
                                          outline='#ffcc00', width=3)
            self._marker_ids.append(iid)
            iid = self.canvas.create_text(cx, cy, text='+',
                                          fill='#ffcc00', font=('Arial', 14, 'bold'))
            self._marker_ids.append(iid)
        # 手动删除的：红色 ×
        for ix, iy in adj['rm']:
            cx, cy = self._img_to_canvas(ix, iy)
            s = 12
            for dx1, dy1, dx2, dy2 in [(-s,-s,s,s), (s,-s,-s,s)]:
                iid = self.canvas.create_line(cx+dx1, cy+dy1, cx+dx2, cy+dy2,
                                              fill='red', width=3)
                self._marker_ids.append(iid)

    def _clear_canvas_ids(self, id_list):
        for iid in id_list:
            try:
                self.canvas.delete(iid)
            except Exception:
                pass

    # ── 有效计数辅助 ──────────────────────────────────────────────────────────

    def _adj_for(self, fname):
        """保证每张图的修正字典含套索与手填字段。"""
        if fname not in self._adj:
            self._adj[fname] = {'add': [], 'rm': [], 'manual_add': 0, 'manual_sub': 0}
        a = self._adj[fname]
        a.setdefault('add', [])
        a.setdefault('rm', [])
        a.setdefault('manual_add', 0)
        a.setdefault('manual_sub', 0)
        return a

    def _get_effective_count(self, fname):
        auto = self.results.get(fname, 0)
        a = self._adj.get(fname)
        if not a:
            return auto
        ma = int(a.get('manual_add', 0) or 0)
        ms = int(a.get('manual_sub', 0) or 0)
        return max(
            0,
            auto
            - len(a.get('rm', []))
            + len(a.get('add', []))
            + ma
            - ms,
        )

    def _update_det_label(self):
        if not self.image_files:
            return
        fname = self.image_files[self.current_idx].name
        eff   = self._get_effective_count(fname)
        adj   = self._adj.get(fname) or {}
        ma    = int(adj.get('manual_add', 0) or 0)
        ms    = int(adj.get('manual_sub', 0) or 0)
        if adj.get('add') or adj.get('rm') or ma or ms:
            note = (
                f'  (自动:{self.results.get(fname, 0)} '
                f'+{len(adj.get("add", []))} -{len(adj.get("rm", []))} '
                f'手填+{ma}-{ms})'
            )
        else:
            note = ''
        self.det_label.config(text=f'检测到 {eff} 个圆片{note}  ·  {fname}')

    def _sync_manual_spinboxes(self):
        if not self.image_files:
            self._manual_add_var.set('0')
            self._manual_sub_var.set('0')
            return
        fname = self.image_files[self.current_idx].name
        a = self._adj.get(fname) or {}
        self._manual_add_var.set(str(int(a.get('manual_add', 0) or 0)))
        self._manual_sub_var.set(str(int(a.get('manual_sub', 0) or 0)))

    def _apply_manual_nums(self, event=None):
        if not self.image_files:
            return
        fname = self.image_files[self.current_idx].name
        try:
            ma = int(str(self._manual_add_var.get()).strip() or '0')
            ms = int(str(self._manual_sub_var.get()).strip() or '0')
        except ValueError:
            messagebox.showwarning('输入错误', '手填数目请填非负整数')
            self._sync_manual_spinboxes()
            return
        ma = max(0, min(9999, ma))
        ms = max(0, min(9999, ms))
        a = self._adj_for(fname)
        a['manual_add'] = ma
        a['manual_sub'] = ms
        self._manual_add_var.set(str(ma))
        self._manual_sub_var.set(str(ms))
        self._update_tree()
        self._update_det_label()
        adj = a
        self._lasso_status.set(
            f'手填已应用  有效计数: {self._get_effective_count(fname)}  '
            f'(自动:{self.results.get(fname, 0)} +{len(adj["add"])} -{len(adj["rm"])} '
            f'手填+{ma}-{ms})'
        )

    # ── 量测工具 ──────────────────────────────────────────────────────────────

    def _toggle_measure(self):
        self._measure_mode = not self._measure_mode
        if self._measure_mode:
            self.canvas.config(cursor='crosshair')
            self.measure_btn.config(text='❌ 退出量测')
            self.det_label.config(
                text='量测模式：在圆片上拖动鼠标（从一边拖到另一边测直径，或从圆心拖到边缘测半径）'
            )
        else:
            self.canvas.config(cursor='')
            self.measure_btn.config(text='📏 量测模式')
            self._clear_measure_overlay()
            self._show_current()

    def _clear_measure_overlay(self):
        if self._m_line_id:
            self.canvas.delete(self._m_line_id)
            self._m_line_id = None
        if self._m_text_id:
            self.canvas.delete(self._m_text_id)
            self._m_text_id = None

    def _on_mouse_move(self, event):
        if self._current_cv is None:
            return
        ix, iy = self._canvas_to_img(event.x, event.y)
        h, w = self._current_cv.shape[:2]
        if 0 <= ix < w and 0 <= iy < h:
            self.coord_label.config(text=f"原图坐标  X: {int(ix)}  Y: {int(iy)}")
        else:
            self.coord_label.config(text="")

    def _on_measure_press(self, event):
        if not self._measure_mode:
            return
        self._m_start = (event.x, event.y)
        self._clear_measure_overlay()

    def _on_measure_drag(self, event):
        if not self._measure_mode or self._m_start is None:
            return
        self._clear_measure_overlay()
        x0, y0 = self._m_start
        x1, y1 = event.x, event.y

        # 黄色虚线
        self._m_line_id = self.canvas.create_line(
            x0, y0, x1, y1, fill='yellow', width=2, dash=(6, 3)
        )
        # 两端画小圆点
        for px, py in [(x0, y0), (x1, y1)]:
            self.canvas.create_oval(px-4, py-4, px+4, py+4,
                                    outline='yellow', width=2,
                                    tags='measure_dot')

        # 实时显示距离（原图像素）
        dx = (x1 - x0) / self._display_scale
        dy = (y1 - y0) / self._display_scale
        dist = (dx**2 + dy**2) ** 0.5
        mid_x, mid_y = (x0 + x1) / 2, (y0 + y1) / 2
        self._m_text_id = self.canvas.create_text(
            mid_x, mid_y - 16,
            text=f"{dist:.0f} px",
            fill='yellow', font=('Arial', 12, 'bold'),
            tags='measure_text'
        )

    def _on_measure_release(self, event):
        if not self._measure_mode or self._m_start is None:
            return
        x0, y0 = self._m_start
        x1, y1 = event.x, event.y
        dx = (x1 - x0) / self._display_scale
        dy = (y1 - y0) / self._display_scale
        dist = (dx**2 + dy**2) ** 0.5

        if dist < 3:   # 防止误触
            self._m_start = None
            return

        # 用户拖的是直径还是半径由自己判断，两种情况都显示
        diameter = int(dist)
        radius   = int(dist / 2)

        self._last_measured_r = radius
        self.apply_btn.config(state='normal')

        self.det_label.config(
            text=f'量测距离: {diameter} 像素'
            f'  |  若测的是直径 → 半径 ≈ {radius} px'
            f'  |  若测的是半径 → 半径 ≈ {diameter} px'
            f'  →  点击「应用量测结果」自动填入参数'
        )
        self._m_start = None

    def _apply_measure(self):
        """将量测半径的 ±35% 作为最小/最大半径填入参数框"""
        if self._last_measured_r is None:
            return
        r = self._last_measured_r
        new_min = max(5,  int(r * 0.65))
        new_max = int(r * 1.35)
        self.min_r.set(new_min)
        self.max_r.set(new_max)
        self.det_label.config(
            text=f'已应用: 最小半径={new_min} px，最大半径={new_max} px  '
                 f'（基于量测半径 {r} px ± 35%）'
        )

    # ── 检测逻辑 ──────────────────────────────────────────────────────────────

    def _test_single(self):
        if not self.image_files:
            messagebox.showinfo("提示", "请先选择文件夹")
            return
        f = self.image_files[self.current_idx]
        count, ann, centers = detect_circles(
            f, self.min_r.get(), self.max_r.get(),
            self.circularity.get(), self.blob_mode.get(),
            self.uniform_size.get()
        )
        self._centers_cache[f.name] = centers
        if ann is None:
            messagebox.showerror("错误", f"无法读取图片:\n{f.name}")
            return
        mode_str = "色块模式" if self.blob_mode.get() else "圆形模式"
        self.det_label.config(text=f"[{mode_str}] 检测到 {count} 个圆片  ·  {f.name}")
        self._show_image_cv(ann)

    def _enhance_current(self):
        """弹出增强调参窗口，处理当前预览图片"""
        if not self.image_files:
            messagebox.showinfo("提示", "请先选择文件夹")
            return
        f = self.image_files[self.current_idx]
        img = _cv_imread(str(f))
        if img is None:
            messagebox.showerror("错误", "无法读取图片")
            return
        self._open_enhance_dialog(f, img)

    def _enhance_selected_from_tree(self):
        """从右键菜单增强统计列表中选中的图片"""
        sel = self.tree.selection()
        if not sel:
            return
        fname = self.tree.item(sel[0])['values'][0]
        for i, f in enumerate(self.image_files):
            if f.name == fname:
                self.current_idx = i
                break
        self._enhance_current()

    def _open_enhance_dialog(self, file_path, orig_img):
        """弹出带实时预览的增强调参对话框"""
        dlg = tk.Toplevel(self.root)
        dlg.title(f"增强图片 — {file_path.name}")
        dlg.geometry("1050x640")
        dlg.resizable(True, True)
        dlg.grab_set()

        after_id = [None]

        # ── 滑块配置 ─────────────────────────────────────────────────────
        sliders_cfg = [
            ('bg_strength', '背景补偿强度',   0,  100,  92, 1),
            ('white_point', '目标白度',      180,  255, 230, 1),
            ('brightness',  '亮度',         -100,  100,   0, 1),
            ('contrast',    '对比度 ×10',      5,   30,  10, 1),
            ('saturation',  '饱和度 ×10',      0,   30,  10, 1),
            ('sharpen',     '锐化 ×10',        0,   30,   5, 1),
        ]
        vars_ = {}
        for key, *rest in sliders_cfg:
            vars_[key] = tk.IntVar(value=rest[3])  # default = index 3

        # ── 布局 ──────────────────────────────────────────────────────────
        left = tk.Frame(dlg, bg='#181825')
        left.pack(side='left', fill='both', expand=True)

        canvas = tk.Canvas(left, bg='#111', highlightthickness=0)
        canvas.pack(fill='both', expand=True, padx=6, pady=6)

        right = tk.Frame(dlg, bg='#1e1e2e', width=240)
        right.pack(side='right', fill='y')
        right.pack_propagate(False)

        tk.Label(right, text="调整增强参数", bg='#1e1e2e', fg='#cdd6f4',
                 font=('微软雅黑', 10, 'bold')).pack(pady=(14, 4))

        tk_img_ref = [None]

        def refresh_preview(*_):
            params = _get_params()
            enhanced = _enhance_for_counter(orig_img, **params)
            h, w = enhanced.shape[:2]
            cw = canvas.winfo_width()  or 780
            ch = canvas.winfo_height() or 580
            scale = min(cw/w, ch/h, 1.0)
            dw, dh = max(1, int(w*scale)), max(1, int(h*scale))
            disp = cv2.resize(enhanced, (dw, dh), interpolation=cv2.INTER_AREA)
            rgb  = cv2.cvtColor(disp, cv2.COLOR_BGR2RGB)
            tk_img_ref[0] = ImageTk.PhotoImage(Image.fromarray(rgb))
            canvas.delete('all')
            canvas.create_image(cw//2, ch//2, anchor='center', image=tk_img_ref[0])

        def schedule(*_):
            if after_id[0]:
                dlg.after_cancel(after_id[0])
            after_id[0] = dlg.after(80, refresh_preview)

        def _get_params():
            v = vars_
            return dict(
                bg_strength = v['bg_strength'].get() / 100,
                white_point = v['white_point'].get(),
                brightness  = v['brightness'].get(),
                contrast    = v['contrast'].get() / 10,
                saturation  = v['saturation'].get() / 10,
                sharpen     = v['sharpen'].get() / 10,
            )

        # 建滑块
        for key, label, lo, hi, default, step in sliders_cfg:
            frm = tk.Frame(right, bg='#1e1e2e')
            frm.pack(fill='x', padx=10, pady=4)
            tk.Label(frm, text=label, bg='#1e1e2e', fg='#cdd6f4',
                     font=('微软雅黑', 9)).pack(anchor='w')
            tk.Scale(frm, from_=lo, to=hi, orient='horizontal',
                     variable=vars_[key], resolution=step,
                     bg='#1e1e2e', fg='#cdd6f4', troughcolor='#313244',
                     highlightthickness=0, sliderrelief='flat',
                     command=schedule).pack(fill='x')

        # 重置 & 应用按钮
        btn_f = tk.Frame(right, bg='#1e1e2e')
        btn_f.pack(fill='x', padx=10, pady=(16, 6))

        def reset():
            defaults = dict(bg_strength=92, white_point=230, brightness=0,
                            contrast=10, saturation=10, sharpen=5)
            for k, v in defaults.items():
                vars_[k].set(v)
            schedule()

        def apply_and_save():
            params = _get_params()
            enhanced = _enhance_for_counter(orig_img, **params)
            _cv_imwrite(str(file_path), enhanced)
            self.status.set(f"✅ 已增强并保存: {file_path.name}，正在重新检测...")
            self.annotated_cache.pop(file_path.name, None)
            self.results.pop(file_path.name, None)
            dlg.destroy()
            self._test_single()

        tk.Button(btn_f, text="重置默认值", command=reset,
                  bg='#313244', fg='#cdd6f4', relief='flat',
                  font=('微软雅黑', 9), pady=4).pack(fill='x', pady=2)
        tk.Button(btn_f, text="✅ 保存并重新检测", command=apply_and_save,
                  bg='#1a6fc4', fg='white', relief='flat',
                  font=('微软雅黑', 10, 'bold'), pady=6).pack(fill='x', pady=2)
        tk.Button(btn_f, text="取消", command=dlg.destroy,
                  bg='#45475a', fg='#cdd6f4', relief='flat',
                  font=('微软雅黑', 9), pady=4).pack(fill='x', pady=2)

        # 画布大小变化时刷新
        canvas.bind('<Configure>', schedule)
        # 初始渲染
        dlg.after(100, refresh_preview)

    def _delete_selected(self):
        """删除统计列表中选中的图片（从磁盘删除）"""
        sel = self.tree.selection()
        if not sel:
            messagebox.showinfo("提示", "请先在列表中选中一张图片")
            return
        fname = self.tree.item(sel[0])['values'][0]
        # 找到对应文件路径
        target = None
        for f in self.image_files:
            if f.name == fname:
                target = f
                break
        if target is None:
            return
        ok = messagebox.askyesno(
            "确认删除",
            f"将从文件夹中永久删除：\n【{fname}】\n\n此操作不可撤销，确定吗？"
        )
        if not ok:
            return
        try:
            target.unlink()  # 删除文件
        except Exception as e:
            messagebox.showerror("错误", f"删除失败：{e}")
            return
        # 从内存中移除
        self.image_files = [f for f in self.image_files if f != target]
        self.results.pop(fname, None)
        self.annotated_cache.pop(fname, None)
        self._adj.pop(fname, None)
        self._centers_cache.pop(fname, None)
        # 修正当前索引
        if self.current_idx >= len(self.image_files):
            self.current_idx = max(0, len(self.image_files) - 1)
        # 刷新 UI
        self._update_tree()
        if self.image_files:
            self._show_current()
        else:
            self.canvas.delete('all')
            self.det_label.config(text="文件夹已无图片")
        self.status.set(f"🗑 已删除: {fname}")

    def _show_tree_menu(self, event):
        """右键弹出菜单"""
        row = self.tree.identify_row(event.y)
        if row:
            self.tree.selection_set(row)
            self._tree_menu.post(event.x_root, event.y_root)

    def _reload_folder(self):
        """重新扫描文件夹，刷新预览"""
        folder = self.folder_path.get()
        if folder:
            self._load_folder(folder)

    def _auto_start(self):
        """自动校准参数 + 批量处理，每张图片单独校准，无需手动调参"""
        if not self.image_files:
            messagebox.showinfo("提示", "请先选择文件夹")
            return
        self._stop_flag = False
        self._set_buttons_running(True)
        self.results.clear()
        self.annotated_cache.clear()
        threading.Thread(target=self._process_all_auto, daemon=True).start()

    def _process_all_auto(self):
        """后台线程：每张图片单独自动校准后再检测"""
        total = len(self.image_files)
        # 记录上一次成功校准的参数，作为校准失败时的备用
        fallback_min_r = self.min_r.get()
        fallback_max_r = self.max_r.get()

        for i, f in enumerate(self.image_files):
            if self._stop_flag:
                break

            self.root.after(0, self.progress.configure, {'value': i / total * 100})

            # 每张图单独校准
            self.root.after(0, self.status.set,
                            f"正在校准: {f.name}  ({i+1}/{total}) ...")
            cal = auto_calibrate(f, self.uniform_size.get())

            if cal is not None:
                med_r, min_r, max_r = cal
                fallback_min_r, fallback_max_r = min_r, max_r  # 更新备用参数
                self.root.after(0, self.min_r.set, min_r)
                self.root.after(0, self.max_r.set, max_r)
                self.root.after(0, self.status.set,
                                f"[{i+1}/{total}] {f.name}  "
                                f"— 校准半径 ≈ {med_r} px，正在检测...")
            else:
                # 校准失败时沿用上一张图的参数
                min_r, max_r = fallback_min_r, fallback_max_r
                self.root.after(0, self.status.set,
                                f"[{i+1}/{total}] {f.name}  "
                                f"— 校准失败，沿用参数 {min_r}~{max_r} px...")

            count, ann, centers = detect_circles(f, min_r, max_r,
                                        self.circularity.get(),
                                        self.blob_mode.get(),
                                        self.uniform_size.get())
            if ann is not None:
                self.results[f.name] = count
                self.annotated_cache[f.name] = ann
                self._centers_cache[f.name] = centers
                self.root.after(0, self._update_preview_after, ann, count, f.name)
                self.root.after(0, self._update_tree)

        self.root.after(0, self._done)

    def _start(self):
        if not self.image_files:
            messagebox.showinfo("提示", "请先选择文件夹")
            return
        self._stop_flag = False
        self._set_buttons_running(True)
        self.results.clear()
        self.annotated_cache.clear()
        threading.Thread(target=self._process_all, daemon=True).start()

    def _set_buttons_running(self, running: bool):
        state_on  = 'disabled' if running else 'normal'
        state_off = 'normal'   if running else 'disabled'
        self.auto_btn.config(state=state_on)
        self.start_btn.config(state=state_on)
        self.stop_btn.config(state=state_off)
        self.export_btn.config(state='disabled')

    def _stop(self):
        self._stop_flag = True
        self.status.set("正在停止...")

    def _process_all(self):
        total = len(self.image_files)
        for i, f in enumerate(self.image_files):
            if self._stop_flag:
                break

            self.root.after(
                0, self.status.set,
                f"正在处理: {f.name}  ({i + 1} / {total})"
            )
            self.root.after(0, self.progress.configure, {'value': i / total * 100})

            count, ann, centers = detect_circles(
                f, self.min_r.get(), self.max_r.get(),
                self.circularity.get(), self.blob_mode.get(),
                self.uniform_size.get()
            )
            if ann is not None:
                self.results[f.name] = count
                self.annotated_cache[f.name] = ann
                self._centers_cache[f.name] = centers
                self.root.after(0, self._update_preview_after, ann, count, f.name)
                self.root.after(0, self._update_tree)

        self.root.after(0, self._done)

    def _update_preview_after(self, img, count, name):
        self._show_image_cv(img)
        self.det_label.config(text=f"检测到 {count} 个圆片  ·  {name}")

    def _done(self):
        self._set_buttons_running(False)
        self.progress.configure(value=100)
        total_count = sum(self.results.values())
        n = len(self.results)
        if self._stop_flag:
            self.status.set(f"已停止  ·  已处理 {n} 张，累计 {total_count} 个圆片")
        else:
            self.status.set(f"处理完成！共 {n} 张图片，累计检测到 {total_count} 个圆片")
        if self.results:
            self.export_btn.config(state='normal')
        self._update_tree()

    # ── 结果列表 ──────────────────────────────────────────────────────────────

    def _update_tree(self):
        self.tree.delete(*self.tree.get_children())
        total = 0
        for f in self.image_files:
            name = f.name
            if name in self.results:
                eff = self._get_effective_count(name)
                adj = self._adj.get(name) or {}
                label = str(eff)
                bits = []
                if adj.get('add') or adj.get('rm'):
                    bits.append(f'+{len(adj["add"])}/-{len(adj["rm"])}')
                ma = int(adj.get('manual_add', 0) or 0)
                ms = int(adj.get('manual_sub', 0) or 0)
                if ma or ms:
                    bits.append(f'手+{ma}-{ms}')
                if bits:
                    label += f' ({" ".join(bits)})'
                self.tree.insert('', 'end', values=(name, label), tags=('done',))
                total += eff
            else:
                self.tree.insert('', 'end', values=(name, '—'), tags=('pending',))
        self.tree.tag_configure('done',    foreground='#004400')
        self.tree.tag_configure('pending', foreground='#999999')
        self.total_var.set(f"总计: {total} 个")
        if total > 0:
            self.export_btn.config(state='normal')

    def _on_tree_select(self, _event):
        sel = self.tree.selection()
        if not sel:
            return
        fname = self.tree.item(sel[0])['values'][0]
        for i, f in enumerate(self.image_files):
            if f.name == fname:
                self.current_idx = i
                self._show_current()
                break

    def _clear(self):
        if not self.results and not self.image_files:
            return
        if messagebox.askyesno("确认", "清空所有检测结果？\n（文件夹内容不变）"):
            self.results.clear()
            self.annotated_cache.clear()
            self._update_tree()
            self.export_btn.config(state='disabled')
            self.total_var.set("总计: 0 个")
            self.status.set("已清空结果")

    # ── 导出 Excel ────────────────────────────────────────────────────────────

    def _export(self):
        if not self.results:
            messagebox.showinfo("提示", "没有可导出的结果")
            return

        folder_name = (
            Path(self.folder_path.get()).name
            if self.folder_path.get() else "结果"
        )
        default_name = (
            f"圆片统计_{folder_name}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.xlsx"
        )
        save_path = filedialog.asksaveasfilename(
            defaultextension='.xlsx',
            filetypes=[('Excel 工作簿', '*.xlsx')],
            initialfile=default_name,
            title="保存统计报告"
        )
        if not save_path:
            return

        wb = Workbook()
        ws = wb.active
        ws.title = "圆片统计"

        # ── 样式定义 ──
        thin       = Side(style='thin', color='BBBBBB')
        border     = Border(left=thin, right=thin, top=thin, bottom=thin)
        center_al  = Alignment(horizontal='center', vertical='center', wrap_text=True)
        left_al    = Alignment(horizontal='left',   vertical='center')

        hdr_font   = Font(bold=True, color='FFFFFF', size=11)
        hdr_fill   = PatternFill(fill_type='solid', fgColor='2E75B6')
        alt_fill   = PatternFill(fill_type='solid', fgColor='EBF3FA')
        total_font = Font(bold=True, size=11)
        total_fill = PatternFill(fill_type='solid', fgColor='BDD7EE')

        # ── 标题信息 ──
        ws.merge_cells('A1:D1')
        ws['A1'] = f"圆片统计报告 — {folder_name}"
        ws['A1'].font = Font(bold=True, size=13, color='1F3864')
        ws['A1'].alignment = center_al
        ws.row_dimensions[1].height = 28

        ws.merge_cells('A2:D2')
        ws['A2'] = f"生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}"
        ws['A2'].font = Font(size=9, color='666666')
        ws['A2'].alignment = center_al
        ws.row_dimensions[2].height = 18

        # ── 表头 ──
        headers = ['箱号/文件夹', '图片文件名', '圆片数量', '备注']
        for col, h in enumerate(headers, 1):
            cell = ws.cell(4, col, h)
            cell.font      = hdr_font
            cell.fill      = hdr_fill
            cell.alignment = center_al
            cell.border    = border
        ws.row_dimensions[4].height = 22

        # ── 数据行 ──
        row = 5
        grand_total = 0
        processed = 0
        for f in self.image_files:
            if f.name not in self.results:
                continue
            eff = self._get_effective_count(f.name)
            adj = self._adj.get(f.name) or {}
            ma = int(adj.get('manual_add', 0) or 0)
            ms = int(adj.get('manual_sub', 0) or 0)
            # 备注：显示手动修正情况
            if adj.get('add') or adj.get('rm') or ma or ms:
                note = (
                    f"已修正 (自动:{self.results[f.name]} "
                    f"+{len(adj.get('add', []))} -{len(adj.get('rm', []))} "
                    f"手填+{ma}-{ms})"
                )
            else:
                note = ''
            values = [folder_name, f.name, eff, note]
            for col, val in enumerate(values, 1):
                cell = ws.cell(row, col, val)
                cell.border    = border
                cell.alignment = center_al if col in (1, 3, 4) else left_al
                if row % 2 == 0:
                    cell.fill = alt_fill
            ws.row_dimensions[row].height = 18
            grand_total += eff
            processed += 1
            row += 1

        # ── 合计行 ──
        ws.cell(row, 1, '合  计').font      = total_font
        ws.cell(row, 1, '合  计').fill      = total_fill
        ws.cell(row, 1, '合  计').alignment = center_al
        ws.cell(row, 1, '合  计').border    = border

        ws.cell(row, 2, f"共 {processed} 张图片").font      = total_font
        ws.cell(row, 2, f"共 {processed} 张图片").fill      = total_fill
        ws.cell(row, 2, f"共 {processed} 张图片").alignment = center_al
        ws.cell(row, 2, f"共 {processed} 张图片").border    = border

        total_cell = ws.cell(row, 3, grand_total)
        total_cell.font      = Font(bold=True, size=12, color='CC0000')
        total_cell.fill      = total_fill
        total_cell.alignment = center_al
        total_cell.border    = border

        ws.cell(row, 4, '').fill   = total_fill
        ws.cell(row, 4, '').border = border
        ws.row_dimensions[row].height = 24

        # ── 列宽 + 冻结 ──
        ws.column_dimensions['A'].width = 22
        ws.column_dimensions['B'].width = 38
        ws.column_dimensions['C'].width = 12
        ws.column_dimensions['D'].width = 28
        ws.freeze_panes = 'A5'

        wb.save(save_path)
        messagebox.showinfo("导出成功", f"报告已保存:\n{save_path}")

        # Windows 自动打开文件
        try:
            os.startfile(save_path)
        except Exception:
            pass


# ─── 入口 ─────────────────────────────────────────────────────────────────────

def main():
    # 优先尝试启用拖放支持
    try:
        from tkinterdnd2 import TkinterDnD
        root = TkinterDnD.Tk()
    except ImportError:
        root = tk.Tk()

    app = PolkaDotCounter(root)
    root.mainloop()


if __name__ == '__main__':
    main()
