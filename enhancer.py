# -*- coding: utf-8 -*-
"""
图像增强器 —— 专为"圆片计数"前处理设计
功能：去除阴影、修正灰色背景、调整亮度/对比度/饱和度/锐化
预览用 1/4 分辨率，保存时用全分辨率
"""
import tkinter as tk
from tkinter import ttk, filedialog, messagebox
import cv2
import numpy as np
from PIL import Image, ImageTk
from pathlib import Path


# ── 工具函数 ───────────────────────────────────────────────────────────────────
def _cv_imread(path: str):
    buf = np.frombuffer(Path(path).read_bytes(), dtype=np.uint8)
    return cv2.imdecode(buf, cv2.IMREAD_COLOR)


def _cv_imwrite(path: str, img):
    ext = Path(path).suffix.lower() or '.jpg'
    ok, buf = cv2.imencode(ext, img,
                           [cv2.IMWRITE_JPEG_QUALITY, 97] if ext in ('.jpg', '.jpeg') else [])
    if ok:
        Path(path).write_bytes(buf.tobytes())
        return True
    return False


def enhance(img_bgr, bg_strength=0.90, white_point=230,
            brightness=0, contrast=1.0, saturation=1.0, sharpen=0.0,
            fast=False):
    """
    img_bgr     : OpenCV BGR 图像
    bg_strength : 背景补偿强度 0-1（越大阴影去除越彻底）
    white_point : 背景目标亮度（越大越白）
    brightness  : 亮度偏移 -100~100
    contrast    : 对比度倍数 0.5~2.0
    saturation  : 饱和度倍数 0~3.0
    sharpen     : 锐化强度 0~3.0
    fast        : True=用 1/4 分辨率（预览用）
    """
    src = img_bgr.copy()

    if fast:
        src = cv2.resize(src, (max(1, src.shape[1]//4),
                               max(1, src.shape[0]//4)),
                         interpolation=cv2.INTER_AREA)

    # ── 1. 背景补偿（去阴影） ───────────────────────────────────────────────
    gray = cv2.cvtColor(src, cv2.COLOR_BGR2GRAY).astype(np.float32)
    H, W = gray.shape
    LONG = 300
    sc = min(LONG / max(W, H), 1.0)
    sw, sh = max(1, int(W*sc)), max(1, int(H*sc))
    small  = cv2.resize(gray, (sw, sh), interpolation=cv2.INTER_AREA)
    bg_sm  = cv2.GaussianBlur(small, (0, 0), sigmaX=20, sigmaY=20)
    bg     = cv2.resize(bg_sm, (W, H), interpolation=cv2.INTER_LINEAR).astype(np.float32)

    # 对每个通道做加法补偿
    result = src.astype(np.float32)
    for c in range(3):
        ch  = result[:, :, c]
        correction = (white_point - bg) * bg_strength
        result[:, :, c] = np.clip(ch + correction, 0, 255)
    result = result.astype(np.uint8)

    # ── 2. 亮度 & 对比度 ────────────────────────────────────────────────────
    if brightness != 0 or contrast != 1.0:
        result = result.astype(np.float32)
        result = result * contrast + brightness
        result = np.clip(result, 0, 255).astype(np.uint8)

    # ── 3. 饱和度 ───────────────────────────────────────────────────────────
    if saturation != 1.0:
        hsv = cv2.cvtColor(result, cv2.COLOR_BGR2HSV).astype(np.float32)
        hsv[:, :, 1] = np.clip(hsv[:, :, 1] * saturation, 0, 255)
        result = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)

    # ── 4. 锐化 ─────────────────────────────────────────────────────────────
    if sharpen > 0:
        blur   = cv2.GaussianBlur(result, (0, 0), sigmaX=2)
        result = cv2.addWeighted(result, 1 + sharpen, blur, -sharpen, 0)
        result = np.clip(result, 0, 255).astype(np.uint8)

    return result


# ── GUI ───────────────────────────────────────────────────────────────────────
class EnhancerApp:
    def __init__(self, root):
        self.root = root
        root.title("图像增强器 — 圆片计数前处理")
        root.configure(bg='#1e1e2e')

        self._orig_bgr  = None   # 原始图（全分辨率）
        self._after_id  = None   # 防抖 ID

        self._build_ui()

    # ── UI 构建 ────────────────────────────────────────────────────────────
    def _build_ui(self):
        root = self.root
        DARK, ACCENT = '#1e1e2e', '#89b4fa'

        # 顶部按钮栏
        top = tk.Frame(root, bg=DARK)
        top.pack(fill='x', padx=12, pady=8)
        btn_style = dict(bg=ACCENT, fg='#1e1e2e', font=('微软雅黑', 10, 'bold'),
                         relief='flat', padx=14, pady=6, cursor='hand2')
        tk.Button(top, text='📂 打开图片', command=self._open, **btn_style).pack(side='left', padx=4)
        tk.Button(top, text='💾 保存增强图', command=self._save, **btn_style).pack(side='left', padx=4)
        tk.Button(top, text='🔄 重置', command=self._reset, **btn_style).pack(side='left', padx=4)
        self._status = tk.Label(top, text='请打开一张图片', bg=DARK, fg='#cdd6f4',
                                font=('微软雅黑', 9))
        self._status.pack(side='left', padx=12)

        # 主体：左=预览，右=滑块
        body = tk.Frame(root, bg=DARK)
        body.pack(fill='both', expand=True, padx=12, pady=4)

        # 预览画布
        self._canvas = tk.Canvas(body, bg='#181825', width=700, height=500,
                                 highlightthickness=0)
        self._canvas.pack(side='left', fill='both', expand=True)

        # 滑块面板
        ctrl = tk.Frame(body, bg='#181825', width=260)
        ctrl.pack(side='right', fill='y', padx=(8, 0))
        ctrl.pack_propagate(False)

        sliders_cfg = [
            ('bg_strength',  '背景补偿强度',   0,   100,  90,  1),
            ('white_point',  '目标白度',        180, 255, 230,  1),
            ('brightness',   '亮度',           -100, 100,   0,  1),
            ('contrast',     '对比度 ×10',       5,  30,  10,  1),
            ('saturation',   '饱和度 ×10',       0,  30,  10,  1),
            ('sharpen',      '锐化 ×10',         0,  30,   0,  1),
        ]
        self._vars = {}
        for key, label, lo, hi, default, step in sliders_cfg:
            var = tk.IntVar(value=default)
            self._vars[key] = var
            frm = tk.Frame(ctrl, bg='#181825')
            frm.pack(fill='x', padx=10, pady=6)
            tk.Label(frm, text=label, bg='#181825', fg='#cdd6f4',
                     font=('微软雅黑', 9)).pack(anchor='w')
            tk.Scale(frm, from_=lo, to=hi, orient='horizontal',
                     variable=var, resolution=step,
                     bg='#181825', fg='#cdd6f4', troughcolor='#313244',
                     highlightthickness=0, sliderrelief='flat',
                     command=lambda _: self._schedule_update()
                     ).pack(fill='x')

        # 对比按钮
        btn2 = dict(bg='#313244', fg='#cdd6f4', font=('微软雅黑', 9),
                    relief='flat', padx=8, pady=4, cursor='hand2')
        self._show_orig = False
        self._cmp_btn = tk.Button(ctrl, text='👁 按住查看原图',
                                  command=self._toggle_orig, **btn2)
        self._cmp_btn.pack(fill='x', padx=10, pady=(16, 4))

    # ── 事件 ──────────────────────────────────────────────────────────────
    def _open(self):
        path = filedialog.askopenfilename(
            title='选择图片',
            filetypes=[('图片', '*.jpg *.jpeg *.png *.bmp *.webp'), ('所有', '*.*')])
        if not path:
            return
        img = _cv_imread(path)
        if img is None:
            messagebox.showerror('错误', '无法读取图片')
            return
        self._orig_bgr = img
        self._src_path = path
        self._status.config(text=Path(path).name)
        self._update_preview()

    def _save(self):
        if self._orig_bgr is None:
            messagebox.showwarning('提示', '请先打开图片')
            return
        p = Path(self._src_path)
        default = str(p.parent / (p.stem + '_enhanced' + p.suffix))
        out = filedialog.asksaveasfilename(
            initialfile=Path(default).name,
            initialdir=str(p.parent),
            defaultextension=p.suffix,
            filetypes=[('JPEG', '*.jpg'), ('PNG', '*.png'), ('所有', '*.*')])
        if not out:
            return
        # 全分辨率处理
        result = enhance(self._orig_bgr, **self._get_params(fast=False))
        if _cv_imwrite(out, result):
            messagebox.showinfo('完成', f'已保存：{Path(out).name}')
        else:
            messagebox.showerror('错误', '保存失败')

    def _reset(self):
        defaults = {'bg_strength': 90, 'white_point': 230,
                    'brightness': 0, 'contrast': 10, 'saturation': 10, 'sharpen': 0}
        for k, v in defaults.items():
            self._vars[k].set(v)
        self._schedule_update()

    def _schedule_update(self):
        if self._after_id:
            self.root.after_cancel(self._after_id)
        self._after_id = self.root.after(80, self._update_preview)

    def _update_preview(self):
        self._after_id = None
        if self._orig_bgr is None:
            return
        src = self._orig_bgr if self._show_orig else None
        result = enhance(self._orig_bgr, **self._get_params(fast=True)) if not self._show_orig else self._orig_bgr
        self._show_on_canvas(result)

    def _toggle_orig(self):
        self._show_orig = not self._show_orig
        self._cmp_btn.config(text='👁 查看增强图' if self._show_orig else '👁 按住查看原图')
        self._update_preview()

    def _show_on_canvas(self, img_bgr):
        cw = self._canvas.winfo_width()  or 700
        ch = self._canvas.winfo_height() or 500
        h, w = img_bgr.shape[:2]
        scale = min(cw/w, ch/h, 1.0)
        dw, dh = max(1, int(w*scale)), max(1, int(h*scale))
        disp = cv2.resize(img_bgr, (dw, dh), interpolation=cv2.INTER_AREA)
        rgb  = cv2.cvtColor(disp, cv2.COLOR_BGR2RGB)
        self._tk_img = ImageTk.PhotoImage(Image.fromarray(rgb))
        self._canvas.delete('all')
        self._canvas.create_image(cw//2, ch//2, anchor='center', image=self._tk_img)

    def _get_params(self, fast=True):
        v = self._vars
        return dict(
            bg_strength = v['bg_strength'].get() / 100,
            white_point = v['white_point'].get(),
            brightness  = v['brightness'].get(),
            contrast    = v['contrast'].get() / 10,
            saturation  = v['saturation'].get() / 10,
            sharpen     = v['sharpen'].get() / 10,
            fast        = fast,
        )


# ── 主入口 ────────────────────────────────────────────────────────────────────
if __name__ == '__main__':
    root = tk.Tk()
    root.geometry('1000x620')
    EnhancerApp(root)
    root.mainloop()
