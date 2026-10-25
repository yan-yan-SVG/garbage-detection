# -*- coding: utf-8 -*-
"""验证打包后的 exe：GUI 模式能否正常打开并渲染。"""
import time
import ctypes
import ctypes.wintypes as wt
import subprocess

from PIL import Image

EXE = (r'D:\GarbageDetection\GarbageDetection\dist'
       r'\GarbageDetection\GarbageDetection.exe')
u = ctypes.windll.user32
g = ctypes.windll.gdi32


def find_main():
    out = []

    def cb(h, _):
        if u.IsWindowVisible(h):
            n = u.GetWindowTextLengthW(h)
            if n:
                b = ctypes.create_unicode_buffer(n + 1)
                u.GetWindowTextW(h, b, n + 1)
                if '智能垃圾分类检测系统' in b.value:
                    r = wt.RECT()
                    u.GetWindowRect(h, ctypes.byref(r))
                    out.append((h, b.value, r.left, r.top,
                                r.right - r.left, r.bottom - r.top))
        return True

    u.EnumWindows(ctypes.WINFUNCTYPE(ctypes.c_bool, wt.HWND, wt.LPARAM)(cb), 0)
    return out


p = subprocess.Popen([EXE])
print('pid', p.pid, flush=True)

target = None
for i in range(50):
    time.sleep(1.5)
    cands = find_main()
    if cands:
        big = max(cands, key=lambda x: x[4] * x[5])
        if big[4] > 600 and big[5] > 400:
            target = big
            print('主窗口出现 (t=%.1fs): %s pos=(%d,%d) %dx%d' % (
                (i + 1) * 1.5, target[1], target[2], target[3],
                target[4], target[5]), flush=True)
            break

if target is None:
    print('未等到主窗口, poll =', p.poll())
else:
    time.sleep(10)  # 等模型加载完
    h, x, y, w, ht = target[0], target[2], target[3], target[4], target[5]
    hdc = u.GetWindowDC(h)
    mdc = g.CreateCompatibleDC(hdc)
    bmp = g.CreateCompatibleBitmap(hdc, w, ht)
    g.SelectObject(mdc, bmp)
    u.PrintWindow(h, mdc, 2)

    class BIH(ctypes.Structure):
        _fields_ = [('biSize', wt.DWORD), ('biWidth', wt.LONG),
                    ('biHeight', wt.LONG), ('biPlanes', wt.WORD),
                    ('biBitCount', wt.WORD), ('biCompression', wt.DWORD),
                    ('biSizeImage', wt.DWORD), ('biXPelsPerMeter', wt.LONG),
                    ('biYPelsPerMeter', wt.LONG), ('biClrUsed', wt.DWORD),
                    ('biClrImportant', wt.DWORD)]

    bi = BIH()
    bi.biSize = ctypes.sizeof(bi)
    bi.biWidth = w
    bi.biHeight = -ht
    bi.biPlanes = 1
    bi.biBitCount = 32
    buf = ctypes.create_string_buffer(w * ht * 4)
    g.GetDIBits(mdc, bmp, 0, ht, buf, ctypes.byref(bi), 0)
    Image.frombuffer('RGBA', (w, ht), buf, 'raw', 'BGRA', 0, 1)\
        .convert('RGB').save('reports/exe_preview.png')
    print('已保存 reports/exe_preview.png', flush=True)
    g.DeleteObject(bmp)
    g.DeleteDC(mdc)
    u.ReleaseDC(h, hdc)

try:
    p.terminate()
except Exception:
    pass
