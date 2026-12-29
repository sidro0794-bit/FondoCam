"""Captura en directo de una ventana de Windows, aunque esté tapada."""
import ctypes
import threading
import time
from ctypes import wintypes as wt

import cv2
import numpy as np

u32 = ctypes.WinDLL("user32")
g32 = ctypes.WinDLL("gdi32")
u32.SetProcessDPIAware()
dwm = ctypes.WinDLL("dwmapi")
dwm.DwmGetWindowAttribute.argtypes = (wt.HWND, wt.DWORD, ctypes.c_void_p, wt.DWORD)

ENUM = ctypes.WINFUNCTYPE(wt.BOOL, wt.HWND, wt.LPARAM)


def firma(fn, res, *args):
    fn.restype, fn.argtypes = res, args


firma(u32.EnumWindows, wt.BOOL, ENUM, wt.LPARAM)
firma(u32.IsWindow, wt.BOOL, wt.HWND)
firma(u32.IsWindowVisible, wt.BOOL, wt.HWND)
firma(u32.IsIconic, wt.BOOL, wt.HWND)
firma(u32.GetWindowTextW, ctypes.c_int, wt.HWND, wt.LPWSTR, ctypes.c_int)
firma(u32.GetWindowRect, wt.BOOL, wt.HWND, ctypes.POINTER(wt.RECT))
firma(u32.GetWindowDC, wt.HDC, wt.HWND)
firma(u32.ReleaseDC, ctypes.c_int, wt.HWND, wt.HDC)
firma(u32.PrintWindow, wt.BOOL, wt.HWND, wt.HDC, wt.UINT)
firma(g32.CreateCompatibleDC, wt.HDC, wt.HDC)
firma(g32.CreateCompatibleBitmap, wt.HBITMAP, wt.HDC, ctypes.c_int, ctypes.c_int)
firma(g32.SelectObject, wt.HGDIOBJ, wt.HDC, wt.HGDIOBJ)
firma(g32.DeleteObject, wt.BOOL, wt.HGDIOBJ)
firma(g32.DeleteDC, wt.BOOL, wt.HDC)
firma(g32.GetDIBits, ctypes.c_int, wt.HDC, wt.HBITMAP, wt.UINT, wt.UINT,
      ctypes.c_void_p, ctypes.c_void_p, wt.UINT)


class BMI(ctypes.Structure):
    _fields_ = [("biSize", wt.DWORD), ("biWidth", wt.LONG), ("biHeight", wt.LONG),
                ("biPlanes", wt.WORD), ("biBitCount", wt.WORD), ("biCompression", wt.DWORD),
                ("biSizeImage", wt.DWORD), ("x", wt.LONG), ("y", wt.LONG),
                ("used", wt.DWORD), ("important", wt.DWORD), ("colores", wt.DWORD * 3)]


def listar():
    res = []

    def uno(h, _):
        t = ctypes.create_unicode_buffer(256)
        u32.GetWindowTextW(h, t, 256)
        if u32.IsWindowVisible(h) and t.value and t.value not in ("FondoCam", "Program Manager"):
            res.append((h, t.value))
        return True

    u32.EnumWindows(ENUM(uno), 0)
    return res


def capturar(h):
    r = wt.RECT()
    if not u32.IsWindow(h) or u32.IsIconic(h) or not u32.GetWindowRect(h, ctypes.byref(r)):
        return None
    w, alto = r.right - r.left, r.bottom - r.top
    if w < 50 or alto < 50:
        return None
    dc = u32.GetWindowDC(h)
    mem = g32.CreateCompatibleDC(dc)
    bmp = g32.CreateCompatibleBitmap(dc, w, alto)
    viejo = g32.SelectObject(mem, bmp)
    ok = u32.PrintWindow(h, mem, 2)  # 2 = incluye contenido dibujado por la tarjeta gráfica
    g32.SelectObject(mem, viejo)
    info = BMI(biSize=40, biWidth=w, biHeight=-alto, biPlanes=1, biBitCount=32)
    buf = np.empty((alto, w, 4), np.uint8)
    g32.GetDIBits(mem, bmp, 0, alto, buf.ctypes.data, ctypes.byref(info), 0)
    g32.DeleteObject(bmp)
    g32.DeleteDC(mem)
    u32.ReleaseDC(h, dc)
    if not ok:
        return None
    img = buf[..., :3]
    v = wt.RECT()  # parte visible: Windows añade un borde invisible alrededor
    if dwm.DwmGetWindowAttribute(h, 9, ctypes.byref(v), ctypes.sizeof(v)) == 0:
        recorte = img[max(0, v.top - r.top):v.bottom - r.top, max(0, v.left - r.left):v.right - r.left]
        if recorte.size:
            img = recorte
    return img


def encajar(img, W, H):
    """Se ve entera, con bordes negros si no coincide la forma."""
    h, w = img.shape[:2]
    if 0.85 < (w / h) / (W / H) < 1.15:  # casi 16:9: llena la pantalla entera
        e = max(W / w, H / h)
        img = cv2.resize(img, (max(W, round(w * e)), max(H, round(h * e))))
        y, x = (img.shape[0] - H) // 2, (img.shape[1] - W) // 2
        return np.ascontiguousarray(img[y:y + H, x:x + W])
    e = min(W / w, H / h)
    nw, nh = max(1, round(w * e)), max(1, round(h * e))
    lienzo = np.zeros((H, W, 3), np.uint8)
    x, y = (W - nw) // 2, (H - nh) // 2
    lienzo[y:y + nh, x:x + nw] = cv2.resize(img, (nw, nh))
    return lienzo


# ---------- pantalla completa ----------
MONITOR = ctypes.WINFUNCTYPE(wt.BOOL, wt.HANDLE, wt.HDC, ctypes.POINTER(wt.RECT), wt.LPARAM)


class CURSOR(ctypes.Structure):
    _fields_ = [("cbSize", wt.DWORD), ("flags", wt.DWORD), ("hCursor", wt.HANDLE), ("pos", wt.POINT)]


firma(u32.EnumDisplayMonitors, wt.BOOL, wt.HDC, ctypes.c_void_p, MONITOR, wt.LPARAM)
firma(u32.GetDC, wt.HDC, wt.HWND)
firma(u32.GetCursorInfo, wt.BOOL, ctypes.POINTER(CURSOR))
firma(u32.DrawIconEx, wt.BOOL, wt.HDC, ctypes.c_int, ctypes.c_int, wt.HANDLE, ctypes.c_int, ctypes.c_int,
      wt.UINT, wt.HANDLE, wt.UINT)
firma(u32.SetWindowDisplayAffinity, wt.BOOL, wt.HWND, wt.DWORD)
firma(g32.BitBlt, wt.BOOL, wt.HDC, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, wt.HDC,
      ctypes.c_int, ctypes.c_int, wt.DWORD)


def _pixeles_reales():
    """Para este hilo: coordenadas sin el zoom de Windows, que puede ser distinto en cada monitor."""
    try:
        u32.SetThreadDpiAwarenessContext.restype = ctypes.c_void_p
        u32.SetThreadDpiAwarenessContext.argtypes = (ctypes.c_void_p,)
        return u32.SetThreadDpiAwarenessContext(ctypes.c_void_p(-4))
    except AttributeError:  # Windows antiguo
        return None


def monitores():
    """Una lista de (x, y, ancho, alto); la principal va primero."""
    res = []

    def uno(_m, _dc, r, _d):
        r = r.contents
        res.append((r.left, r.top, r.right - r.left, r.bottom - r.top))
        return True

    antes = _pixeles_reales()
    u32.EnumDisplayMonitors(None, None, MONITOR(uno), 0)
    if antes:
        u32.SetThreadDpiAwarenessContext(antes)
    return sorted(res, key=lambda m: (m[0], m[1]) != (0, 0))


def capturar_pantalla(monitor):
    x, y, w, h = monitor
    dc = u32.GetDC(None)
    mem = g32.CreateCompatibleDC(dc)
    bmp = g32.CreateCompatibleBitmap(dc, w, h)
    viejo = g32.SelectObject(mem, bmp)
    ok = g32.BitBlt(mem, 0, 0, w, h, dc, x, y, 0x00CC0020 | 0x40000000)  # copiar, con ventanas transparentes
    c = CURSOR(cbSize=ctypes.sizeof(CURSOR))
    if ok and u32.GetCursorInfo(ctypes.byref(c)) and c.flags & 1:  # el puntero del ratón
        u32.DrawIconEx(mem, c.pos.x - x, c.pos.y - y, c.hCursor, 0, 0, 0, None, 3)
    g32.SelectObject(mem, viejo)
    info = BMI(biSize=40, biWidth=w, biHeight=-h, biPlanes=1, biBitCount=32)
    buf = np.empty((h, w, 4), np.uint8)
    g32.GetDIBits(mem, bmp, 0, h, buf.ctypes.data, ctypes.byref(info), 0)
    g32.DeleteObject(bmp)
    g32.DeleteDC(mem)
    u32.ReleaseDC(None, dc)
    return buf[..., :3] if ok else None  # con la sesión bloqueada no hay imagen


def ocultar_de_capturas(h, si):
    """La ventana se ve normal, pero no sale en la captura (así no hay efecto de espejo infinito)."""
    u32.SetWindowDisplayAffinity(h, 0x11 if si else 0)


class FondoPantalla:
    def __init__(self, monitor, W, H):
        self.monitor, self.tam, self.activo = monitor, (W, H), True
        self.img = np.zeros((H, W, 3), np.uint8)
        threading.Thread(target=self._bucle, daemon=True).start()

    def _bucle(self):
        _pixeles_reales()
        while self.activo:
            t = time.time()
            f = capturar_pantalla(self.monitor)
            if f is not None:
                self.img = encajar(f, *self.tam)
            time.sleep(max(0.005, 1 / 30 - (time.time() - t)))

    def frame(self):
        return self.img

    def cerrar(self):
        self.activo = False


class FondoVentana:
    """Captura en su propio hilo para no frenar la cámara."""

    def __init__(self, h, W, H):
        self.h, self.tam, self.activo = h, (W, H), True
        self.img = np.zeros((H, W, 3), np.uint8)
        threading.Thread(target=self._bucle, daemon=True).start()

    def _bucle(self):
        while self.activo and u32.IsWindow(self.h):
            t = time.time()
            f = capturar(self.h)
            if f is not None:  # minimizada: se queda la última imagen
                self.img = encajar(f, *self.tam)
            time.sleep(max(0.005, 1 / 30 - (time.time() - t)))

    def frame(self):
        return self.img

    def cerrar(self):
        self.activo = False
