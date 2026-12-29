"""Estilos gráficos del personaje. Unos se hacen en la tarjeta gráfica y otros retocando la imagen."""
import cv2
import numpy as np

# nombre -> número de sombreado en la tarjeta gráfica
SOMBREADO = {"Anime": 0, "Plastilina": 1, "Metal": 2, "Holograma": 3, "Urbano (GTA)": 4,
             "Ghibli": 5, "Cartoon Network": 6, "Overwatch": 7}


def _pixel(c, a, paso=9, tonos=24):
    h, w = a.shape
    tam = max(1, w // paso), max(1, h // paso)
    chico = cv2.resize(c, tam, interpolation=cv2.INTER_AREA)
    ca = cv2.resize(a, tam, interpolation=cv2.INTER_AREA)
    # el fondo transparente es negro: se deshace la mezcla para que el borde no salga oscuro
    chico = np.clip(chico / np.maximum(ca, .01)[..., None], 0, 255).astype(np.uint8)
    chico = chico // tonos * tonos + tonos // 2
    ca = (ca > .5).astype(np.float32)
    return (cv2.resize(chico, (w, h), interpolation=cv2.INTER_NEAREST),
            cv2.resize(ca, (w, h), interpolation=cv2.INTER_NEAREST))


_tachuelas = {}


def _bloques(c, a, paso=18):
    c, a = _pixel(c, a, paso, 16)
    h, w = a.shape
    if "base" not in _tachuelas:  # una pieza de juguete: tachuela redonda y juntas
        p = np.ones((paso, paso), np.float32)
        cv2.circle(p, (paso // 2 + 1, paso // 2 + 1), paso * 3 // 10, .72, -1, cv2.LINE_AA)
        cv2.circle(p, (paso // 2, paso // 2), paso * 3 // 10, 1.18, -1, cv2.LINE_AA)
        p[0], p[:, 0] = .7, .7
        _tachuelas["base"] = np.tile(p, (1080 // paso + 2, 1920 // paso + 2))
    luz = _tachuelas["base"][:h, :w]
    return cv2.multiply(c, cv2.merge((luz, luz, luz)), dtype=cv2.CV_8U), a


_mallas = {}


def _malla_triangulos(W, H, lado=20):
    """Para cada píxel, el centro de su triángulo y cuánta luz le toca."""
    if (W, H) not in _mallas:
        az = np.random.default_rng(5)
        xs, ys = np.arange(-lado, W + 2 * lado, lado), np.arange(-lado, H + 2 * lado, lado)
        pts = np.stack(np.meshgrid(xs, ys), -1).astype(np.float32)
        pts += az.uniform(-lado * .32, lado * .32, pts.shape).astype(np.float32)
        mx, my = np.zeros((H, W), np.float32), np.zeros((H, W), np.float32)
        luz = np.ones((H, W), np.float32)
        for j in range(len(ys) - 1):
            for i in range(len(xs) - 1):
                a, b, c, d = pts[j, i], pts[j, i + 1], pts[j + 1, i + 1], pts[j + 1, i]
                for tri in ((a, b, c), (a, c, d)):
                    t = np.array(tri)
                    cx, cy = t.mean(0)
                    poli = t.round().astype(np.int32)
                    cv2.fillConvexPoly(mx, poli, float(np.clip(cx, 0, W - 1)))
                    cv2.fillConvexPoly(my, poli, float(np.clip(cy, 0, H - 1)))
                    cv2.fillConvexPoly(luz, poli, float(az.uniform(.93, 1.07)))
        _mallas[W, H] = mx, my, cv2.merge((luz, luz, luz))
    return _mallas[W, H]


def _poligonal(c, a, x0, y0, W, H):
    mx, my, luz = _malla_triangulos(W, H)
    h, w = a.shape
    mx, my = mx[y0:y0 + h, x0:x0 + w] - x0, my[y0:y0 + h, x0:x0 + w] - y0
    c = cv2.remap(c, mx, my, cv2.INTER_NEAREST, borderMode=cv2.BORDER_REPLICATE)
    a = cv2.remap(a, mx, my, cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT)
    return cv2.multiply(c, luz[y0:y0 + h, x0:x0 + w], dtype=cv2.CV_8U), a


def _boceto(c, a):
    gris = cv2.cvtColor(c, cv2.COLOR_BGR2GRAY)
    lineas = cv2.adaptiveThreshold(cv2.medianBlur(gris, 3), 255, cv2.ADAPTIVE_THRESH_MEAN_C,
                                   cv2.THRESH_BINARY, 9, 4)
    papel = cv2.addWeighted(gris, .35, np.full_like(gris, 255), .65, 0)
    y, x = np.ogrid[:a.shape[0], :a.shape[1]]
    papel[((x + y) % 7 < 2) & (gris < 130)] -= 70  # rayado en las sombras
    tinta = cv2.min(papel, cv2.max(lineas, 40))
    return cv2.cvtColor(tinta, cv2.COLOR_GRAY2BGR), a


def _urbano(c, a):
    """Contorno negro grueso alrededor de la figura y líneas de tinta donde cambia el color."""
    bordes = cv2.Canny(cv2.cvtColor(c, cv2.COLOR_BGR2GRAY), 50, 120)
    c = c.copy()
    c[cv2.dilate(bordes, np.ones((2, 2), np.uint8)) > 0] = (14, 10, 12)
    gordo = cv2.dilate(a, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
    c[a < .5] = (14, 10, 12)
    return c, gordo


_papel = {}


def _ghibli(c, a):
    """Manchas de acuarela y grano de papel."""
    h, w = a.shape
    if "p" not in _papel:
        az = np.random.default_rng(3)
        manchas = cv2.resize(az.uniform(.95, 1.05, (28, 48)).astype(np.float32), (1960, 1120),
                             interpolation=cv2.INTER_CUBIC)
        grano = az.normal(0, .02, (1120, 1960)).astype(np.float32)
        _papel["p"] = manchas + cv2.GaussianBlur(grano, (3, 3), 0)
    p = _papel["p"][:h, :w]
    c = cv2.GaussianBlur(c, (3, 3), 0)
    return cv2.multiply(c, cv2.merge((p, p, p)), dtype=cv2.CV_8U), a


def _cartoon(c, a):
    """Línea negra gruesa y uniforme."""
    bordes = cv2.Canny(c, 40, 100)
    c = c.copy()
    c[cv2.dilate(bordes, np.ones((3, 3), np.uint8)) > 0] = 0
    gordo = cv2.dilate(a, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11)))
    c[a < .5] = 0
    return c, gordo


RETOQUES = {"Urbano (GTA)": _urbano, "Ghibli": _ghibli, "Cartoon Network": _cartoon, "Pixel art": _pixel, "Bloques": _bloques, "Poligonal": _poligonal, "Boceto": _boceto}
NOMBRES = list(dict.fromkeys([*SOMBREADO, *RETOQUES]))  # algunos están en los dos


def aplicar(nombre, color, alfa):
    """Retoca solo el rectángulo donde está el personaje."""
    f = RETOQUES.get(nombre)
    if not f:
        return color, alfa
    x, y, w, h = cv2.boundingRect((alfa > 0).astype(np.uint8))
    if not w:
        return color, alfa
    H, W = alfa.shape
    x0, y0 = x // 18 * 18, y // 18 * 18  # la cuadrícula no baila al moverte
    x1, y1 = min(W, x + w + 18), min(H, y + h + 18)
    c, a = color[y0:y1, x0:x1], alfa[y0:y1, x0:x1]
    c, a = f(c, a, x0, y0, W, H) if nombre == "Poligonal" else f(c, a)
    color, alfa = color.copy(), alfa.copy()
    color[y0:y1, x0:x1], alfa[y0:y1, x0:x1] = c, a
    return color, alfa
