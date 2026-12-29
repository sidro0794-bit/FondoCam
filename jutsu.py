"""Jutsu de desaparecer: sello con las manos juntas, animación ninja y solo se ve el fondo."""
import cv2
import numpy as np

MANTENER = 1.5                       # segundos que hay que aguantar el sello
CAMBIO_IDA, FIN_IDA = 1.15, 2.2      # segundos: cuándo desapareces (tapado por el humo) y fin
CAMBIO_VUELTA, FIN_VUELTA = 0.45, 1.3


def _d(a, b):
    return float(np.linalg.norm(a - b))


def _tam(m):
    return max(_d(m[9], m[0]), _d(m[17], m[5]) * 1.5, 1.0)


def _giro(a, b):
    """Grados desde la vertical (0 = hacia arriba) del segmento a→b."""
    return float(np.degrees(np.arctan2(b[0] - a[0], a[1] - b[1])))


def de_lado(m):
    """El anular cruzado hacia un lado: pasa al entrelazar las manos.
    No cuenta un dedo recogido hacia la muñeca (señalar) ni una palma abierta ladeada."""
    if not (40 < abs(_giro(m[13], m[16])) < 128 and _d(m[13], m[16]) > _tam(m) * 0.45):
        return False
    dedo, muneca = m[16] - m[13], m[0] - m[13]
    if np.dot(dedo, muneca) > 0.82 * np.linalg.norm(dedo) * np.linalg.norm(muneca):
        return False
    estirado = _d(m[16], m[0]) > _d(m[14], m[0]) * 1.15
    return not estirado or abs(_giro(m[9], m[12]) - _giro(m[13], m[16])) > 22


def dos_dedos(m):
    """Índice y corazón juntos hacia arriba, anular y meñique recogidos: así ve a veces el sello."""
    t = _tam(m)
    arriba = all(abs(_giro(m[a], m[a + 3])) < 28 and _d(m[a], m[a + 3]) > t * 0.6 for a in (5, 9))
    recogidos = all(_d(m[p], m[0]) < _d(m[p - 2], m[0]) * 1.12 for p in (16, 20))
    return arriba and recogidos and _d(m[8], m[12]) < t * 0.3


def dos_indices_juntos(manos):
    """Las dos manos pegadas con los dos índices arriba: así ve muchas veces el sello.
    Separadas son la pizarra."""
    arriba = [m for m in manos if abs(_giro(m[5], m[8])) < 32 and _d(m[5], m[8]) > _tam(m) * 0.6
              and all(_d(m[p], m[0]) < _d(m[p - 2], m[0]) * 1.3 for p in (16, 20))]
    return any(_d(a[8], b[8]) < (_tam(a) + _tam(b)) * 0.75 and _d(a[0], b[0]) < (_tam(a) + _tam(b)) * 1.3
               for i, a in enumerate(arriba) for b in arriba[i + 1:])


def sello(manos):
    """¿Manos juntas con un índice hacia arriba y el resto de dedos cruzados de lado?
    El detector a veces ve las dos manos como una sola, así que vale con una."""
    if any(dos_dedos(m) for m in manos) or dos_indices_juntos(manos):
        return True
    for m in manos:
        arriba = abs(_giro(m[5], m[8])) < 32 and _d(m[5], m[8]) > _tam(m) * 0.6
        if not arriba:
            continue
        for otra in manos:
            juntas = _d(m[0], otra[0]) < _tam(m) * 2.2
            cruzado = de_lado(otra) and abs(_giro(otra[13], otra[16]) - _giro(m[5], m[8])) > 33
            if juntas and cruzado:
                return True
    return False


def zona_de_zoom(m, W, H):
    """Cuadrado alrededor de una mano, para mirarla otra vez más de cerca."""
    cx, cy = m.mean(axis=0)
    lado = int(min(max(_tam(m) * 4.6, 200), H))
    x = int(np.clip(cx - lado / 2, 0, W - lado))
    y = int(np.clip(cy - lado * 0.6, 0, H - lado))
    return x, y, lado


def _bola_de_humo(azar):
    n = 128
    y, x = np.mgrid[-1:1:n * 1j, -1:1:n * 1j].astype(np.float32)
    ruido = cv2.resize(azar.random((9, 9)).astype(np.float32), (n, n), interpolation=cv2.INTER_CUBIC)
    d = np.sqrt(x * x + y * y) + (ruido - 0.5) * 0.45
    alfa = np.clip((0.95 - d) / 0.3, 0, 1) * np.clip((1 - np.sqrt(x * x + y * y)) / 0.1, 0, 1)
    luz = np.clip(0.86 - y * 0.16 - np.clip(d - 0.55, 0, 1) * 0.35 + (ruido - 0.5) * 0.2, 0, 1)
    return alfa.astype(np.float32), luz.astype(np.float32)


def _kanji():
    """El sello 忍 (ninja) dentro de un círculo, con su brillo. None si no hay letra japonesa."""
    try:
        from PIL import Image, ImageDraw, ImageFont
        for nombre in ("YuGothB.ttc", "msgothic.ttc", "meiryob.ttc", "NotoSansCJK-Bold.ttc"):
            try:
                letra = ImageFont.truetype(nombre, 230)
                break
            except OSError:
                letra = None
        if letra is None:
            return None
        lienzo = Image.new("L", (400, 400), 0)
        d = ImageDraw.Draw(lienzo)
        d.ellipse((30, 30, 370, 370), outline=255, width=10)
        d.ellipse((52, 52, 348, 348), outline=255, width=3)
        d.text((200, 200), "忍", font=letra, fill=255, anchor="mm")
        return np.array(lienzo)
    except Exception:
        return None


class Jutsu:
    def __init__(self, W, H):
        self.W, self.H = W, H
        self.estado, self.t0 = "visible", 0
        self.desde, self.visto, self.armado = None, 0, True
        self.vistas, self.con_sello = 0, 0
        self.azar = np.random.default_rng(3)
        self.humos = [_bola_de_humo(self.azar) for _ in range(5)]
        self.kanji = _kanji()
        ruido = self.azar.random((23, 40)).astype(np.float32)  # llamas: se repite sin costuras al subir
        self.ruido = cv2.resize(np.tile(ruido, (3, 1)), (320, 540), interpolation=cv2.INTER_CUBIC)[180:]
        self.nubes, self.centro = [], (W / 2, H * 0.6)
        y, x = np.mgrid[-1:1:180j, -1:1:320j].astype(np.float32)
        self.vineta = np.clip((np.sqrt(x * x + y * y) - 0.35) / 0.9, 0, 1)

    @property
    def cargando(self):
        return self.desde is not None

    @property
    def animando(self):
        return self.estado in ("yendose", "volviendo")

    def actualizar(self, manos, t):
        """Devuelve True mientras se está haciendo el sello (los demás gestos esperan)."""
        hecho = sello(manos)
        if self.desde is not None and t - self.visto > 0.5:  # se ha soltado: la cuenta empieza de cero
            self.desde = None
        if t - self.visto > 1.0:  # para repetirlo hay que deshacer antes el sello (1 segundo)
            self.armado = True
        if hecho:
            if self.desde is None:
                self.desde, self.vistas, self.con_sello = t, 0, 0
            self.visto = t
        if self.desde is not None:
            self.vistas, self.con_sello = self.vistas + 1, self.con_sello + hecho
            # MANTENER segundos seguidos, y viéndose al menos la mitad del rato (así no salta solo)
            if (hecho and self.armado and not self.animando and t - self.desde >= MANTENER
                    and self.con_sello >= self.vistas * 0.5):
                self.estado = "yendose" if self.estado == "visible" else "volviendo"
                self.t0, self.armado, self.nubes = t, False, []
        return self.desde is not None

    # ---------- dibujo ----------
    def componer(self, salida, fondo, silueta, t):
        """salida: la imagen contigo; fondo() y silueta() solo se llaman si hacen falta."""
        if self.estado == "oculto":
            return fondo()
        if self.estado == "visible":
            return salida
        ida = self.estado == "yendose"
        dt = t - self.t0
        if dt >= (FIN_IDA if ida else FIN_VUELTA):
            self.estado = "oculto" if ida else "visible"
            return fondo() if ida else salida
        cambio = CAMBIO_IDA if ida else CAMBIO_VUELTA
        con_persona = (dt < cambio) == ida
        img = (salida if con_persona else fondo()).copy()
        alfa = silueta() if not self.nubes or (ida and dt < cambio) else None
        if not self.nubes:
            self._preparar(alfa)
        if ida and dt < cambio:
            self._carga(img, alfa, dt, t)
        self._humo(img, dt - cambio)
        self._hojas(img, dt - cambio, t)
        destello = max(0.0, 1 - abs(dt - cambio) / 0.14)
        if destello > 0:
            img = cv2.addWeighted(img, 1 - destello * 0.75, np.full_like(img, 255), destello * 0.75, 0)
        return img

    def _preparar(self, alfa):
        """Reparte las nubes de humo para que tapen tu silueta entera."""
        W, H = self.W, self.H
        x, y, w, h = W // 4, H // 5, W // 2, H - H // 5
        if alfa is not None:
            caja = cv2.boundingRect((alfa > 0.5).astype(np.uint8))
            if caja[2] > 40 and caja[3] > 40:
                x, y, w, h = caja
        self.centro = (x + w / 2, y + h / 2)
        radio = max(w / 4, h / 4, 110)
        for fila in range(4):
            for col in range(4):
                p = np.array((x + w * (col + 0.5) / 4, y + h * (fila + 0.5) / 4)) + self.azar.normal(0, 22, 2)
                fuera = (p - self.centro) * self.azar.uniform(0.5, 1.0) + (0, -self.azar.uniform(30, 90))
                self.nubes.append((p, fuera, radio * self.azar.uniform(0.85, 1.25),
                                   int(self.azar.integers(5)), self.azar.uniform(-0.12, 0.05)))

    def _carga(self, img, alfa, dt, t):
        """Aura de chakra, oscuridad, líneas de velocidad y el sello."""
        W, H = self.W, self.H
        fuerza = min(1.0, dt / 0.35)
        oscuro = cv2.resize((self.vineta * 0.75 + 0.15) * fuerza, (W, H))
        cv2.blendLinear(img, np.zeros_like(img), 1 - oscuro, oscuro, dst=img)
        cx, cy = self.centro
        if alfa is not None:
            chica = cv2.resize(alfa, (320, 180), interpolation=cv2.INTER_AREA).astype(np.float32)
            gorda = cv2.dilate(chica, np.ones((9, 9), np.uint8))
            subida = np.float32([[1, 0, 0], [0, 1.25, -45]])  # las llamas suben
            gorda = np.maximum(gorda, cv2.warpAffine(gorda, subida, (320, 180)))
            sube = int(t * 160) % 180
            llama = self.ruido[sube:sube + 180]
            aura = np.clip(cv2.GaussianBlur(gorda, (0, 0), 6) * (0.45 + llama * 1.3) - chica * 0.85, 0, 1) * fuerza
            color = np.dstack((aura * 255, aura * 150 + aura ** 3 * 100, aura ** 2 * 120))
            cv2.add(img, cv2.resize(np.clip(color, 0, 255).astype(np.uint8), (W, H)), dst=img)
        capa = np.zeros_like(img)
        for _ in range(int(70 * min(1.0, dt / 0.8))):  # líneas de velocidad hacia el centro
            a = self.azar.uniform(0, 2 * np.pi)
            u = np.array((np.cos(a), np.sin(a)))
            r = self.azar.uniform(430, 640)
            p, q = (cx, cy) + u * r, (cx, cy) + u * (r + self.azar.uniform(140, 420))
            cv2.line(capa, (int(p[0]), int(p[1])), (int(q[0]), int(q[1])), (255, 235, 200), 2, cv2.LINE_AA)
        for k in range(3):  # ondas de energía
            f = (dt * 1.5 - k * 0.28) % 1.0 if dt * 1.5 > k * 0.28 else 0
            if f:
                cv2.ellipse(capa, (int(cx), int(cy)), (int(60 + f * 620), int(40 + f * 420)), 0, 0, 360,
                            (int(255 * (1 - f)), int(170 * (1 - f)), int(60 * (1 - f))), 6, cv2.LINE_AA)
        for i in range(60):  # chispas que suben
            x = int((i * 137) % W)
            y = int(H - (t * (220 + i * 7 % 180) + i * 91) % H)
            cv2.circle(capa, (x, y), 2 + i % 3, (255, 210, 110), -1, cv2.LINE_AA)
        cv2.add(img, capa, dst=img)
        if self.kanji is not None and dt > 0.18:
            salto = min(1.0, (dt - 0.18) / 0.18)
            lado = int(330 * (1.9 - 0.9 * salto))
            sello_ = cv2.resize(self.kanji, (lado, lado))
            halo = cv2.GaussianBlur(sello_, (0, 0), 9)
            px = int(W * 0.79 if cx < W * 0.55 else W * 0.21)  # al lado contrario de donde estás
            py = int(H * 0.36)
            x0, y0 = px - lado // 2, py - lado // 2
            a, b = max(x0, 0), max(y0, 0)
            c, d = min(x0 + lado, W), min(y0 + lado, H)
            s = sello_[b - y0:d - y0, a - x0:c - x0].astype(np.float32) / 255 * salto
            g = halo[b - y0:d - y0, a - x0:c - x0].astype(np.float32) / 255 * salto
            luz = np.dstack((s * 90 + g * 40, s * 190 + g * 110, s * 255 + g * 255))
            zona = img[b:d, a:c]
            cv2.add(zona, np.clip(luz, 0, 255).astype(np.uint8), dst=zona)

    def _humo(self, img, rel):
        """rel = segundos respecto al momento de desaparecer (o aparecer)."""
        if rel < -0.32 or not self.nubes:
            return
        todo_a, todo_l = np.zeros((180, 320), np.float32), np.zeros((180, 320), np.float32)
        for p, fuera, radio, cual, retraso in self.nubes:
            edad = rel + 0.32 + min(retraso, 0)
            if edad <= 0:
                continue
            crece = 1 - (1 - min(1.0, edad / 0.3)) ** 3
            lejos = max(0.0, rel)
            r = int((radio * (0.25 + 0.95 * crece) + lejos * 90) / 4)
            opaco = min(1.0, edad / 0.12) * float(np.clip(1 - (lejos - 0.2 - retraso) / 0.7, 0, 1))
            if r < 3 or opaco <= 0:
                continue
            x, y = ((p + fuera * lejos * 1.4) / 4).astype(int)
            alfa, luz = self.humos[cual]
            x0, y0 = x - r, y - r
            a, b, c, d = max(x0, 0), max(y0, 0), min(x + r, 320), min(y + r, 180)
            if c <= a or d <= b:
                continue
            al = cv2.resize(alfa, (2 * r, 2 * r))[b - y0:d - y0, a - x0:c - x0] * opaco
            lu = cv2.resize(luz, (2 * r, 2 * r))[b - y0:d - y0, a - x0:c - x0]
            todo_l[b:d, a:c] = todo_l[b:d, a:c] * (1 - al) + lu * al
            todo_a[b:d, a:c] = todo_a[b:d, a:c] * (1 - al) + al
        if not todo_a.any():
            return
        gris = todo_l / np.maximum(todo_a, 1e-4)
        color = np.dstack((gris * 244, gris * 240, gris * 238)).astype(np.uint8)
        a = cv2.resize(todo_a, (self.W, self.H))
        cv2.blendLinear(cv2.resize(color, (self.W, self.H)), img, a, 1 - a, dst=img)

    def _hojas(self, img, rel, t):
        if rel < -0.25:
            return
        cx, cy = self.centro
        edad = rel + 0.25
        opaca = float(np.clip((0.95 - rel) / 0.25, 0, 1))
        if opaca <= 0:
            return
        for i in range(26):
            a = i * 2.4 + edad * (3.0 + i % 3)
            r = 40 + edad * (260 + (i * 53) % 260)
            x = cx + np.cos(a) * r
            y = cy + np.sin(a) * r * 0.55 + edad * edad * 140 - (i % 5) * 30
            tam = int((10 + i % 4 * 4) * (0.5 + 0.5 * opaca))
            giro = (t * 400 + i * 47) % 360
            cv2.ellipse(img, (int(x), int(y)), (tam, max(2, tam // 3)), giro, 0, 360,
                        (50, 140 + i % 3 * 25, 60), -1, cv2.LINE_AA)
            u = np.array((np.cos(np.radians(giro)), np.sin(np.radians(giro)))) * tam
            cv2.line(img, (int(x - u[0]), int(y - u[1])), (int(x + u[0]), int(y + u[1])), (30, 90, 35), 1, cv2.LINE_AA)
