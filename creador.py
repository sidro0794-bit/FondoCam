"""Crear avatares con la API de Gemini.

Dos formas:
 - 3D (modelos de texto, con nivel gratuito): Gemini elige piezas y colores y la app monta el muñeco.
 - Imagen (modelos de imagen, de pago): Gemini dibuja el personaje y la app anima ese dibujo.
"""
import base64
import json
import os
import urllib.error
import urllib.request

import cv2
import numpy as np
import rutas

import avatar
import modelos

AQUI = rutas.DATOS
CARPETA = os.path.join(AQUI, "mis_avatares")
CLAVE = os.path.join(AQUI, "gemini_clave.txt")
RECETAS = os.path.join(CARPETA, "recetas.json")
MODELOS_TEXTO = ("gemini-3.5-flash", "gemini-3-flash-preview", "gemini-2.5-flash")
MODELOS_IMAGEN = ("gemini-3.1-flash-image", "gemini-2.5-flash-image")
ESTILOS = {
    "Ilustración GTA": "painted video game loading-screen illustration, bold ink lines, hard cel shadows",
    "3D estilizado": "stylized 3D game character render, soft studio lighting, expressive",
    "Anime": "clean anime illustration with cel shading",
    "Ghibli": "hand painted watercolor animated film look, soft warm colors",
    "Cartoon": "flat 2D TV cartoon, thick outlines, simple shapes",
}
TITERES = {}  # nombre -> ruta del dibujo
_cargados = {}


def leer_clave():
    try:
        with open(CLAVE, encoding="utf-8") as f:
            return f.read().strip()
    except OSError:
        return ""


def guardar_clave(clave):
    with open(CLAVE, "w", encoding="utf-8") as f:
        f.write(clave.strip())


def _pedir(nombres, cuerpo, espera=150):
    clave = leer_clave()
    if not clave:
        raise RuntimeError("Falta la clave de API. Pégala arriba y pulsa Guardar.")
    for i, modelo in enumerate(nombres):
        peticion = urllib.request.Request(
            "https://generativelanguage.googleapis.com/v1beta/models/%s:generateContent" % modelo,
            json.dumps(cuerpo).encode(), {"Content-Type": "application/json", "x-goog-api-key": clave})
        try:
            with urllib.request.urlopen(peticion, timeout=espera) as r:
                datos = json.load(r)
            break
        except urllib.error.HTTPError as e:
            if e.code == 404 and i + 1 < len(nombres):
                continue  # ese modelo ya no existe: se prueba el siguiente
            try:
                detalle = json.load(e)["error"]["message"]
            except Exception:
                detalle = str(e)
            if e.code == 429:
                detalle = "Sin cuota (las imágenes necesitan facturación activada). " + detalle
            raise RuntimeError("Gemini %d: %s" % (e.code, detalle[:220]))
        except urllib.error.URLError as e:
            raise RuntimeError("No hay conexión con Gemini: %s" % e.reason)
    try:
        return datos["candidates"][0]["content"]["parts"]
    except (KeyError, IndexError):
        raise RuntimeError("Gemini no ha devuelto nada (puede haber rechazado la descripción).")


def _referencia(ruta):
    """La imagen elegida, reducida, para mandarla a Gemini."""
    img = cv2.imdecode(np.fromfile(ruta, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise RuntimeError("No puedo abrir esa imagen.")
    escala = 1024 / max(img.shape[:2])
    if escala < 1:
        img = cv2.resize(img, None, fx=escala, fy=escala, interpolation=cv2.INTER_AREA)
    jpg = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 90])[1].tobytes()
    return {"inlineData": {"mimeType": "image/jpeg", "data": base64.b64encode(jpg).decode()}}


DE_IMAGEN = (" Use the attached picture as the reference: keep its hairstyle, hair and skin colors, clothing and "
             "accessories, and draw it clearly as a cartoon, fully clothed. If it shows a character from an "
             "existing franchise, do not copy that character: design a different original one.")


def _nombre_libre(base):
    base = " ".join(base.split())[:18] or "Mi avatar"
    nombre, n = base, 2
    while nombre in avatar.PERSONAJES or nombre in TITERES:
        nombre, n = "%s %d" % (base, n), n + 1
    return nombre


# ---------- muñeco 3D a partir de una receta ----------
PEINADOS = ("corto", "melena", "coletas", "puntas", "mohicana", "moño", "calvo")
TRAJES = {"sudadera": None, "corbata": modelos.corbata, "kimono": modelos.kimono, "armadura": modelos.armadura,
          "vestido": modelos.vestido, "dorsal": modelos.dorsal, "chaqueta": modelos.chaqueta,
          "cadena": modelos.cadena_cuello, "peto": modelos.peto}
EXTRAS = ("gorra", "bandana", "barba", "aretes", "gafas_sol", "corona")


def _color(v, defecto):
    try:
        return tuple(int(min(255, max(0, x))) for x in v[:3]) if len(v) >= 3 else defecto
    except (TypeError, ValueError):
        return defecto


def personaje_de_receta(r):
    pelo = _color(r.get("pelo"), (60, 40, 30))
    claro = tuple(min(255, int(x * 1.25) + 12) for x in pelo)
    gorro = _color(r.get("color_accesorio"), (40, 40, 48))
    peinado, extras = r.get("peinado"), [e for e in r.get("extras", []) if e in EXTRAS]

    def extra():
        piezas = []
        if peinado == "corto":
            piezas += [avatar.casco_pelo(pelo)] + avatar.flequillo(pelo, claro)
        elif peinado == "melena":
            piezas += avatar.melena(pelo, claro)
        elif peinado == "coletas":
            piezas += avatar.coletas(pelo, claro)
        elif peinado == "puntas":
            piezas += avatar.puntas(pelo, claro)
        elif peinado == "mohicana":
            piezas += modelos.mohicana(pelo, claro)
        elif peinado == "moño":
            piezas += modelos.moño(pelo, claro)
        if "gorra" in extras:
            piezas += modelos.gorra_calle(gorro, ancho=1.1 if peinado in ("melena", "coletas", "puntas") else 1.0)
        if "bandana" in extras:
            piezas += modelos.bandana(gorro)
        if "barba" in extras:
            piezas += modelos.barba_corta(pelo)
        if "aretes" in extras:
            piezas += modelos.aretes()
        if "gafas_sol" in extras:
            piezas += modelos.gafas_calle()
        if "corona" in extras:
            piezas += modelos.corona_grande()
        return piezas

    return avatar.P(_color(r.get("piel"), (240, 196, 164)), iris=_color(r.get("ojos"), (80, 50, 30)),
                    iris2=_color(r.get("ojos_claro"), (150, 110, 70)), ropa=_color(r.get("ropa"), (80, 90, 160)),
                    detalle=_color(r.get("detalle"), (240, 200, 60)), cejas=pelo,
                    rubor=(255, 150, 160) if r.get("rubor") else None, traje=TRAJES.get(r.get("traje")),
                    extra=extra)


def crear_3d(descripcion, referencia=None):
    pedido = (
        "Design an ORIGINAL fictional cartoon character (never a real person or an existing franchise "
        "character) for this description: %r. Answer only JSON with these keys: nombre (short, Spanish), "
        "piel, pelo, ojos, ojos_claro, ropa, detalle, color_accesorio (each an [R,G,B] array), "
        "peinado (one of %s), traje (one of %s), extras (array, any of %s), rubor (boolean)."
        % (descripcion, list(PEINADOS), list(TRAJES), list(EXTRAS)))
    contenido = [{"text": pedido}]
    if referencia:
        contenido = [_referencia(referencia), {"text": pedido + DE_IMAGEN}]
    partes = _pedir(MODELOS_TEXTO, {"contents": [{"parts": contenido}],
                                    "generationConfig": {"responseMimeType": "application/json"}})
    try:
        receta = json.loads("".join(p.get("text", "") for p in partes if not p.get("thought")))
        receta = receta[0] if isinstance(receta, list) else receta
        personaje = personaje_de_receta(receta)
    except (ValueError, AttributeError, IndexError, TypeError):
        raise RuntimeError("La respuesta de Gemini no se entiende. Prueba otra vez.")
    nombre = _nombre_libre(str(receta.get("nombre", "")))
    avatar.PERSONAJES[nombre] = personaje
    receta["nombre"] = nombre
    os.makedirs(CARPETA, exist_ok=True)
    with open(RECETAS, "w", encoding="utf-8") as f:
        json.dump(_recetas() + [receta], f, ensure_ascii=False)
    return nombre


def _recetas():
    try:
        with open(RECETAS, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return []


# ---------- modelo por piezas (editor 3D) a partir de una imagen ----------
GUIA = """You are building a cartoon 3D bust that imitates the reference picture as closely as possible, \
using only simple parts. Answer only JSON.

Coordinates: x right, y up, z towards the viewer. The head is already there: an egg centred at (0,0,0), about \
x -1..1, y -1.05..1.1, z -1..1, chin narrower. Eyes (at x +-0.42, y -0.12), eyebrows (y 0.27), nose (y -0.42) \
and mouth (y -0.66) are drawn automatically on its front and animate: do NOT cover them unless the picture \
does (glasses, mask, beard). Neck and a hooded top are already there, shoulders at y -1.7, x -1.6..1.6, \
front surface near z 0.6.

JSON: {"nombre": str, "piel": [r,g,b], "ropa": [r,g,b], "iris": [r,g,b], "cejas": [r,g,b], "cara": true, \
"piezas": [part, ...]}
Every part: {"forma": ..., "color": [r,g,b], "espejo": bool (also draw it mirrored in x), \
"pos": [x,y,z], "escala": [x,y,z], "rot": [degrees x,y,z]}
forma:
- "esfera", "cubo", "cilindro" (axis y), "cono" (tip +y), "capsula" (axis y): radius 1 before "escala".
- "toro": ring of radius 1 lying flat; rot [90,0,0] makes it face the viewer (glasses, earrings).
- "casco": hair cap that fits the head with the face left open. Use pos [0,0,0], escala [1,1,1].
- "tubo": smooth tapered strand through "puntos": [[x,y,z],...] (2 to 8) with "radios": [r,...]. Use pos \
[0,0,0], escala [1,1,1]. Best for locks of hair, fringe, braids, collars, straps, seams and zips.

Use 40 to 120 parts. Get the silhouette first (hair volume and shape, hat), then colours sampled from the \
picture, then clothing over the top (jacket, collar, print as small shapes) and accessories. If the picture \
shows a character from an existing franchise, do not copy that character: make an original one instead."""


def modelo_desde_imagen(ruta, anterior=None, render=None):
    partes = [{"text": GUIA}, {"text": "Reference picture:"}, _referencia(ruta)]
    if anterior:
        partes += [{"text": "Your current model renders like this:"},
                   {"inlineData": {"mimeType": "image/png", "data": base64.b64encode(render).decode()}},
                   {"text": "Its JSON: " + anterior + "\nCompare both pictures: silhouette, proportions, colours, "
                            "missing details, parts that float or cover the face. Return the complete corrected "
                            "JSON."}]
    res = _pedir(MODELOS_TEXTO, {"contents": [{"parts": partes}],
                                 "generationConfig": {"responseMimeType": "application/json"}}, espera=300)
    try:
        return json.loads("".join(p.get("text", "") for p in res if not p.get("thought")))
    except ValueError:
        raise RuntimeError("Gemini ha devuelto un JSON incompleto. Prueba otra vez.")


# ---------- dibujo hecho por Gemini ----------
def crear_imagen(descripcion, estilo, referencia=None):
    pedido = (
        "Portrait of an ORIGINAL fictional character, not resembling any real person or existing franchise "
        "character: %s. Art style: %s. Front view, looking at the camera, neutral expression, mouth closed, "
        "eyes open, head and shoulders down to the chest, shoulders reaching the bottom edge, whole hair "
        "visible with margin above. Background: one flat solid pure green color, no shadows, no text."
        % (descripcion, ESTILOS[estilo]))
    contenido = [{"text": pedido}]
    if referencia:
        contenido = [_referencia(referencia), {"text": pedido + DE_IMAGEN}]
    partes = _pedir(MODELOS_IMAGEN, {"contents": [{"parts": contenido}],
                                     "generationConfig": {"responseModalities": ["TEXT", "IMAGE"],
                                                          "imageConfig": {"aspectRatio": "1:1"}}})
    for p in partes:
        if "inlineData" in p and not p.get("thought"):
            datos = np.frombuffer(base64.b64decode(p["inlineData"]["data"]), np.uint8)
            img = cv2.imdecode(datos, cv2.IMREAD_COLOR)
            break
    else:
        raise RuntimeError("Gemini no ha devuelto ninguna imagen. Cambia la descripción.")
    os.makedirs(CARPETA, exist_ok=True)
    nombre = _nombre_libre(descripcion.title())
    nombre = "".join(c for c in nombre if c.isalnum() or c == " ").strip() or "Mi avatar"
    nombre = _nombre_libre(nombre)
    ruta = os.path.join(CARPETA, nombre + ".png")
    cv2.imencode(".png", img)[1].tofile(ruta)
    TITERES[nombre] = ruta
    return nombre


def cargar_guardados():
    for r in _recetas():
        avatar.PERSONAJES[r["nombre"]] = personaje_de_receta(r)
    if os.path.isdir(CARPETA):
        for archivo in sorted(os.listdir(CARPETA)):
            if archivo.lower().endswith(".png"):
                TITERES[archivo[:-4]] = os.path.join(CARPETA, archivo)


def propios():
    return [r["nombre"] for r in _recetas()] + list(TITERES)


# ---------- animar el dibujo ----------
OJO_IZQUIERDA = (33, 246, 161, 160, 159, 158, 157, 173, 133, 155, 154, 153, 145, 144, 163, 7)  # en pantalla
OJO_DERECHA = (362, 398, 384, 385, 386, 387, 388, 466, 263, 249, 390, 373, 374, 380, 381, 382)


def quitar_fondo(img):
    """Transparenta el color liso del borde (solo lo que está unido al borde)."""
    borde = np.vstack([img[:8].reshape(-1, 3), img[:img.shape[0] // 2, :8].reshape(-1, 3),
                       img[:img.shape[0] // 2, -8:].reshape(-1, 3)])
    fondo = np.median(borde, 0)
    verde = fondo[1] > fondo[0] + 50 and fondo[1] > fondo[2] + 50
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB).astype(np.float32)
    dif = lab - cv2.cvtColor(np.uint8([[fondo]]), cv2.COLOR_BGR2LAB).astype(np.float32)[0, 0]
    # con verde croma manda el color; con otro fondo también tiene que coincidir la luz
    dist = np.linalg.norm(dif * np.float32((.25 if verde else 1, 1, 1)), axis=2)
    parecido = (dist < (40 if verde else 16)).astype(np.uint8)
    _, zonas = cv2.connectedComponents(parecido, connectivity=4)
    fuera = np.unique(np.concatenate([zonas[0], zonas[:, 0], zonas[:, -1]]))
    quitar = np.isin(zonas, fuera[fuera > 0]) & (parecido > 0)
    if verde:  # huecos encerrados, por ejemplo entre mechones
        quitar |= dist < 22
    alfa = cv2.GaussianBlur(cv2.erode((~quitar).astype(np.uint8) * 255, np.ones((3, 3), np.uint8)), (3, 3), 0)
    limpio = img.copy()
    if verde:  # reflejo verde en el contorno
        orilla = cv2.dilate(quitar.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
        tope = np.maximum(limpio[..., 0], limpio[..., 2])
        limpio[..., 1][orilla] = np.minimum(limpio[..., 1], tope)[orilla]
    return limpio, alfa


def puntos_cara(img):
    import mediapipe as mp
    from mediapipe.tasks import python as tareas
    from mediapipe.tasks.python import vision
    with open(rutas.descargar(avatar.URL, avatar.MODELO), "rb") as f:
        modelo = f.read()
    opciones = vision.FaceLandmarkerOptions(base_options=tareas.BaseOptions(model_asset_buffer=modelo),
                                            min_face_detection_confidence=.2, min_face_presence_confidence=.2)
    with vision.FaceLandmarker.create_from_options(opciones) as detector:
        h, w = img.shape[:2]
        # con dibujos a veces solo acierta si la cara se ve más pequeña, así que se prueba con margen
        for margen in (0, .25, .6):
            mx, my = int(w * margen), int(h * margen)
            prueba = cv2.copyMakeBorder(img, my, my, mx, mx, cv2.BORDER_REPLICATE)
            rgb = np.ascontiguousarray(cv2.cvtColor(prueba, cv2.COLOR_BGR2RGB))
            r = detector.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
            if r.face_landmarks:
                return np.array([(p.x * prueba.shape[1] - mx, p.y * prueba.shape[0] - my)
                                 for p in r.face_landmarks[0]], np.float32)
    return None


class Titere:
    """Un dibujo que se mueve contigo: cabeza, parpadeo y boca."""

    def __init__(self, ruta, W, H, puntos="detectar"):
        img = cv2.imdecode(np.fromfile(ruta, np.uint8), cv2.IMREAD_COLOR)
        img = cv2.resize(img, (900, int(900 * img.shape[0] / img.shape[1])), interpolation=cv2.INTER_AREA)
        self.W, self.H = W, H
        p = puntos_cara(img) if isinstance(puntos, str) else puntos
        color, alfa = quitar_fondo(img)
        extra = img.shape[0] // 2  # alarga el torso hacia abajo para que no flote
        self.color = cv2.copyMakeBorder(color, 0, extra, 0, 0, cv2.BORDER_REPLICATE)
        self.alfa = cv2.copyMakeBorder(alfa, 0, extra, 0, 0, cv2.BORDER_REPLICATE)
        self.p = p
        if p is None:  # sin cara reconocida: el dibujo se mueve pero no gesticula
            self.centro, self.ancho = np.float32((450, img.shape[0] * .45)), 360.0
        else:
            self.centro = p[[234, 454, 10, 152]].mean(0)
            self.ancho = float(np.linalg.norm(p[454] - p[234]))
            self._preparar()

    def _preparar(self):
        p = self.p
        self.ojos = []
        for indices in (OJO_IZQUIERDA, OJO_DERECHA):
            poli = p[list(indices)]
            centro = poli.mean(0)
            poli = (poli - centro) * (1.18, 1.4) + centro
            x, y = int(centro[0]), int(poli[:, 1].max() + self.ancho * .05)  # piel justo debajo del ojo
            trozo = self.color[max(0, y - 5):y + 6, max(0, x - 8):x + 9].reshape(-1, 3)
            piel = tuple(int(v) for v in np.median(trozo, 0))
            dentro = np.zeros(self.color.shape[:2], np.uint8)
            cv2.fillPoly(dentro, [poli.astype(np.int32)], 255)
            luz = cv2.cvtColor(self.color, cv2.COLOR_BGR2GRAY)[dentro > 0]
            if not luz.size or np.percentile(luz, 92) < 130:
                self.ojos.append(None)
                continue  # sin blanco en el ojo (gafas de sol): no se parpadea
            self.ojos.append((poli.astype(np.int32), piel))
        # zona de la mandíbula que baja al abrir la boca
        self.labio = (p[13] + p[14]) / 2
        medio = max(np.linalg.norm(p[308] - p[78]) / 2, self.ancho * .12)
        x0, x1 = int(self.labio[0] - medio * 2.2), int(self.labio[0] + medio * 2.2)
        y0, y1 = int(self.labio[1]), int(p[152][1] + self.ancho * .35)
        self.zona = max(0, x0), max(0, y0), min(self.color.shape[1], x1), min(self.color.shape[0], y1)
        x0, y0, x1, y1 = self.zona
        xs, ys = np.meshgrid(np.arange(x0, x1, dtype=np.float32), np.arange(y0, y1, dtype=np.float32))
        lado = np.clip(1 - ((xs - self.labio[0]) / (medio * 2.0)) ** 2, 0, 1)
        barbilla = p[152][1]
        abajo = np.where(ys <= barbilla, 1.0, np.clip(1 - (ys - barbilla) / max(y1 - barbilla, 1), 0, 1))
        self.peso, self.xs, self.ys, self.medio = (lado * abajo).astype(np.float32), xs, ys, float(medio)

    def _gesticular(self, cara):
        color = self.color.copy()
        ojo_i, ojo_d, boca, sonrisa = cara[0], cara[1], cara[2], cara[3]
        for ojo, cierre in zip(self.ojos, (ojo_d, ojo_i)):
            if ojo is None:
                continue
            poli, piel = ojo
            cerrado = min(max((cierre - .15) / .45, 0), 1)
            if cerrado < .1:
                continue
            x, y, w, h = cv2.boundingRect(poli)
            corte = y + int(h * cerrado)
            mascara = np.zeros(color.shape[:2], np.uint8)
            cv2.fillPoly(mascara, [poli], 255)
            mascara[corte:] = 0
            suave = cv2.GaussianBlur(mascara, (5, 5), 0)[y - 3:y + h + 3, x - 3:x + w + 3, None] / 255.0
            roi = color[y - 3:y + h + 3, x - 3:x + w + 3]
            roi[:] = (roi * (1 - suave) + np.float32(piel) * suave).astype(np.uint8)
            t = np.linspace(-1, 1, 9)
            alto = min(corte, y + h * .72)
            curva = np.int32(np.c_[x + w * .5 + t * w * .46, alto - h * .18 * t ** 2 + h * .05])
            cv2.polylines(color, [curva], False, (30, 24, 34), max(2, h // 8), cv2.LINE_AA)
        abre = min(max((boca - .04) * 2.0, 0), 1) * self.medio * .8
        if abre > 2:
            x0, y0, x1, y1 = self.zona
            mx = self.xs - x0
            my = self.ys - y0 - abre * self.peso
            roi = color[y0:y1, x0:x1].copy()
            color[y0:y1, x0:x1] = cv2.remap(roi, mx, my.astype(np.float32), cv2.INTER_LINEAR,
                                            borderMode=cv2.BORDER_REPLICATE)
            c = int(self.labio[0]), int(self.labio[1] + abre * .45)
            ejes = int(self.medio * (.78 + .15 * min(sonrisa, 1))), int(abre * .55)
            cv2.ellipse(color, c, ejes, 0, 0, 360, (28, 14, 48), -1, cv2.LINE_AA)
            if abre > self.medio * .3:
                cv2.ellipse(color, (c[0], int(c[1] + ejes[1] * .45)), (ejes[0] // 2, ejes[1] // 3), 0, 0, 360,
                            (110, 90, 205), -1, cv2.LINE_AA)
        return color

    def dibujar(self, pos, escala, angulos, cara):
        """Misma salida que el muñeco 3D: imagen BGR del tamaño de la cámara y transparencia 0..1."""
        color = self._gesticular(cara) if self.p is not None else self.color
        s = escala * 2.1 / self.ancho
        cx, cy = float(self.centro[0]), float(self.centro[1])
        m = cv2.getRotationMatrix2D((cx, cy), float(np.degrees(angulos[2])), s)
        m[0, 2] += pos[0] - cx + angulos[1] * escala * .45
        m[1, 2] += pos[1] - cy + angulos[0] * escala * .3
        color = cv2.warpAffine(color, m, (self.W, self.H), flags=cv2.INTER_LINEAR)
        alfa = cv2.warpAffine(self.alfa, m, (self.W, self.H), flags=cv2.INTER_LINEAR)
        return color, alfa.astype(np.float32) / 255


def titere(nombre, W, H):
    if nombre not in _cargados:
        _cargados[nombre] = Titere(TITERES[nombre], W, H)
    return _cargados[nombre]
