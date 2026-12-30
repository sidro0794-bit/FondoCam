<div align="center">

<a href="https://github.com/sidro0794-bit/FondoCam/releases/latest/download/FondoCam-Instalador.exe">
  <img src="imagenes/descargar.png" alt="Descargar el instalador de FondoCam para Windows" width="640">
</a>

Windows 10 y 11 de 64 bits. Lleva dentro la cámara virtual: no hay que instalar nada más.

# FondoCam

**Cambia tu fondo, conviértete en un personaje 3D y lanza efectos con las manos en cualquier videollamada.**

<img src="imagenes/inicio.png" alt="Ventana de FondoCam con un zorro 3D en la vista previa y los tres pasos para empezar" width="900">

</div>

## Empezar

1. Descarga el instalador con el botón de arriba y ábrelo. Di que sí cuando Windows pida permiso: es para instalar la cámara virtual.
2. Pulsa *Instalar*. Al terminar, FondoCam se abre sola. La primera vez necesita internet para bajar los modelos (unos 30 MB).
3. En Discord, OmeTV, Azar o WhatsApp Web, elige la cámara **OBS Virtual Camera**.

> **¿Windows dice que protegió tu PC?** Sale porque el programa no está firmado. Si lo has descargado de esta página, pulsa *Más información* y *Ejecutar de todas formas*.

## Qué puedes hacer

| | |
|---|---|
| **Fondos** | Una foto, un vídeo o tu propia pantalla detrás de ti |
| **Personajes** | 52 personajes 3D que copian tu cabeza, tu boca, tus ojos y tus manos, en 12 estilos de dibujo |
| **Accesorios y filtros** | 21 accesorios para la cara y 34 filtros de imagen |
| **Gestos** | Fuego, telarañas, explosión, invisibilidad, pizarra y pantallas en el aire |
| **Juegos** | Cortar fruta, nave con la nariz, boca comilona y puzle |
| **Tu clon** | Graba 12 segundos y aparece dos veces en la imagen |
| **Crear** | Haz tu personaje en el editor 3D o con IA (con tu clave de Gemini) |

<img src="imagenes/personajes.png" alt="Página de personajes con miniaturas y filtros por tipo" width="900">

## Gestos

| Haz esto | Y pasa esto |
|---|---|
| Un índice arriba | Llama en el dedo. Mueve la mano de golpe para lanzarla |
| Boca muy abierta, 1 segundo | Aliento de fuego |
| Manos a la cabeza con los codos abiertos, 1,3 segundos | Tu cabeza arde. Repítelo para apagarla |
| Índice y meñique estirados | Telarañas |
| Un pulgar arriba, 1,3 segundos | Explosión y fondo negro. Repítelo para volver |
| Sello ninja, 1,5 segundos | Desapareces. Repítelo para volver |
| Dos índices arriba | Pizarra: el índice pinta y la palma borra |
| Dos palmas abiertas | Modo pantalla en el aire: luego pellizca para sacarla y moverla |
| Paz con las dos manos | Entras o sales del modo personaje |
| Gesto OK, 1,5 segundos | Aparece o se va tu clon |

## Si algo falla

- **No sale la cámara en mi app:** cierra y abre la app (o el navegador) con FondoCam ya en marcha.
- **«Falta la cámara virtual»:** vuelve a abrir el instalador.
- **«La cámara no responde»:** otra app está usando tu webcam. En esa app elige OBS Virtual Camera.
- **WhatsApp:** usa [WhatsApp Web](https://web.whatsapp.com). La app de Windows no muestra las cámaras virtuales.
- **Va a tirones:** en Ajustes, apaga el seguimiento de manos.

## Privacidad

La imagen de tu cámara se procesa en tu ordenador. Solo se envía algo fuera si creas un personaje con IA: tu descripción y la imagen que elijas van a Google.

## Para programadores

```
git clone https://github.com/sidro0794-bit/FondoCam.git
```

Abre `ABRIR.bat`: instala Python 3.11, OBS y las dependencias si faltan, y arranca la app. Para crear el instalador, instala [Inno Setup 6](https://jrsoftware.org/isdl.php) y abre después `crear_exe.bat`; sale en `dist\FondoCam-Instalador.exe`.

| Archivo | Para qué |
|---|---|
| `fondocam.py`, `interfaz.py` | Ventana y piezas de la interfaz |
| `motor.py` | Cámara, mezcla de la imagen y envío a la cámara virtual |
| `recorte.py` | Recorte de la persona |
| `avatar.py`, `modelos.py`, `objetos.py` | Seguimiento de la cara y personajes 3D |
| `pantalla_gestos.py` y un archivo por efecto | Gestos con las manos |
| `juego.py`, `juegos.py` | Juegos |
| `instalador.iss`, `camara/` | Instalador y cámara virtual de OBS |

Usa [MediaPipe](https://github.com/google-ai-edge/mediapipe), [Robust Video Matting](https://github.com/PeterL1n/RobustVideoMatting), [pyvirtualcam](https://github.com/letmaik/pyvirtualcam), [ONNX Runtime](https://github.com/microsoft/onnxruntime), [OpenCV](https://opencv.org) y [ModernGL](https://github.com/moderngl/moderngl).

La cámara virtual de `camara/` es la de [OBS Studio](https://github.com/obsproject/obs-studio), sin cambios y con licencia GPL 2. FondoCam no está hecha ni respaldada por OBS Project.
