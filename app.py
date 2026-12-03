"""
Prueba del detector de humo – versión web (Render).

Es la misma página del prototipo local, pero usa el modelo en formato ONNX (sin PyTorch)
para que quepa en un servidor pequeño. Los ejemplos vienen ya analizados (carpeta
ejemplos/resultados, creada con precalcular.py) y se muestran al instante; las fotos y
videos que suba el usuario se analizan en vivo.

Local:   python app.py          →  http://localhost:10000
Render:  ver render.yaml
"""
import base64
import html
import json
import os
import tempfile
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

AQUI = Path(__file__).resolve().parent
EJ = AQUI / "ejemplos"
RES = EJ / "resultados"
FUENTE = AQUI / "fuentes" / "DejaVuSans-Bold.ttf"
LOGO = AQUI / "estaticos" / "logo_inacap.png"

ROJO = (235, 46, 42)
CARBON = (47, 47, 47)
ANCHO = 960             # ancho del video de salida
CUADROS_POR_SEG = 3     # cuadros analizados por segundo de video
K_SEGUIDAS = 2          # la alerta se da al ver humo en 2 cuadros seguidos
TAM_EJEMPLOS = 1280     # resolución de análisis de los ejemplos (igual que el prototipo local)

# En el servidor gratuito (0,1 CPU) lo subido se revisa con menos detalle para que responda.
TAM_FOTO = int(os.environ.get("FOTO_TAM", 640))
TAM_VIDEO = int(os.environ.get("VIDEO_TAM", 480))
MAX_CUADROS = int(os.environ.get("VIDEO_IMAGENES", 16))

SENSIBILIDAD = {"Alta": 0.25, "Media": 0.40, "Baja": 0.55}
ESPERADO = ["Incendio", "Sin incendio", "No lo sé"]

# Ejemplos: incendios reales de California (FIgLib / HPWREN) y cámaras de Francia (Pyro-SDIS)
# que el modelo nunca vio al entrenar.
VIDEOS = [
    dict(clave="incendio_1", archivo="1_incendio_real.mp4", titulo="Incendio 1", esperado="Incendio",
         mini="1_incendio_real.mp4.jpg", minutos=list(range(-8, 21))),
    dict(clave="incendio_2", archivo="4_incendio_2.mp4", titulo="Incendio 2", esperado="Incendio",
         mini="4_incendio_2.mp4.jpg", minutos=list(range(-8, 21))),
    dict(clave="incendio_3", archivo="5_incendio_3.mp4", titulo="Incendio 3", esperado="Incendio",
         mini="5_incendio_3.mp4.jpg", minutos=list(range(-8, 21))),
    dict(clave="sin_humo", archivo="2_sin_humo_antes_del_incendio.mp4", titulo="Sin humo", esperado="Sin incendio",
         mini="sin_humo.jpg", minutos=None),
    dict(clave="nubes", archivo="3_nubes_y_neblina.mp4", titulo="Nubes", esperado="Sin incendio",
         mini="nubes.jpg", minutos=None),
]
FOTOS_HUMO = [
    dict(clave="f_incendio_1", archivo="california_incendio1_min2.jpg", titulo="Incendio 1", mini="foto_1_incendio_real.mp4.jpg"),
    dict(clave="f_incendio_2", archivo="california_incendio2_min4.jpg", titulo="Incendio 2", mini="foto_4_incendio_2.mp4.jpg"),
    dict(clave="f_incendio_3", archivo="california_incendio3_min6.jpg", titulo="Incendio 3", mini="foto_5_incendio_3.mp4.jpg"),
    dict(clave="f_humo_1", archivo="force-06_valbonne-138_2024-01-31T16-24-04.jpg", titulo="Humo 1", mini="humo_1.jpg"),
    dict(clave="f_humo_2", archivo="sdis-07_brison-20_2024-02-08T18-22-36.jpg", titulo="Humo 2", mini="humo_2.jpg"),
    dict(clave="f_humo_3", archivo="sdis-07_courmettes-275_2023-10-30T11-29-22.jpg", titulo="Humo 3", mini="humo_3.jpg"),
    dict(clave="f_humo_4", archivo="force-06_valbonne-138_2024-01-13T17-19-19.jpg", titulo="Humo 4", mini="humo_4.jpg"),
    dict(clave="f_humo_5", archivo="sdis-77_videlles-01-157_2025-08-05T13-40-16.jpg", titulo="Humo 5", mini="humo_5.jpg"),
]
FOTOS_SIN = [
    dict(clave="f_despejado", archivo="force-06_valbonne-138_2023-10-28T13-08-31.jpg", titulo="Despejado", mini="sin_Despejado.jpg"),
    dict(clave="f_nublado", archivo="sdis-07_brison-20_2024-01-18T12-20-29.jpg", titulo="Nublado", mini="sin_Nublado.jpg"),
    dict(clave="f_lluvia", archivo="sdis-07_brison-200_2024-09-04T16-11-05.jpg", titulo="Lluvia", mini="sin_Lluvia.jpg"),
    dict(clave="f_neblina", archivo="sdis-07_brison-20_2024-01-05T10-33-48.jpg", titulo="Neblina", mini="sin_Neblina.jpg"),
    dict(clave="f_amanecer", archivo="force-06_valbonne-138_2023-10-22T06-31-04.jpg", titulo="Amanecer", mini="sin_Amanecer.jpg"),
    dict(clave="f_nubes_bajas", archivo="sdis-07_brison-20_2024-06-30T08-36-16.jpg", titulo="Nubes bajas", mini="sin_Nubes_bajas.jpg"),
]
for f in FOTOS_HUMO:
    f["esperado"] = "Incendio"
for f in FOTOS_SIN:
    f["esperado"] = "Sin incendio"


def fuente(tam):
    try:
        return ImageFont.truetype(str(FUENTE), tam)
    except OSError:
        return ImageFont.load_default()


def mmss(seg):
    return f"{int(seg // 60)}:{int(seg % 60):02d}"


# ================================================================== dibujo sobre las imágenes
def dibujar_cajas(img, cajas, escala=1.0):
    d = ImageDraw.Draw(img, "RGBA")
    W = img.width
    grosor = max(3, W // 320)
    f = fuente(max(16, W // 50))
    for (x1, y1, x2, y2, c) in cajas:
        x1, y1, x2, y2 = [v * escala for v in (x1, y1, x2, y2)]
        d.rectangle([x1, y1, x2, y2], outline=ROJO, width=grosor)
        texto = f"humo {round(c * 100)} %"
        tw, th = d.textbbox((0, 0), texto, font=f)[2:]
        ex = min(max(0, x1), W - tw - 12)
        ey = y1 - th - 10 if y1 - th - 10 >= 0 else y2 + 2
        d.rectangle([ex, ey, ex + tw + 12, ey + th + 10], fill=ROJO + (235,))
        d.text((ex + 6, ey + 4), texto, font=f, fill=(255, 255, 255))
    return img


def dibujar_cuadro(img, cajas, escala, t, alerta, primera):
    img = dibujar_cajas(img, cajas, escala)
    d = ImageDraw.Draw(img, "RGBA")
    W, H = img.size
    d.rounded_rectangle([12, 12, 112, 52], radius=8, fill=CARBON + (200,))
    d.text((26, 17), mmss(t), font=fuente(26), fill=(255, 255, 255))
    if alerta:
        d.rectangle([0, H - 64, W, H], fill=ROJO + (235,))
        d.text((20, H - 52), "ALERTA: posible humo, revisar", font=fuente(32), fill=(255, 255, 255))
    elif primera is not None:
        d.rectangle([0, H - 44, W, H], fill=CARBON + (200,))
        d.text((20, H - 36), f"Alerta enviada en {mmss(primera)}", font=fuente(24), fill=(255, 255, 255))
    return img


# ================================================================== análisis
def analizar_foto(detector, ruta, umbral, tam=TAM_FOTO):
    img = Image.open(ruta).convert("RGB")
    cajas = detector.detectar(np.array(img), umbral, tam)
    return dibujar_cajas(img, cajas), dict(tipo="foto", alerta=bool(cajas), zonas=len(cajas))


def analizar_video(detector, ruta, umbral, tam, max_cuadros, salida, minutos=None, avance=None):
    """Revisa el video cuadro a cuadro, escribe el video marcado en 'salida' y devuelve el resultado."""
    import cv2
    import imageio.v2 as imageio

    inicio = time.time()
    cap = cv2.VideoCapture(str(ruta))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
    paso = max(1, int(round(fps / CUADROS_POR_SEG)))
    if total and total // paso > max_cuadros:   # repartir las imágenes a lo largo de todo el video
        paso = -(-total // max_cuadros)
    fps_salida = max(1, int(round(fps / paso)))
    a_revisar = min(max_cuadros, max(1, total // paso)) if total else max_cuadros
    escritor = None
    tiempos, con_humo, indices = [], [], []
    seguidas, primera = 0, None
    i = 0
    while len(tiempos) < max_cuadros:
        ok, cuadro = cap.read()
        if not ok:
            break
        if i % paso == 0:
            rgb = cuadro[..., ::-1].copy()
            t = i / fps
            cajas = detector.detectar(rgb, umbral, tam)
            seguidas = seguidas + 1 if cajas else 0
            alerta = seguidas >= K_SEGUIDAS
            if alerta and primera is None:
                primera = t
            img = Image.fromarray(rgb)
            escala = ANCHO / img.width
            alto = int(round(img.height * escala / 16) * 16)
            img = dibujar_cuadro(img.resize((ANCHO, alto)), cajas, escala, t, alerta, primera)
            if escritor is None:
                escritor = imageio.get_writer(str(salida), fps=fps_salida, codec="libx264", quality=7,
                                              pixelformat="yuv420p", macro_block_size=16)
            escritor.append_data(np.array(img))
            tiempos.append(t)
            con_humo.append(bool(cajas))
            indices.append(len(indices))
            if avance:
                avance(min(1.0, len(tiempos) / a_revisar))
        i += 1
    cap.release()
    if escritor is None:
        return None
    escritor.close()
    min_real = None
    if primera is not None and minutos:
        idx = indices[tiempos.index(primera)]
        if idx < len(minutos):
            min_real = minutos[idx]
    return dict(tipo="video", alerta=primera is not None, t_alerta=primera, min_real=min_real,
                n=len(tiempos), segundos=time.time() - inicio, tiempos=tiempos, con_humo=con_humo,
                duracion=i / fps, cortado=bool(total and len(tiempos) >= max_cuadros and i < total))


# ================================================================== tarjetas HTML
TARJETA_VACIA = """
<div class="tarjeta vacia">
  <div class="veredicto">Esperando un video</div>
  <div class="detalle">Elige un ejemplo o sube tu video. La IA lo revisa sola y el resultado aparece aquí.</div>
</div>"""

TARJETA_VACIA_FOTO = TARJETA_VACIA.replace("un video", "una foto").replace("tu video", "tu foto")


def tarjeta(estado, esperado):
    if not estado:
        return TARJETA_VACIA
    es_video = estado["tipo"] == "video"
    if estado["alerta"]:
        clase, titulo = "humo", "Humo detectado"
        if es_video:
            detalle = f"Posible incendio. La IA dio la alerta en el segundo {mmss(estado['t_alerta'])} del video"
            m = estado.get("min_real")
            if m is not None and m >= 0:
                m = round(m)
                detalle += (", apenas apareció el humo" if m == 0 else
                            f", {'1 minuto' if m == 1 else f'unos {m} minutos'} después de que apareció el humo")
            detalle += "."
        else:
            n = estado["zonas"]
            detalle = f"Posible incendio. La IA marcó {n} zona{'s' if n != 1 else ''} con humo."
    else:
        clase, titulo = "limpio", "Sin humo"
        detalle = f"La IA no ve señales de incendio en {'este video' if es_video else 'esta foto'}."
    extra = ""
    if es_video:
        if estado.get("ejemplo"):
            extra = f"<div class='pie'>Revisó {estado['n']} imágenes.</div>"
        else:
            seg = f"{estado['segundos']:.1f}".replace(".", ",")
            extra = f"<div class='pie'>Revisó {estado['n']} imágenes en {seg} segundos."
            if estado.get("cortado"):
                extra += f" En esta versión web se revisan hasta {MAX_CUADROS} imágenes repartidas en el video."
            extra += "</div>"

    dijo = "Incendio" if estado["alerta"] else "Sin incendio"
    if esperado in ("Incendio", "Sin incendio"):
        if dijo == esperado:
            prueba = f"<div class='prueba ok'><span>✔</span> Prueba superada: se esperaba «{esperado}» y la IA acertó.</div>"
        elif estado["alerta"]:
            prueba = ("<div class='prueba mal'><span>✘</span> Prueba no superada: no había incendio, pero la IA dio una "
                      "falsa alarma. Suele confundir nubes o neblina con humo.</div>")
        else:
            prueba = "<div class='prueba mal'><span>✘</span> Prueba no superada: había humo, pero la IA no lo vio.</div>"
    else:
        prueba = ("<div class='prueba neutra'>Marca qué muestra el "
                  f"{'video' if es_video else 'foto'} («Incendio» o «Sin incendio») para saber si la IA acertó.</div>")
    return (f"<div class='tarjeta {clase}'><div class='etiqueta'>Resultado de la IA</div>"
            f"<div class='veredicto'>{titulo}</div><div class='detalle'>{html.escape(detalle)}</div>{extra}</div>{prueba}")


def linea_de_tiempo(estado):
    if not estado or not estado.get("tiempos"):
        return ""
    tiempos, con_humo, t_alerta = estado["tiempos"], estado["con_humo"], estado["t_alerta"]
    segs = "".join(f"<span class='{'h' if h else 'n'}'></span>" for h in con_humo)
    marca = ""
    if t_alerta is not None:
        i = tiempos.index(t_alerta)
        izq = (i + 0.5) / len(tiempos) * 100
        marca = f"<div class='marca' style='left:{izq:.1f}%'><b>Alerta</b></div>"
    return f"""
<div class="linea">
  <div class="linea-titulo">Qué vio la IA, de principio a fin</div>
  <div class="barra-wrap">{marca}<div class="barra">{segs}</div></div>
  <div class="ejes"><span>0:00</span><span>{mmss(estado['duracion'])}</span></div>
  <div class="leyenda"><i class="h"></i>vio humo <i class="n"></i>no vio humo</div>
</div>"""


# ================================================================== página
CSS = """
:root, .gradio-container { --inacap-rojo:#EB2E2A; --carbon:#2F2F2F; }
body, gradio-app, .gradio-container { background:#FFFFFF !important; }
.gradio-container { max-width:1180px !important; margin:0 auto !important; }
footer { display:none !important; }

.encabezado { display:flex; align-items:center; justify-content:space-between; gap:24px;
              padding:10px 2px 18px; border-bottom:1px solid #E3E3E3; }
.encabezado .sobre { font-size:13px; letter-spacing:.06em; text-transform:uppercase; color:#EB2E2A; font-weight:700; }
.encabezado h1 { margin:4px 0 6px; font-size:36px; line-height:1.1; color:#2F2F2F; font-weight:800; }
.encabezado p { margin:0; font-size:16px; color:#555; max-width:720px; }
.encabezado img { height:44px; width:auto; flex:none; }

.pasos { display:flex; gap:12px; margin:16px 0 6px; flex-wrap:wrap; }
.pasos div { flex:1; min-width:220px; display:flex; align-items:center; gap:10px; font-size:15px; color:#333;
             background:#F5F5F5; border-radius:10px; padding:10px 14px; }
.pasos b { display:inline-flex; align-items:center; justify-content:center; width:28px; height:28px; flex:none;
           border-radius:50%; background:#EB2E2A; color:#fff; font-size:15px; }

.nota { font-size:13px; color:#6E6E6E !important; margin:2px 2px 0; }
.subtitulo { font-size:15px; font-weight:600; color:#2F2F2F !important; margin:0 2px 6px; }

.tarjeta { border-radius:14px; padding:22px 24px; }
.tarjeta .etiqueta { font-size:12px; letter-spacing:.08em; text-transform:uppercase; font-weight:700; opacity:.85; }
.tarjeta .veredicto { font-size:36px; font-weight:800; line-height:1.1; margin:6px 0 8px; }
.tarjeta .detalle { font-size:17px; line-height:1.4; }
.tarjeta .pie { font-size:13px; margin-top:10px; opacity:.85; }
.tarjeta.humo, .tarjeta.humo * { background:#EB2E2A; color:#FFFFFF !important; }
.tarjeta.limpio, .tarjeta.limpio * { background:#F2F2F2; color:#2F2F2F !important; }
.tarjeta.vacia { background:#FFFFFF; color:#6E6E6E; border:2px dashed #D0D0D0; }
.tarjeta.vacia .veredicto { font-size:24px; color:#4A4A4A; }

.prueba { margin-top:10px; border-radius:12px; padding:12px 16px; font-size:16px; font-weight:600; display:flex; gap:10px; align-items:center; }
.prueba span { font-size:20px; }
.prueba.ok, .prueba.ok * { background:#2F2F2F; color:#FFFFFF !important; }
.prueba.mal { background:#FFFFFF; border:2px solid #EB2E2A; }
.prueba.mal, .prueba.mal * { color:#B3201C !important; }
.prueba.neutra { background:#FFFFFF; color:#6E6E6E; border:1px solid #E3E3E3; font-weight:500; font-size:14px; }

.linea { margin-top:4px; }
.linea-titulo { font-size:14px; font-weight:600; color:#4A4A4A; margin-bottom:22px; }
.barra-wrap { position:relative; }
.barra { display:flex; height:22px; border-radius:6px; overflow:hidden; gap:1px; background:#FFFFFF; }
.barra span { flex:1; }
.barra span.h { background:#EB2E2A; }
.barra span.n { background:#DADADA; }
.marca { position:absolute; top:-20px; transform:translateX(-50%); font-size:12px; color:#2F2F2F; white-space:nowrap; }
.marca::after { content:""; position:absolute; left:50%; top:16px; height:30px; border-left:2px solid #2F2F2F; }
.ejes { display:flex; justify-content:space-between; font-size:12px; color:#7A7A7A; margin-top:4px; }
.leyenda { font-size:13px; color:#555; margin-top:6px; display:flex; align-items:center; gap:6px; }
.leyenda i { display:inline-block; width:12px; height:12px; border-radius:3px; margin-left:8px; }
.leyenda i:first-child { margin-left:0; }
.leyenda i.h { background:#EB2E2A; } .leyenda i.n { background:#DADADA; }

@media (max-width: 820px) {
  .encabezado { flex-direction:column-reverse; align-items:flex-start; gap:12px; }
  .encabezado img { height:32px; }
  .encabezado h1 { font-size:28px; }
  .tarjeta .veredicto { font-size:28px; }
  .pasos div { min-width:100%; }
}
.creditos { text-align:center; font-size:12px; color:#8A8A8A; border-top:1px solid #E3E3E3; padding-top:10px; margin-top:8px; }
"""

# La página se ve siempre en modo claro, aunque el navegador esté en modo oscuro.
JS_CLARO = """
() => {
  const url = new URL(window.location);
  if (url.searchParams.get('__theme') !== 'light') {
    url.searchParams.set('__theme', 'light');
    window.location.replace(url.href);
  }
}
"""


def tema_inacap():
    import gradio as gr
    rojo = gr.themes.Color(c50="#FDECEC", c100="#FBD5D4", c200="#F6ABA9", c300="#F2807D", c400="#EE5652",
                           c500="#EB2E2A", c600="#C92420", c700="#B3201C", c800="#8A1915", c900="#61120F",
                           c950="#3D0B09", name="inacap")
    return gr.themes.Base(primary_hue=rojo, secondary_hue=rojo, neutral_hue="gray",
                          font=[gr.themes.Font(f) for f in ("Segoe UI", "Calibri", "Arial", "Helvetica")],
                          radius_size="md").set(
        body_background_fill="#FFFFFF",
        background_fill_primary="#FFFFFF",
        background_fill_secondary="#F7F7F7",
        body_text_color="#333333",
        block_border_color="#E3E3E3",
        block_label_text_color="#4A4A4A",
        block_title_text_color="#2F2F2F",
        block_title_text_weight="600",
        checkbox_label_background_fill_selected="#FDECEC",
        checkbox_label_border_color_selected="#EB2E2A",
        button_primary_background_fill="#EB2E2A",
        button_primary_background_fill_hover="#B3201C",
        button_primary_text_color="#FFFFFF",
        slider_color="#EB2E2A",
    )


def encabezado_html():
    logo = ""
    if LOGO.exists():
        logo = f"<img src='data:image/png;base64,{base64.b64encode(LOGO.read_bytes()).decode()}' alt='INACAP'>"
    return f"""
<div class="encabezado">
  <div>
    <div class="sobre">Prototipo · Detección temprana de incendios forestales</div>
    <h1>Prueba del detector de humo</h1>
    <p>La IA revisa imágenes de cámaras de vigilancia y avisa si ve humo. En el servicio real,
       una persona de CONAF confirma la alerta antes de enviar brigadas.</p>
  </div>
  {logo}
</div>
<div class="pasos">
  <div><b>1</b>Elige un ejemplo o sube tu video o foto</div>
  <div><b>2</b>La IA busca humo imagen por imagen</div>
  <div><b>3</b>Avisa si ve humo en 2 imágenes seguidas</div>
</div>"""


def cargar_precalculados():
    ruta = RES / "resultados.json"
    return json.loads(ruta.read_text(encoding="utf-8")) if ruta.exists() else {}


def crear_app():
    import gradio as gr
    from detector import Detector

    detector = Detector()
    pre = cargar_precalculados()
    videos = [v for v in VIDEOS if (EJ / "videos" / v["archivo"]).exists()]
    por_clave = {e["clave"]: e for e in VIDEOS + FOTOS_HUMO + FOTOS_SIN}

    def guardado(clave, sens):
        r = pre.get(clave, {}).get(sens)
        if not r:
            return None, None
        estado = dict(r["estado"], ejemplo=True)
        return str(RES / r["archivo"]), estado

    # ---------------------------------------------------------------- video
    def analizar(ruta_video, sens, esperado, clave, progress=gr.Progress()):
        if not ruta_video:
            return None, TARJETA_VACIA, "", None
        salida_pre, estado = guardado(clave, sens) if clave else (None, None)
        if salida_pre:
            return salida_pre, tarjeta(estado, esperado), linea_de_tiempo(estado), estado
        progress(0, desc="La IA está revisando el video…")
        salida = Path(tempfile.mkdtemp()) / f"resultado_{int(time.time())}.mp4"
        minutos = por_clave.get(clave, {}).get("minutos") if clave else None
        estado = analizar_video(detector, ruta_video, SENSIBILIDAD.get(sens, 0.25), TAM_VIDEO, MAX_CUADROS, salida,
                                minutos, lambda f: progress(f, desc="La IA está revisando el video…"))
        if not estado:
            return None, ("<div class='tarjeta vacia'><div class='veredicto'>No se pudo leer el video</div>"
                          "<div class='detalle'>Prueba con un archivo MP4.</div></div>"), "", None
        return str(salida), tarjeta(estado, esperado), linea_de_tiempo(estado), estado

    # ---------------------------------------------------------------- foto
    def detectar(ruta, sens, esperado, clave):
        if not ruta:
            return None, TARJETA_VACIA_FOTO, None
        salida_pre, estado = guardado(clave, sens) if clave else (None, None)
        if salida_pre:
            return salida_pre, tarjeta(estado, esperado), estado
        img, estado = analizar_foto(detector, ruta, SENSIBILIDAD.get(sens, 0.25))
        return img, tarjeta(estado, esperado), estado

    ajustes_info = "Más sensible: detecta humo más débil, pero confunde más nubes con humo."

    with gr.Blocks(title="Prueba del detector de humo") as app:
        gr.HTML(encabezado_html(), padding=False)

        with gr.Tabs():
            # ------------------------------------------------ VIDEO
            with gr.Tab("Probar con un video"):
                v_estado = gr.State(None)
                v_clave = gr.State(None)
                with gr.Row(equal_height=False):
                    with gr.Column(scale=5):
                        gr.HTML("<div class='subtitulo'>Ejemplos: haz clic en uno</div>", padding=False)
                        v_gal = gr.Gallery(value=[(str(EJ / "mini" / e["mini"]), e["titulo"]) for e in videos],
                                           show_label=False, columns=3, height=350,
                                           allow_preview=False, object_fit="cover", buttons=[])
                        gr.HTML("<p class='nota'>Los incendios y «Sin humo» son de cámaras de vigilancia de California "
                                "que toman una foto por minuto: el video avanza unos 2 minutos por segundo. "
                                "«Nubes» junta fotos de cámaras de Francia.</p>", padding=False)
                        v_in = gr.Video(label="…o sube tu propio video (MP4)", sources=["upload"], height=250)
                        gr.HTML(f"<p class='nota'>Versión web gratuita: los videos subidos se revisan en {MAX_CUADROS} imágenes "
                                "repartidas a lo largo del video y a menor resolución que los ejemplos, así que el humo "
                                "lejano o pequeño puede pasar inadvertido. Tarda cerca de un minuto.</p>",
                                padding=False)
                        v_esp = gr.Radio(ESPERADO, value="No lo sé", label="¿Qué muestra el video?",
                                         info="Sirve para saber si la IA acertó.")
                        with gr.Accordion("Ajustes", open=False):
                            v_sens = gr.Radio(list(SENSIBILIDAD), value="Alta", label="Sensibilidad de la IA",
                                              info=ajustes_info)
                    with gr.Column(scale=6):
                        v_card = gr.HTML(TARJETA_VACIA, padding=False)
                        v_out = gr.Video(label="Lo que vio la IA", show_label=False, interactive=False,
                                         autoplay=True, height=330)
                        v_linea = gr.HTML("", padding=False)

                entradas = [v_in, v_sens, v_esp, v_clave]
                salidas = [v_out, v_card, v_linea, v_estado]

                def elegir_video(evt: gr.SelectData):
                    e = videos[evt.index]
                    return str(EJ / "videos" / e["archivo"]), e["esperado"], e["clave"]

                v_gal.select(elegir_video, None, [v_in, v_esp, v_clave]).then(analizar, entradas, salidas)
                v_in.upload(lambda: ("No lo sé", None), None, [v_esp, v_clave]).then(analizar, entradas, salidas)
                v_in.clear(lambda: (None, TARJETA_VACIA, "", None, "No lo sé", None), None,
                           [v_out, v_card, v_linea, v_estado, v_esp, v_clave])
                v_esp.input(tarjeta, [v_estado, v_esp], v_card)
                v_sens.input(analizar, entradas, salidas)

            # ------------------------------------------------ FOTO
            with gr.Tab("Probar con una foto"):
                f_estado = gr.State(None)
                f_clave = gr.State(None)
                with gr.Row(equal_height=False):
                    with gr.Column(scale=5):
                        gr.HTML("<div class='subtitulo'>Fotos con humo (California y Francia): haz clic en una</div>",
                                padding=False)
                        f_gal_h = gr.Gallery(value=[(str(EJ / "mini" / e["mini"]), e["titulo"]) for e in FOTOS_HUMO],
                                             show_label=False, columns=4, height=262,
                                             allow_preview=False, object_fit="cover", buttons=[])
                        gr.HTML("<div class='subtitulo'>Fotos sin humo</div>", padding=False)
                        f_gal_s = gr.Gallery(value=[(str(EJ / "mini" / e["mini"]), e["titulo"]) for e in FOTOS_SIN],
                                             show_label=False, columns=4, height=262,
                                             allow_preview=False, object_fit="cover", buttons=[])
                        f_in = gr.Image(type="filepath", label="…o sube tu propia foto", sources=["upload"], height=280)
                        gr.HTML("<p class='nota'>Versión web gratuita: las fotos subidas se revisan a menor resolución que los "
                                "ejemplos y tardan unos segundos.</p>", padding=False)
                        f_esp = gr.Radio(ESPERADO, value="No lo sé", label="¿Qué muestra la foto?",
                                         info="Sirve para saber si la IA acertó.")
                        with gr.Accordion("Ajustes", open=False):
                            f_sens = gr.Radio(list(SENSIBILIDAD), value="Alta", label="Sensibilidad de la IA",
                                              info=ajustes_info)
                    with gr.Column(scale=6):
                        f_card = gr.HTML(TARJETA_VACIA_FOTO, padding=False)
                        f_out = gr.Image(label="Lo que vio la IA", interactive=False, height=380)

                f_ent = [f_in, f_sens, f_esp, f_clave]
                f_sal = [f_out, f_card, f_estado]

                def elegidor(lista):
                    def elegir_foto(evt: gr.SelectData):
                        e = lista[evt.index]
                        return str(EJ / "fotos" / e["archivo"]), e["esperado"], e["clave"]
                    return elegir_foto

                f_gal_h.select(elegidor(FOTOS_HUMO), None, [f_in, f_esp, f_clave]).then(detectar, f_ent, f_sal)
                f_gal_s.select(elegidor(FOTOS_SIN), None, [f_in, f_esp, f_clave]).then(detectar, f_ent, f_sal)
                f_in.upload(lambda: ("No lo sé", None), None, [f_esp, f_clave]).then(detectar, f_ent, f_sal)
                f_in.clear(lambda: (None, TARJETA_VACIA_FOTO, None, "No lo sé", None), None,
                           [f_out, f_card, f_estado, f_esp, f_clave])
                f_esp.input(tarjeta, [f_estado, f_esp], f_card)
                f_sens.input(detectar, f_ent, f_sal)

        gr.HTML("<div class='creditos'>Prototipo hecho con fotos de cámaras de California (FIgLib / HPWREN) y Francia "
                "(Pyro-SDIS / Pyronear). El servicio real necesita imágenes de Los Ríos para entrenar y validar. "
                "Modelo YOLOv8n ajustado, licencia AGPL-3.0.</div>", padding=False)
    return app


def main():
    app = crear_app()
    app.queue(default_concurrency_limit=1).launch(
        server_name="0.0.0.0", server_port=int(os.environ.get("PORT", 10000)),
        theme=tema_inacap(), css=CSS, js=JS_CLARO, allowed_paths=[str(EJ)], footer_links=[])


if __name__ == "__main__":
    main()
