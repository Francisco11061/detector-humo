# Prueba del detector de humo (versión web)

Prototipo de detección temprana de humo de incendios forestales con IA, hecho para la
Evaluación 3 de Aplicaciones de IA (INACAP). Propuesta de piloto para CONAF Los Ríos.

La página permite elegir ejemplos o subir una foto o un video; la IA busca humo imagen por
imagen y da la alerta cuando lo ve en 2 imágenes seguidas.

## Cómo funciona
- **Modelo:** YOLOv8n ajustado con fotos de Pyro-SDIS (Pyronear), exportado a ONNX
  (`modelo/humo_v1.onnx`). Se ejecuta con ONNX Runtime, sin PyTorch, para que quepa en un
  servidor pequeño. Da los mismos resultados que el modelo original (`.pt`).
- **Ejemplos:** incendios reales de California (FIgLib / HPWREN) y cámaras de Francia
  (Pyro-SDIS) que el modelo no vio al entrenar. Están analizados de antemano con las tres
  sensibilidades (`precalcular.py`) para mostrarse al instante.
- **Lo que sube el usuario:** se analiza en vivo. En el plan gratuito de Render
  (0,1 CPU) las fotos se revisan a 640 px (`FOTO_TAM`) y los videos a 480 px en 16 imágenes repartidas
  a lo largo del video (`VIDEO_TAM`, `VIDEO_IMAGENES`). En un plan pagado se pueden subir.

## Ejecutar en tu computador
```
pip install -r requirements.txt
python app.py        # abre http://localhost:10000
```

## Publicar en Render
Conecta este repositorio en Render como *Blueprint* (usa `render.yaml`) o crea un
*Web Service* de Python con:
- Build: `pip install -r requirements.txt`
- Start: `python app.py`

El plan gratuito se apaga tras 15 minutos sin visitas y tarda cerca de un minuto en
volver: abre la página un par de minutos antes de presentar.

## Licencias y datos
Modelo entrenado con Ultralytics YOLO (AGPL-3.0); este repositorio se publica bajo la misma
licencia. Datos: Pyro-SDIS (Pyronear) y FIgLib (HPWREN, http://hpwren.ucsd.edu/).
Son imágenes de Francia y California: el prototipo demuestra el concepto y no reemplaza
imágenes de Los Ríos.
