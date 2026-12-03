"""Analiza una sola vez los ejemplos (videos y fotos) con las tres sensibilidades y guarda
los resultados en ejemplos/resultados, para que la página web los muestre al instante.

Uso:  python precalcular.py
"""
import json

from app import (EJ, FOTOS_HUMO, FOTOS_SIN, RES, SENSIBILIDAD, TAM_EJEMPLOS, VIDEOS,
                 analizar_foto, analizar_video)
from detector import Detector


def main():
    RES.mkdir(parents=True, exist_ok=True)
    detector = Detector(hilos=4)
    salida = {}
    for v in VIDEOS:
        for sens, umbral in SENSIBILIDAD.items():
            nombre = f"{v['clave']}_{sens.lower()}.mp4"
            estado = analizar_video(detector, EJ / "videos" / v["archivo"], umbral, TAM_EJEMPLOS, 400,
                                    RES / nombre, v["minutos"])
            salida.setdefault(v["clave"], {})[sens] = dict(archivo=nombre, estado=estado)
            print(f"{v['titulo']:<12} {sens:<6} alerta={estado['alerta']}  t={estado['t_alerta']}  "
                  f"min_real={estado['min_real']}  n={estado['n']}")
    for f in FOTOS_HUMO + FOTOS_SIN:
        for sens, umbral in SENSIBILIDAD.items():
            nombre = f"{f['clave']}_{sens.lower()}.jpg"
            img, estado = analizar_foto(detector, EJ / "fotos" / f["archivo"], umbral, TAM_EJEMPLOS)
            img.thumbnail((1280, 1280))
            img.save(RES / nombre, quality=88)
            salida.setdefault(f["clave"], {})[sens] = dict(archivo=nombre, estado=estado)
            print(f"{f['titulo']:<12} {sens:<6} alerta={estado['alerta']}  zonas={estado['zonas']}")
    (RES / "resultados.json").write_text(json.dumps(salida, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
