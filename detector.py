"""Detector de humo con ONNX Runtime (sin PyTorch), para correr liviano en un servidor."""
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

MODELO = Path(__file__).resolve().parent / "modelo" / "humo_v1.onnx"


class Detector:
    def __init__(self, ruta=MODELO, hilos=1):
        op = ort.SessionOptions()
        op.intra_op_num_threads = hilos
        op.inter_op_num_threads = 1
        self.sesion = ort.InferenceSession(str(ruta), op, providers=["CPUExecutionProvider"])
        self.entrada = self.sesion.get_inputs()[0].name

    @staticmethod
    def _letterbox(img, tam, stride=32):
        h, w = img.shape[:2]
        r = min(tam / h, tam / w)
        nw, nh = int(round(w * r)), int(round(h * r))
        dw, dh = (tam - nw) % stride / 2, (tam - nh) % stride / 2
        if (w, h) != (nw, nh):
            img = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
        top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
        left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
        img = cv2.copyMakeBorder(img, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(114, 114, 114))
        return img, r, left, top

    @staticmethod
    def _nms(cajas, conf, iou=0.5):
        orden = conf.argsort()[::-1]
        quedan = []
        x1, y1, x2, y2 = cajas.T
        area = (x2 - x1) * (y2 - y1)
        while orden.size:
            i = orden[0]
            quedan.append(i)
            xx1 = np.maximum(x1[i], x1[orden[1:]]); yy1 = np.maximum(y1[i], y1[orden[1:]])
            xx2 = np.minimum(x2[i], x2[orden[1:]]); yy2 = np.minimum(y2[i], y2[orden[1:]])
            inter = np.clip(xx2 - xx1, 0, None) * np.clip(yy2 - yy1, 0, None)
            solape = inter / (area[i] + area[orden[1:]] - inter + 1e-9)
            orden = orden[1:][solape <= iou]
        return quedan

    def detectar(self, rgb, umbral=0.25, tam=1280):
        """rgb: arreglo HxWx3 (RGB). Devuelve [(x1, y1, x2, y2, confianza), ...] en píxeles de la imagen."""
        h, w = rgb.shape[:2]
        img, r, left, top = self._letterbox(rgb, tam)
        x = np.ascontiguousarray(img.transpose(2, 0, 1)[None], dtype=np.float32) / 255.0
        salida = self.sesion.run(None, {self.entrada: x})[0][0]  # (5, N)
        conf = salida[4]
        m = conf > umbral
        if not m.any():
            return []
        cx, cy, bw, bh = salida[:4, m]
        conf = conf[m]
        cajas = np.stack([cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2], 1)
        quedan = self._nms(cajas, conf)[:300]
        cajas, conf = cajas[quedan], conf[quedan]
        cajas[:, [0, 2]] = ((cajas[:, [0, 2]] - left) / r).clip(0, w)
        cajas[:, [1, 3]] = ((cajas[:, [1, 3]] - top) / r).clip(0, h)
        return [(*map(float, c), float(p)) for c, p in zip(cajas, conf)]
