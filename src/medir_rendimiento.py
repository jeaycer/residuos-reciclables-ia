"""
medir_rendimiento.py — Medición de rendimiento del pipeline desplegado
=======================================================================

Visión Inteligente · Maestría en IA · Unidad 4 · Actividad 4.2

¿Para qué sirve?
----------------
La actividad pide *simular un despliegue edge/contenedor con medición de
rendimiento*. Este script es esa medición: se ejecuta igual en la computadora
(entorno nativo), dentro del contenedor Docker sin límites y dentro del
contenedor con recursos recortados para imitar un dispositivo edge. Como el
código y los datos son idénticos en los tres casos, cualquier diferencia en
los números se debe al entorno, que es justo lo que se quiere comparar.

Qué mide
--------
1. **Entorno:** versión de Python y librerías, núcleos visibles, y los límites
   de CPU y memoria que impone Docker (se leen de los cgroups de Linux).
2. **Arranque en frío:** cuánto tarda en importarse la librería y cargarse el
   modelo. En un despliegue esto es lo que tarda el servicio en estar listo.
3. **Lote:** las imágenes de ``data/prueba`` procesadas una por una y en lotes
   de distintos tamaños (mejor de N repeticiones).
4. **Tiempo real simulado:** el video fotograma a fotograma, comparando la
   latencia contra el presupuesto de la cámara (33.3 ms a 30 fps), y la
   estrategia de procesar 1 de cada 2 fotogramas.
5. **Memoria:** el pico de memoria RAM que usó el proceso.

Salida: un JSON en ``--salida`` (por defecto ``outputs/rendimiento``) con todos
los números, más un resumen legible en pantalla.

Uso
---
    python src/medir_rendimiento.py --etiqueta nativo
    docker run --rm --cpus=1 --memory=1g ... python src/medir_rendimiento.py --etiqueta edge_1cpu_1gb
"""

from __future__ import annotations

# El arranque se mide desde ANTES de importar las librerías pesadas
import time
T_INICIO = time.perf_counter()

import argparse
import json
import os
import platform
import resource
import statistics
import sys
from pathlib import Path

RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ))


# ---------------------------------------------------------------- entorno
def leer_limites_cgroup() -> dict:
    """Límites de CPU y memoria que Docker impone al contenedor.

    Docker no "crea" una computadora más chica: le dice al kernel de Linux,
    mediante los *cgroups*, cuánto tiempo de CPU y cuánta memoria puede usar el
    proceso. Esos límites se pueden leer como archivos. Se soportan las dos
    versiones de cgroups (v2, la actual, y v1, la anterior).
    """
    limites = {"cpus_limite": None, "memoria_limite_mb": None}
    # cgroups v2: "cuota periodo" en cpu.max ("max" = sin límite)
    try:
        cuota, periodo = Path("/sys/fs/cgroup/cpu.max").read_text().split()
        if cuota != "max":
            limites["cpus_limite"] = round(int(cuota) / int(periodo), 2)
    except (OSError, ValueError):
        # cgroups v1
        try:
            cuota = int(Path("/sys/fs/cgroup/cpu/cpu.cfs_quota_us").read_text())
            periodo = int(Path("/sys/fs/cgroup/cpu/cpu.cfs_period_us").read_text())
            if cuota > 0:
                limites["cpus_limite"] = round(cuota / periodo, 2)
        except (OSError, ValueError):
            pass
    for ruta in ("/sys/fs/cgroup/memory.max", "/sys/fs/cgroup/memory/memory.limit_in_bytes"):
        try:
            valor = Path(ruta).read_text().strip()
            if valor != "max" and int(valor) < 1 << 50:      # valores enormes = sin límite
                limites["memoria_limite_mb"] = round(int(valor) / 2**20)
            break
        except (OSError, ValueError):
            continue
    return limites


def describir_entorno(etiqueta: str) -> dict:
    import cv2
    import torch
    import ultralytics
    return {
        "etiqueta": etiqueta,
        "en_contenedor": Path("/.dockerenv").exists(),
        "sistema": f"{platform.system()} {platform.release()}",
        "procesador": platform.processor() or platform.machine(),
        "nucleos_visibles": os.cpu_count(),
        "hilos_torch": torch.get_num_threads(),
        **leer_limites_cgroup(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "opencv": cv2.__version__,
        "ultralytics": ultralytics.__version__,
    }


# ---------------------------------------------------------------- pruebas
def resumen_latencias(lat_ms: list[float], presupuesto_ms: float) -> dict:
    """Estadísticos de latencia. Se reportan percentiles además de la media
    porque en tiempo real lo que rompe el sistema son los picos."""
    ordenadas = sorted(lat_ms)
    p = lambda q: ordenadas[min(len(ordenadas) - 1, int(round(q * (len(ordenadas) - 1))))]
    fuera = sum(l > presupuesto_ms for l in lat_ms)
    return {"fotogramas": len(lat_ms), "media_ms": statistics.mean(lat_ms), "p50_ms": p(0.50),
            "p95_ms": p(0.95), "max_ms": max(lat_ms), "fps_sostenidos": 1000 / statistics.mean(lat_ms),
            "presupuesto_ms": presupuesto_ms, "fuera_de_presupuesto": fuera,
            "pct_fuera": 100 * fuera / len(lat_ms)}


def medir_lote(pipe, rutas, tamanos, repeticiones) -> list[dict]:
    """Throughput de punta a punta (lectura incluida), mejor de N repeticiones."""
    filas = []
    modos = [("individual", None)] + [(f"lote de {t}", t) for t in tamanos]
    for nombre, tam in modos:
        mejor = float("inf")
        for _ in range(repeticiones):
            t0 = time.perf_counter()
            if tam is None:
                res = [pipe.predecir(r) for r in rutas]
            else:
                res = pipe.predecir_lote(rutas, tam_lote=tam)
            mejor = min(mejor, time.perf_counter() - t0)
        errores = sum(r.error is not None for r in res)
        filas.append({"modo": nombre, "imagenes": len(rutas), "total_s": mejor,
                      "img_por_s": len(rutas) / mejor, "ms_por_img": 1000 * mejor / len(rutas),
                      "errores": errores})
        print(f"   {nombre:12s} {len(rutas) / mejor:7.1f} img/s  ({1000 * mejor / len(rutas):6.1f} ms/img)")
    return filas


def medir_video(pipe, ruta_video, cada_n) -> dict:
    import cv2
    fps = cv2.VideoCapture(str(ruta_video)).get(cv2.CAP_PROP_FPS) or 30.0
    presupuesto = 1000 * cada_n / fps
    lat, con_det = [], 0
    for _, r in pipe.procesar_video(ruta_video, cada_n=cada_n):
        lat.append(r.latencia_total_ms)
        con_det += bool(r.detecciones)
    resumen = resumen_latencias(lat, presupuesto)
    resumen.update({"cada_n": cada_n, "fps_origen": fps, "con_deteccion": con_det})
    print(f"   1 de cada {cada_n}: media {resumen['media_ms']:.1f} ms | p95 {resumen['p95_ms']:.1f} ms | "
          f"{resumen['fps_sostenidos']:.1f} fps | fuera de {presupuesto:.1f} ms: {resumen['pct_fuera']:.1f} %")
    return resumen


# ---------------------------------------------------------------- principal
def main():
    ap = argparse.ArgumentParser(description="Mide el rendimiento del pipeline en el entorno actual.")
    ap.add_argument("--etiqueta", required=True, help="nombre del entorno: nativo, contenedor, edge_1cpu_1gb…")
    ap.add_argument("--salida", type=Path, default=RAIZ / "outputs" / "rendimiento", help="carpeta del JSON")
    ap.add_argument("--imagenes", type=Path, default=RAIZ / "data" / "prueba", help="carpeta para la prueba de lote")
    ap.add_argument("--video", type=Path, default=RAIZ / "data" / "video" / "residuos_celular.mp4")
    ap.add_argument("--lotes", type=int, nargs="+", default=[4, 8], help="tamaños de lote a probar")
    ap.add_argument("--repeticiones", type=int, default=3)
    args = ap.parse_args()

    # 1) Arranque en frío: importar el pipeline (y con él PyTorch) y cargar el modelo
    from src.pipeline import PipelineResiduos
    t_import = time.perf_counter()
    pipe = PipelineResiduos(RAIZ / "config" / "config.yaml")
    t_listo = time.perf_counter()
    arranque = {"importacion_s": t_import - T_INICIO, "carga_modelo_s": t_listo - t_import,
                "total_s": t_listo - T_INICIO}

    entorno = describir_entorno(args.etiqueta)
    print(f"\n=== Rendimiento · {args.etiqueta} ===")
    print(f"   {'contenedor' if entorno['en_contenedor'] else 'nativo'} | núcleos visibles {entorno['nucleos_visibles']}"
          f" | límite CPU {entorno['cpus_limite'] or 'ninguno'} | límite RAM "
          f"{str(entorno['memoria_limite_mb']) + ' MB' if entorno['memoria_limite_mb'] else 'ninguno'}")
    print(f"   Arranque: importación {arranque['importacion_s']:.2f} s + carga del modelo "
          f"{arranque['carga_modelo_s']:.2f} s = {arranque['total_s']:.2f} s")

    # 2) Lote
    rutas = sorted(p for p in args.imagenes.iterdir() if p.suffix.lower() in pipe.ext_imagen)
    print(f"Lote ({len(rutas)} imágenes, mejor de {args.repeticiones}):")
    lote = medir_lote(pipe, rutas, args.lotes, args.repeticiones)

    # 3) Tiempo real simulado
    print(f"Tiempo real simulado ({args.video.name}):")
    video = [medir_video(pipe, args.video, 1), medir_video(pipe, args.video, 2)]

    # 4) Memoria pico del proceso (Linux reporta ru_maxrss en KB)
    memoria_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    print(f"Memoria RAM pico del proceso: {memoria_mb:.0f} MB")

    resultado = {"entorno": entorno, "arranque": arranque, "lote": lote, "video": video,
                 "memoria_pico_mb": memoria_mb, "fecha": time.strftime("%Y-%m-%d %H:%M:%S")}
    args.salida.mkdir(parents=True, exist_ok=True)
    destino = args.salida / f"rendimiento_{args.etiqueta}.json"
    destino.write_text(json.dumps(resultado, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Resultados: {destino}")


if __name__ == "__main__":
    main()
