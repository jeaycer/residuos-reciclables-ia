"""
detectar.py — Uso del pipeline desde la terminal
=================================================

Visión Inteligente · Maestría en IA · Unidad 4 · Actividad 4.1

Este script es la "puerta de entrada" del sistema para quien no programa:
no hay que abrir un notebook ni editar código, solo indicar QUÉ procesar.
Todos los parámetros se reciben como argumentos (``argparse``), de modo que
no existe ninguna ruta escrita a mano dentro del código.

Tres modos (se elige exactamente uno):

    # 1) Una imagen  → imprime las detecciones y guarda JSON + imagen anotada
    python src/detectar.py --imagen data/ejemplos/cardboard380.jpg

    # 2) Una carpeta → procesa por lotes y guarda un CSV con todo
    python src/detectar.py --carpeta data/ejemplos --lote 8

    # 3) Un video    → tiempo real simulado, fotograma a fotograma
    python src/detectar.py --video data/video/residuos_celular.mp4 --guardar-video

Opciones comunes:
    --config      Archivo de configuración (por defecto config/config.yaml)
    --conf        Sobreescribe el umbral de confianza del YAML
    --cada-n      En video, procesa 1 de cada n fotogramas

Se ejecuta desde la carpeta raíz del proyecto.
"""

from __future__ import annotations

import argparse
import statistics
import sys
import time
from pathlib import Path

import cv2

# Permite ejecutar "python src/detectar.py" desde la raíz del proyecto:
# agrega la raíz al camino de búsqueda para poder importar el paquete src.
RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ))

from src.pipeline import PipelineResiduos  # noqa: E402


def leer_argumentos() -> argparse.Namespace:
    """Define y lee los argumentos de la línea de comandos."""
    p = argparse.ArgumentParser(
        description="Detector de residuos reciclables (cartón, metal, plástico) con YOLO11n.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="Ejemplo: python src/detectar.py --imagen data/ejemplos/metal100.jpg")
    modo = p.add_mutually_exclusive_group(required=True)
    modo.add_argument("--imagen", type=Path, help="ruta de UNA imagen")
    modo.add_argument("--carpeta", type=Path, help="carpeta con imágenes (procesamiento por lotes)")
    modo.add_argument("--video", type=Path, help="video para el modo de tiempo real simulado")

    p.add_argument("--config", type=Path, default=RAIZ / "config" / "config.yaml",
                   help="archivo de configuración YAML (por defecto: config/config.yaml)")
    p.add_argument("--conf", type=float, help="umbral de confianza (sobreescribe el YAML)")
    p.add_argument("--lote", type=int, default=8, help="imágenes por lote en modo carpeta (por defecto 8)")
    p.add_argument("--cada-n", type=int, default=1, help="en video: procesar 1 de cada n fotogramas")
    p.add_argument("--guardar-video", action="store_true", help="en video: guardar el video anotado en outputs/")
    return p.parse_args()


def modo_imagen(pipe: PipelineResiduos, ruta: Path):
    """Una imagen: muestra el resultado y lo guarda en JSON y como imagen anotada."""
    res = pipe.predecir(ruta)
    print(f"\nImagen: {ruta.name}  ({res.ancho}×{res.alto} px)")
    if not res.detecciones:
        print("  Sin detecciones por encima del umbral de confianza.")
    for i, d in enumerate(res.detecciones, 1):
        print(f"  {i}. {d.nombre:9s} confianza {d.confianza:.2f}  caja {d.caja}")
    print("  Tiempos (ms): " + ", ".join(f"{k} {v:.1f}" for k, v in res.tiempos_ms.items())
          + f" | total {res.latencia_total_ms:.1f}")

    salida = pipe.dir_salida
    pipe.guardar_json(res, salida / f"{ruta.stem}.json")
    cv2.imwrite(str(salida / f"{ruta.stem}_anotada.jpg"), pipe.dibujar(cv2.imread(str(ruta)), res.detecciones))
    print(f"  Guardado: {salida / (ruta.stem + '.json')} y la imagen anotada")


def modo_carpeta(pipe: PipelineResiduos, carpeta: Path, tam_lote: int):
    """Una carpeta: procesamiento por lotes y resumen por clase."""
    t0 = time.perf_counter()
    resultados = pipe.procesar_carpeta(carpeta, tam_lote)
    segundos = time.perf_counter() - t0
    ok = [r for r in resultados if r.error is None]
    errores = [r for r in resultados if r.error]
    conteo: dict[str, int] = {}
    for r in ok:
        for d in r.detecciones:
            conteo[d.nombre] = conteo.get(d.nombre, 0) + 1
    print(f"\nCarpeta: {carpeta}  |  {len(ok)} imágenes procesadas, {len(errores)} con error")
    print(f"  Tiempo total {segundos:.2f} s  →  {len(ok) / segundos:.1f} imágenes/s (incluye lectura y guardado)")
    print("  Detecciones por clase: " + (", ".join(f"{k} {v}" for k, v in sorted(conteo.items())) or "ninguna"))
    print(f"  Sin detección: {sum(1 for r in ok if not r.detecciones)} imágenes")
    for r in errores:
        print(f"  ERROR {Path(r.fuente).name}: {r.error}")
    print(f"  Resultados: {pipe.dir_salida / 'resultados_lote.csv'}")


def modo_video(pipe: PipelineResiduos, ruta: Path, cada_n: int, guardar: bool):
    """Un video: procesa fotograma a fotograma y compara contra el presupuesto de tiempo."""
    fps_origen = cv2.VideoCapture(str(ruta)).get(cv2.CAP_PROP_FPS) or 30.0
    presupuesto = 1000.0 * cada_n / fps_origen   # ms disponibles por fotograma procesado
    destino = pipe.dir_salida / f"{ruta.stem}_anotado.mp4" if guardar else None
    latencias, con_deteccion = [], 0
    for n, res in pipe.procesar_video(ruta, guardar=destino, cada_n=cada_n):
        latencias.append(res.latencia_total_ms)
        con_deteccion += bool(res.detecciones)
        if len(latencias) % 50 == 0:
            print(f"  fotograma {n}: {len(res.detecciones)} detecciones, {res.latencia_total_ms:.1f} ms")
    tarde = sum(l > presupuesto for l in latencias)
    print(f"\nVideo: {ruta.name}  |  {len(latencias)} fotogramas procesados (1 de cada {cada_n}, origen {fps_origen:.0f} fps)")
    print(f"  Latencia: media {statistics.mean(latencias):.1f} ms, mediana {statistics.median(latencias):.1f} ms, "
          f"máx {max(latencias):.1f} ms")
    print(f"  Velocidad sostenida: {1000 / statistics.mean(latencias):.1f} fps | presupuesto {presupuesto:.1f} ms "
          f"→ {tarde} fotogramas fuera de tiempo ({100 * tarde / len(latencias):.1f} %)")
    print(f"  Fotogramas con al menos una detección: {con_deteccion} de {len(latencias)}")
    if destino:
        print(f"  Video anotado: {destino}")


def main():
    args = leer_argumentos()
    ajustes = {"umbral_confianza": args.conf} if args.conf is not None else {}
    try:
        t0 = time.perf_counter()
        pipe = PipelineResiduos(args.config, **ajustes)
        print(f"Modelo {pipe.info_modelo['archivo']} cargado en {time.perf_counter() - t0:.1f} s "
              f"(entrada {pipe.tam_entrada} px, umbral {pipe.umbral_conf})")
        if args.imagen:
            modo_imagen(pipe, args.imagen)
        elif args.carpeta:
            modo_carpeta(pipe, args.carpeta, args.lote)
        else:
            modo_video(pipe, args.video, args.cada_n, args.guardar_video)
    except (FileNotFoundError, ValueError) as e:
        # Errores esperables (ruta mal escrita, archivo dañado): mensaje claro y
        # código de salida 1, sin el rastro interno de Python.
        print(f"ERROR: {e}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
