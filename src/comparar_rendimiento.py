"""
comparar_rendimiento.py — Tabla comparativa de los entornos medidos
====================================================================

Visión Inteligente · Unidad 4 · Actividad 4.2

Lee todos los ``rendimiento_*.json`` que dejó ``medir_rendimiento.py`` en una
carpeta y escribe una tabla Markdown (``comparacion.md``) con una columna por
entorno. Es la tabla que va al reporte como evidencia.

    python src/comparar_rendimiento.py evidencia/20261202_1200
"""

import json
import sys
from pathlib import Path

ORDEN = ["nativo", "contenedor", "edge_2cpu_2gb", "edge_1cpu_1gb", "edge_1cpu_1gb_sin_ajuste"]


def main():
    carpeta = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("outputs/rendimiento")
    datos = {}
    for f in sorted(carpeta.glob("rendimiento_*.json")):
        d = json.loads(f.read_text(encoding="utf-8"))
        datos[d["entorno"]["etiqueta"]] = d
    if not datos:
        sys.exit(f"No hay archivos rendimiento_*.json en {carpeta}")
    columnas = sorted(datos, key=lambda e: ORDEN.index(e) if e in ORDEN else len(ORDEN))

    def fila(nombre, valor):
        return f"| {nombre} | " + " | ".join(valor(datos[c]) for c in columnas) + " |"

    def lote(d, modo):
        return next((x for x in d["lote"] if x["modo"] == modo), None)

    def mejor_lote(d):
        x = max((x for x in d["lote"] if x["modo"] != "individual"), key=lambda x: x["img_por_s"])
        return f"{x['img_por_s']:.1f} ({x['modo']})"

    lineas = [
        "| Métrica | " + " | ".join(columnas) + " |",
        "|---|" + "---|" * len(columnas),
        fila("Dentro de un contenedor", lambda d: "sí" if d["entorno"]["en_contenedor"] else "no"),
        fila("Núcleos visibles / límite de CPU", lambda d: f"{d['entorno']['nucleos_visibles']} / {d['entorno']['cpus_limite'] or '—'}"),
        fila("Límite de RAM (MB)", lambda d: str(d["entorno"]["memoria_limite_mb"] or "—")),
        fila("Hilos de PyTorch", lambda d: str(d["entorno"]["hilos_torch"])),
        fila("Arranque: importación + modelo (s)", lambda d: f"{d['arranque']['total_s']:.2f}"),
        fila("Lote: individual (img/s)", lambda d: f"{lote(d, 'individual')['img_por_s']:.1f}"),
        fila("Lote: mejor tamaño (img/s)", mejor_lote),
        fila("Video: latencia media (ms)", lambda d: f"{d['video'][0]['media_ms']:.1f}"),
        fila("Video: latencia p95 (ms)", lambda d: f"{d['video'][0]['p95_ms']:.1f}"),
        fila("Video: fps sostenidos", lambda d: f"{d['video'][0]['fps_sostenidos']:.1f}"),
        fila("Video 30 fps: fotogramas fuera de 33.3 ms (%)", lambda d: f"{d['video'][0]['pct_fuera']:.1f}"),
        fila("Video 1 de cada 2: fuera de 66.7 ms (%)", lambda d: f"{d['video'][1]['pct_fuera']:.1f}"),
        fila("Fotogramas con detección", lambda d: f"{d['video'][0]['con_deteccion']} de {d['video'][0]['fotogramas']}"),
        fila("Memoria RAM pico (MB)", lambda d: f"{d['memoria_pico_mb']:.0f}"),
    ]
    tabla = "\n".join(lineas)
    (carpeta / "comparacion.md").write_text(tabla + "\n", encoding="utf-8")
    print(tabla)


if __name__ == "__main__":
    main()
