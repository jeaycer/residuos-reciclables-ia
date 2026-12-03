| Métrica | contenedor_1h | contenedor_2h | contenedor_4h | contenedor_9h | nativo_1h | nativo_2h | nativo_4h | nativo_9h |
|---|---|---|---|---|---|---|---|---|
| Dentro de un contenedor | sí | sí | sí | sí | no | no | no | no |
| Núcleos visibles / límite de CPU | 18 / — | 18 / — | 18 / — | 18 / — | 18 / — | 18 / — | 18 / — | 18 / — |
| Límite de RAM (MB) | — | — | — | — | — | — | — | — |
| Hilos de PyTorch | 1 | 2 | 4 | 9 | 1 | 2 | 4 | 9 |
| Arranque: importación + modelo (s) | 2.64 | 4.18 | 3.38 | 4.08 | 1.92 | 2.20 | 2.59 | 2.06 |
| Lote: individual (img/s) | 29.9 | 26.9 | 26.8 | 25.4 | 32.0 | 18.9 | 22.8 | 31.3 |
| Lote: mejor tamaño (img/s) | 35.4 (lote de 4) | 41.0 (lote de 8) | 31.5 (lote de 8) | 42.4 (lote de 8) | 37.0 (lote de 8) | 29.6 (lote de 8) | 45.5 (lote de 8) | 33.6 (lote de 4) |
| Video: latencia media (ms) | 26.9 | 39.0 | 44.4 | 48.2 | 24.6 | 42.3 | 27.5 | 42.8 |
| Video: latencia p95 (ms) | 29.5 | 60.3 | 65.8 | 65.2 | 26.3 | 60.1 | 36.2 | 55.1 |
| Video: fps sostenidos | 37.1 | 25.6 | 22.5 | 20.8 | 40.7 | 23.6 | 36.4 | 23.4 |
| Video 30 fps: fotogramas fuera de 33.3 ms (%) | 1.6 | 54.2 | 82.7 | 96.2 | 0.0 | 96.0 | 11.9 | 96.0 |
| Video 1 de cada 2: fuera de 66.7 ms (%) | 0.0 | 26.2 | 0.0 | 3.5 | 0.0 | 0.7 | 0.0 | 0.7 |
| Fotogramas con detección | 572 de 572 | 572 de 572 | 572 de 572 | 572 de 572 | 572 de 572 | 572 de 572 | 572 de 572 | 572 de 572 |
| Memoria RAM pico (MB) | 560 | 664 | 705 | 698 | 623 | 638 | 611 | 610 |
