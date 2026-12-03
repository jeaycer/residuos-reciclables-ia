| Métrica | nativo | contenedor | edge_2cpu_2gb | edge_1cpu_1gb | edge_1cpu_1gb_sin_ajuste |
|---|---|---|---|---|---|
| Dentro de un contenedor | no | sí | sí | sí | sí |
| Núcleos visibles / límite de CPU | 18 / — | 18 / — | 18 / 2.0 | 18 / 1.0 | 18 / 1.0 |
| Límite de RAM (MB) | — | — | 2048 | 1024 | 1024 |
| Hilos de PyTorch | 9 | 9 | 2 | 1 | 9 |
| Arranque: importación + modelo (s) | 2.73 | 5.24 | 3.89 | 4.40 | 4.74 |
| Lote: individual (img/s) | 40.6 | 18.3 | 15.9 | 22.7 | 2.6 |
| Lote: mejor tamaño (img/s) | 67.8 (lote de 8) | 30.6 (lote de 8) | 18.8 (lote de 4) | 20.7 (lote de 4) | 4.7 (lote de 8) |
| Video: latencia media (ms) | 39.9 | 42.0 | 44.2 | 38.9 | 338.0 |
| Video: latencia p95 (ms) | 46.1 | 61.8 | 71.1 | 64.9 | 405.7 |
| Video: fps sostenidos | 25.1 | 23.8 | 22.6 | 25.7 | 3.0 |
| Video 30 fps: fotogramas fuera de 33.3 ms (%) | 96.5 | 78.5 | 65.0 | 55.8 | 100.0 |
| Video 1 de cada 2: fuera de 66.7 ms (%) | 4.9 | 20.6 | 0.3 | 0.0 | 100.0 |
| Fotogramas con detección | 572 de 572 | 572 de 572 | 572 de 572 | 572 de 572 | 572 de 572 |
| Memoria RAM pico (MB) | 619 | 704 | 635 | 547 | 598 |
