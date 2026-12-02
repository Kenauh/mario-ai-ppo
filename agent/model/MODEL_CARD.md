# Tarjeta del modelo: agente final

| Campo | Valor |
|---|---|
| Archivo exportado | `agent/model/policy_3800896.pt` (PyTorch, solo el actor; lo carga `agent/mario_agent/agent.py`) |
| Modelo original de SB3 | `models/sb3/best_sb3_3800896.zip` |
| Origen | Config 2 (`reward_scale = 0.02`), checkpoint guardado a los 3 800 896 pasos |
| sha256 de `policy_3800896.pt` | `9c89fcdad5c9e7bda76e923e96523d1e9e8026ae0e2f579dba61c5dd28a9b5cb` |
| Tamaño | 6.75 MB (`policy_3800896.pt`) |
| Entrada | un fotograma RGB crudo de 240×256×3 (uint8) por llamada |
| Salida | índice de acción entre 0 y 6 (SIMPLE_MOVEMENT) |

## Evaluación de prueba (semillas 1000 a 1099, no usadas para elegirlo)

- P1, inicio estándar, 100 episodios estocásticos: **99 de 100** llegan a la bandera (IC 95 %: 94.6 a 99.8 %).
- P2, con 0 a 32 fotogramas de retraso inicial, 100 episodios estocásticos: **96 de 100** (90.2 a 98.4 %).
- Determinista, 31 retrasos iniciales (0 a 120 fotogramas): **31 de 31** (89.0 a 100 %).
- Determinista con inicio estándar: bandera en 1080 fotogramas.

El detalle, la regla de selección del checkpoint y el análisis de errores están en `notebooks/notebook_mario_AI.ipynb`.

## Uso rápido

```bash
python agent/play.py agent/model/policy_3800896.pt --out partida.mp4
# esperado: causa=bandera | max_x=3161 | fotogramas=1080 | flag_get=True
```

Más detalles en `agent/README.md`. El modelo se exportó con `training/mario_train/export.py` y se verificó que da exactamente las mismas respuestas que SB3 (bandera, x máxima y fotogramas en 62 episodios deterministas).
