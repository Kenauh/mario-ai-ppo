# Agente ejecutable

Esta carpeta es **autocontenida**: tiene todo lo necesario para ejecutar el agente final que juega el Mundo 1-1 de Super Mario Bros. El agente solo depende de PyTorch, NumPy y OpenCV; **no usa Stable-Baselines3, Gymnasium ni NES-Py** (el emulador solo se necesita para jugar, y vive aparte en `mario_agent/emulator.py`).

Resumen principal del proyecto: [`../README.md`](../README.md).

## Contenido

```
agent/
├── README.md
├── mario_agent/
│   ├── __init__.py
│   ├── agent.py          MarioAgent: inicializar, reiniciar, actuar y cerrar
│   ├── policy.py         la red neuronal (CNN de Nature) en PyTorch puro
│   ├── preprocess.py     RGB -> gris 84x84 (el mismo código que en el entrenamiento)
│   ├── actions.py        las 7 acciones (SIMPLE_MOVEMENT)
│   └── emulator.py       puente al emulador (solo para jugar; usa gym y nes-py)
├── model/
│   ├── policy_3800896.pt     política final exportada (6.75 MB)
│   └── MODEL_CARD.md         de dónde sale, sha256 y resultados
├── play.py               juega una partida en vivo; graba video y registro de progreso
├── check_fixture.py      prueba sin emulador: reproduce fotogramas grabados y compara acciones
├── replay_video.py       genera un video a partir de fotogramas grabados (sin emulador)
├── requirements.txt      dependencias del agente: torch, numpy, opencv-python-headless
└── requirements-play.txt dependencias para jugar con el emulador (sin SB3)
```

## Jugar una partida en vivo

Linux o WSL2 (Ubuntu 22.04, Python 3.10), desde la raíz del repositorio:

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install --upgrade pip
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r agent/requirements-play.txt          # incluye el emulador (numpy<2 por nes-py)
python agent/play.py agent/model/policy_3800896.pt --out partida.mp4
```

Resultado esperado con el modelo final (determinista, inicio estándar):

```
Agente cargado: policy_3800896.pt | sha256 9c89fcdad5c9e7bd... | modo: determinista | acciones: 7
  botones: NOOP, right, right+A, right+B, right+A+B, A, left
Inicio de la partida (sin intervencion humana)
  fotograma   120 | x=... | tiempo=... | accion=...        (una línea cada 120 fotogramas)
Resultado: causa=bandera | max_x=3161 | fotogramas=1080 | flag_get=True | ... s | video: partida.mp4
```

Opciones útiles de `play.py`:

| Opción | Para qué sirve |
|---|---|
| `--no-video` | no graba video (más rápido) |
| `--csv registro.csv` | guarda el progreso: un renglón por fotograma (fotograma, x, tiempo del juego, acción) |
| `--log-every N` | imprime el progreso cada N fotogramas (0 = nunca) |
| `--noop-k K` | espera inicial de K decisiones NOOP (4 fotogramas cada una): prueba que el agente no repite una secuencia fija |
| `--stochastic --seed N` | muestrea las acciones en lugar de elegir la más probable |

## Usar el agente desde código

El agente recibe **un fotograma RGB crudo (240×256×3, uint8) por llamada**, mantiene su propio buffer de 4 fotogramas, decide cada 4 llamadas y repite la acción entre decisiones. La política está congelada: no cambia durante el intento.

```python
import sys
sys.path.insert(0, "agent")
from mario_agent.agent import MarioAgent

agent = MarioAgent("agent/model/policy_3800896.pt", device="cpu", deterministic=True, seed=0)
agent.reset()                    # reiniciar el estado interno al empezar un intento
action = agent.act(obs)          # obs: fotograma RGB crudo -> índice de acción (0 a 6)
botones = agent.buttons[action]  # lista de botones, p. ej. ['right', 'A']
agent.close()                    # finalizar
```

| Interfaz común pedida | En este agente |
|---|---|
| Inicializar el agente | `MarioAgent(modelo.pt, ...)` |
| Reiniciar su estado interno | `agent.reset()` |
| Recibir observaciones | `agent.act(obs)` con un fotograma RGB crudo |
| Obtener una acción válida | índice entre 0 y 6; `agent.buttons` da los botones |
| Finalizar correctamente | `agent.close()` |

Si el evaluador entregara una observación por decisión (ya con el salto de fotogramas aplicado), se crea el agente con `decide_every=1`. Si entregara otro formato (gris, 84×84 o apilado), haría falta un adaptador: el agente espera RGB uint8 de forma (H, W, 3) y lanza `ValueError` en otro caso. `reset()` reinicia también el generador aleatorio con la semilla del constructor; en modo estocástico, dos intentos sobre el mismo emulador darían el mismo resultado, así que para intentos distintos hay que crear el agente con otra semilla.

## Probar el agente sin emulador (en otra máquina)

Solo necesita `torch`, `numpy` y `opencv-python-headless`:

```bash
pip install -r agent/requirements.txt
python agent/check_fixture.py agent/model/policy_3800896.pt frames_actions.npz
# esperado: sha256 del modelo igual al de la grabación: True ... acciones distintas = 0 ... OK: mismas acciones
```

La grabación (`frames_actions.npz`) se genera con `evaluation/make_fixture.py` en una máquina con emulador. No se versiona porque contiene fotogramas del juego. Esta prueba dio 0 acciones distintas de 600 en tres entornos (WSL con Python 3.10, Windows con Python 3.14 y NumPy 2, y Colab con Python 3.13).
