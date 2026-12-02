# Guion de la demostración en vivo

**Proyecto:** Mario AI Challenge, agente PPO · **Autor:** Jonathan Alberto Salinas Sanchez (GitHub: Kenauh)

Este guion sigue, punto por punto, lo que el profesor verificará durante la presentación. Las frases son **sugerencias**: dilas con tus palabras. Duración objetivo: unos 10 minutos. ⚠ Confirma con el profesor cuánto tiempo tendrás.

## Lo que se verificará y dónde lo muestras

| # | Punto que verifica el profesor | Qué muestras | Tiempo |
|---|---|---|---|
| 1 | Inicialización correcta del agente | Arranque de `agent/play.py`: carga del modelo, `sha256`, 7 acciones | 1 min |
| 2 | Ejecución autónoma | La partida completa sin tocar el teclado, y con un retraso inicial distinto | 2 min |
| 3 | Selección de acciones mediante la estrategia implementada | `agent.py` y `policy.py`: de la imagen al botón; PPO | 2 min |
| 4 | Registro de progreso | Progreso en consola, `registro.csv` y curvas del notebook | 1 min |
| 5 | Integración con el evaluador | La interfaz de 5 puntos y `evaluation/eval_agent.py` con 5 intentos | 1.5 min |
| 6 | Resultados de desempeño | Tabla de resultados y gráficas del notebook | 1.5 min |
| 7 | Explicación de decisiones técnicas | Las 6 decisiones clave, cada una con su evidencia | 1.5 min |

## Antes de la demo

**Preparación de la laptop (una sola vez), en Ubuntu con WSL2:**

```bash
cd ~ && git clone https://github.com/Kenauh/mario-ai-ppo.git && cd mario-ai-ppo
source ~/mario-play/.venv/bin/activate        # el entorno que ya funcionó en la laptop (torch CPU + emulador)
python agent/play.py agent/model/policy_3800896.pt --no-video --log-every 0
# esperado: Resultado: causa=bandera | max_x=3161 | fotogramas=1080 | flag_get=True
```

Si prefieres un entorno nuevo: `python3 -m venv .venv && source .venv/bin/activate && pip install torch --index-url https://download.pytorch.org/whl/cpu && pip install -r agent/requirements-play.txt`.

**Checklist (la noche anterior y 10 minutos antes):**

1. Laptop cargada y conectada. **Pausar las actualizaciones de Windows y desactivar la suspensión** (un reinicio automático ya mató un entrenamiento).
2. Correr el comando de prueba de arriba una vez: debe dar bandera en 1080 fotogramas.
3. Dejar abiertos: una terminal en la raíz del repositorio con el entorno activo, el notebook ejecutado (con sus salidas), `README.md`, `agent/model/MODEL_CARD.md`, `agent/mario_agent/agent.py` y `agent/mario_agent/policy.py`.
4. Tener a la mano un video de respaldo (`partida.mp4`) y, fuera del repositorio, la carpeta `fixture/` (para el plan B).
5. Letra grande en la terminal y el editor.

## Guion

### 1. Inicialización correcta del agente (1 min)

```bash
python agent/play.py agent/model/policy_3800896.pt --out partida.mp4 --csv registro.csv
```

**Qué se ve en pantalla:** `Agente cargado: policy_3800896.pt | sha256 9c89fcdad5c9e7bd... | modo: determinista | acciones: 7`, y la lista de botones.

**Qué decir (sugerencia):** «El agente se inicializa cargando un solo archivo, `policy_3800896.pt`, de 6.75 MB. Su huella `sha256` coincide con la de la tarjeta del modelo, así que es exactamente el que evalué. Solo usa PyTorch, NumPy y OpenCV: no depende de Stable-Baselines3, de Gymnasium ni de NES-Py.»

**Si te piden verificarlo:** `sha256sum agent/model/policy_3800896.pt` y comparar con `agent/model/MODEL_CARD.md`.

### 2. Ejecución autónoma (2 min)

La misma partida sigue corriendo: aparece `Inicio de la partida (sin intervencion humana)` y una línea de progreso cada 120 fotogramas. **No toques el teclado.** Al terminar debe salir `Resultado: causa=bandera | max_x=3161 | fotogramas=1080 | flag_get=True`. Abre el video con `explorer.exe .` y reprodúcelo.

**Para demostrar que no es una grabación de botones**, repite con un inicio distinto (esperado: bandera en 1080 más 4 fotogramas por cada decisión de espera, según lo medido: con k = 8 fueron 1112):

```bash
python agent/play.py agent/model/policy_3800896.pt --no-video --noop-k 7 --log-every 0
python agent/play.py agent/model/policy_3800896.pt --no-video --noop-k 20 --log-every 0
```

**Qué decir:** «Cada decisión sale de mirar la imagen; no reproduzco una secuencia de botones. Si cambio cuánto espera antes de empezar, el agente se adapta y también llega a la bandera. En mis pruebas llegó en los 31 retrasos que probé, de 0 a 120 fotogramas.»

### 3. Selección de acciones mediante la estrategia implementada (2 min)

Muestra `agent/mario_agent/agent.py` (el método `act`) y `agent/mario_agent/policy.py`.

**Qué decir:** «El agente recibe un fotograma crudo, lo pasa a gris de 84×84 y guarda los últimos 4. Cada 4 fotogramas una red convolucional, la CNN de Nature, entrega 7 valores, uno por acción, y elijo el más probable. Esa red es el actor de un método PPO: la entrené jugando, premiando avanzar a la derecha, penalizando el tiempo y castigando morir con −25.» Si te preguntan, abre el notebook en la sección 2 (cómo aprende PPO).

### 4. Registro de progreso (1 min)

```bash
head -4 registro.csv && tail -2 registro.csv && wc -l registro.csv
```

**Qué se ve:** un renglón por fotograma (fotograma, x, tiempo del juego, acción, botones); el último llega a x = 3161. Después abre el notebook, sección 6: curvas de aprendizaje y entropía de las dos configuraciones.

**Qué decir:** «El programa registra el progreso mientras juega, y durante el entrenamiento guardé cada episodio, cada evaluación y los parámetros de cada corrida, que son los CSV de `results/`.»

### 5. Integración con el evaluador (1.5 min)

Muestra la tabla de la interfaz común (README o `agent/README.md`): inicializar, reiniciar, recibir observaciones, dar una acción válida y finalizar. Luego corre varios intentos con esa misma interfaz:

```bash
python evaluation/eval_agent.py --model agent/model/policy_3800896.pt --label demo --mode det \
    --episodes 5 --noop-max 4 --out /tmp/demo_eval.csv
```

**Qué se ve (esperado):** `n=5 banderas=5 tasa=1.000 IC95=[0.566, 1.000]` y `causas={'bandera': 5}`. Tarda unos 10 segundos (estimación).

**Qué decir:** «El docente confirmó que no habrá anexo técnico, así que la evaluación corre aquí, en mi laptop, con la interfaz de cinco puntos que pide el proyecto. Este script la usa para jugar varios intentos y calcular las métricas de competencia: tasa de finalización, progreso máximo y fotogramas.»

### 6. Resultados de desempeño (1.5 min)

Abre el README (sección de resultados) y el notebook, secciones 7 y 9.

| Prueba (agente final, semillas 1000 a 1099) | Resultado |
|---|---|
| Inicio estándar, 100 episodios estocásticos | 99 de 100 (IC 95 %: 94.6 a 99.8 %), mediana de 1082 fotogramas |
| Con 0 a 32 fotogramas de retraso, 100 episodios | 96 de 100 (90.2 a 98.4 %) |
| Determinista, 31 retrasos | 31 de 31 (89.0 a 100 %) |
| Determinista, inicio estándar | bandera en 1080 fotogramas |

**Qué decir:** «Una política aleatoria llega en promedio a x ≈ 861 y nunca a la bandera; mi agente la alcanza en 99 de 100 episodios y, de forma determinista, en 1080 fotogramas. Comparé dos configuraciones: sin escalar la recompensa no llegó a la bandera en ninguno de los casos; con escala 0.02 llegó en 94.6 % de los episodios de entrenamiento al final.»

### 7. Explicación de decisiones técnicas (1.5 min)

| Decisión | Por qué | Evidencia |
|---|---|---|
| PPO con solo píxeles | Acciones discretas, estable, entornos en paralelo, estándar en Atari | Notebook, sección 2 |
| `reward_scale = 0.02` | El gradiente del crítico dominaba con la recompensa sin escalar (hipótesis H1, fijada antes de ver datos) | A 2 M: 0/177 contra 63/462 banderas; a 5 M: 0/3333 contra 348/368 |
| Agente sin SB3 | Portabilidad: que corra en cualquier máquina | Mismas acciones en WSL, Windows y Colab; coincide con SB3 en 62 episodios |
| Evaluación estandarizada con regla fijada antes | Evitar sesgo de selección; semillas de selección (0–99) y de prueba (1000–1099) | Notebook, secciones 7 y 9 |
| Elegir `best.zip` (3.8 M pasos) y no el último checkpoint | El de 5 M tuvo 84 de 100 y `best.zip` 96 de 100 en la selección | Tabla de selección del notebook |
| Análisis de errores | Saber dónde falla y por qué | Primer Goomba (x ≈ 315), par de Goombas (x ≈ 1791), hueco (x ≈ 2469) |

## Línea de tiempo sugerida

| Minuto | Qué haces |
|---|---|
| 0:00 a 0:30 | Presentación breve: qué problema resolviste y con qué método |
| 0:30 a 1:30 | Punto 1 (arranque del agente) |
| 1:30 a 3:30 | Punto 2 (partida autónoma y retrasos distintos) |
| 3:30 a 5:30 | Punto 3 (de la imagen al botón; PPO) |
| 5:30 a 6:30 | Punto 4 (registro de progreso) |
| 6:30 a 8:00 | Punto 5 (interfaz con el evaluador) |
| 8:00 a 9:30 | Punto 6 (resultados) |
| 9:30 a 11:00 | Punto 7 (decisiones técnicas) y cierre |

## Plan B si algo falla

- **El emulador no arranca o la partida se traba:** reproduce `partida.mp4` (el video que ya grabaste) y muestra que el agente funciona sin emulador con `python agent/check_fixture.py agent/model/policy_3800896.pt fixture/frames_actions.npz` (esperado: `OK: mismas acciones`). Para esto lleva `fixture/` fuera del repositorio.
- **WSL no abre:** muestra el notebook ya ejecutado (tiene todas las salidas) y, en Colab, la prueba sin emulador.
- **El video no se reproduce:** abre el mismo archivo con el reproductor predeterminado de Windows (`explorer.exe .`).
- **Mantén la calma:** el notebook y el README contienen todas las cifras; la demo es una confirmación de lo que ya está documentado.

## Preguntas probables del profesor, con respuesta corta

1. **¿Por qué PPO?** Acciones discretas y pocas, entrenamiento estable, muestras en paralelo y es un estándar en juegos tipo Atari; además usted mismo comentó que suele dar muy buenos resultados.
2. **¿Cómo sé que no es una secuencia de botones grabada?** Porque cada acción se calcula a partir de la imagen, y llega a la bandera con 31 retrasos iniciales distintos (de 0 a 120 fotogramas); una grabación se rompería.
3. **¿Qué es la cadena de Markov de su agente?** Al fijar la política, el sistema pasa de estado en estado con probabilidad P_π(s'∣s); si elige siempre el argmax es una sola trayectoria, y morir, la bandera y el límite de fotogramas son estados absorbentes. También estimé una cadena por zonas de x para ver dónde muere.
4. **¿Por qué escaló la recompensa?** Mis mediciones apuntaban a que, sin escalar, el gradiente del crítico dominaba a la política; la hipótesis H1 la fijé antes de ver datos y se cumplió en mi semilla (a 2 M: 0/177 contra 63/462).
5. **¿Por qué no usó el último checkpoint?** Porque el rendimiento no crece de forma monótona: el de 5 M tuvo 84 de 100 y el de 3.8 M, 96 de 100; elegí con una regla fijada de antemano y lo reporté con semillas distintas.
6. **¿Qué es la entropía?** La aleatoriedad de la política; cerca de 0 significa que casi siempre elige lo mismo. La de cfg1 cayó a ≈ 0.07 nats desde los 258 000 pasos y su política dejó de explorar.
7. **¿Dónde falla?** Sobre todo en el primer Goomba cuando el inicio se retrasa (x ≈ 315), en un par de Goombas (x ≈ 1791) y en un hueco entre escaleras (x ≈ 2469).
8. **¿Cuánto tardó en entrenar?** Unas 2.7 h la Config 1 y 2.8 h la Config 2, en una RTX 4070 Ti.
9. **¿Qué limita sus conclusiones?** Una sola semilla de entrenamiento por configuración, la comparación solo varía la escala de recompensa y la única perturbación probada es el retraso inicial.
10. **¿Qué haría con más tiempo?** Más semillas, separar actor y crítico para aislar el mecanismo, entrenar con inicios aleatorios y un detector de atasco.
11. **¿Se puede reproducir?** Sí: el README tiene los comandos de instalación, entrenamiento y evaluación, y cada corrida guarda su `run_info` con comando, versiones y commit.

## Qué evitar

- No afirmes que generaliza a otros niveles o a otros emuladores: solo se probó el Mundo 1-1.
- No presentes la comparación de escalas como si probara el mecanismo: apoya la hipótesis, pero con una semilla.
- No improvises resultados en vivo; si algo sale distinto de lo esperado, dilo y apóyate en el notebook.

## Para practicar

1. Haz la demostración completa dos veces, con cronómetro, siguiendo la línea de tiempo.
2. Una vez, simula el plan B (sin emulador).
3. Repasa en voz alta las 11 preguntas probables.
