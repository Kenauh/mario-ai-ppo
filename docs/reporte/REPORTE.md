# Guía para escribir el reporte técnico

**Proyecto:** Mario AI Challenge, agente PPO para el Mundo 1-1 de Super Mario Bros. · **Autor:** Jonathan Alberto Salinas Sanchez (GitHub: Kenauh)

Esta guía te ayuda a **leer y entender qué pide cada parte del reporte** y a redactarlo **con tus propias palabras**. El reporte final es un PDF de **máximo 10 cuartillas** de contenido principal (la portada, las referencias y los anexos no cuentan).

## Cómo usar esta guía

1. Lee cada sección: qué pide el profesor, qué debe responder tu texto y qué datos reales ya tienes.
2. Contesta las **preguntas numeradas** con tus palabras, en 2 a 5 líneas cada una, sin preocuparte por la redacción.
3. Con tus respuestas se arma cada sección: se ordenan, se corrigen errores conceptuales, se señalan huecos y se les da formato. El texto sigue siendo tuyo.
4. **Los datos salen solo del README, de `configs/*.json` y del notebook.** No se inventa ninguna cifra; si falta una, se mide.

Una marca **⚠** significa que no está verificado y hay que confirmarlo antes de usarlo.

## Presupuesto de cuartillas

⚠ La definición de «cuartilla» no está confirmada. Aquí se supone ≈ 250 a 300 palabras (unas 2500 a 3000 palabras en total, más figuras y tablas). Conviene preguntarle al profesor.

| # | Sección | Cuartillas |
|---|---|---|
| 1 | Introducción y planteamiento del problema | 0.5 |
| 2 | Objetivo y alcance | 0.5 |
| 3 | Formalización del problema | 1.5 |
| 4 | Estrategia de inteligencia artificial seleccionada | 1 |
| 5 | Arquitectura del agente | 1 |
| 6 | Procedimiento de desarrollo y entrenamiento | 1 |
| 7 | Diseño experimental | 1 |
| 8 | Resultados y comparación de configuraciones | 2 |
| 9 | Análisis de errores y limitaciones | 1 |
| 10 | Conclusiones y posibles mejoras | 0.5 |
| | **Total** | **10** |

---

## 1. Introducción y planteamiento del problema (0.5 cuartilla)

**Qué pide el profesor.** Introducción y planteamiento del problema.

**Qué debe responder tu texto.** Qué es el problema, por qué es difícil para una computadora aunque a una persona le parezca sencillo, y qué hiciste en una frase.

**Datos reales que ya existen** (README y notebook, sección 1)
- Super Mario Bros., Mundo 1-1: el agente debe llegar a la bandera sin intervención humana, viendo solo la imagen.
- Obstáculos: Goombas, Koopas, tuberías, huecos y escaleras.
- La x de la bandera, medida en los episodios que la alcanzan, es 3161.
- La observación es una imagen RGB de 240×256×3. Superar al agente del docente (DQN/Double DQN) no es obligatorio.

**Preguntas**
1. Con tus palabras, ¿qué problema resuelve tu agente y por qué es difícil para una computadora?
2. ¿Qué esperabas lograr al empezar el proyecto?
3. ¿Qué resultado obtuviste, en una frase?

## 2. Objetivo y alcance (0.5 cuartilla)

**Qué pide el profesor.** Objetivo y alcance.

**Qué debe responder tu texto.** Qué te propusiste, qué quedó dentro y qué fuera, y cómo se mide el éxito.

**Datos reales que ya existen** (README)
- Dentro del alcance: formalizar el problema, entrenar con aprendizaje por refuerzo, comparar dos configuraciones con hipótesis, evaluar con métricas reales, analizar errores y entregar un agente ejecutable.
- Fuera: otros niveles, desarrollar un emulador, superar obligatoriamente al docente.
- Métricas de competencia: tasa de finalización, progreso máximo normalizado (x máxima entre 3161) y eficiencia temporal (fotogramas en las ejecuciones exitosas).
- El docente confirmó que no habrá anexo técnico: quedan como oficiales 8000 fotogramas, un intento igual a una vida, observación RGB de 240×256×3, salto de 4 fotogramas y 7 acciones. El agente corre de forma autónoma en la laptop del estudiante.

**Preguntas**
4. ¿Cuál fue tu objetivo general y cuál tu objetivo secundario?
5. ¿Qué decidiste dejar fuera y por qué?
6. ¿Cómo sabes si tu agente tuvo éxito? Explica las tres métricas de competencia con tus palabras.

## 3. Formalización del problema (1.5 cuartillas)

**Qué pide el profesor.** Identificar y describir: 1) objetivo del agente, 2) información observable, 3) representación del estado, 4) acciones disponibles, 5) obstáculos y situaciones de riesgo, 6) condiciones de éxito y fracaso, 7) criterios para seleccionar acciones, 8) limitaciones del método. Además, el profesor te pidió expresar y modelar tu estrategia como **cadena de Markov**.

**Qué debe responder tu texto.** Los ocho puntos, la tupla del MDP y cómo se ve la cadena de Markov de tu agente, con un ejemplo.

**Datos reales que ya existen** (notebook, sección 1)

| Punto | En tu proyecto |
|---|---|
| Objetivo | Llegar a la bandera (x = 3161) sin intervención humana; en pocos fotogramas |
| Observable | Imagen RGB 240×256×3; la política nunca recibe `info` (x, bandera, vidas) |
| Estado | Pila de las últimas 4 imágenes en gris de 84×84 (4×84×84, uint8), una por decisión |
| Acciones | 7: NOOP, right, right+A, right+B, right+A+B, A, left; cada decisión dura 4 fotogramas |
| Riesgos | Goombas, Koopas, tuberías, huecos, escaleras (zonas medidas en el análisis de errores) |
| Éxito y fracaso | Éxito: tocar la bandera. Fracaso: morir o agotar el límite de 8000 fotogramas |
| Selección de acciones | La red da una probabilidad por botón; se elige la más probable (determinista) o se muestrea (estocástico) |

- **MDP:** (S, A, P, R, γ) con γ = 0.99 y P determinista (dos corridas del emulador dieron exactamente lo mismo). Como el agente solo ve imágenes, el problema es parcialmente observable (POMDP) y se aproxima con la pila de 4 fotogramas.
- **Recompensa** (código de `gym-super-mario-bros`, `smb_env.py`): R = Δx + Δreloj − 25 si Mario muere. En 5 de 6 episodios con bandera del piloto, la recompensa del episodio coincide con (x_final − 40) − (400 − reloj restante); en el sexto difiere en 6 puntos y no se explicó.
- **Cadena de Markov:** al fijar la política π, P_π(s'∣s) = Σₐ π(a∣s)·P(s'∣s,a). Con la acción más probable es una sola trayectoria; si muestrea, se ramifica. Morir, tocar la bandera y agotar el límite son estados absorbentes; un atasco (Mario quieto y el argmax repitiendo el botón) es un estado casi absorbente no terminal.
- **Cadena por zonas:** zonas de 100 píxeles de x, con `q_muerte` (probabilidad de morir en la zona dado que se llegó a ella) y `p_sigue`. El producto de los `p_sigue` reproduce la tasa de bandera por construcción.

**Preguntas**
7. ¿Qué ve exactamente tu agente y qué NO ve? ¿Por qué eso lo vuelve un problema parcialmente observable?
8. ¿Por qué se apilan 4 fotogramas? ¿Qué información da que una sola imagen no da?
9. ¿Por qué 7 acciones y no todas las combinaciones de botones?
10. Explica con tus palabras qué es la cadena de Markov de tu agente. ¿En qué cambia si el agente elige siempre la acción más probable o si la muestrea?
11. ¿Qué es un estado absorbente? Menciona los que hay en tu problema y por qué un atasco es especial.
12. ¿Cómo interpretas la recompensa? ¿Qué premia, qué castiga y por qué eso no lo anima a quedarse quieto?

## 4. Estrategia de inteligencia artificial seleccionada (1 cuartilla)

**Qué pide el profesor.** La estrategia seleccionada, con justificación. No hay algoritmo obligatorio, pero debe tener un fundamento identificable de IA y un mecanismo autónomo de selección de acciones.

**Qué debe responder tu texto.** Qué algoritmo usaste, cómo funciona a grandes rasgos y por qué lo elegiste.

**Datos reales que ya existen** (notebook, sección 2; `configs/base.json`)
- **PPO** con Stable-Baselines3 y `CnnPolicy`, solo con píxeles. Es actor-crítico *on-policy*: el actor da π(a∣s) y el crítico V(s) estima el retorno esperado.
- Hiperparámetros: learning_rate 2.5e-4, n_steps 128, batch_size 256, n_epochs 4, γ 0.99, gae_lambda 0.95, clip_range 0.1, ent_coef 0.01, vf_coef 0.5, max_grad_norm 0.5; 8 entornos en paralelo (1024 muestras por iteración); semilla 0. Son puntos de partida típicos de Atari, **no optimizados**.
- Decisión de portabilidad: se entrena con SB3, pero el agente final se ejecuta sin SB3, Gymnasium ni NES-Py (solo PyTorch, NumPy y OpenCV).
- El profesor comentó que PPO suele dar muy buenos resultados.

**Preguntas**
13. ¿Por qué elegiste PPO? ¿Qué otras opciones consideraste (búsqueda, algoritmos evolutivos, DQN) y por qué no?
14. Explica con tus palabras cómo aprende PPO: qué hacen el actor y el crítico, y qué es el recorte (clip).
15. ¿Qué es la entropía de la política y para qué sirve el término de entropía?
16. ¿Por qué decidiste que el agente final no dependa de SB3? ¿Qué ganas y qué tuviste que cuidar?

## 5. Arquitectura del agente (1 cuartilla)

**Qué pide el profesor.** La arquitectura del agente: cómo recibe información, la procesa y devuelve una acción.

**Qué debe responder tu texto.** El recorrido de un fotograma hasta el botón, la red neuronal y cómo se organiza el código.

**Datos reales que ya existen** (notebook, `agent/mario_agent/policy.py`, README)
- Flujo: emulador (RGB 240×256×3) → puente a Gymnasium → repetir la acción 4 fotogramas → límite de 8000 → gris 84×84 → pila de 4 → red.
- Red (CNN de Nature, leída de `policy.py`): entrada 4×84×84 normalizada /255 dentro de la red; conv 32 filtros 8×8 paso 4; conv 64 filtros 4×4 paso 2; conv 64 filtros 3×3 paso 1; aplanado de 3136 valores (64×7×7); capa de 512; salida de 7 valores (uno por acción).
- El agente (`MarioAgent`) recibe un fotograma crudo por llamada, mantiene su buffer de 4 fotogramas, decide cada 4 llamadas y repite la acción; la política está congelada. Interfaz: inicializar, `reset()`, `act(obs)`, `close()`.
- El `.pt` pesa 6.75 MB. Latencia por llamada: 0.18 ms (WSL), 0.21 ms (Windows), 0.54 ms (Colab).
- Organización: `agent/` (autocontenida), `training/`, `evaluation/`.

**Preguntas**
17. Describe, paso a paso, qué le pasa a un fotograma desde que sale del emulador hasta que se convierte en un botón.
18. ¿Por qué el agente decide cada 4 fotogramas y no en cada uno?
19. ¿Cómo cumple tu agente la interfaz común (inicializar, reiniciar, recibir observaciones, dar una acción válida, finalizar)?
20. ¿Qué pones en `agent/`, qué en `training/` y qué en `evaluation/`, y por qué las separaste así?

## 6. Procedimiento de desarrollo, entrenamiento u optimización (1 cuartilla)

**Qué pide el profesor.** El procedimiento que usaste para desarrollar, ajustar o mejorar el agente, con evidencia del proceso: recompensas, hiperparámetros, entrenamiento, registro de episodios y análisis del aprendizaje.

**Qué debe responder tu texto.** Qué hiciste, en qué orden, qué problemas encontraste y qué recursos usaste.

**Datos reales que ya existen** (notebook, sección 4)
- Velocidad medida: ≈ 180 decisiones por segundo con un entorno; ≈ 455 a 550 fps con 8.
- Línea base aleatoria (50 episodios): x media 861, mediana 875, máximo 1796; nunca llega a la bandera.
- Diagnósticos previos: un checkpoint temprano jugando de forma determinista se quedaba en x = 40 con la acción A (punto fijo del argmax; no era error de exportación). Con recompensa sin escalar, el gradiente del crítico es de ≈ 3×10⁴ a 8×10⁴ veces el de la política; con escala 0.02 baja a ≈ 320 (medición aproximada). Pilotos de 300 000 pasos: escala 1 errática; escala 0.02 estable pero al nivel del azar.
- Puerta de decisión a 1 M de pasos para la Config 2 (fijada antes de ver datos): continuar si la media de `max_x` ≥ 1000 o la evaluación determinista > 700. Con los datos completos decía «interrumpir» (955 y 594); la corrida siguió y despegó pasado 1.3 M.
- Interrupción de cfg1: dos reinicios planeados de Windows Update (02:29 y 02:36) a los 2 603 008 pasos; se reanudó desde el checkpoint de 2 600 000; quedan ≈ 3000 pasos duplicados.
- Recursos: RTX 4070 Ti (12 GB), Ryzen 7 5700G, 16 GB, Windows 11 con WSL2. cfg1 ≈ 2.7 h; cfg2 ≈ 2.8 h; ≈ 5.5 h en total.

**Preguntas**
21. ¿Cómo preparaste el entorno y qué problemas tuviste que resolver al principio?
22. ¿Qué descubriste en los diagnósticos antes de entrenar y cómo cambiaron tus decisiones?
23. ¿Qué viste durante la corrida de la Config 2 y por qué dejaste que siguiera, aunque la puerta decía «interrumpir»?
24. ¿Qué pasó con la interrupción de cfg1 y cómo la resolviste? ¿Qué efecto tiene en tus datos?

## 7. Diseño experimental (1 cuartilla)

**Qué pide el profesor.** Comparar al menos dos configuraciones: establecer una inicial, desarrollar una segunda, identificar su diferencia, ejecutar pruebas en condiciones comparables, registrar métricas, analizar y seleccionar la configuración final. Cada cambio debe responder a una hipótesis explicable.

**Qué debe responder tu texto.** Qué comparaste, por qué, cómo evitaste trampas y qué métricas usaste.

**Datos reales que ya existen** (notebook, secciones 3, 5, 7 y 9)
- Config 1: `reward_scale = 1.0`. Config 2: `reward_scale = 0.02` (solo en el entrenamiento; las métricas usan la recompensa sin escalar). Misma semilla, mismos pasos, mismos entornos y mismo PPO.
- **Hipótesis H1** (fijada antes de ver datos de cfg1): con escala 1, el gradiente del crítico domina el extractor compartido, y a 2 M de pasos cfg1 tendrá menos banderas que cfg2. Métricas fijadas: tasa de bandera y media de `max_x` en (1.9 M, 2.0 M] y pasos hasta la primera ventana con media ≥ 1000.
- **Evaluación estandarizada**, definida antes de ver resultados, con los checkpoints de 2 M y 5 M: P1 (inicio estándar; 100 episodios estocásticos con semillas 0 a 99 y 1 determinista) y P2 (robustez: k = 0 a 8 decisiones NOOP al inicio; 100 estocásticos y 9 deterministas). Intervalos de Wilson al 95 %.
- **Selección del agente final:** candidatos tardíos de cfg2 con semillas de selección 0 a 99; reemplaza al de 5 M solo con al menos 87 banderas de 100; con 2 puntos o menos de diferencia, gana la menor mediana de fotogramas. El elegido se reporta con semillas de prueba 1000 a 1099 y un barrido determinista de 31 retrasos.

**Preguntas**
25. ¿Por qué escogiste `reward_scale` como la variable a cambiar, y no otra (por ejemplo `ent_coef`)?
26. ¿Cuál era tu hipótesis H1 y por qué es importante haberla fijado antes de ver los datos?
27. ¿Qué miden P1 y P2 y por qué hacen falta las dos?
28. ¿Por qué separaste semillas de selección y de prueba? ¿Qué problema evita?

## 8. Resultados y comparación de configuraciones (2 cuartillas)

**Qué pide el profesor.** Resultados de las dos configuraciones con gráficas o tablas comparativas **y su análisis**, no solo la presentación de los números. Métricas mínimas: porcentaje de ejecuciones que completan el nivel, máximo progreso horizontal, número de episodios, duración en fotogramas, causas de fallo y comparación de las dos configuraciones; además las métricas del método (recompensa acumulada).

**Qué debe responder tu texto.** Qué mostraron los datos, qué significan y qué tan seguros son.

**Datos reales que ya existen** (README y notebook, secciones 6, 7 y 9)

| Última ventana de entrenamiento | cfg1 a 2 M | cfg2 a 2 M | cfg1 a 5 M | cfg2 a 5 M |
|---|---|---|---|---|
| Episodios | 177 | 462 | 3333 | 368 |
| Banderas | 0 | 63 (13.6 %) | 0 | 348 (94.6 %) |
| Media de max_x | 650 | 1844 | 314 | 3046 |

- Primera ventana con media de `max_x` ≥ 1000: cfg2 en (1.2 M, 1.3 M]; cfg1 en (2.2 M, 2.3 M].
- Entropía de la política: cfg1 ≈ 0.07 nats ya a 258 000 pasos (cfg2: 1.34); el colapso de rendimiento de cfg1 (hacia 3.2 M) coincide con una caída brusca de la entropía de ≈ 0.1 a ≈ 10⁻⁵ nats.
- **Evaluación estandarizada** (estocástico, IC 95 %): a 2 M, cfg1 0/100 (0 a 3.7 %) y cfg2 16/100 en P1 (10.1 a 24.4 %) y 18/100 en P2; a 5 M, cfg1 0/100 y cfg2 93/100 en P1 (86.3 a 96.6 %) y 84/100 en P2 (75.6 a 89.9 %). En cfg1 a 2 M, 31 de 100 episodios terminan atascados por el límite de fotogramas; en cfg2, ninguno.
- **Selección** (banderas de 100, P2): 3.0 M: 60; 3.8 M (`best.zip`): 96; 4.0 M: 83; 4.5 M: 95; 5.0 M: 84. El último checkpoint no fue el mejor.
- **Agente final** (`best.zip`, 3 800 896 pasos), con semillas de prueba 1000 a 1099: P1 99/100 (94.6 a 99.8 %), mediana de 1082 fotogramas; P2 96/100 (90.2 a 98.4 %); determinista con 31 retrasos: 31/31 (89.0 a 100 %); determinista con inicio estándar: bandera en 1080 fotogramas.
- **Portabilidad:** el agente portable coincide con SB3 en bandera, x máxima y fotogramas en 62 episodios deterministas; produce las mismas acciones (0 de 600 distintas) en WSL, Windows (NumPy 2) y Colab; jugó una partida completa en vivo en la laptop.
- Entrenamiento total ≈ 5.5 h en GPU.

**Preguntas**
29. ¿Qué comparan las tablas de H1 y qué concluyes? ¿Se cumplió tu hipótesis?
30. ¿Qué le pasa a cfg1 después de 3 M de pasos y qué te sugiere la entropía? ¿Qué NO puedes afirmar con estos datos?
31. ¿Por qué el último checkpoint no fue el mejor y qué consecuencia tiene para cómo se elige un agente?
32. Explica con tus palabras qué es un intervalo de confianza y qué dicen los de tu agente final.
33. ¿Qué te dicen las pruebas de portabilidad sobre tu agente?
34. ¿Qué gráficas o tablas incluirías en el cuerpo del reporte y cuáles dejarías en anexos?

## 9. Análisis de errores y limitaciones (1 cuartilla)

**Qué pide el profesor.** Las situaciones que provocan fallos y las limitaciones del método y del estudio.

**Qué debe responder tu texto.** Dónde y por qué falla el agente, con evidencia, y qué limita tus conclusiones.

**Datos reales que ya existen** (notebook, sección 8)
- cfg2 entre 1.5 M y 2.0 M de pasos, probabilidad de morir en la zona dado que se llegó: x 2400–2499: 51.5 % (hueco entre escaleras); x 1700–1799: 33.9 % (par de Goombas); x 2000–2099: 33.7 % (sin identificar); x 1900–1999: 21.4 %; x 1500–1599: 16.2 %.
- cfg1 hasta 2 M: el cuello de botella es x 700–799 (68.2 % muere y 18.8 % se atasca; solo 12.9 % continúa).
- cfg2 entre 4 M y 5 M: ninguna zona supera 0.7 % de probabilidad de morir; el riesgo restante está repartido.
- Fallos del checkpoint de 5 M: el **primer obstáculo** (x ≈ 315, primer Goomba) explica 2 de 7 fallos en P1 y 9 de 16 en P2; con retraso k = 8 fallan 7 de 11 episodios. El determinista de 5 M falla en k = 8, 9, 20 y 21 (27 de 31). *Hipótesis no probada:* el salto de ese checkpoint está sincronizado con la ruta sin espera y un retraso lo desfasa del enemigo.
- Atascos deterministas (punto fijo del argmax) vistos en video: x = 40, la primera tubería (x = 434) y el valle entre escaleras (x = 2226).
- Limitaciones: una semilla por configuración; la comparación solo varía la escala de recompensa; la única perturbación de robustez probada es el retraso con NOOP; observabilidad parcial (no se ve el estado de los botones); portabilidad medida con una trayectoria de ≈ 150 decisiones, comparando acciones y no logits.

**Preguntas**
35. ¿Dónde falla tu agente y por qué crees que ocurre ahí?
36. ¿Qué es un punto fijo y cómo lo viste en los videos?
37. ¿Qué limita las conclusiones de tu estudio? Menciona al menos tres limitaciones con tus palabras.

## 10. Conclusiones y posibles mejoras (0.5 cuartilla)

**Qué pide el profesor.** Conclusiones y posibles mejoras.

**Qué debe responder tu texto.** Qué aprendiste, qué se logró y qué harías con más tiempo.

**Datos reales que ya existen**
- Con una semilla, reescalar la recompensa a 0.02 convirtió una política que no pasaba de x ≈ 314 en una que llega a la bandera en ≈ 95 % de los episodios de entrenamiento a 5 M de pasos; el agente final elegido llega en 99 de 100 con inicio estándar.
- Mejoras posibles, **no probadas**: separar actor y crítico, más semillas, entrenar con inicios aleatorios, un detector de atasco basado solo en la observación y recompensa moldeada.

**Preguntas**
38. ¿Qué concluyes sobre el efecto de la escala de la recompensa? ¿Qué no puedes concluir?
39. ¿Qué harías con más tiempo y por qué?
40. ¿Qué fue lo más difícil y qué aprendiste del proyecto?

---

## Glosario mínimo

- **Política (π):** regla que, dado un estado, da la probabilidad de cada acción.
- **MDP:** proceso de decisión de Markov (estados, acciones, transiciones, recompensas y descuento γ), donde el futuro depende solo del estado actual.
- **POMDP:** MDP parcialmente observable: el agente no ve el estado completo, solo observaciones.
- **PPO:** *Proximal Policy Optimization*; método que mejora la política con pasos pequeños, limitados por un recorte.
- **Actor y crítico:** el actor propone acciones (la política); el crítico estima cuánto retorno se espera desde un estado.
- **Ventaja:** cuánto mejor fue una acción que lo esperado.
- **Entropía:** medida de aleatoriedad de la política. Con 7 acciones el máximo es ln 7 ≈ 1.946; cerca de 0 significa que casi siempre elige lo mismo.
- **Estado absorbente:** estado del que una cadena de Markov ya no sale (morir, tocar la bandera, agotar el límite).
- **Determinista y estocástico:** determinista elige siempre la acción más probable (argmax); estocástico la muestrea según las probabilidades.
- **Punto fijo:** situación en la que la política determinista repite siempre la misma acción y nada cambia en la imagen.
- **Intervalo de Wilson:** intervalo de confianza para una proporción (aquí, la tasa de bandera).

## Anexos sugeridos

- A. Tabla de hiperparámetros (`configs/base.json`).
- B. Tabla completa de la evaluación estandarizada (`results/eval/`).
- C. Figuras: curvas de aprendizaje, entropía y zonas de muerte (notebook, secciones 6 y 8).
- D. Tabla de portabilidad (tres entornos) y de paridad con SB3.
- E. Diagrama de la cadena de Markov (estados, absorbentes y cadena por zonas).

## Referencias sugeridas

⚠ Verifica cada referencia (autores, año, revista) antes de citarla.

- Schulman, Wolski, Dhariwal, Radford y Klimov (2017). *Proximal Policy Optimization Algorithms*. arXiv:1707.06347.
- Schulman, Moritz, Levine, Jordan y Abbeel (2015). *High-Dimensional Continuous Control Using Generalized Advantage Estimation*. arXiv:1506.02438.
- Mnih et al. (2015). *Human-level control through deep reinforcement learning*. Nature 518.
- Raffin et al. (2021). *Stable-Baselines3: Reliable Reinforcement Learning Implementations*. Journal of Machine Learning Research 22.
- Sutton y Barto (2018). *Reinforcement Learning: An Introduction*, 2.ª ed. MIT Press.
- Paquetes `nes-py` y `gym-super-mario-bros` (Christian Kauten) y Gymnasium: citar la versión usada (ver README).

## Pendientes

1. ⚠ Confirmar con el profesor qué es una «cuartilla» y el formato de portada.
2. ⚠ Confirmar qué profundidad espera en la cadena de Markov.
3. Contestar las preguntas 1 a 40 con tus palabras (una sección a la vez).
4. Exportar las figuras del notebook que irán en el reporte.
5. Revisar el texto final y generar el PDF.
