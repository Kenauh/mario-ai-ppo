"""Juega una partida EN VIVO con el agente portable (.pt) sobre el emulador, sin intervencion humana.

Solo necesita torch, numpy, opencv y el emulador (nes-py + gym-super-mario-bros); NO usa SB3.
Muestra el arranque del agente, el progreso durante la partida y, opcionalmente, graba un video
y un registro CSV (un renglon por fotograma).

Uso:
  python agent/play.py agent/model/policy_3800896.pt --out partida.mp4
  python agent/play.py agent/model/policy_3800896.pt --no-video --csv registro.csv
Opciones: --stochastic  --seed N  --noop-k K  --max-frames 8000  --log-every 120  --scale 2
Esperado con el modelo final (determinista, inicio estandar):
  Resultado: causa=bandera | max_x=3161 | fotogramas=1080 | flag_get=True
"""
import argparse
import csv
import hashlib
import sys
import time
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parent))
from mario_agent.agent import MarioAgent
from mario_agent.emulator import LegacyNESToGymnasium

ap = argparse.ArgumentParser()
ap.add_argument("model", help="archivo .pt del agente exportado")
ap.add_argument("--stochastic", action="store_true", help="muestrea acciones en vez de elegir la mas probable")
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--noop-k", type=int, default=0, help="decisiones NOOP iniciales (4 fotogramas cada una)")
ap.add_argument("--max-frames", type=int, default=8000)
ap.add_argument("--scale", type=int, default=2)
ap.add_argument("--out", default="partida.mp4", help="video de salida")
ap.add_argument("--no-video", action="store_true", help="no grabar video (mas rapido)")
ap.add_argument("--csv", default=None, help="registro de progreso: un renglon por fotograma")
ap.add_argument("--log-every", type=int, default=120, help="imprime el progreso cada N fotogramas (0 = nunca)")
a = ap.parse_args()


def draw(frame_rgb, scale, lines):
    img = cv2.resize(frame_rgb, None, fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST)
    img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
    y = img.shape[0] - 8 - 18 * (len(lines) - 1)
    for t in lines:
        cv2.putText(img, t, (6, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(img, t, (6, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1, cv2.LINE_AA)
        y += 18
    return img


# --- 1. Inicializacion del agente -------------------------------------------------------------
sha = hashlib.sha256(Path(a.model).read_bytes()).hexdigest()
agent = MarioAgent(a.model, device="cpu", deterministic=not a.stochastic, seed=a.seed)
modo = "estocastico" if a.stochastic else "determinista"
print(f"Agente cargado: {Path(a.model).name} | sha256 {sha[:16]}... | modo: {modo} | acciones: {len(agent.buttons)}")
print("  botones:", ", ".join("+".join(b) for b in agent.buttons))
env = LegacyNESToGymnasium()
obs, _ = env.reset(seed=a.seed)
agent.reset()

# --- 2. Salidas opcionales: video y registro ----------------------------------------------------
h, w = obs.shape[:2]
wr, vpath = None, "-"
if not a.no_video:
    out = Path(a.out)
    wr = cv2.VideoWriter(str(out), cv2.VideoWriter_fourcc(*"mp4v"), 60, (w * a.scale, h * a.scale))
    if not wr.isOpened():
        out = out.with_suffix(".avi")
        wr = cv2.VideoWriter(str(out), cv2.VideoWriter_fourcc(*"MJPG"), 60, (w * a.scale, h * a.scale))
    vpath = str(out)
log_f = open(a.csv, "w", newline="", encoding="utf-8") if a.csv else None
log_w = csv.writer(log_f) if log_f else None
if log_w:
    log_w.writerow(["fotograma", "x", "tiempo_juego", "accion", "botones"])

# --- 3. Partida autonoma: el agente decide solo, a partir de la imagen -------------------------
print("Inicio de la partida (sin intervencion humana)")
frames, max_x, cause, info, t0 = 0, 0, "limite_fotogramas", {}, time.time()
while frames < a.max_frames:
    action = agent.act(obs)                     # un fotograma crudo por llamada
    if frames < 4 * a.noop_k:
        action = 0                              # espera inicial: NOOP (el agente igual recibe los fotogramas)
    obs, _, done, _, info = env.step(action)
    frames += 1
    x = int(info.get("x_pos", 0))
    max_x = max(max_x, x)
    label = "+".join(agent.buttons[action])
    if log_w:
        log_w.writerow([frames, x, info.get("time"), action, label])
    if a.log_every and frames % a.log_every == 0:
        print(f"  fotograma {frames:5d} | x={x:4d} | tiempo={info.get('time')} | accion={label}")
    if wr is not None:
        wr.write(draw(obs, a.scale, [f"x={info.get('x_pos')}  fotograma={frames}  tiempo={info.get('time')}", f"accion={label}"]))
    if done:
        cause = "bandera" if info.get("flag_get") else "muerte"
        break
if wr is not None:
    wr.release()
if log_f:
    log_f.close()
agent.close()
env.close()
print(f"Resultado: causa={cause} | max_x={max_x} | fotogramas={frames} | flag_get={bool(info.get('flag_get'))} | {time.time() - t0:.1f} s | video: {vpath}")
