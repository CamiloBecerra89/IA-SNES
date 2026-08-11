# -*- coding: utf-8 -*-
# =============================================================================
# PLAY.PY — Evaluación/visualización de modelos entrenados en gym-retro
# =============================================================================
# Carga un modelo entrenado (.pt) y lo ejecuta en el emulador con render.
#
# Uso:
#   python3 play.py --game dkc2 --model model_dkc2.pt --state dkc2_pirate.state
#   python3 play.py --game mmx --model league_mmx/boss_256.pt --episodes 3
#   python3 play.py --game smw --model model_smw.pt --record video_smw.mp4
#
# Requisitos: gym-retro, torch, numpy, opencv-python (para grabación)
# =============================================================================
import os
import sys
import argparse
import time
from collections import deque

import numpy as np

try:
    import torch
    import torch.nn as nn
    _HAS_TORCH = True
except Exception:
    _HAS_TORCH = False
    print("ERROR: PyTorch no está instalado. pip install torch")
    sys.exit(1)

try:
    import retro
    _HAS_RETRO = True
except Exception:
    _HAS_RETRO = False

try:
    import cv2
    _HAS_CV2 = True
except Exception:
    _HAS_CV2 = False


# =============================================================================
# CONFIGURACIÓN DE JUEGOS
# =============================================================================
GAMES = {
    "dkc1": {
        "name": "Donkey Kong Country",
        "retro_game": "DonkeyKongCountry-Snes",
        "default_state": "dkc1_jungle.state",
        "default_model": "model_dkc1.pt",
    },
    "dkc2": {
        "name": "Donkey Kong Country 2",
        "retro_game": "DonkeyKongCountry2-Snes",
        "default_state": "dkc2_pirate.state",
        "default_model": "model_dkc2.pt",
    },
    "dkc3": {
        "name": "Donkey Kong Country 3",
        "retro_game": "DonkeyKongCountry3-Snes",
        "default_state": "dkc3_lakeside.state",
        "default_model": "model_dkc3.pt",
    },
    "smw": {
        "name": "Super Mario World",
        "retro_game": "SuperMarioWorld-Snes",
        "default_state": "smw_yi1.state",
        "default_model": "model_smw.pt",
    },
    "mmx": {
        "name": "Mega Man X",
        "retro_game": "MegaManX-Snes",
        "default_state": "mmx_intro.state",
        "default_model": "model_mmx.pt",
    },
    "mmx2": {
        "name": "Mega Man X2",
        "retro_game": "MegaManX2-Snes",
        "default_state": "mmx2_intro.state",
        "default_model": "model_mmx2.pt",
    },
    "mmx3": {
        "name": "Mega Man X3",
        "retro_game": "MegaManX3-Snes",
        "default_state": "mmx3_intro.state",
        "default_model": "model_mmx3.pt",
    },
    "ki": {
        "name": "Killer Instinct",
        "retro_game": "KillerInstinct-Snes",
        "default_state": "ki_jago.state",
        "default_model": "model_ki.pt",
        "platform": "snes",
    },
    "battletoads": {
        "name": "Battletoads (SNES)",
        "retro_game": "Battletoads-Snes",
        "default_state": "bt_ragnarok.state",
        "default_model": "model_bt.pt",
        "platform": "snes",
    },
    "mm1": {
        "name": "Mega Man (NES)",
        "retro_game": "MegaMan-Nes",
        "default_state": "mm1_start.state",
        "default_model": "model_mm1.pt",
        "platform": "nes",
    },
    "mm2": {
        "name": "Mega Man 2 (NES)",
        "retro_game": "MegaMan2-Nes",
        "default_state": "mm2_start.state",
        "default_model": "model_mm2.pt",
        "platform": "nes",
    },
    "mm3": {
        "name": "Mega Man 3 (NES)",
        "retro_game": "MegaMan3-Nes",
        "default_state": "mm3_start.state",
        "default_model": "model_mm3.pt",
        "platform": "nes",
    },
    "mm4": {
        "name": "Mega Man 4 (NES)",
        "retro_game": "MegaMan4-Nes",
        "default_state": "mm4_start.state",
        "default_model": "model_mm4.pt",
        "platform": "nes",
    },
    "mm5": {
        "name": "Mega Man 5 (NES)",
        "retro_game": "MegaMan5-Nes",
        "default_state": "mm5_start.state",
        "default_model": "model_mm5.pt",
        "platform": "nes",
    },
    "mm6": {
        "name": "Mega Man 6 (NES)",
        "retro_game": "MegaMan6-Nes",
        "default_state": "mm6_start.state",
        "default_model": "model_mm6.pt",
        "platform": "nes",
    },
}

N_ACTIONS = 12
FRAME_STACK = 4
FRAME_SIZE = 84


# =============================================================================
# RED ACTOR-CRITIC (igual a los scripts de entrenamiento)
# =============================================================================
class ActorCritic(nn.Module):
    def __init__(self, n_actions=N_ACTIONS, in_ch=FRAME_STACK):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_ch, 32, 8, 4), nn.ReLU(),
            nn.Conv2d(32, 64, 4, 2), nn.ReLU(),
            nn.Conv2d(64, 64, 3, 1), nn.ReLU(),
        )
        self.fc = nn.Sequential(nn.Linear(64 * 7 * 7, 512), nn.ReLU())
        self.pi = nn.Linear(512, n_actions)
        self.v = nn.Linear(512, 1)

    def _feat(self, x):
        x = x.float() / 255.0
        x = self.conv(x)
        x = x.reshape(x.size(0), -1)
        return self.fc(x)

    def forward(self, x, mask=None):
        h = self._feat(x)
        logits = self.pi(h)
        if mask is not None:
            logits = logits.masked_fill(mask < 0.5, -1e9)
        return logits, self.v(h).squeeze(-1)

    def act(self, x, mask=None, deterministic=False):
        """Selecciona una acción. Si deterministic=True, toma la de mayor probabilidad."""
        logits, value = self.forward(x, mask)
        probs = torch.softmax(logits, dim=-1)
        if deterministic:
            action = torch.argmax(probs, dim=-1)
        else:
            dist = torch.distributions.Categorical(probs=probs)
            action = dist.sample()
        return action, value


# =============================================================================
# PREPROCESADO Y MAPEO DE ACCIONES
# =============================================================================
def _preprocess(frame):
    """Preprocesa un frame de 224x256x3 a 84x84 escala de grises."""
    if _HAS_CV2:
        g = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)
        g = cv2.resize(g, (FRAME_SIZE, FRAME_SIZE), interpolation=cv2.INTER_AREA)
        return g
    g = frame.mean(axis=2) if frame.ndim == 3 else frame
    h, w = g.shape
    yi = (np.linspace(0, h - 1, FRAME_SIZE)).astype(int)
    xi = (np.linspace(0, w - 1, FRAME_SIZE)).astype(int)
    return g[yi][:, xi].astype(np.uint8)


def _logical_to_buttons(a, platform="snes"):
    """Convierte acción lógica (0-11) a botones de gym-retro.
    El modelo siempre usa 12 acciones lógicas; solo esta capa de traducción
    se adapta al control físico.
      SNES: [B, Y, SELECT, START, UP, DOWN, LEFT, RIGHT, A, X, L, R]
      NES : [B, null, SELECT, START, UP, DOWN, LEFT, RIGHT, A]"""
    if platform == "nes":
        b = [0] * 9
        if a == 1:  b[6] = 1                   # LEFT
        elif a == 2: b[7] = 1                  # RIGHT
        elif a == 3: b[4] = 1                  # UP
        elif a == 4: b[5] = 1                  # DOWN
        elif a == 5: b[8] = 1                  # A (salto)
        elif a == 6: b[0] = 1                  # B (disparo/acción)
        elif a == 7: b[0] = 1                  # X_SHOOT -> B
        elif a == 8: b[8] = 1; b[7] = 1        # dash -> salto + derecha
        elif a == 9: pass                      # L n/a
        elif a == 10: pass                     # R n/a
        elif a == 11: b[0] = 1; b[8] = 1       # SPECIAL -> disparo + salto
        return b
    b = [0] * 12
    if a == 1:  b[6] = 1                       # LEFT
    elif a == 2: b[7] = 1                      # RIGHT
    elif a == 3: b[4] = 1                      # UP
    elif a == 4: b[5] = 1                      # DOWN
    elif a == 5: b[8] = 1                      # A (salto)
    elif a == 6: b[0] = 1                      # B (acción)
    elif a == 7: b[9] = 1                      # X (disparo)
    elif a == 8: b[1] = 1; b[7] = 1            # Y + RIGHT (dash)
    elif a == 9: b[10] = 1                     # L
    elif a == 10: b[11] = 1                    # R
    elif a == 11: b[9] = 1; b[8] = 1           # SPECIAL (X+A)
    return b


# =============================================================================
# ENTORNO DE EVALUACIÓN (sin reward shaping, solo render)
# =============================================================================
class PlayEnv:
    """Wrapper ligero sobre gym-retro para evaluación/visualización."""
    
    def __init__(self, game_id, state=None, render=True, platform="snes"):
        self.game_id = game_id
        self.state = state
        self.render_mode = render
        self.platform = platform
        self.frames = deque(maxlen=FRAME_STACK)
        
        kwargs = {"game": game_id}
        if state:
            kwargs["state"] = state
        if render:
            kwargs["render_mode"] = "human"  # Muestra ventana del emulador
        
        self.env = retro.make(**kwargs)
        
    def reset(self):
        obs = self.env.reset()
        f = _preprocess(obs)
        for _ in range(FRAME_STACK):
            self.frames.append(f)
        return np.stack(self.frames, axis=0)
    
    def step(self, action):
        buttons = _logical_to_buttons(int(action), self.platform)
        obs, reward, done, info = self.env.step(buttons)
        self.frames.append(_preprocess(obs))
        return np.stack(self.frames, axis=0), reward, done, info
    
    def close(self):
        self.env.close()


# =============================================================================
# GRABADOR DE VIDEO (opcional)
# =============================================================================
class VideoRecorder:
    """Graba frames del emulador a un archivo MP4."""
    
    def __init__(self, path, fps=60, resolution=(256, 224)):
        if not _HAS_CV2:
            print("AVISO: opencv-python no disponible. No se grabará video.")
            self.writer = None
            return
        
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        self.writer = cv2.VideoWriter(path, fourcc, fps, resolution)
        print(f"📹 Grabando video en: {path}")
    
    def write(self, frame):
        """Escribe un frame RGB al video."""
        if self.writer is not None:
            # gym-retro devuelve RGB, cv2 espera BGR
            bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
            self.writer.write(bgr)
    
    def close(self):
        if self.writer is not None:
            self.writer.release()
            print("✅ Video guardado")


# =============================================================================
# FUNCIÓN PRINCIPAL DE EVALUACIÓN
# =============================================================================
def play(game_key, model_path, state=None, episodes=1, deterministic=True,
         fps=60, record_path=None, device=None):
    """
    Ejecuta el modelo entrenado en el emulador.
    
    Args:
        game_key: clave del juego ('dkc2', 'mmx', etc.)
        model_path: ruta al modelo .pt
        state: save state opcional (None = desde inicio)
        episodes: número de episodios a jugar
        deterministic: si True, toma siempre la acción más probable
        fps: frames por segundo (controla velocidad de juego)
        record_path: si se especifica, graba video en esta ruta
        device: 'cuda' o 'cpu'
    """
    if not _HAS_RETRO:
        print("ERROR: gym-retro no está instalado.")
        print("Instala con: pip install gym-retro")
        sys.exit(1)
    
    if game_key not in GAMES:
        print(f"ERROR: juego '{game_key}' no reconocido.")
        print(f"Juegos disponibles: {', '.join(GAMES.keys())}")
        sys.exit(1)
    
    game_info = GAMES[game_key]
    state = state or game_info["default_state"]
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    
    print("=" * 72)
    print(f"  🎮 REPRODUCIENDO — {game_info['name']}")
    print(f"  modelo: {model_path}")
    print(f"  estado: {state}")
    print(f"  episodios: {episodes}")
    print(f"  determinista: {deterministic}")
    print(f"  dispositivo: {device}")
    print("=" * 72)
    
    # Cargar modelo
    if not os.path.exists(model_path):
        print(f"ERROR: modelo no encontrado: {model_path}")
        sys.exit(1)
    
    model = ActorCritic(N_ACTIONS).to(device)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()
    print(f"✅ Modelo cargado desde {model_path}")
    
    # Crear entorno
    env = PlayEnv(game_info["retro_game"], state=state, render=True,
                  platform=game_info.get("platform", "snes"))
    
    # Grabador de video (opcional)
    recorder = VideoRecorder(record_path, fps=fps) if record_path else None
    
    frame_time = 1.0 / fps
    
    for ep in range(episodes):
        obs = env.reset()
        done = False
        step_count = 0
        total_reward = 0.0
        
        print(f"\n--- Episodio {ep + 1}/{episodes} ---")
        
        while not done:
            t_start = time.time()
            
            # Inferencia
            obs_t = torch.as_tensor(obs[None], dtype=torch.float32, device=device)
            with torch.no_grad():
                action, value = model.act(obs_t, deterministic=deterministic)
            
            action = int(action.item())
            
            # Step en el entorno
            obs, reward, done, info = env.step(action)
            total_reward += reward
            step_count += 1
            
            # Grabar frame (si está habilitado)
            if recorder and hasattr(env.env, 'img'):
                recorder.write(env.env.img)
            
            # Control de velocidad (para que no vaya más rápido que el juego real)
            elapsed = time.time() - t_start
            if elapsed < frame_time:
                time.sleep(frame_time - elapsed)
        
        print(f"  Finalizado: {step_count} frames, reward total: {total_reward:.2f}")
    
    env.close()
    if recorder:
        recorder.close()
    
    print("\n✅ Evaluación completada")


# =============================================================================
# CLI
# =============================================================================
def main():
    p = argparse.ArgumentParser(
        description="Reproduce un modelo entrenado en gym-retro con visualización",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Ejemplos:
  # Jugar DKC2 con el modelo principal
  python3 play.py --game dkc2 --model model_dkc2.pt
  
  # Jugar Mega Man X desde un checkpoint de liga específico
  python3 play.py --game mmx --model league_mmx/boss_1024.pt --episodes 3
  
  # Grabar video de Super Mario World
  python3 play.py --game smw --model model_smw.pt --record video_smw.mp4
  
  # Modo no determinista (agente explora)
  python3 play.py --game dkc3 --model model_dkc3.pt --no-deterministic
  
  # Listar juegos disponibles
  python3 play.py --list-games
        """
    )
    
    p.add_argument("--game", type=str, help="ID del juego (dkc1, dkc2, dkc3, smw, mmx, mmx2, mmx3)")
    p.add_argument("--model", type=str, help="Ruta al modelo .pt (si no se especifica, usa el default del juego)")
    p.add_argument("--state", type=str, help="Save state opcional (archivo .state)")
    p.add_argument("--episodes", type=int, default=1, help="Número de episodios a jugar")
    p.add_argument("--fps", type=int, default=60, help="Frames por segundo (velocidad de juego)")
    p.add_argument("--no-deterministic", action="store_true", 
                   help="Modo no determinista (el agente muestrea acciones)")
    p.add_argument("--record", type=str, help="Grabar video en esta ruta (.mp4)")
    p.add_argument("--device", type=str, choices=["cpu", "cuda"], help="Dispositivo (auto-detecta si no se especifica)")
    p.add_argument("--list-games", action="store_true", help="Lista los juegos disponibles")
    
    args = p.parse_args()
    
    if args.list_games:
        print("Juegos disponibles:\n")
        for key, info in GAMES.items():
            print(f"  {key:<8} — {info['name']}")
            print(f"           ROM: {info['retro_game']}")
            print(f"           Modelo default: {info['default_model']}\n")
        return
    
    if not args.game:
        print("ERROR: debes especificar --game (o usar --list-games)")
        print("Ejemplo: python3 play.py --game dkc2 --model model_dkc2.pt")
        sys.exit(1)
    
    model_path = args.model or GAMES[args.game]["default_model"]
    
    play(
        game_key=args.game,
        model_path=model_path,
        state=args.state,
        episodes=args.episodes,
        deterministic=not args.no_deterministic,
        fps=args.fps,
        record_path=args.record,
        device=args.device,
    )


if __name__ == "__main__":
    main()
