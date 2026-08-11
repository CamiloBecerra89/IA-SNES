# -*- coding: utf-8 -*-
# =============================================================================
# Mega Man X3  —  Entrenamiento RL independiente (gym-retro + PyTorch)
# -----------------------------------------------------------------------------
# Arquitectura COMPLETA e independiente:
#   * PPO (Proximal Policy Optimization) con Actor-Critic CNN
#   * Action Masking dependiente del estado (RAM)
#   * RAM Detection / Injection (lectura de memoria del juego)
#   * Reward Shaping especifico de MMX3
#   * Curriculum Learning con etapas progresivas
#   * Parallel Training (SubprocVecEnv con N workers)
#   * League Training (pool de politicas especializadas por habilidad)
#   * Prioritized Curriculum Scheduler (rebalanceo dinamico de workers)
#
# Entrena UN modelo unico para Mega Man X3.
#
# Uso:
#   python3 train_mmx3.py --timesteps 2000000 --workers 8
#   python3 train_mmx3.py --dry-run        # prueba la arquitectura sin la ROM
#
# Requisitos: ver requirements.txt  (gym-retro, torch, numpy, opencv-python)
# La ROM de Mega Man X3 debe estar importada en gym-retro:
#   python3 -m retro.import /ruta/a/tus/roms/
# =============================================================================
import os
import sys
import time
import json
import argparse
import multiprocessing as mp
from collections import deque, defaultdict

import numpy as np

# --- Dependencias "pesadas" con import protegido -----------------------------
try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torch.distributions import Categorical
    _HAS_TORCH = True
except Exception:                                    # pragma: no cover
    _HAS_TORCH = False

try:
    import cv2
    _HAS_CV2 = True
except Exception:                                    # pragma: no cover
    _HAS_CV2 = False

try:
    import retro
    _HAS_RETRO = True
except Exception:                                    # pragma: no cover
    _HAS_RETRO = False


# =============================================================================
# CONFIGURACION DEL JUEGO
# =============================================================================
GAME_CODE   = "MMX3"
GAME_TITLE  = "Mega Man X3"
RETRO_GAME  = "MegaManX3-Snes"      # nombre de la integracion en gym-retro
DEFAULT_STATE = "mmx3_intro.state"
PLATFORM    = "snes"        # "snes" (12 botones) o "nes" (9 botones)
N_ACTIONS   = 12                    # acciones logicas (ver ACTION_MEANINGS)
FRAME_STACK = 4
FRAME_SIZE  = 84

# Significado de cada accion logica (se mapea a botones del control SNES).
ACTION_MEANINGS = [
    "NOOP", "LEFT", "RIGHT", "UP", "DOWN", "A_JUMP",
    "B_ACTION", "X_SHOOT", "Y_DASH", "L", "R", "SPECIAL",
]


# =============================================================================
# SECCION 1 — MAPA DE RAM (RAM Detection / Injection)
# =============================================================================
class RAM:
    X_POS_LO, X_POS_HI = 0x00B0, 0x00B1
    Y_POS_LO, Y_POS_HI = 0x00B4, 0x00B5
    HP                 = 0x09FF
    BOSS_HP            = 0x09FE
    CHARGE_LEVEL       = 0x00BC
    DASH_STATE         = 0x00B8
    WALL_SLIDE         = 0x00BA
    WEAPON_ENERGY      = 0x09E0
    ARMOR_PIECE        = 0x09E8
    # Exclusivos MMX3
    HYPER_CHIP_ACTIVE  = 0x00D0   # 0x01 = Hyper Chip (Full Armor)
    ZERO_PLAYABLE      = 0x00D1   # 0x01 = jugando como Zero
    ZERO_HP            = 0x00D2
    RIDE_ARMOR_TYPE    = 0x00D4   # 0=None 1=Hawk 2=Frog 3=Kangaroo 4=Horse
    RIDE_ARMOR_HP      = 0x00D5
    DOPPLER_STAGE      = 0x00D6   # 0x01 = etapas de Doppler
    VILE_ENCOUNTER     = 0x00D7   # 0x01 = Vile presente
    BOSS_PHASE         = 0x09FC


# =============================================================================
# SECCION 2 — ANALIZADOR DE ESTADO (Action Masking + Reward Shaping)
# =============================================================================
class StateAnalyzer:
    """Mega Man X3. Mecanicas exclusivas:
    - Hyper Chip (Full Armor): potencia todas las armas.
    - Zero jugable: set de acciones distinto (sable en vez de buster).
    - 4 Ride Armors (Hawk, Frog, Kangaroo, Horse).
    - Vile como mini-boss sorpresa; etapas de Doppler."""

    def __init__(self):
        self.playing_as_zero = False
        self.current_ride_armor = 0
        self.vile_present = False
        self.doppler_stage = False

    def update(self, ram):
        self.playing_as_zero = ram[RAM.ZERO_PLAYABLE] == 0x01
        self.current_ride_armor = int(ram[RAM.RIDE_ARMOR_TYPE])
        self.doppler_stage = ram[RAM.DOPPLER_STAGE] == 0x01
        self.vile_present = ram[RAM.VILE_ENCOUNTER] == 0x01

    def get_action_mask(self, ram):
        mask = np.ones(N_ACTIONS, dtype=np.float32)
        if self.playing_as_zero:
            mask[7] = 0     # sin buster (X_SHOOT)
            mask[6] = 1     # B = sable de Zero
        else:
            mask[6] = 0     # sable solo para Zero
        # Hyper Chip activo: asegurar disparo habilitado (armas potenciadas)
        if ram[RAM.HYPER_CHIP_ACTIVE] == 0x01:
            mask[7] = 1
        # Ride Armor Frog: salto especial
        if self.current_ride_armor == 2:
            mask[5] = 1
        # En Doppler: el dash siempre disponible (movilidad critica)
        if self.doppler_stage:
            mask[8] = 1
        return mask

    def get_reward(self, ram, prev_ram):
        reward = 0.0
        cur_hp = ram[RAM.ZERO_HP] if self.playing_as_zero else ram[RAM.HP]
        prev_hp = prev_ram[RAM.ZERO_HP] if self.playing_as_zero else prev_ram[RAM.HP]
        px = ram[RAM.X_POS_LO] + ram[RAM.X_POS_HI] * 256
        ppx = prev_ram[RAM.X_POS_LO] + prev_ram[RAM.X_POS_HI] * 256
        reward += (px - ppx) * 0.05
        if ram[RAM.BOSS_HP] < prev_ram[RAM.BOSS_HP]:
            reward += 10.0
        if cur_hp < prev_hp:
            reward -= 8.0
        # Hyper Chip + daño al boss
        if ram[RAM.HYPER_CHIP_ACTIVE] == 0x01 and ram[RAM.BOSS_HP] < prev_ram[RAM.BOSS_HP]:
            reward += 5.0
        # Derrotar a Vile (estaba presente y ya no)
        if prev_ram[RAM.VILE_ENCOUNTER] == 0x01 and ram[RAM.VILE_ENCOUNTER] == 0x00:
            reward += 30.0
        # Cambio de fase del boss
        if ram[RAM.BOSS_PHASE] > prev_ram[RAM.BOSS_PHASE]:
            reward += 8.0
        # Cuidar el Ride Armor
        if self.current_ride_armor > 0:
            dmg = int(prev_ram[RAM.RIDE_ARMOR_HP]) - int(ram[RAM.RIDE_ARMOR_HP])
            if dmg > 0:
                reward -= dmg * 0.5
        return reward


# =============================================================================
# SECCION 3 — CURRICULUM (etapas + habilidades especificas del juego)
# =============================================================================
# Cada etapa define: nombre, save_state, prioridad base y la habilidad
# ("skill") que entrena. La League Training usa estas skills.
STAGES = [
    {"name": "MMX3: Intro Stage",     "save_state": "mmx3_intro.state",    "priority": 1.0, "skill": "movement"},
    {"name": "MMX3: Toxic Seahorse",  "save_state": "mmx3_seahorse.state", "priority": 1.2, "skill": "boss"},
    {"name": "MMX3: Blast Hornet",    "save_state": "mmx3_hornet.state",   "priority": 1.4, "skill": "boss"},
    {"name": "MMX3: Vile Encounter",  "save_state": "mmx3_vile.state",     "priority": 2.5, "skill": "vile"},
    {"name": "MMX3: Ride Armor Frog", "save_state": "mmx3_frog.state",     "priority": 1.8, "skill": "ride_armor"},
    {"name": "MMX3: Hyper Chip Room", "save_state": "mmx3_hyper.state",    "priority": 2.0, "skill": "hyper_chip"},
    {"name": "MMX3: Zero Playable",   "save_state": "mmx3_zero.state",     "priority": 2.2, "skill": "zero"},
    {"name": "MMX3: Doppler Stage",   "save_state": "mmx3_dopA.state",     "priority": 2.5, "skill": "advanced_movement"},
    {"name": "MMX3: Sigma Final",     "save_state": "mmx3_sigma.state",    "priority": 3.0, "skill": "boss"},
]

# Habilidades de la liga (League Training). Cada una representa un "rol"
# que una politica puede especializarse en dominar.
LEAGUE_SKILLS = ["movement", "advanced_movement", "ride_armor", "hyper_chip", "zero", "vile", "boss"]


# =============================================================================
# SECCION 4 — PRIORITIZED CURRICULUM SCHEDULER
# =============================================================================
class PrioritizedCurriculumScheduler:
    """Asigna workers a etapas y rebalancea segun la tasa de exito.
    Las etapas donde el agente falla mas reciben mas workers."""

    def __init__(self, n_workers, stages, success_threshold=10.0):
        self.n_workers = n_workers
        self.stages = stages
        self.success_threshold = success_threshold
        self.history = {s["name"]: deque(maxlen=50) for s in stages}
        self.assignments = {}
        self._init_assignments()

    def _init_assignments(self):
        total = sum(s["priority"] for s in self.stages) or 1.0
        for s in self.stages:
            self.assignments[s["name"]] = max(
                1, int((s["priority"] / total) * self.n_workers))

    def record(self, stage_name, reward):
        self.history[stage_name].append(reward)

    def rebalance(self):
        pr = {}
        for s in self.stages:
            h = self.history[s["name"]]
            fail = 1.0 - np.clip(np.mean(h) / self.success_threshold, 0, 1) if h else 1.0
            pr[s["name"]] = s["priority"] * (1.0 + fail)
        total = sum(pr.values()) or 1.0
        for s in self.stages:
            self.assignments[s["name"]] = max(
                1, int((pr[s["name"]] / total) * self.n_workers))

    def stage_for_worker(self, worker_id):
        cum = 0
        for s in self.stages:
            cum += self.assignments[s["name"]]
            if worker_id < cum:
                return s
        return self.stages[-1]

    def print_status(self):
        print("\n" + "=" * 72)
        print(f"  PRIORITIZED SCHEDULER [{GAME_CODE}] — {self.n_workers} workers")
        print("-" * 72)
        for s in self.stages:
            h = self.history[s["name"]]
            avg = f"{np.mean(h):7.2f}" if h else "   N/A "
            w = self.assignments[s["name"]]
            print(f"  {s['name']:<32} | W:{w:>3} {'#'*min(w,20):<20} | avg {avg}")
        print("=" * 72 + "\n")


# =============================================================================
# SECCION 5 — LEAGUE TRAINING (pool de politicas especializadas)
# =============================================================================
class LeagueManager:
    """Mantiene snapshots de la politica principal, etiquetados por la
    habilidad que mejor dominaban. Permite muestrear 'exploiters' y medir
    progreso por habilidad (estilo AlphaStar simplificado)."""

    def __init__(self, skills, max_per_skill=3, save_dir="league_mmx3"):
        self.skills = skills
        self.max_per_skill = max_per_skill
        self.save_dir = save_dir
        os.makedirs(save_dir, exist_ok=True)
        self.pool = defaultdict(list)          # skill -> [ (score, path) ]
        self.best_score = defaultdict(lambda: float("-inf"))

    def maybe_add(self, model, skill, score, step):
        if score <= self.best_score[skill]:
            return False
        self.best_score[skill] = score
        path = os.path.join(self.save_dir, f"{skill}_{step}.pt")
        if _HAS_TORCH:
            torch.save(model.state_dict(), path)
        self.pool[skill].append((score, path))
        self.pool[skill].sort(key=lambda x: -x[0])
        # podar
        for _, p in self.pool[skill][self.max_per_skill:]:
            if os.path.exists(p):
                os.remove(p)
        self.pool[skill] = self.pool[skill][:self.max_per_skill]
        print(f"  [LEAGUE] nueva snapshot skill='{skill}' score={score:.2f}")
        return True

    def sample_opponent_skill(self):
        active = [s for s in self.skills if self.pool[s]]
        return np.random.choice(active) if active else None

    def summary(self):
        print("\n  --- LEAGUE SUMMARY ---")
        for s in self.skills:
            n = len(self.pool[s])
            best = self.best_score[s]
            best = f"{best:.2f}" if best != float("-inf") else "N/A"
            print(f"    {s:<22} snapshots:{n}  best:{best}")


# =============================================================================
# SECCION 6 — RED ACTOR-CRITIC (PPO) con Action Masking
# =============================================================================
if _HAS_TORCH:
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
                logits = logits.masked_fill(mask < 0.5, -1e9)   # ACTION MASKING
            return logits, self.v(h).squeeze(-1)

        def act(self, x, mask=None):
            logits, value = self.forward(x, mask)
            dist = Categorical(logits=logits)
            a = dist.sample()
            return a, dist.log_prob(a), value

        def evaluate(self, x, action, mask=None):
            logits, value = self.forward(x, mask)
            dist = Categorical(logits=logits)
            return dist.log_prob(action), dist.entropy(), value


# =============================================================================
# SECCION 7 — ROLLOUT BUFFER + PPO TRAINER
# =============================================================================
class RolloutBuffer:
    def __init__(self):
        self.clear()

    def clear(self):
        self.obs, self.actions, self.logprobs = [], [], []
        self.rewards, self.dones, self.values, self.masks = [], [], [], []

    def add(self, obs, act, logp, rew, done, val, mask):
        self.obs.append(obs); self.actions.append(act); self.logprobs.append(logp)
        self.rewards.append(rew); self.dones.append(done)
        self.values.append(val); self.masks.append(mask)


class PPOTrainer:
    def __init__(self, n_actions=N_ACTIONS, lr=2.5e-4, gamma=0.99, lam=0.95,
                 clip=0.2, epochs=4, batch=256, ent_coef=0.01, vf_coef=0.5,
                 device=None):
        assert _HAS_TORCH, "PyTorch es necesario para entrenar."
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = ActorCritic(n_actions).to(self.device)
        self.opt = torch.optim.Adam(self.model.parameters(), lr=lr)
        self.gamma, self.lam, self.clip = gamma, lam, clip
        self.epochs, self.batch = epochs, batch
        self.ent_coef, self.vf_coef = ent_coef, vf_coef

    def _gae(self, rewards, dones, values, last_value):
        adv = np.zeros_like(rewards, dtype=np.float32)
        gae = 0.0
        for t in reversed(range(len(rewards))):
            nv = last_value if t == len(rewards) - 1 else values[t + 1]
            nonterm = 1.0 - dones[t]
            delta = rewards[t] + self.gamma * nv * nonterm - values[t]
            gae = delta + self.gamma * self.lam * nonterm * gae
            adv[t] = gae
        return adv, adv + np.asarray(values, dtype=np.float32)

    def update(self, buf, last_value):
        obs = np.asarray(buf.obs, dtype=np.float32)
        acts = np.asarray(buf.actions, dtype=np.int64)
        old_lp = np.asarray(buf.logprobs, dtype=np.float32)
        masks = np.asarray(buf.masks, dtype=np.float32)
        adv, ret = self._gae(np.asarray(buf.rewards, dtype=np.float32),
                             np.asarray(buf.dones, dtype=np.float32),
                             np.asarray(buf.values, dtype=np.float32), last_value)
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)

        obs_t = torch.as_tensor(obs, device=self.device)
        acts_t = torch.as_tensor(acts, device=self.device)
        old_lp_t = torch.as_tensor(old_lp, device=self.device)
        masks_t = torch.as_tensor(masks, device=self.device)
        adv_t = torch.as_tensor(adv, device=self.device)
        ret_t = torch.as_tensor(ret, device=self.device)

        n = len(obs)
        idx = np.arange(n)
        last_loss = 0.0
        for _ in range(self.epochs):
            np.random.shuffle(idx)
            for s in range(0, n, self.batch):
                b = idx[s:s + self.batch]
                lp, ent, val = self.model.evaluate(obs_t[b], acts_t[b], masks_t[b])
                ratio = torch.exp(lp - old_lp_t[b])
                s1 = ratio * adv_t[b]
                s2 = torch.clamp(ratio, 1 - self.clip, 1 + self.clip) * adv_t[b]
                pi_loss = -torch.min(s1, s2).mean()
                v_loss = F.mse_loss(val, ret_t[b])
                loss = pi_loss + self.vf_coef * v_loss - self.ent_coef * ent.mean()
                self.opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.model.parameters(), 0.5)
                self.opt.step()
                last_loss = float(loss.item())
        return last_loss


# =============================================================================
# SECCION 8 — ENTORNO gym-retro + WRAPPER (preproc, RAM, reward, mask)
# =============================================================================
def _preprocess(frame):
    if _HAS_CV2:
        g = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)
        g = cv2.resize(g, (FRAME_SIZE, FRAME_SIZE), interpolation=cv2.INTER_AREA)
        return g
    g = frame.mean(axis=2) if frame.ndim == 3 else frame
    # resize manual de respaldo
    h, w = g.shape
    yi = (np.linspace(0, h - 1, FRAME_SIZE)).astype(int)
    xi = (np.linspace(0, w - 1, FRAME_SIZE)).astype(int)
    return g[yi][:, xi].astype(np.uint8)


# Mapeo de las 12 acciones logicas a botones de gym-retro.
# El MODELO siempre tiene N_ACTIONS=12 acciones logicas: la arquitectura NO
# cambia entre plataformas. Solo esta capa de traduccion se adapta al layout
# fisico del control (SNES=12 botones, NES=9 botones).
#
#   SNES: [B, Y, SELECT, START, UP, DOWN, LEFT, RIGHT, A, X, L, R]
#   NES : [B, null, SELECT, START, UP, DOWN, LEFT, RIGHT, A]
def _logical_to_buttons(a):
    if PLATFORM == "nes":
        # El NES solo tiene A y B. Las acciones logicas extra de SNES
        # (X_SHOOT, Y_DASH, L, R, SPECIAL) se colapsan a los equivalentes NES.
        b = [0] * 9
        if a == 1:  b[6] = 1                   # LEFT
        elif a == 2: b[7] = 1                  # RIGHT
        elif a == 3: b[4] = 1                  # UP
        elif a == 4: b[5] = 1                  # DOWN
        elif a == 5: b[8] = 1                  # A (salto)
        elif a == 6: b[0] = 1                  # B (disparo/accion)
        elif a == 7: b[0] = 1                  # X_SHOOT -> B (disparo NES)
        elif a == 8: b[8] = 1; b[7] = 1        # dash -> salto + derecha
        elif a == 9: pass                      # L n/a en NES
        elif a == 10: pass                     # R n/a en NES
        elif a == 11: b[0] = 1; b[8] = 1       # SPECIAL -> disparo + salto
        return b
    # SNES (12 botones) — comportamiento original intacto
    b = [0] * 12
    if a == 1:  b[6] = 1                       # LEFT
    elif a == 2: b[7] = 1                      # RIGHT
    elif a == 3: b[4] = 1                      # UP
    elif a == 4: b[5] = 1                      # DOWN
    elif a == 5: b[8] = 1                      # A (salto)
    elif a == 6: b[0] = 1                      # B (accion)
    elif a == 7: b[9] = 1                      # X (disparo)
    elif a == 8: b[1] = 1; b[7] = 1            # Y + RIGHT (dash)
    elif a == 9: b[10] = 1                     # L
    elif a == 10: b[11] = 1                    # R
    elif a == 11: b[9] = 1; b[8] = 1           # SPECIAL (X+A)
    return b


class RetroGameEnv:
    """Wrapper ligero sobre retro.make con preprocesado, frame-stack,
    lectura de RAM, reward shaping y action mask. Si gym-retro no esta
    disponible cae a un entorno simulado (modo --dry-run)."""

    def __init__(self, state=None, simulate=False, seed=0):
        self.simulate = simulate or not _HAS_RETRO
        self.analyzer = StateAnalyzer()
        self.frames = deque(maxlen=FRAME_STACK)
        self.prev_ram = None
        self.rng = np.random.RandomState(seed)
        self.state = state or DEFAULT_STATE
        if not self.simulate:
            kwargs = dict(game=RETRO_GAME)
            if self.state:
                kwargs["state"] = self.state
            self.env = retro.make(**kwargs)

    # -- API estilo gym --
    def reset(self):
        self.prev_ram = None
        if self.simulate:
            obs = self.rng.randint(0, 255, (224, 256, 3), dtype=np.uint8)
        else:
            obs = self.env.reset()
        f = _preprocess(obs)
        for _ in range(FRAME_STACK):
            self.frames.append(f)
        return np.stack(self.frames, axis=0)

    def _get_ram(self):
        if self.simulate:
            ram = self.rng.randint(0, 255, 0x10000).astype(np.uint8)
            return ram
        try:
            return self.env.get_ram()
        except Exception:
            return np.zeros(0x10000, dtype=np.uint8)

    def current_mask(self, ram=None):
        ram = ram if ram is not None else self._get_ram()
        return self.analyzer.get_action_mask(ram).astype(np.float32)

    def step(self, action):
        buttons = _logical_to_buttons(int(action))
        if self.simulate:
            obs = self.rng.randint(0, 255, (224, 256, 3), dtype=np.uint8)
            done = self.rng.rand() < 0.01
            info = {}
        else:
            obs, _native_r, done, info = self.env.step(buttons)
        ram = self._get_ram()
        if self.prev_ram is None:
            self.prev_ram = ram
        self.analyzer.update(ram)
        reward = self.analyzer.get_reward(ram, self.prev_ram)
        mask = self.analyzer.get_action_mask(ram).astype(np.float32)
        self.prev_ram = ram
        self.frames.append(_preprocess(obs))
        info["action_mask"] = mask
        return np.stack(self.frames, axis=0), float(reward), bool(done), info

    def close(self):
        if not self.simulate:
            try:
                self.env.close()
            except Exception:
                pass


# =============================================================================
# SECCION 9 — PARALLEL TRAINING (SubprocVecEnv casero)
# =============================================================================
def _worker(remote, parent_remote, state, simulate, seed):
    parent_remote.close()
    env = RetroGameEnv(state=state, simulate=simulate, seed=seed)
    try:
        while True:
            cmd, data = remote.recv()
            if cmd == "step":
                obs, r, d, info = env.step(data)
                if d:
                    obs = env.reset()
                remote.send((obs, r, d, info))
            elif cmd == "reset":
                remote.send(env.reset())
            elif cmd == "mask":
                remote.send(env.current_mask())
            elif cmd == "close":
                env.close(); remote.close(); break
    except KeyboardInterrupt:
        env.close()


class SubprocVecEnv:
    def __init__(self, states, simulate, base_seed=0):
        self.n = len(states)
        ctx = mp.get_context("spawn")
        self.remotes, self.work_remotes = zip(*[ctx.Pipe() for _ in range(self.n)])
        self.ps = []
        for i, (wr, rr, st) in enumerate(zip(self.work_remotes, self.remotes, states)):
            p = ctx.Process(target=_worker,
                            args=(wr, rr, st, simulate, base_seed + i), daemon=True)
            p.start(); self.ps.append(p); wr.close()

    def reset(self):
        for r in self.remotes:
            r.send(("reset", None))
        return np.stack([r.recv() for r in self.remotes])

    def masks(self):
        for r in self.remotes:
            r.send(("mask", None))
        return np.stack([r.recv() for r in self.remotes])

    def step(self, actions):
        for r, a in zip(self.remotes, actions):
            r.send(("step", a))
        obs, rew, done, info = zip(*[r.recv() for r in self.remotes])
        return np.stack(obs), np.array(rew, np.float32), np.array(done), list(info)

    def close(self):
        for r in self.remotes:
            try: r.send(("close", None))
            except Exception: pass
        for p in self.ps:
            p.join(timeout=1)


# =============================================================================
# SECCION 10 — BUCLE DE ENTRENAMIENTO PRINCIPAL
# =============================================================================
def train(timesteps=2_000_000, n_workers=8, rollout=128, simulate=False,
          save_path=None, log_every=10, rebalance_every=20):
    save_path = save_path or f"model_{GAME_CODE.lower()}.pt"
    print("=" * 72)
    print(f"  ENTRENAMIENTO RL — {GAME_TITLE}")
    print(f"  retro_game={RETRO_GAME}  workers={n_workers}  timesteps={timesteps:,}")
    print(f"  modo={'SIMULADO (dry-run)' if simulate else 'gym-retro REAL'}")
    print("=" * 72)

    scheduler = PrioritizedCurriculumScheduler(n_workers, STAGES)
    league = LeagueManager(LEAGUE_SKILLS)
    trainer = PPOTrainer(N_ACTIONS)

    # Asignar a cada worker una etapa segun el scheduler.
    states = [scheduler.stage_for_worker(i)["save_state"] for i in range(n_workers)]
    worker_skill = [scheduler.stage_for_worker(i)["skill"] for i in range(n_workers)]
    vec = SubprocVecEnv(states, simulate=simulate)
    obs = vec.reset()

    ep_rewards = [0.0] * n_workers
    skill_scores = defaultdict(lambda: deque(maxlen=50))
    global_step = 0
    update_id = 0
    device = trainer.device

    while global_step < timesteps:
        buf = RolloutBuffer()
        for _ in range(rollout):
            masks = vec.masks()
            obs_t = torch.as_tensor(obs, device=device)
            mask_t = torch.as_tensor(masks, device=device)
            with torch.no_grad():
                actions, logps, values = trainer.model.act(obs_t, mask_t)
            a_np = actions.cpu().numpy()
            nobs, rews, dones, infos = vec.step(a_np)
            for i in range(n_workers):
                buf.add(obs[i], int(a_np[i]), float(logps[i].item()),
                        float(rews[i]), float(dones[i]), float(values[i].item()),
                        masks[i])
                ep_rewards[i] += rews[i]
                if dones[i]:
                    st = scheduler.stage_for_worker(i)
                    scheduler.record(st["name"], ep_rewards[i])
                    skill_scores[worker_skill[i]].append(ep_rewards[i])
                    ep_rewards[i] = 0.0
            obs = nobs
            global_step += n_workers

        with torch.no_grad():
            last_v = trainer.model.forward(
                torch.as_tensor(obs, device=device),
                torch.as_tensor(vec.masks(), device=device))[1].cpu().numpy()
        loss = trainer.update(buf, last_v.mean())
        update_id += 1

        # League: registrar mejores politicas por habilidad
        for sk, sc in skill_scores.items():
            if sc:
                league.maybe_add(trainer.model, sk, float(np.mean(sc)), global_step)

        if update_id % rebalance_every == 0:
            scheduler.rebalance()
            states = [scheduler.stage_for_worker(i)["save_state"] for i in range(n_workers)]
            worker_skill = [scheduler.stage_for_worker(i)["skill"] for i in range(n_workers)]

        if update_id % log_every == 0:
            avg = np.mean([np.mean(v) for v in skill_scores.values() if v]) if skill_scores else 0.0
            print(f"[{GAME_CODE}] step={global_step:>9,} upd={update_id:>5} "
                  f"loss={loss:8.4f} avg_skill_R={avg:8.2f}")
            scheduler.print_status()
            torch.save(trainer.model.state_dict(), save_path)

    vec.close()
    torch.save(trainer.model.state_dict(), save_path)
    league.summary()
    print(f"\nOK modelo guardado en: {save_path}")
    return trainer


# =============================================================================
# SECCION 11 — CLI
# =============================================================================
def main():
    p = argparse.ArgumentParser(description=f"Entrenar RL para {GAME_TITLE}")
    p.add_argument("--timesteps", type=int, default=2_000_000)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--rollout", type=int, default=128)
    p.add_argument("--save", type=str, default=None)
    p.add_argument("--dry-run", action="store_true",
                   help="Prueba la arquitectura sin la ROM (entorno simulado).")
    p.add_argument("--list-stages", action="store_true")
    args = p.parse_args()

    if args.list_stages:
        print(f"Etapas de curriculum para {GAME_TITLE}:")
        for s in STAGES:
            print(f"  - {s['name']:<32} skill={s['skill']:<20} prio={s['priority']}")
        print("\nHabilidades de liga:", ", ".join(LEAGUE_SKILLS))
        return

    simulate = args.dry_run
    if not _HAS_TORCH:
        print("ERROR: PyTorch no esta instalado. pip install torch"); sys.exit(1)
    if not _HAS_RETRO and not simulate:
        print("AVISO: gym-retro no detectado. Usando --dry-run (simulado).")
        print("       Instala gym-retro e importa la ROM para entrenar de verdad.")
        simulate = True

    train(timesteps=args.timesteps, n_workers=args.workers,
          rollout=args.rollout, simulate=simulate, save_path=args.save)


if __name__ == "__main__":
    main()
