# -*- coding: utf-8 -*-
"""
Generador de los 5 scripts de entrenamiento independientes.
Cada script comparte la MISMA arquitectura completa (PPO, Action Masking,
RAM Detection, Reward Shaping, Curriculum Learning, Parallel Training,
League Training, Prioritized Curriculum Scheduler) pero personalizada por juego.

Ejecuta:  python3 _generate_train_scripts.py
Produce:  train_dkc2.py, train_smw.py, train_mmx.py, train_mmx2.py, train_mmx3.py
"""
import os

OUT_DIR = os.path.dirname(os.path.abspath(__file__))

# =============================================================================
# PLANTILLA COMÚN  (tokens @@...@@ se reemplazan por juego)
# =============================================================================
TEMPLATE = r'''# -*- coding: utf-8 -*-
# =============================================================================
# @@GAME_TITLE@@  —  Entrenamiento RL independiente (gym-retro + PyTorch)
# -----------------------------------------------------------------------------
# Arquitectura COMPLETA e independiente:
#   * PPO (Proximal Policy Optimization) con Actor-Critic CNN
#   * Action Masking dependiente del estado (RAM)
#   * RAM Detection / Injection (lectura de memoria del juego)
#   * Reward Shaping especifico de @@GAME_CODE@@
#   * Curriculum Learning con etapas progresivas
#   * Parallel Training (SubprocVecEnv con N workers)
#   * League Training (pool de politicas especializadas por habilidad)
#   * Prioritized Curriculum Scheduler (rebalanceo dinamico de workers)
#
# Entrena UN modelo unico para @@GAME_TITLE@@.
#
# Uso:
#   python3 @@FILENAME@@ --timesteps 2000000 --workers 8
#   python3 @@FILENAME@@ --dry-run        # prueba la arquitectura sin la ROM
#
# Requisitos: ver requirements.txt  (gym-retro, torch, numpy, opencv-python)
# La ROM de @@GAME_TITLE@@ debe estar importada en gym-retro:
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
GAME_CODE   = "@@GAME_CODE@@"
GAME_TITLE  = "@@GAME_TITLE@@"
RETRO_GAME  = "@@RETRO_GAME@@"      # nombre de la integracion en gym-retro
DEFAULT_STATE = "@@DEFAULT_STATE@@"
PLATFORM    = "@@PLATFORM@@"        # "snes" (12 botones) o "nes" (9 botones)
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
@@RAM_CLASS@@


# =============================================================================
# SECCION 2 — ANALIZADOR DE ESTADO (Action Masking + Reward Shaping)
# =============================================================================
@@ANALYZER_CLASS@@


# =============================================================================
# SECCION 3 — CURRICULUM (etapas + habilidades especificas del juego)
# =============================================================================
# Cada etapa define: nombre, save_state, prioridad base y la habilidad
# ("skill") que entrena. La League Training usa estas skills.
STAGES = @@STAGES@@

# Habilidades de la liga (League Training). Cada una representa un "rol"
# que una politica puede especializarse en dominar.
LEAGUE_SKILLS = @@LEAGUE_SKILLS@@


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

    def __init__(self, skills, max_per_skill=3, save_dir="league_@@GAME_CODE_LOWER@@"):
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
'''


# =============================================================================
# ANALIZADORES POR JUEGO  (cuerpo de la clase StateAnalyzer)
# =============================================================================

ANALYZER_DKC2 = '''class StateAnalyzer:
    """Donkey Kong Country 2 (Diddy & Dixie).
    Habilidades clave: ca\xf1ones-barril, animal buddies (Rambi, Squawks,
    Squitter), team-up throw y patrones de boss (K. Rool)."""

    def __init__(self):
        self.in_barrel_frames = 0
        self.distance_history = deque(maxlen=120)

    def update(self, ram):
        if ram[RAM.IN_BARREL] == 0x01:
            self.in_barrel_frames += 1
        else:
            self.in_barrel_frames = 0

    def get_action_mask(self, ram):
        mask = np.ones(N_ACTIONS, dtype=np.float32)
        # Dentro de un barril-ca\xf1on solo importa disparar (A); bloquear mov.
        if ram[RAM.IN_BARREL] == 0x01:
            mask[1] = mask[2] = mask[3] = mask[4] = 0  # sin mov. direccional
            mask[8] = 0                                 # sin dash
            mask[5] = 1                                 # A = disparar barril
        # SPECIAL (team-up) solo util fuera de barril
        if ram[RAM.IN_BARREL] == 0x01:
            mask[11] = 0
        return mask

    def get_reward(self, ram, prev_ram):
        reward = 0.0
        px = ram[RAM.X_POS_LO] + ram[RAM.X_POS_HI] * 256
        ppx = prev_ram[RAM.X_POS_LO] + prev_ram[RAM.X_POS_HI] * 256
        reward += (px - ppx) * 0.1                      # progreso horizontal
        self.distance_history.append(px)
        # Perdida de vida
        if ram[RAM.LIVES] < prev_ram[RAM.LIVES]:
            reward -= 25.0
        # Da\xf1o al boss
        if ram[RAM.BOSS_HP] < prev_ram[RAM.BOSS_HP]:
            reward += 12.0
        # Bonus por golpe cuando el boss es vulnerable
        if ram[RAM.BOSS_VULNERABLE] == 0x01 and ram[RAM.BOSS_HP] < prev_ram[RAM.BOSS_HP]:
            reward += 4.0
        # Bonus por usar un barril-ca\xf1on (lanzamiento exitoso)
        if prev_ram[RAM.IN_BARREL] == 0x01 and ram[RAM.IN_BARREL] == 0x00:
            reward += 3.0
        return reward'''

RAM_DKC2 = '''    X_POS_LO, X_POS_HI = 0x0711, 0x0712
    Y_POS_LO, Y_POS_HI = 0x0715, 0x0716
    LIVES              = 0x0605
    IN_BARREL          = 0x00A0
    BARREL_ROT         = 0x08D2
    BOSS_HP            = 0x0F20
    BOSS_VULNERABLE    = 0x0F24'''

STAGES_DKC2 = '''[
    {"name": "DKC2: Pirate Panic",   "save_state": "dkc2_pirate.state",  "priority": 1.0, "skill": "movement"},
    {"name": "DKC2: Hornet Hole",    "save_state": "dkc2_hornet.state",  "priority": 1.4, "skill": "animal_buddy"},
    {"name": "DKC2: Bramble Blast",  "save_state": "dkc2_bramble.state", "priority": 2.0, "skill": "barrel_cannon"},
    {"name": "DKC2: Kleever Boss",   "save_state": "dkc2_kleever.state", "priority": 2.4, "skill": "boss"},
    {"name": "DKC2: K. Rool Final",  "save_state": "dkc2_krool.state",   "priority": 3.0, "skill": "boss"},
]'''

LEAGUE_DKC2 = '["movement", "animal_buddy", "barrel_cannon", "boss"]'


ANALYZER_SMW = '''class StateAnalyzer:
    """Super Mario World. Habilidades: capa (vuelo), Yoshi, spin-jump,
    gestion de power-ups y bosses de castillo."""

    def __init__(self):
        self.cape_fly_frames = 0

    def update(self, ram):
        if ram[RAM.CAPE_FLYING] == 0x01:
            self.cape_fly_frames += 1
        else:
            self.cape_fly_frames = 0

    def get_action_mask(self, ram):
        mask = np.ones(N_ACTIONS, dtype=np.float32)
        # Spin-jump (X_SHOOT->reutilizado como spin) solo si NO eres small
        if ram[RAM.POWERUP_STATE] == 0:
            mask[3] = 0                # sin 'up' para entrar a tuberias/volar
        # SPECIAL = montar/desmontar Yoshi solo si Yoshi presente
        if ram[RAM.YOSHI_MOUNTED] == 0x00:
            mask[11] = 0
        return mask

    def get_reward(self, ram, prev_ram):
        reward = 0.0
        px = ram[RAM.X_POS_LO] + ram[RAM.X_POS_HI] * 256
        ppx = prev_ram[RAM.X_POS_LO] + prev_ram[RAM.X_POS_HI] * 256
        reward += (px - ppx) * 0.1
        if ram[RAM.COINS] > prev_ram[RAM.COINS]:
            reward += 0.5
        if ram[RAM.POWERUP_STATE] > prev_ram[RAM.POWERUP_STATE]:
            reward += 5.0
        if ram[RAM.POWERUP_STATE] < prev_ram[RAM.POWERUP_STATE]:
            reward -= 5.0
        if ram[RAM.LIVES] < prev_ram[RAM.LIVES]:
            reward -= 25.0
        if ram[RAM.YOSHI_MOUNTED] == 0x01 and prev_ram[RAM.YOSHI_MOUNTED] == 0x00:
            reward += 8.0
        if ram[RAM.BOSS_HP] < prev_ram[RAM.BOSS_HP]:
            reward += 12.0
        # Mantener vuelo con capa es valioso
        if self.cape_fly_frames > 30:
            reward += 0.02 * self.cape_fly_frames
        return reward'''

RAM_SMW = '''    X_POS_LO, X_POS_HI = 0x0094, 0x0095
    Y_POS_LO, Y_POS_HI = 0x0096, 0x0097
    LIVES              = 0x0DBE
    COINS              = 0x0DBF
    POWERUP_STATE      = 0x0019
    YOSHI_MOUNTED      = 0x0187
    SPIN_JUMP          = 0x0071
    CAPE_FLYING        = 0x0072
    BOSS_HP            = 0x1DFB
    STAR_ACTIVE        = 0x0015'''

STAGES_SMW = '''[
    {"name": "SMW: Yoshi Island 1",  "save_state": "smw_yi1.state",    "priority": 1.0, "skill": "movement"},
    {"name": "SMW: Yoshi Island 2",  "save_state": "smw_yi2.state",    "priority": 1.1, "skill": "yoshi"},
    {"name": "SMW: Cape Flight",     "save_state": "smw_cape.state",   "priority": 1.6, "skill": "cape_flight"},
    {"name": "SMW: Donut Plains",    "save_state": "smw_donut.state",  "priority": 1.4, "skill": "powerup"},
    {"name": "SMW: Bowser Castle",   "save_state": "smw_bowser.state", "priority": 3.0, "skill": "boss"},
]'''

LEAGUE_SMW = '["movement", "yoshi", "cape_flight", "powerup", "boss"]'


ANALYZER_MMX = '''class StateAnalyzer:
    """Mega Man X (1). Habilidades: dash, wall-slide/jump, charged buster,
    piezas de armadura (Foot/Body/Helmet/Arm), sub-tanks y bosses Maverick."""

    def __init__(self):
        self.charge_frames = 0
        self.wall_slide_frames = 0

    def update(self, ram):
        self.charge_frames = ram[RAM.CHARGE_LEVEL]
        if ram[RAM.WALL_SLIDE] == 0x01:
            self.wall_slide_frames += 1
        else:
            self.wall_slide_frames = 0

    def get_action_mask(self, ram):
        mask = np.ones(N_ACTIONS, dtype=np.float32)
        # Si no se tiene la pieza de pies (Foot Parts), bloquear dash hasta tenerla
        if ram[RAM.ARMOR_PIECE] == 0x00:
            mask[8] = 0                       # dash deshabilitado
        # SPECIAL reservado para disparo cargado: solo util si hay carga
        if ram[RAM.CHARGE_LEVEL] < 1:
            mask[11] = 0
        return mask

    def get_reward(self, ram, prev_ram):
        reward = 0.0
        px = ram[RAM.X_POS_LO] + ram[RAM.X_POS_HI] * 256
        ppx = prev_ram[RAM.X_POS_LO] + prev_ram[RAM.X_POS_HI] * 256
        reward += (px - ppx) * 0.1
        if ram[RAM.HP] < prev_ram[RAM.HP]:
            reward -= 8.0
        if ram[RAM.BOSS_HP] < prev_ram[RAM.BOSS_HP]:
            reward += 10.0
        # Bonus por golpe cargado (mas da\xf1o)
        if ram[RAM.CHARGE_LEVEL] >= 2 and ram[RAM.BOSS_HP] < prev_ram[RAM.BOSS_HP] - 2:
            reward += 6.0
        # Recoger pieza de armadura
        if ram[RAM.ARMOR_PIECE] > prev_ram[RAM.ARMOR_PIECE]:
            reward += 25.0
        # Llenar sub-tank
        if ram[RAM.SUBTANK_FILL] > prev_ram[RAM.SUBTANK_FILL]:
            reward += 2.0
        # Boss vulnerable golpeado
        if ram[RAM.BOSS_VULNERABLE] == 0x01 and ram[RAM.BOSS_HP] < prev_ram[RAM.BOSS_HP]:
            reward += 3.0
        return reward'''

RAM_MMX = '''    X_POS_LO, X_POS_HI = 0x00B0, 0x00B1
    Y_POS_LO, Y_POS_HI = 0x00B4, 0x00B5
    HP                 = 0x09FF
    BOSS_HP            = 0x09FE
    WEAPON_ENERGY      = 0x09E0
    DASH_STATE         = 0x00B8
    WALL_SLIDE         = 0x00BA
    CHARGE_LEVEL       = 0x00BC
    BOSS_VULNERABLE    = 0x09FD
    ARMOR_PIECE        = 0x09E8
    SUBTANK_FILL       = 0x09EA'''

STAGES_MMX = '''[
    {"name": "MMX: Intro Highway",   "save_state": "mmx_intro.state",   "priority": 1.0, "skill": "movement"},
    {"name": "MMX: Chill Penguin",   "save_state": "mmx_chill.state",   "priority": 1.3, "skill": "boss"},
    {"name": "MMX: Storm Eagle",     "save_state": "mmx_eagle.state",   "priority": 1.4, "skill": "boss"},
    {"name": "MMX: Armor Hunt",      "save_state": "mmx_armor.state",   "priority": 1.8, "skill": "armor"},
    {"name": "MMX: Sigma Stage 1",   "save_state": "mmx_sigma1.state",  "priority": 2.2, "skill": "advanced_movement"},
    {"name": "MMX: Sigma Final",     "save_state": "mmx_sigma_f.state", "priority": 3.0, "skill": "boss"},
]'''

LEAGUE_MMX = '["movement", "advanced_movement", "armor", "boss"]'


ANALYZER_MMX2 = '''class StateAnalyzer:
    """Mega Man X2. Mecanicas exclusivas:
    - Zero Counter: contraataque si se tienen partes de Zero.
    - Shoryuken: ataque definitivo, solo con HP lleno.
    - Ride Armor: proteccion extra que limita movimientos.
    - X-Buster upgrades y X-Hunters (recuperar partes de Zero)."""

    def __init__(self):
        self.zero_parts = 0
        self.ride_armor_frames = 0

    def update(self, ram):
        self.zero_parts = bin(int(ram[RAM.ZERO_PARTS])).count("1")
        if ram[RAM.RIDE_ARMOR_ACTIVE] == 0x01:
            self.ride_armor_frames += 1
        else:
            self.ride_armor_frames = 0

    def get_action_mask(self, ram):
        mask = np.ones(N_ACTIONS, dtype=np.float32)
        # En Ride Armor: bloquear wall-slide y dash normal (el armor tiene el suyo)
        if ram[RAM.RIDE_ARMOR_ACTIVE] == 0x01:
            mask[9] = 0     # L (wall actions)
            mask[8] = 0     # dash normal
        # SPECIAL = Shoryuken: solo si esta desbloqueado y HP lleno
        if ram[RAM.SHORYUKEN_UNLOCKED] == 0x00 or ram[RAM.HP] < 0x20:
            mask[11] = 0
        # R = Zero Counter: solo si esta disponible
        if ram[RAM.ZERO_COUNTER_ACTIVE] == 0x00:
            mask[10] = 0
        return mask

    def get_reward(self, ram, prev_ram):
        reward = 0.0
        px = ram[RAM.X_POS_LO] + ram[RAM.X_POS_HI] * 256
        ppx = prev_ram[RAM.X_POS_LO] + prev_ram[RAM.X_POS_HI] * 256
        reward += (px - ppx) * 0.05
        if ram[RAM.BOSS_HP] < prev_ram[RAM.BOSS_HP]:
            reward += 10.0
        if ram[RAM.HP] < prev_ram[RAM.HP]:
            reward -= 8.0
        # Recoger una parte de Zero (X-Hunters)
        if bin(int(ram[RAM.ZERO_PARTS])).count("1") > bin(int(prev_ram[RAM.ZERO_PARTS])).count("1"):
            reward += 25.0
        # Zero Counter exitoso
        if ram[RAM.ZERO_COUNTER_ACTIVE] == 0x01 and ram[RAM.BOSS_HP] < prev_ram[RAM.BOSS_HP]:
            reward += 5.0
        # Shoryuken (da\xf1o masivo)
        if ram[RAM.SHORYUKEN_UNLOCKED] == 0x01 and ram[RAM.BOSS_HP] < prev_ram[RAM.BOSS_HP] - 5:
            reward += 15.0
        # Mejora del X-Buster
        if ram[RAM.X_BUSTER_UPGRADE] > prev_ram[RAM.X_BUSTER_UPGRADE]:
            reward += 12.0
        # Cuidar el Ride Armor
        if ram[RAM.RIDE_ARMOR_ACTIVE] == 0x01:
            dmg = int(prev_ram[RAM.RIDE_ARMOR_HP]) - int(ram[RAM.RIDE_ARMOR_HP])
            if dmg > 0:
                reward -= dmg * 0.5
        return reward'''

RAM_MMX2 = '''    X_POS_LO, X_POS_HI = 0x00B0, 0x00B1
    Y_POS_LO, Y_POS_HI = 0x00B4, 0x00B5
    HP                 = 0x09FF
    BOSS_HP            = 0x09FE
    CHARGE_LEVEL       = 0x00BC
    DASH_STATE         = 0x00B8
    WALL_SLIDE         = 0x00BA
    WEAPON_ENERGY      = 0x09E0
    ARMOR_PIECE        = 0x09E8
    # Exclusivos MMX2
    ZERO_PARTS          = 0x09EB   # bits: 0=Saber 1=Buster 2=Legs
    ZERO_COUNTER_ACTIVE = 0x00C2   # 0x01 = Zero Counter disponible
    SHORYUKEN_UNLOCKED  = 0x09EC   # 0x01 = Shoryuken desbloqueado
    X_BUSTER_UPGRADE    = 0x09ED   # nivel de mejora del Buster (0-3)
    RIDE_ARMOR_ACTIVE   = 0x00C5   # 0x01 = en Ride Armor
    RIDE_ARMOR_HP       = 0x00C6'''

STAGES_MMX2 = '''[
    {"name": "MMX2: Intro Stage",      "save_state": "mmx2_intro.state",   "priority": 1.0, "skill": "movement"},
    {"name": "MMX2: Overdrive Ostrich","save_state": "mmx2_ostrich.state", "priority": 1.3, "skill": "boss"},
    {"name": "MMX2: Wire Sponge",      "save_state": "mmx2_sponge.state",  "priority": 1.3, "skill": "boss"},
    {"name": "MMX2: Zero Parts (XHunt)","save_state": "mmx2_zero1.state",  "priority": 2.0, "skill": "zero_parts"},
    {"name": "MMX2: Shoryuken Room",   "save_state": "mmx2_shory.state",   "priority": 2.5, "skill": "shoryuken"},
    {"name": "MMX2: X-Hunter Stage",   "save_state": "mmx2_xh1.state",     "priority": 1.9, "skill": "advanced_movement"},
    {"name": "MMX2: Sigma Final",      "save_state": "mmx2_sigma.state",   "priority": 3.0, "skill": "boss"},
]'''

LEAGUE_MMX2 = '["movement", "advanced_movement", "zero_parts", "shoryuken", "boss"]'


ANALYZER_MMX3 = '''class StateAnalyzer:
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
        # Hyper Chip + da\xf1o al boss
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
        return reward'''

RAM_MMX3 = '''    X_POS_LO, X_POS_HI = 0x00B0, 0x00B1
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
    BOSS_PHASE         = 0x09FC'''

STAGES_MMX3 = '''[
    {"name": "MMX3: Intro Stage",     "save_state": "mmx3_intro.state",    "priority": 1.0, "skill": "movement"},
    {"name": "MMX3: Toxic Seahorse",  "save_state": "mmx3_seahorse.state", "priority": 1.2, "skill": "boss"},
    {"name": "MMX3: Blast Hornet",    "save_state": "mmx3_hornet.state",   "priority": 1.4, "skill": "boss"},
    {"name": "MMX3: Vile Encounter",  "save_state": "mmx3_vile.state",     "priority": 2.5, "skill": "vile"},
    {"name": "MMX3: Ride Armor Frog", "save_state": "mmx3_frog.state",     "priority": 1.8, "skill": "ride_armor"},
    {"name": "MMX3: Hyper Chip Room", "save_state": "mmx3_hyper.state",    "priority": 2.0, "skill": "hyper_chip"},
    {"name": "MMX3: Zero Playable",   "save_state": "mmx3_zero.state",     "priority": 2.2, "skill": "zero"},
    {"name": "MMX3: Doppler Stage",   "save_state": "mmx3_dopA.state",     "priority": 2.5, "skill": "advanced_movement"},
    {"name": "MMX3: Sigma Final",     "save_state": "mmx3_sigma.state",    "priority": 3.0, "skill": "boss"},
]'''

LEAGUE_MMX3 = '["movement", "advanced_movement", "ride_armor", "hyper_chip", "zero", "vile", "boss"]'


ANALYZER_DKC1 = '''class StateAnalyzer:
    """Donkey Kong Country 1 (Donkey & Diddy).
    Habilidades clave: roll-jump (rodar y saltar para cruzar huecos),
    animal buddies (Rambi, Enguarde, Expresso, Winky), barriles-canon,
    minecart, y patrones de boss (Very Gnawty, Master Necky, K. Rool)."""

    def __init__(self):
        self.in_barrel_frames = 0
        self.minecart_frames = 0
        self.distance_history = deque(maxlen=120)

    def update(self, ram):
        if ram[RAM.IN_BARREL] == 0x01:
            self.in_barrel_frames += 1
        else:
            self.in_barrel_frames = 0
        if ram[RAM.IN_MINECART] == 0x01:
            self.minecart_frames += 1
        else:
            self.minecart_frames = 0

    def get_action_mask(self, ram):
        mask = np.ones(N_ACTIONS, dtype=np.float32)
        # Dentro de un barril-canon solo importa disparar (A); bloquear mov.
        if ram[RAM.IN_BARREL] == 0x01:
            mask[1] = mask[2] = mask[3] = mask[4] = 0  # sin mov. direccional
            mask[8] = 0                                 # sin dash/roll
            mask[5] = 1                                 # A = disparar barril
            mask[11] = 0                                # sin team-up en barril
        # En minecart: solo saltar (A) y avanzar; bloquear retroceso/agacharse
        if ram[RAM.IN_MINECART] == 0x01:
            mask[1] = 0     # no izquierda
            mask[4] = 0     # no abajo
            mask[5] = 1     # salto disponible
        return mask

    def get_reward(self, ram, prev_ram):
        reward = 0.0
        px = ram[RAM.X_POS_LO] + ram[RAM.X_POS_HI] * 256
        ppx = prev_ram[RAM.X_POS_LO] + prev_ram[RAM.X_POS_HI] * 256
        reward += (px - ppx) * 0.1                      # progreso horizontal
        self.distance_history.append(px)
        # Recoger bananas
        if ram[RAM.BANANAS] > prev_ram[RAM.BANANAS]:
            reward += 0.5
        # Perdida de vida
        if ram[RAM.LIVES] < prev_ram[RAM.LIVES]:
            reward -= 25.0
        # Perder un companero (Kong activo cambia / pierde a uno)
        if ram[RAM.KONG_COUNT] < prev_ram[RAM.KONG_COUNT]:
            reward -= 10.0
        # Montar un animal buddy
        if ram[RAM.ANIMAL_BUDDY] > 0 and prev_ram[RAM.ANIMAL_BUDDY] == 0:
            reward += 8.0
        # Dano al boss
        if ram[RAM.BOSS_HP] < prev_ram[RAM.BOSS_HP]:
            reward += 12.0
        # Bonus por lanzamiento de barril exitoso
        if prev_ram[RAM.IN_BARREL] == 0x01 and ram[RAM.IN_BARREL] == 0x00:
            reward += 3.0
        # Sobrevivir tramos de minecart es valioso
        if self.minecart_frames > 0 and ram[RAM.IN_MINECART] == 0x01:
            reward += 0.05
        return reward'''

RAM_DKC1 = '''    X_POS_LO, X_POS_HI = 0x0AF9, 0x0AFA
    Y_POS_LO, Y_POS_HI = 0x0AFD, 0x0AFE
    LIVES              = 0x05F6
    BANANAS            = 0x05F4
    KONG_COUNT         = 0x0598   # numero de Kongs en juego (1 o 2)
    ANIMAL_BUDDY       = 0x0AA0   # 0=ninguno, >0 = montando un animal
    IN_BARREL          = 0x00A0
    IN_MINECART        = 0x0AB2
    BOSS_HP            = 0x0E20
    BOSS_VULNERABLE    = 0x0E24'''

STAGES_DKC1 = '''[
    {"name": "DKC1: Jungle Hijinxs",  "save_state": "dkc1_jungle.state",  "priority": 1.0, "skill": "movement"},
    {"name": "DKC1: Reptile Rumble",  "save_state": "dkc1_reptile.state", "priority": 1.3, "skill": "animal_buddy"},
    {"name": "DKC1: Mine Cart Carnage","save_state": "dkc1_minecart.state","priority": 1.8, "skill": "minecart"},
    {"name": "DKC1: Barrel Cannon Cy.","save_state": "dkc1_barrel.state",  "priority": 2.0, "skill": "barrel_cannon"},
    {"name": "DKC1: Master Necky",    "save_state": "dkc1_necky.state",   "priority": 2.4, "skill": "boss"},
    {"name": "DKC1: K. Rool Final",   "save_state": "dkc1_krool.state",   "priority": 3.0, "skill": "boss"},
]'''

LEAGUE_DKC1 = '["movement", "animal_buddy", "minecart", "barrel_cannon", "boss"]'


ANALYZER_DKC3 = '''class StateAnalyzer:
    """Donkey Kong Country 3 (Dixie & Kiddy).
    Habilidades clave: Dixie helicopter-spin (planeo), Kiddy water-skip
    (rebotar sobre el agua), team-up throw, animal buddies (Ellie, Squitter,
    Parry, Squawks), barriles-canon y bosses (Belcha, Arich, KAOS, Baron)."""

    def __init__(self):
        self.in_barrel_frames = 0
        self.helicopter_frames = 0
        self.distance_history = deque(maxlen=120)

    def update(self, ram):
        if ram[RAM.IN_BARREL] == 0x01:
            self.in_barrel_frames += 1
        else:
            self.in_barrel_frames = 0
        if ram[RAM.HELICOPTER_SPIN] == 0x01:
            self.helicopter_frames += 1
        else:
            self.helicopter_frames = 0

    def get_action_mask(self, ram):
        mask = np.ones(N_ACTIONS, dtype=np.float32)
        # Dentro de barril-canon: solo disparar
        if ram[RAM.IN_BARREL] == 0x01:
            mask[1] = mask[2] = mask[3] = mask[4] = 0
            mask[8] = 0
            mask[5] = 1
            mask[11] = 0
        # Helicopter-spin (Dixie): SPECIAL solo si Dixie es lider
        if ram[RAM.ACTIVE_KONG] != 0x00:    # 0 = Dixie
            mask[11] = 0
        # Team-up throw requiere ambos Kongs presentes
        if ram[RAM.KONG_COUNT] < 2:
            mask[6] = 0     # B (throw) deshabilitado en solitario
        return mask

    def get_reward(self, ram, prev_ram):
        reward = 0.0
        px = ram[RAM.X_POS_LO] + ram[RAM.X_POS_HI] * 256
        ppx = prev_ram[RAM.X_POS_LO] + prev_ram[RAM.X_POS_HI] * 256
        reward += (px - ppx) * 0.1
        self.distance_history.append(px)
        # Recoger bananas / bear coins
        if ram[RAM.BANANAS] > prev_ram[RAM.BANANAS]:
            reward += 0.5
        if ram[RAM.BEAR_COINS] > prev_ram[RAM.BEAR_COINS]:
            reward += 1.0
        # Perdida de vida
        if ram[RAM.LIVES] < prev_ram[RAM.LIVES]:
            reward -= 25.0
        # Perder un companero Kong
        if ram[RAM.KONG_COUNT] < prev_ram[RAM.KONG_COUNT]:
            reward -= 10.0
        # Montar un animal buddy
        if ram[RAM.ANIMAL_BUDDY] > 0 and prev_ram[RAM.ANIMAL_BUDDY] == 0:
            reward += 8.0
        # Dano al boss
        if ram[RAM.BOSS_HP] < prev_ram[RAM.BOSS_HP]:
            reward += 12.0
        if ram[RAM.BOSS_VULNERABLE] == 0x01 and ram[RAM.BOSS_HP] < prev_ram[RAM.BOSS_HP]:
            reward += 4.0
        # Bonus por lanzamiento de barril exitoso
        if prev_ram[RAM.IN_BARREL] == 0x01 and ram[RAM.IN_BARREL] == 0x00:
            reward += 3.0
        # Planeo controlado de Dixie sobre huecos (helicopter-spin)
        if self.helicopter_frames > 10:
            reward += 0.02 * self.helicopter_frames
        return reward'''

RAM_DKC3 = '''    X_POS_LO, X_POS_HI = 0x0AF9, 0x0AFA
    Y_POS_LO, Y_POS_HI = 0x0AFD, 0x0AFE
    LIVES              = 0x0599
    BANANAS            = 0x05F4
    BEAR_COINS         = 0x05F8
    KONG_COUNT         = 0x0598   # numero de Kongs (1 o 2)
    ACTIVE_KONG        = 0x08A6   # 0 = Dixie, 1 = Kiddy
    ANIMAL_BUDDY       = 0x0AA0   # 0=ninguno, >0 = montando un animal
    HELICOPTER_SPIN    = 0x0AB0   # 0x01 = Dixie planeando
    IN_BARREL          = 0x00A0
    BOSS_HP            = 0x0F20
    BOSS_VULNERABLE    = 0x0F24'''

STAGES_DKC3 = '''[
    {"name": "DKC3: Lakeside Limbo",   "save_state": "dkc3_lakeside.state", "priority": 1.0, "skill": "movement"},
    {"name": "DKC3: Doorstop Dash",    "save_state": "dkc3_doorstop.state", "priority": 1.2, "skill": "helicopter"},
    {"name": "DKC3: Tidal Trouble",    "save_state": "dkc3_tidal.state",    "priority": 1.4, "skill": "animal_buddy"},
    {"name": "DKC3: Squeals on Wheels","save_state": "dkc3_squeals.state",  "priority": 1.9, "skill": "barrel_cannon"},
    {"name": "DKC3: Belcha Boss",      "save_state": "dkc3_belcha.state",   "priority": 2.4, "skill": "boss"},
    {"name": "DKC3: KAOS / Baron Final","save_state": "dkc3_kaos.state",    "priority": 3.0, "skill": "boss"},
]'''

LEAGUE_DKC3 = '["movement", "helicopter", "animal_buddy", "barrel_cannon", "boss"]'


# =============================================================================
# KILLER INSTINCT (SNES) — juego de pelea 1v1
# =============================================================================
ANALYZER_KI = '''class StateAnalyzer:
    """Killer Instinct (SNES). Juego de pelea. En lugar de progreso
    horizontal, el objetivo es reducir la vida del rival, encadenar combos
    y ganar rounds. Se recompensa el dano infligido, los combos y ganar el
    round; se penaliza recibir dano y perder rounds."""

    def __init__(self):
        self.combo_frames = 0
        self.distance_history = deque(maxlen=120)  # historial de HP rival

    def update(self, ram):
        if ram[RAM.COMBO_COUNT] > 0:
            self.combo_frames += 1
        else:
            self.combo_frames = 0

    def get_action_mask(self, ram):
        mask = np.ones(N_ACTIONS, dtype=np.float32)
        # En un juego de pelea todas las acciones son validas casi siempre.
        # Durante el "KO/round transition" congelamos el movimiento.
        if ram[RAM.ROUND_STATE] != 0x01:   # 0x01 = combate activo
            mask[1] = mask[2] = mask[3] = mask[4] = 0
        return mask

    def get_reward(self, ram, prev_ram):
        reward = 0.0
        # Dano infligido al rival (su HP baja)
        if ram[RAM.ENEMY_HP] < prev_ram[RAM.ENEMY_HP]:
            reward += (prev_ram[RAM.ENEMY_HP] - ram[RAM.ENEMY_HP]) * 0.5
        self.distance_history.append(int(ram[RAM.ENEMY_HP]))
        # Dano recibido (nuestro HP baja)
        if ram[RAM.PLAYER_HP] < prev_ram[RAM.PLAYER_HP]:
            reward -= (prev_ram[RAM.PLAYER_HP] - ram[RAM.PLAYER_HP]) * 0.5
        # Mantener/incrementar combo
        if ram[RAM.COMBO_COUNT] > prev_ram[RAM.COMBO_COUNT]:
            reward += 3.0 + ram[RAM.COMBO_COUNT] * 0.5
        # Ganar un round
        if ram[RAM.ROUNDS_WON] > prev_ram[RAM.ROUNDS_WON]:
            reward += 50.0
        # Perder un round
        if ram[RAM.ROUNDS_LOST] > prev_ram[RAM.ROUNDS_LOST]:
            reward -= 40.0
        return reward'''

RAM_KI = '''    PLAYER_HP    = 0x1804   # vida del jugador (0-...) [verificar con scanner]
    ENEMY_HP     = 0x1904   # vida del rival
    COMBO_COUNT  = 0x1830   # contador de combo actual
    ROUNDS_WON   = 0x1850   # rounds ganados por el jugador
    ROUNDS_LOST  = 0x1950   # rounds ganados por el rival
    ROUND_STATE  = 0x1800   # 0x01 = combate activo
    PLAYER_X     = 0x1810
    ENEMY_X      = 0x1910'''

STAGES_KI = '''[
    {"name": "KI: Jago (spar)",       "save_state": "ki_jago.state",    "priority": 1.0, "skill": "neutral"},
    {"name": "KI: Combo Trials",      "save_state": "ki_combo.state",   "priority": 1.6, "skill": "combo"},
    {"name": "KI: Fulgore Duel",      "save_state": "ki_fulgore.state", "priority": 2.0, "skill": "zoning"},
    {"name": "KI: Eyedol Boss",       "save_state": "ki_eyedol.state",  "priority": 2.8, "skill": "boss"},
]'''

LEAGUE_KI = '["neutral", "combo", "zoning", "boss"]'


# =============================================================================
# BATTLETOADS (SNES) — beat 'em up con niveles de scroll variados
# =============================================================================
ANALYZER_BT = '''class StateAnalyzer:
    """Battletoads (SNES). Beat 'em up con tramos muy variados
    (peleas, Turbo Tunnel de velocidad, escalada). Se recompensa el progreso,
    derrotar enemigos y sobrevivir; se penaliza perder vidas. En tramos de
    scroll rapido (speeder-bike) el reflejo/timing es crucial."""

    def __init__(self):
        self.speeder_frames = 0
        self.distance_history = deque(maxlen=120)

    def update(self, ram):
        if ram[RAM.SPEEDER_MODE] == 0x01:
            self.speeder_frames += 1
        else:
            self.speeder_frames = 0

    def get_action_mask(self, ram):
        mask = np.ones(N_ACTIONS, dtype=np.float32)
        # En el Turbo Tunnel (speeder-bike) solo importan salto/esquivar
        # y arriba/abajo de carril; bloquear ataques que no aplican.
        if ram[RAM.SPEEDER_MODE] == 0x01:
            mask[6] = 0     # B (golpe) no aplica en la moto
            mask[7] = 0     # X (disparo) no aplica
            mask[5] = 1     # salto/esquiva disponible
        return mask

    def get_reward(self, ram, prev_ram):
        reward = 0.0
        px = ram[RAM.X_POS_LO] + ram[RAM.X_POS_HI] * 256
        ppx = prev_ram[RAM.X_POS_LO] + prev_ram[RAM.X_POS_HI] * 256
        reward += (px - ppx) * 0.1
        self.distance_history.append(px)
        # Derrotar enemigos (baja el contador de enemigos en pantalla)
        if ram[RAM.ENEMY_COUNT] < prev_ram[RAM.ENEMY_COUNT]:
            reward += 5.0
        # Perder vida
        if ram[RAM.LIVES] < prev_ram[RAM.LIVES]:
            reward -= 25.0
        # Perder HP
        if ram[RAM.PLAYER_HP] < prev_ram[RAM.PLAYER_HP]:
            reward -= 5.0
        # Sobrevivir el Turbo Tunnel es muy valioso
        if self.speeder_frames > 0 and ram[RAM.SPEEDER_MODE] == 0x01:
            reward += 0.1
        # Dano al boss
        if ram[RAM.BOSS_HP] < prev_ram[RAM.BOSS_HP]:
            reward += 12.0
        return reward'''

RAM_BT = '''    X_POS_LO, X_POS_HI = 0x0500, 0x0501   # [verificar con scanner]
    PLAYER_HP    = 0x0520
    LIVES        = 0x0530
    ENEMY_COUNT  = 0x0560   # enemigos activos en pantalla
    SPEEDER_MODE = 0x0570   # 0x01 = tramo Turbo Tunnel / speeder-bike
    BOSS_HP      = 0x05A0'''

STAGES_BT = '''[
    {"name": "BT: Ragnarok Canyon",   "save_state": "bt_ragnarok.state", "priority": 1.0, "skill": "movement"},
    {"name": "BT: Wookie Hole",       "save_state": "bt_wookie.state",   "priority": 1.4, "skill": "combat"},
    {"name": "BT: Turbo Tunnel",      "save_state": "bt_turbo.state",    "priority": 2.2, "skill": "speeder"},
    {"name": "BT: Rat Race",          "save_state": "bt_ratrace.state",  "priority": 2.0, "skill": "timing"},
    {"name": "BT: Dark Queen Boss",   "save_state": "bt_queen.state",    "priority": 2.8, "skill": "boss"},
]'''

LEAGUE_BT = '["movement", "combat", "speeder", "timing", "boss"]'


# =============================================================================
# MEGA MAN 1-6 (NES) — plataforma/accion clasica (A=salto, B=disparo)
# =============================================================================
# Nota: los NES Mega Man no tienen dash ni carga (eso llego con X en SNES).
# Las direcciones RAM aqui son valores comunes de referencia y DEBEN
# verificarse con un memory scanner por juego (la RAM del NES es 0x0000-0x07FF).
def _make_mm_nes(hp_addr, boss_hp_addr, lives_addr, xlo, xhi, weapon_addr):
    analyzer = '''class StateAnalyzer:
    """Mega Man (NES). A=salto, B=disparo. No hay dash ni carga.
    Se recompensa progreso, dano al boss, recoger armas/items y disparar
    con proposito; se penaliza perder vida/HP. El cambio de arma (SELECT en
    el juego real) se abstrae: el agente aprende a usar el disparo estandar."""

    def __init__(self):
        self.distance_history = deque(maxlen=120)

    def update(self, ram):
        pass

    def get_action_mask(self, ram):
        mask = np.ones(N_ACTIONS, dtype=np.float32)
        # El NES no tiene L/R ni un segundo boton de accion util aqui:
        # deshabilitamos las acciones logicas que no existen fisicamente.
        mask[9] = 0     # L
        mask[10] = 0    # R
        mask[8] = 0     # dash (no existe en NES Mega Man clasico)
        return mask

    def get_reward(self, ram, prev_ram):
        reward = 0.0
        px = ram[RAM.X_POS_LO] + ram[RAM.X_POS_HI] * 256
        ppx = prev_ram[RAM.X_POS_LO] + prev_ram[RAM.X_POS_HI] * 256
        reward += (px - ppx) * 0.1                      # progreso horizontal
        self.distance_history.append(px)
        # Perder vida
        if ram[RAM.LIVES] < prev_ram[RAM.LIVES]:
            reward -= 25.0
        # Perder HP
        if ram[RAM.PLAYER_HP] < prev_ram[RAM.PLAYER_HP]:
            reward -= (prev_ram[RAM.PLAYER_HP] - ram[RAM.PLAYER_HP]) * 0.3
        # Dano al boss (Robot Master / Wily)
        if ram[RAM.BOSS_HP] < prev_ram[RAM.BOSS_HP]:
            reward += 12.0
        # Conseguir un arma nueva al derrotar un Robot Master
        if ram[RAM.WEAPON] != prev_ram[RAM.WEAPON]:
            reward += 5.0
        return reward'''
    ram = ('''    X_POS_LO, X_POS_HI = %s, %s   # [verificar con scanner]
    PLAYER_HP          = %s
    BOSS_HP            = %s
    LIVES              = %s
    WEAPON             = %s''' % (xlo, xhi, hp_addr, boss_hp_addr, lives_addr, weapon_addr))
    return analyzer, ram

def _mm_stages(code, prefix):
    return ('''[
    {"name": "%s: Stage Start",     "save_state": "%s_start.state",  "priority": 1.0, "skill": "movement"},
    {"name": "%s: Mid Platforming", "save_state": "%s_mid.state",    "priority": 1.4, "skill": "platforming"},
    {"name": "%s: Robot Master",    "save_state": "%s_rm.state",     "priority": 2.2, "skill": "boss"},
    {"name": "%s: Wily Stage",      "save_state": "%s_wily.state",   "priority": 2.6, "skill": "platforming"},
    {"name": "%s: Wily Boss",       "save_state": "%s_wilyb.state",  "priority": 3.0, "skill": "boss"},
]''' % (code, prefix, code, prefix, code, prefix, code, prefix, code, prefix))

LEAGUE_MM = '["movement", "platforming", "boss"]'

# Direcciones RAM de referencia por juego (verificar con memory scanner).
# (hp, boss_hp, lives, x_lo, x_hi, weapon)
_MM_RAM = {
    "MM1": ("0x006A", "0x006B", "0x00A6", "0x0460", "0x0480", "0x006C"),
    "MM2": ("0x06C0", "0x06C1", "0x00A8", "0x0460", "0x0480", "0x00A9"),
    "MM3": ("0x00A2", "0x00A3", "0x00AE", "0x0460", "0x0480", "0x00A0"),
    "MM4": ("0x00B0", "0x00B1", "0x00A9", "0x0460", "0x0480", "0x00AF"),
    "MM5": ("0x00B0", "0x00B1", "0x00A9", "0x0460", "0x0480", "0x00AF"),
    "MM6": ("0x00A2", "0x00A3", "0x00A9", "0x0460", "0x0480", "0x00A0"),
}

ANALYZER_MM1, RAM_MM1 = _make_mm_nes(*[_MM_RAM["MM1"][i] for i in (0,1,2,3,4,5)])
ANALYZER_MM2, RAM_MM2 = _make_mm_nes(*[_MM_RAM["MM2"][i] for i in (0,1,2,3,4,5)])
ANALYZER_MM3, RAM_MM3 = _make_mm_nes(*[_MM_RAM["MM3"][i] for i in (0,1,2,3,4,5)])
ANALYZER_MM4, RAM_MM4 = _make_mm_nes(*[_MM_RAM["MM4"][i] for i in (0,1,2,3,4,5)])
ANALYZER_MM5, RAM_MM5 = _make_mm_nes(*[_MM_RAM["MM5"][i] for i in (0,1,2,3,4,5)])
ANALYZER_MM6, RAM_MM6 = _make_mm_nes(*[_MM_RAM["MM6"][i] for i in (0,1,2,3,4,5)])

STAGES_MM1 = _mm_stages("MM1", "mm1")
STAGES_MM2 = _mm_stages("MM2", "mm2")
STAGES_MM3 = _mm_stages("MM3", "mm3")
STAGES_MM4 = _mm_stages("MM4", "mm4")
STAGES_MM5 = _mm_stages("MM5", "mm5")
STAGES_MM6 = _mm_stages("MM6", "mm6")


# =============================================================================
# CONFIG POR JUEGO
# =============================================================================
GAMES = {
    "train_dkc1.py": {
        "GAME_CODE": "DKC1", "GAME_TITLE": "Donkey Kong Country", "PLATFORM": "snes",
        "RETRO_GAME": "DonkeyKongCountry-Snes", "DEFAULT_STATE": "dkc1_jungle.state",
        "RAM_CLASS": RAM_DKC1, "ANALYZER_CLASS": ANALYZER_DKC1,
        "STAGES": STAGES_DKC1, "LEAGUE_SKILLS": LEAGUE_DKC1,
    },
    "train_dkc2.py": {
        "GAME_CODE": "DKC2", "GAME_TITLE": "Donkey Kong Country 2", "PLATFORM": "snes",
        "RETRO_GAME": "DonkeyKongCountry2-Snes", "DEFAULT_STATE": "dkc2_pirate.state",
        "RAM_CLASS": RAM_DKC2, "ANALYZER_CLASS": ANALYZER_DKC2,
        "STAGES": STAGES_DKC2, "LEAGUE_SKILLS": LEAGUE_DKC2,
    },
    "train_smw.py": {
        "GAME_CODE": "SMW", "GAME_TITLE": "Super Mario World", "PLATFORM": "snes",
        "RETRO_GAME": "SuperMarioWorld-Snes", "DEFAULT_STATE": "smw_yi1.state",
        "RAM_CLASS": RAM_SMW, "ANALYZER_CLASS": ANALYZER_SMW,
        "STAGES": STAGES_SMW, "LEAGUE_SKILLS": LEAGUE_SMW,
    },
    "train_mmx.py": {
        "GAME_CODE": "MMX", "GAME_TITLE": "Mega Man X", "PLATFORM": "snes",
        "RETRO_GAME": "MegaManX-Snes", "DEFAULT_STATE": "mmx_intro.state",
        "RAM_CLASS": RAM_MMX, "ANALYZER_CLASS": ANALYZER_MMX,
        "STAGES": STAGES_MMX, "LEAGUE_SKILLS": LEAGUE_MMX,
    },
    "train_mmx2.py": {
        "GAME_CODE": "MMX2", "GAME_TITLE": "Mega Man X2", "PLATFORM": "snes",
        "RETRO_GAME": "MegaManX2-Snes", "DEFAULT_STATE": "mmx2_intro.state",
        "RAM_CLASS": RAM_MMX2, "ANALYZER_CLASS": ANALYZER_MMX2,
        "STAGES": STAGES_MMX2, "LEAGUE_SKILLS": LEAGUE_MMX2,
    },
    "train_mmx3.py": {
        "GAME_CODE": "MMX3", "GAME_TITLE": "Mega Man X3", "PLATFORM": "snes",
        "RETRO_GAME": "MegaManX3-Snes", "DEFAULT_STATE": "mmx3_intro.state",
        "RAM_CLASS": RAM_MMX3, "ANALYZER_CLASS": ANALYZER_MMX3,
        "STAGES": STAGES_MMX3, "LEAGUE_SKILLS": LEAGUE_MMX3,
    },
    "train_dkc3.py": {
        "GAME_CODE": "DKC3", "GAME_TITLE": "Donkey Kong Country 3", "PLATFORM": "snes",
        "RETRO_GAME": "DonkeyKongCountry3-Snes", "DEFAULT_STATE": "dkc3_lakeside.state",
        "RAM_CLASS": RAM_DKC3, "ANALYZER_CLASS": ANALYZER_DKC3,
        "STAGES": STAGES_DKC3, "LEAGUE_SKILLS": LEAGUE_DKC3,
    },
    # ---- Nuevos: SNES ----
    "train_ki.py": {
        "GAME_CODE": "KI", "GAME_TITLE": "Killer Instinct", "PLATFORM": "snes",
        "RETRO_GAME": "KillerInstinct-Snes", "DEFAULT_STATE": "ki_jago.state",
        "RAM_CLASS": RAM_KI, "ANALYZER_CLASS": ANALYZER_KI,
        "STAGES": STAGES_KI, "LEAGUE_SKILLS": LEAGUE_KI,
    },
    "train_battletoads.py": {
        "GAME_CODE": "BT", "GAME_TITLE": "Battletoads (SNES)", "PLATFORM": "snes",
        "RETRO_GAME": "Battletoads-Snes", "DEFAULT_STATE": "bt_ragnarok.state",
        "RAM_CLASS": RAM_BT, "ANALYZER_CLASS": ANALYZER_BT,
        "STAGES": STAGES_BT, "LEAGUE_SKILLS": LEAGUE_BT,
    },
    # ---- Nuevos: NES (Mega Man clasico 1-6) ----
    "train_mm1.py": {
        "GAME_CODE": "MM1", "GAME_TITLE": "Mega Man", "PLATFORM": "nes",
        "RETRO_GAME": "MegaMan-Nes", "DEFAULT_STATE": "mm1_start.state",
        "RAM_CLASS": RAM_MM1, "ANALYZER_CLASS": ANALYZER_MM1,
        "STAGES": STAGES_MM1, "LEAGUE_SKILLS": LEAGUE_MM,
    },
    "train_mm2.py": {
        "GAME_CODE": "MM2", "GAME_TITLE": "Mega Man 2", "PLATFORM": "nes",
        "RETRO_GAME": "MegaMan2-Nes", "DEFAULT_STATE": "mm2_start.state",
        "RAM_CLASS": RAM_MM2, "ANALYZER_CLASS": ANALYZER_MM2,
        "STAGES": STAGES_MM2, "LEAGUE_SKILLS": LEAGUE_MM,
    },
    "train_mm3.py": {
        "GAME_CODE": "MM3", "GAME_TITLE": "Mega Man 3", "PLATFORM": "nes",
        "RETRO_GAME": "MegaMan3-Nes", "DEFAULT_STATE": "mm3_start.state",
        "RAM_CLASS": RAM_MM3, "ANALYZER_CLASS": ANALYZER_MM3,
        "STAGES": STAGES_MM3, "LEAGUE_SKILLS": LEAGUE_MM,
    },
    "train_mm4.py": {
        "GAME_CODE": "MM4", "GAME_TITLE": "Mega Man 4", "PLATFORM": "nes",
        "RETRO_GAME": "MegaMan4-Nes", "DEFAULT_STATE": "mm4_start.state",
        "RAM_CLASS": RAM_MM4, "ANALYZER_CLASS": ANALYZER_MM4,
        "STAGES": STAGES_MM4, "LEAGUE_SKILLS": LEAGUE_MM,
    },
    "train_mm5.py": {
        "GAME_CODE": "MM5", "GAME_TITLE": "Mega Man 5", "PLATFORM": "nes",
        "RETRO_GAME": "MegaMan5-Nes", "DEFAULT_STATE": "mm5_start.state",
        "RAM_CLASS": RAM_MM5, "ANALYZER_CLASS": ANALYZER_MM5,
        "STAGES": STAGES_MM5, "LEAGUE_SKILLS": LEAGUE_MM,
    },
    "train_mm6.py": {
        "GAME_CODE": "MM6", "GAME_TITLE": "Mega Man 6", "PLATFORM": "nes",
        "RETRO_GAME": "MegaMan6-Nes", "DEFAULT_STATE": "mm6_start.state",
        "RAM_CLASS": RAM_MM6, "ANALYZER_CLASS": ANALYZER_MM6,
        "STAGES": STAGES_MM6, "LEAGUE_SKILLS": LEAGUE_MM,
    },
}


def build():
    for filename, cfg in GAMES.items():
        code = TEMPLATE
        code = code.replace("@@FILENAME@@", filename)
        code = code.replace("@@GAME_CODE_LOWER@@", cfg["GAME_CODE"].lower())
        for tok, val in cfg.items():
            code = code.replace("@@" + tok + "@@", val)
        path = os.path.join(OUT_DIR, filename)
        with open(path, "w", encoding="utf-8") as f:
            f.write(code)
        print(f"escrito: {path}  ({len(code.splitlines())} lineas)")


if __name__ == "__main__":
    build()
