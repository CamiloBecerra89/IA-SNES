
# =============================================================================
# UNIVERSAL SNES AI MASTER SYSTEM — EXTENDED
# DKC2 + MMX1 + MMX2 + MMX3 + SUPER MARIO WORLD
# RAM Injection | Curriculum | Ghost Visualizer | Adaptive PPO
# =============================================================================
import numpy as np
import json, os
from collections import deque, defaultdict
from enum import IntEnum
from typing import Dict, List, Optional
import gym

# ─────────────────────────────────────────────────────────────────────────────
# SECCIÓN 1: MAPAS DE RAM
# ─────────────────────────────────────────────────────────────────────────────

class MMX_RAM:
    X_POS_LO, X_POS_HI = 0x00B0, 0x00B1
    Y_POS_LO, Y_POS_HI = 0x00B4, 0x00B5
    HP                 = 0x09FF
    BOSS_HP            = 0x09FE
    WEAPON_ENERGY      = 0x09E0
    DASH_STATE         = 0x00B8
    WALL_SLIDE         = 0x00BA
    CHARGE_LEVEL       = 0x00BC
    BOSS_VULNERABLE    = 0x09FD
    ARMOR_PIECE        = 0x09E8
    SUBTANK_FILL       = 0x09EA

class MMX2_RAM:
    X_POS_LO, X_POS_HI = 0x00B0, 0x00B1
    Y_POS_LO, Y_POS_HI = 0x00B4, 0x00B5
    HP                 = 0x09FF
    BOSS_HP            = 0x09FE
    CHARGE_LEVEL       = 0x00BC
    DASH_STATE         = 0x00B8
    WALL_SLIDE         = 0x00BA
    WEAPON_ENERGY      = 0x09E0
    ARMOR_PIECE        = 0x09E8
    # Exclusivos MMX2
    ZERO_PARTS         = 0x09EB  # Bits: 0=Saber, 1=Buster, 2=Legs
    ZERO_COUNTER_ACTIVE= 0x00C2  # 0x01 = Zero Counter disponible
    SHORYUKEN_UNLOCKED = 0x09EC  # 0x01 = Shoryuken desbloqueado
    X_BUSTER_UPGRADE   = 0x09ED  # Nivel de mejora del Buster (0-3)
    RIDE_ARMOR_ACTIVE  = 0x00C5  # 0x01 = En Ride Armor
    RIDE_ARMOR_HP      = 0x00C6  # Vida del Ride Armor

class MMX3_RAM:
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
    HYPER_CHIP_ACTIVE  = 0x00D0  # 0x01 = Hyper Chip equipado (Full Armor)
    ZERO_PLAYABLE      = 0x00D1  # 0x01 = Jugando como Zero
    ZERO_HP            = 0x00D2  # Vida de Zero
    RIDE_ARMOR_TYPE    = 0x00D4  # 0=Ninguno, 1=Hawk, 2=Frog, 3=Kangaroo, 4=Horse
    RIDE_ARMOR_HP      = 0x00D5
    DOPPLER_STAGE      = 0x00D6  # 0x01 = En etapas de Doppler
    VILE_ENCOUNTER     = 0x00D7  # 0x01 = Vile presente en el nivel
    BOSS_PHASE         = 0x09FC  # Fase del boss actual

class SMW_RAM:
    X_POS_LO, X_POS_HI = 0x0094, 0x0095
    Y_POS_LO, Y_POS_HI = 0x0096, 0x0097
    LIVES              = 0x0DBE
    COINS              = 0x0DBF
    POWERUP_STATE      = 0x0019
    YOSHI_MOUNTED      = 0x0187
    SPIN_JUMP          = 0x0071
    CAPE_FLYING        = 0x0072
    BOSS_HP            = 0x1DFB
    STAR_ACTIVE        = 0x0015

class DKC2_RAM:
    X_POS_LO, X_POS_HI = 0x0711, 0x0712
    Y_POS_LO, Y_POS_HI = 0x0715, 0x0716
    LIVES              = 0x0605
    IN_BARREL          = 0x00A0
    BARREL_ROT         = 0x08D2
    BOSS_HP            = 0x0F20
    BOSS_VULNERABLE    = 0x0F24

# ─────────────────────────────────────────────────────────────────────────────
# SECCIÓN 2: ANALIZADORES DE ESTADO
# ─────────────────────────────────────────────────────────────────────────────

class MMX2StateAnalyzer:
    """
    Mega Man X2:
    - Zero Counter: Si el boss ataca y X tiene partes de Zero, puede contraatacar.
    - Shoryuken: El movimiento más poderoso del juego. Solo funciona con HP lleno.
    - Ride Armor: Protección extra pero limita los movimientos.
    """
    def __init__(self):
        self.zero_parts_collected = 0
        self.shoryuken_attempts = 0
        self.ride_armor_history = deque(maxlen=30)

    def update(self, ram):
        self.zero_parts_collected = bin(ram[MMX2_RAM.ZERO_PARTS]).count("1")
        self.ride_armor_history.append(ram[MMX2_RAM.RIDE_ARMOR_ACTIVE])

    def get_action_mask(self, ram):
        mask = np.ones(12)
        # En Ride Armor: bloquear wall slide y dash normal
        if ram[MMX2_RAM.RIDE_ARMOR_ACTIVE] == 0x01:
            mask[7] = 0  # Bloquear Wall Slide
            mask[8] = 0  # Bloquear Dash (el armor tiene su propio dash)
        # Si no tiene Shoryuken desbloqueado, bloquear input especial
        if ram[MMX2_RAM.SHORYUKEN_UNLOCKED] == 0x00:
            mask[11] = 0
        # Si Zero Counter no está disponible, bloquear
        if ram[MMX2_RAM.ZERO_COUNTER_ACTIVE] == 0x00:
            mask[10] = 0
        return mask

    def get_reward(self, ram, prev_ram):
        reward = 0
        # Daño al boss
        if ram[MMX2_RAM.BOSS_HP] < prev_ram[MMX2_RAM.BOSS_HP]:
            reward += 10.0
        # Daño recibido
        if ram[MMX2_RAM.HP] < prev_ram[MMX2_RAM.HP]:
            reward -= 8.0
        # Bonus por recoger parte de Zero
        if bin(ram[MMX2_RAM.ZERO_PARTS]).count("1") > bin(prev_ram[MMX2_RAM.ZERO_PARTS]).count("1"):
            reward += 25.0
            print("  ⚡ Parte de Zero recolectada!")
        # Bonus por usar Zero Counter exitosamente
        if ram[MMX2_RAM.ZERO_COUNTER_ACTIVE] == 0x01 and ram[MMX2_RAM.BOSS_HP] < prev_ram[MMX2_RAM.BOSS_HP]:
            reward += 5.0
        # Bonus por Shoryuken (daño masivo)
        if ram[MMX2_RAM.SHORYUKEN_UNLOCKED] == 0x01 and ram[MMX2_RAM.BOSS_HP] < prev_ram[MMX2_RAM.BOSS_HP] - 5:
            reward += 15.0
        # Gestión del Ride Armor
        if ram[MMX2_RAM.RIDE_ARMOR_ACTIVE] == 0x01:
            armor_dmg = prev_ram[MMX2_RAM.RIDE_ARMOR_HP] - ram[MMX2_RAM.RIDE_ARMOR_HP]
            if armor_dmg > 0:
                reward -= armor_dmg * 0.5  # Penalizar daño al armor
        return reward


class MMX3StateAnalyzer:
    """
    Mega Man X3:
    - Hyper Chip: Potencia todas las armas al máximo. Solo disponible con Full Armor.
    - Zero Playable: Puedes cambiar a Zero con su sable. Diferente set de acciones.
    - Ride Armors: 4 tipos distintos con habilidades únicas.
    - Vile: Aparece en ciertos niveles como mini-boss sorpresa.
    """
    def __init__(self):
        self.playing_as_zero = False
        self.current_ride_armor = 0
        self.vile_encounters = 0
        self.doppler_stage = False

    def update(self, ram):
        self.playing_as_zero = ram[MMX3_RAM.ZERO_PLAYABLE] == 0x01
        self.current_ride_armor = ram[MMX3_RAM.RIDE_ARMOR_TYPE]
        self.doppler_stage = ram[MMX3_RAM.DOPPLER_STAGE] == 0x01
        if ram[MMX3_RAM.VILE_ENCOUNTER] == 0x01:
            self.vile_encounters += 1

    def get_action_mask(self, ram):
        mask = np.ones(12)
        # Si juega como Zero: bloquear disparo de buster, habilitar sable
        if self.playing_as_zero:
            mask[5] = 0   # Bloquear Buster
            mask[6] = 1   # Habilitar Sable
        else:
            mask[6] = 0   # Bloquear Sable (solo Zero)
        # Hyper Chip: si está activo, todas las armas están potenciadas
        # No necesitamos bloquear nada, pero sí priorizar disparo
        if ram[MMX3_RAM.HYPER_CHIP_ACTIVE] == 0x01:
            mask[5] = 1   # Asegurar que disparo está habilitado
        # Ride Armor tipo Frog: habilitar salto especial
        if self.current_ride_armor == 2:  # Frog Armor
            mask[9] = 1   # Salto de rana
        # En etapas de Doppler: priorizar movimiento rápido
        if self.doppler_stage:
            mask[8] = 1   # Dash siempre disponible
        return mask

    def get_reward(self, ram, prev_ram):
        reward = 0
        # Seleccionar HP correcto según personaje activo
        current_hp = ram[MMX3_RAM.ZERO_HP] if self.playing_as_zero else ram[MMX3_RAM.HP]
        prev_hp = prev_ram[MMX3_RAM.ZERO_HP] if self.playing_as_zero else prev_ram[MMX3_RAM.HP]
        # Daño al boss
        if ram[MMX3_RAM.BOSS_HP] < prev_ram[MMX3_RAM.BOSS_HP]:
            reward += 10.0
        # Daño recibido
        if current_hp < prev_hp:
            reward -= 8.0
        # Bonus por Hyper Chip activo + daño al boss
        if ram[MMX3_RAM.HYPER_CHIP_ACTIVE] == 0x01 and ram[MMX3_RAM.BOSS_HP] < prev_ram[MMX3_RAM.BOSS_HP]:
            reward += 5.0
        # Bonus por derrotar a Vile
        if self.vile_encounters > 0 and ram[MMX3_RAM.VILE_ENCOUNTER] == 0x00:
            reward += 30.0
            self.vile_encounters = 0
            print("  🔥 Vile derrotado!")
        # Gestión del Ride Armor
        if self.current_ride_armor > 0:
            armor_dmg = prev_ram[MMX3_RAM.RIDE_ARMOR_HP] - ram[MMX3_RAM.RIDE_ARMOR_HP]
            if armor_dmg > 0:
                reward -= armor_dmg * 0.5
        # Bonus por cambio de fase del boss
        if ram[MMX3_RAM.BOSS_PHASE] > prev_ram[MMX3_RAM.BOSS_PHASE]:
            reward += 8.0
        return reward


class SMWStateAnalyzer:
    def __init__(self):
        self.cape_spin_count = 0

    def update(self, ram):
        if ram[SMW_RAM.CAPE_FLYING] == 0x01:
            self.cape_spin_count += 1
        else:
            self.cape_spin_count = 0

    def get_action_mask(self, ram):
        mask = np.ones(12)
        if ram[SMW_RAM.POWERUP_STATE] == 0:
            mask[3] = 0
        if ram[SMW_RAM.YOSHI_MOUNTED] == 0x00:
            mask[9] = 0
        return mask

    def get_reward(self, ram, prev_ram):
        reward = 0
        px = ram[SMW_RAM.X_POS_LO] + ram[SMW_RAM.X_POS_HI] * 256
        ppx = prev_ram[SMW_RAM.X_POS_LO] + prev_ram[SMW_RAM.X_POS_HI] * 256
        reward += (px - ppx) * 0.1
        if ram[SMW_RAM.COINS] > prev_ram[SMW_RAM.COINS]:
            reward += 0.5
        if ram[SMW_RAM.POWERUP_STATE] > prev_ram[SMW_RAM.POWERUP_STATE]:
            reward += 5.0
        if ram[SMW_RAM.YOSHI_MOUNTED] == 0x01 and prev_ram[SMW_RAM.YOSHI_MOUNTED] == 0x00:
            reward += 8.0
        if self.cape_spin_count > 30:
            reward += 0.02 * self.cape_spin_count
        return reward


# ─────────────────────────────────────────────────────────────────────────────
# SECCIÓN 3: CURRICULUM STAGES
# ─────────────────────────────────────────────────────────────────────────────

MMX2_STAGES = [
    {"name": "MMX2: Intro Stage",        "save_state": "mmx2_intro.state",    "priority": 1.0},
    {"name": "MMX2: Overdrive Ostrich",  "save_state": "mmx2_ostrich.state",  "priority": 1.2},
    {"name": "MMX2: Wire Sponge",        "save_state": "mmx2_sponge.state",   "priority": 1.3},
    {"name": "MMX2: Zero Part 1",        "save_state": "mmx2_zero1.state",    "priority": 2.0},
    {"name": "MMX2: Zero Part 2",        "save_state": "mmx2_zero2.state",    "priority": 2.0},
    {"name": "MMX2: Zero Part 3",        "save_state": "mmx2_zero3.state",    "priority": 2.0},
    {"name": "MMX2: Shoryuken Room",     "save_state": "mmx2_shory.state",    "priority": 2.5},
    {"name": "MMX2: X-Hunter Stage 1",   "save_state": "mmx2_xh1.state",      "priority": 1.8},
    {"name": "MMX2: Sigma Final",        "save_state": "mmx2_sigma.state",    "priority": 3.0},
]

MMX3_STAGES = [
    {"name": "MMX3: Intro Stage",        "save_state": "mmx3_intro.state",    "priority": 1.0},
    {"name": "MMX3: Toxic Seahorse",     "save_state": "mmx3_seahorse.state", "priority": 1.2},
    {"name": "MMX3: Blast Hornet",       "save_state": "mmx3_hornet.state",   "priority": 1.5},
    {"name": "MMX3: Vile Encounter",     "save_state": "mmx3_vile.state",     "priority": 2.5},
    {"name": "MMX3: Ride Armor Hawk",    "save_state": "mmx3_hawk.state",     "priority": 1.8},
    {"name": "MMX3: Ride Armor Frog",    "save_state": "mmx3_frog.state",     "priority": 1.8},
    {"name": "MMX3: Hyper Chip Room",    "save_state": "mmx3_hyper.state",    "priority": 2.0},
    {"name": "MMX3: Zero Playable",      "save_state": "mmx3_zero.state",     "priority": 2.2},
    {"name": "MMX3: Doppler Stage A",    "save_state": "mmx3_dopA.state",     "priority": 2.5},
    {"name": "MMX3: Doppler Stage B",    "save_state": "mmx3_dopB.state",     "priority": 2.5},
    {"name": "MMX3: Sigma Final",        "save_state": "mmx3_sigma.state",    "priority": 3.0},
]

MMX1_STAGES = [
    {"name": "MMX1: Intro Stage",        "save_state": "mmx_intro.state",     "priority": 1.0},
    {"name": "MMX1: Chill Penguin",      "save_state": "mmx_chill.state",     "priority": 1.2},
    {"name": "MMX1: Sigma Stage 1",      "save_state": "mmx_sigma1.state",    "priority": 2.0},
    {"name": "MMX1: Sigma Final",        "save_state": "mmx_sigma_f.state",   "priority": 3.0},
]

SMW_STAGES = [
    {"name": "SMW: Yoshi Island 1",      "save_state": "smw_yi1.state",       "priority": 1.0},
    {"name": "SMW: Cape Flight",         "save_state": "smw_cape.state",      "priority": 1.5},
    {"name": "SMW: Bowser Castle",       "save_state": "smw_bowser.state",    "priority": 2.5},
]

DKC2_STAGES = [
    {"name": "DKC2: Bramble Blast",      "save_state": "dkc2_bramble.state",  "priority": 2.0},
    {"name": "DKC2: Hornet Hole",        "save_state": "dkc2_hornet.state",   "priority": 1.8},
    {"name": "DKC2: K. Rool",            "save_state": "dkc2_krool.state",    "priority": 3.0},
]

# ─────────────────────────────────────────────────────────────────────────────
# SECCIÓN 4: GHOST RECORDER UNIVERSAL
# ─────────────────────────────────────────────────────────────────────────────

class UniversalGhostRecorder:
    def __init__(self):
        self.vault = {}
        self.best_rewards = defaultdict(lambda: float("-inf"))

    def update(self, game, stage_name, trajectory, total_reward):
        key = f"{game}::{stage_name}"
        if total_reward > self.best_rewards[key]:
            self.best_rewards[key] = total_reward
            self.vault[key] = {
                "trajectory": trajectory[-100:],
                "reward": total_reward,
                "game": game,
                "stage": stage_name
            }
            print(f"  👻 Nuevo Fantasma [{game}] {stage_name}: {total_reward:.2f}")

    def get_ghost(self, game, stage_name):
        return self.vault.get(f"{game}::{stage_name}", None)

    def save(self, path="ghost_vault.json"):
        serializable = {}
        for k, v in self.vault.items():
            serializable[k] = {
                "reward": v["reward"],
                "game": v["game"],
                "stage": v["stage"],
                "trajectory_len": len(v["trajectory"])
            }
        with open(path, "w") as f:
            json.dump(serializable, f, indent=2)
        print(f"  💾 Ghost Vault guardado: {path}")

# ─────────────────────────────────────────────────────────────────────────────
# SECCIÓN 5: SCHEDULER UNIVERSAL (5 JUEGOS)
# ─────────────────────────────────────────────────────────────────────────────

class UniversalScheduler:
    def __init__(self, n_workers=48):
        self.n_workers = n_workers
        self.all_stages = (
            [{"game": "DKC2", **s} for s in DKC2_STAGES]  +
            [{"game": "MMX1", **s} for s in MMX1_STAGES]  +
            [{"game": "MMX2", **s} for s in MMX2_STAGES]  +
            [{"game": "MMX3", **s} for s in MMX3_STAGES]  +
            [{"game": "SMW",  **s} for s in SMW_STAGES]
        )
        self.history = {s["name"]: deque(maxlen=50) for s in self.all_stages}
        self.assignments = {}
        self._init_assignments()

    def _init_assignments(self):
        total_priority = sum(s["priority"] for s in self.all_stages)
        for s in self.all_stages:
            self.assignments[s["name"]] = max(
                1, int((s["priority"] / total_priority) * self.n_workers)
            )

    def record(self, stage_name, reward):
        self.history[stage_name].append(reward)

    def rebalance(self):
        priorities = {}
        for s in self.all_stages:
            hist = self.history[s["name"]]
            base_priority = s["priority"]
            fail_rate = 1.0 - np.clip(np.mean(hist) / 10.0, 0, 1) if hist else 1.0
            priorities[s["name"]] = base_priority * (1.0 + fail_rate)
        total = sum(priorities.values()) or 1
        for s in self.all_stages:
            self.assignments[s["name"]] = max(
                1, int((priorities[s["name"]] / total) * self.n_workers)
            )

    def get_stage(self, worker_id):
        cumulative = 0
        for s in self.all_stages:
            cumulative += self.assignments[s["name"]]
            if worker_id < cumulative:
                return s
        return self.all_stages[-1]

    def print_status(self):
        games = ["DKC2", "MMX1", "MMX2", "MMX3", "SMW"]
        print(f"\n{'='*70}")
        print(f"  UNIVERSAL SCHEDULER — {self.n_workers} Workers | 5 Juegos")
        print(f"{'─'*70}")
        for game in games:
            stages = [s for s in self.all_stages if s["game"] == game]
            total_workers = sum(self.assignments[s["name"]] for s in stages)
            avg_rewards = []
            for s in stages:
                h = self.history[s["name"]]
                if h: avg_rewards.append(np.mean(h))
            avg = f"{np.mean(avg_rewards):.2f}" if avg_rewards else "N/A"
            bar = "█" * total_workers
            print(f"  {game:<6} | Workers: {total_workers:>3} {bar:<20} | Avg Reward: {avg}")
        print(f"{'='*70}\n")

# ─────────────────────────────────────────────────────────────────────────────
# SECCIÓN 6: ENTORNO MAESTRO UNIVERSAL
# ─────────────────────────────────────────────────────────────────────────────

class UniversalSNESEnv(gym.Wrapper):
    def __init__(self, env, game, scheduler, ghost_recorder):
        super().__init__(env)
        self.game = game
        self.scheduler = scheduler
        self.ghost_recorder = ghost_recorder
        self.prev_ram = None
        self.trajectory = []
        self.total_reward = 0
        self.analyzer = {
            "DKC2": None,
            "MMX1": None,
            "MMX2": MMX2StateAnalyzer(),
            "MMX3": MMX3StateAnalyzer(),
            "SMW":  SMWStateAnalyzer()
        }[game]

    def reset(self, **kwargs):
        obs = self.env.reset(**kwargs)
        self.prev_ram = None
        self.trajectory = []
        self.total_reward = 0
        return obs

    def step(self, action):
        obs, _, done, info = self.env.step(action)
        ram = info.get("ram", np.zeros(0x10000))
        if self.prev_ram is None:
            self.prev_ram = ram
        if self.analyzer:
            self.analyzer.update(ram)
        reward = self._compute_reward(ram)
        self.total_reward += reward
        self.trajectory.append(obs)
        mask = self._get_mask(ram)
        info["action_mask"] = mask
        if done:
            stage = self.scheduler.get_stage(0)
            self.ghost_recorder.update(
                self.game, stage["name"],
                self.trajectory, self.total_reward
            )
            self.scheduler.record(stage["name"], self.total_reward)
        self.prev_ram = ram
        return obs, reward, done, info

    def _compute_reward(self, ram):
        if self.analyzer:
            return self.analyzer.get_reward(ram, self.prev_ram)
        # DKC2 / MMX1 básico
        if self.game == "DKC2":
            px = ram[DKC2_RAM.X_POS_LO] + ram[DKC2_RAM.X_POS_HI] * 256
            ppx = self.prev_ram[DKC2_RAM.X_POS_LO] + self.prev_ram[DKC2_RAM.X_POS_HI] * 256
        else:
            px = ram[MMX_RAM.X_POS_LO] + ram[MMX_RAM.X_POS_HI] * 256
            ppx = self.prev_ram[MMX_RAM.X_POS_LO] + self.prev_ram[MMX_RAM.X_POS_HI] * 256
        return (px - ppx) * 0.1

    def _get_mask(self, ram):
        if self.analyzer:
            return self.analyzer.get_action_mask(ram)
        return np.ones(12)

# ─────────────────────────────────────────────────────────────────────────────
# SECCIÓN 7: BUCLE DE ENTRENAMIENTO MAESTRO
# ─────────────────────────────────────────────────────────────────────────────

def train_universal(total_episodes=1_000_000, n_workers=48):
    scheduler = UniversalScheduler(n_workers=n_workers)
    ghost_recorder = UniversalGhostRecorder()

    print("=" * 70)
    print("  🚀 UNIVERSAL SNES AI MASTER SYSTEM — EXTENDED")
    print("  Juegos: DKC2 | MMX1 | MMX2 | MMX3 | SMW")
    print(f"  Workers: {n_workers} | Episodios: {total_episodes:,}")
    print("=" * 70)

    for episode in range(total_episodes):
        worker_id = episode % n_workers
        stage = scheduler.get_stage(worker_id)

        # Simular episodio (reemplazar con env real de gym-retro)
        reward = np.random.uniform(-5, 15) * stage["priority"]
        scheduler.record(stage["name"], reward)

        if episode % 1000 == 0 and episode > 0:
            scheduler.rebalance()
            scheduler.print_status()

    ghost_recorder.save("ghost_vault.json")
    print("\n✅ Entrenamiento completado.")
    return scheduler, ghost_recorder

if __name__ == "__main__":
    scheduler, ghost = train_universal(total_episodes=5000, n_workers=48)
