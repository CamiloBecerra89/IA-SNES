# 🎮 Guía: Mega Man X4, X5, X6 (PlayStation) con gym-retro

## ⚠️ Lo primero: NO son juegos de SNES

| Juego | Plataforma real | ¿Encaja en los scripts SNES de este repo? |
|---|---|---|
| Mega Man X1 / X2 / X3 | **SNES** | ✅ Sí (`train_mmx.py`, `train_mmx2.py`, `train_mmx3.py`) |
| **Mega Man X4** | **PlayStation (PSX)** | ❌ No directamente |
| **Mega Man X5** | **PlayStation (PSX)** | ❌ No directamente |
| **Mega Man X6** | **PlayStation (PSX)** | ❌ No directamente |

Los scripts `train_*.py` están construidos para la **arquitectura SNES**:
`retro.make(game="...-Snes")`, mapas de RAM de 16-bit (`0x0000`–`0xFFFF`) y un
core de emulación SNES. **X4/X5/X6 corren en PlayStation**, que tiene otra CPU
(MIPS R3000), 2 MB de RAM, gráficos 3D/2.5D y un core de emulación distinto. Por
eso **no se incluye un script SNES para ellos**: forzarlos rompería el mapeo de
RAM y la configuración de retro.

El usuario pidió **"mantener la arquitectura actual" (SNES)**, así que la
decisión de diseño es: **scripts SNES para X1–X3** + esta guía para portar la
**misma lógica** (PPO, masking, curriculum, liga, scheduler) a PSX cuando se
desee. Toda la arquitectura de IA es **reutilizable**; lo único que cambia es la
**capa de emulación y el mapa de memoria**.

---

## ✅ ¿Puede gym-retro emular PlayStation?

**Parcialmente.** El paquete `gym-retro` oficial **no trae** un core de
PlayStation por defecto (sus cores estables son SNES, Genesis, NES, GB, etc.).
Hay dos caminos realistas:

### Opción A — Core PSX vía libretro/Beetle PSX (avanzado)
gym-retro usa cores **libretro**. Existe `mednafen_psx` / `beetle-psx`, pero
integrarlo en gym-retro requiere compilar/registrar el core y crear una
**integración custom** (no es soportado "out of the box" y puede ser inestable).

### Opción B (RECOMENDADA) — Usar un entorno PSX distinto y reutilizar la IA
Mantén **toda** la arquitectura de estos scripts (PPO, Action Masking,
Reward Shaping, Curriculum, League, Scheduler) y **sustituye solo la capa de
entorno** por un emulador PSX con scripting de memoria, por ejemplo:

- **PCSX-Redux** (tiene API de Lua/gRPC para leer RAM y enviar inputs).
- **BizHawk** (core Octoshock/Nymashock + Lua API; muy usado para TAS/RL).
- **DuckStation** (debugger de memoria; integrable vía sockets).

La idea: crear un wrapper `RetroGameEnv`-equivalente que hable con el emulador
PSX en vez de `retro.make(...)`. El resto del script (secciones 4–11) **no
cambia**.

---

## 🔧 Cómo adaptar (paso a paso)

Partiendo de cualquier `train_mmx*.py` como base:

### 1) Cambiar la capa de emulación (SECCIÓN 8)
Reemplaza el cuerpo de `RetroGameEnv` para que, en vez de `retro.make`, se
conecte a tu emulador PSX. Necesitas tres operaciones:
- `reset()` → cargar un save state PSX.
- `step(buttons)` → enviar inputs del DualShock y avanzar 1 frame.
- `get_ram()` → leer los 2 MB de RAM principal del PSX.

```python
# Pseudocódigo del wrapper PSX (Opción B con BizHawk/PCSX-Redux vía socket)
class PSXGameEnv:
    def __init__(self, state, host="127.0.0.1", port=9999):
        self.sock = connect(host, port)      # API Lua/gRPC del emulador
        self.load_state(state)
    def get_ram(self):
        return read_main_ram(self.sock)      # bytearray de 0x200000 (2 MB)
    def step(self, buttons):
        send_input(self.sock, buttons)       # mapea a botones DualShock
        advance_frame(self.sock)
        return screenshot(self.sock), 0, self.is_done(), {}
```

### 2) Reescribir el mapa de RAM (SECCIÓN 1)
Las direcciones SNES (`0x09FF`, etc.) **no sirven** en PSX. La RAM PSX va de
`0x000000` a `0x1FFFFF`. Debes encontrar las direcciones con un buscador de
memoria (Cheat Engine sobre el emulador, o el RAM Search de BizHawk):

```python
class RAM:                       # ejemplo X4 (direcciones a DESCUBRIR tú mismo)
    X_POS      = 0x141924        # placeholder — usar RAM search
    HP         = 0x172DF8        # placeholder
    BOSS_HP    = 0x1729A4        # placeholder
    WEAPON     = 0x172E00        # placeholder
    # X5/X6 tienen además: partes de armadura, modo Zero, Nightmare (X6), etc.
```

> **Importante:** nadie debe inventar estas direcciones. Localízalas con RAM
> search jugando y observando qué bytes cambian (HP al recibir daño, posición al
> moverse, etc.). Hay tablas comunitarias (TASVideos, foros de speedrun) que
> publican mapas de RAM de X4/X5/X6.

### 3) Definir mecánicas específicas en `StateAnalyzer` (SECCIÓN 2)
Adapta `get_action_mask` y `get_reward` a cada juego:

- **X4** — Elegir **X o Zero** desde el inicio (sets de acción distintos: buster
  vs. Z-Saber con combos aéreos). Reward por combos de saber y por dash aéreo.
- **X5** — Sistema de **enigma/Eurasia (cuenta atrás)**, **niveles de armadura
  Falcon/Gaea**, y "partes" mejorables. Reward por elevar el % de éxito del
  enigma y por elegir armadura correcta.
- **X6** — **Nightmare System** (efectos de nivel variables), **rescate de
  Reploids**, **Saber de Zero** y partes/chips. Penaliza Reploids perdidos;
  premia rescates y derrotar a High Max/Nightmare bosses.

### 4) Curriculum y League (SECCIONES 3–5)
Reescribe `STAGES` con los niveles y save states del juego PSX y sus `skill`s
(p.ej. `zero_saber`, `falcon_armor`, `reploid_rescue`, `nightmare`). El
`PrioritizedCurriculumScheduler` y el `LeagueManager` **funcionan sin cambios**.

### 5) El resto NO cambia
PPO (SECC. 6–7), SubprocVecEnv (SECC. 9), bucle de entrenamiento (SECC. 10) y
CLI (SECC. 11) se reutilizan tal cual. Solo asegúrate de que la observación
siga siendo un frame stack `84x84x4` (preprocesa el framebuffer PSX igual).

---

## 📋 Resumen de qué cambia vs. qué se mantiene

| Componente | SNES (X1–X3) | PSX (X4–X6) |
|---|---|---|
| Core de emulación | `retro.make("...-Snes")` | BizHawk / PCSX-Redux / DuckStation |
| Tamaño de RAM | 64 KB (`0xFFFF`) | 2 MB (`0x1FFFFF`) |
| Direcciones de RAM | definidas (clase `RAM`) | **redescubrir** con RAM search |
| Inputs | botones SNES (12) | DualShock (mapear) |
| PPO / red CNN | ✅ igual | ✅ igual |
| Action Masking | ✅ misma lógica | ✅ misma lógica (nuevas reglas) |
| Reward Shaping | por juego | reescribir por juego |
| Curriculum / Stages | definido | reescribir niveles/states |
| Scheduler prioritario | ✅ igual | ✅ igual |
| League Training | ✅ igual | ✅ igual |
| Parallel (SubprocVecEnv)| ✅ igual | ✅ igual |

**Conclusión:** la "inteligencia" (≈80% del código) es portable sin cambios.
El esfuerzo de portar X4/X5/X6 está en (1) la capa de emulación PSX y (2)
mapear la RAM de cada juego. Una vez resuelto eso, copia un `train_mmx*.py`,
sustituye SECCIONES 1, 2, 3 y 8, y tendrás `train_mmx4.py`, `train_mmx5.py`,
`train_mmx6.py` con la misma arquitectura.
