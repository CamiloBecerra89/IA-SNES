# 🎮 Entrenamiento RL por juego (SNES + NES · gym-retro · PyTorch)

Colección de **scripts de entrenamiento independientes**, uno por juego. Cada
script entrena **un modelo único** para su juego y contiene **toda la
arquitectura** (no dependen entre sí ni de ningún módulo compartido):

| Script | Juego | Plataforma | Modelo de salida |
|---|---|---|---|
| `train_dkc1.py` | Donkey Kong Country   | SNES | `model_dkc1.pt` |
| `train_dkc2.py` | Donkey Kong Country 2 | SNES | `model_dkc2.pt` |
| `train_dkc3.py` | Donkey Kong Country 3 | SNES | `model_dkc3.pt` |
| `train_smw.py`  | Super Mario World     | SNES | `model_smw.pt` |
| `train_mmx.py`  | Mega Man X            | SNES | `model_mmx.pt` |
| `train_mmx2.py` | Mega Man X2           | SNES | `model_mmx2.pt` |
| `train_mmx3.py` | Mega Man X3           | SNES | `model_mmx3.pt` |
| `train_ki.py`   | Killer Instinct       | SNES | `model_ki.pt` |
| `train_battletoads.py` | Battletoads    | SNES | `model_bt.pt` |
| `train_mm1.py`  | Mega Man              | NES  | `model_mm1.pt` |
| `train_mm2.py`  | Mega Man 2            | NES  | `model_mm2.pt` |
| `train_mm3.py`  | Mega Man 3            | NES  | `model_mm3.pt` |
| `train_mm4.py`  | Mega Man 4            | NES  | `model_mm4.pt` |
| `train_mm5.py`  | Mega Man 5            | NES  | `model_mm5.pt` |
| `train_mm6.py`  | Mega Man 6            | NES  | `model_mm6.pt` |

**15 juegos** en total. La arquitectura RL (PPO, action masking, curriculum,
league, scheduler) es **idéntica** para todos; lo único que cambia por juego es
el mapa de RAM, el reward shaping y las etapas de curriculum.

> 🎛️ **SNES vs NES — misma arquitectura, distinto control.** El modelo siempre
> usa **12 acciones lógicas**; solo la capa `_logical_to_buttons` se adapta al
> layout físico del control: **SNES = 12 botones**, **NES = 9 botones** (A/B).
> Esto se controla con el campo `PLATFORM` en cada script — la red neuronal
> **no cambia** entre plataformas.

> ⚠️ **Mega Man X4, X5, X6 son de PlayStation (PSX), no SNES.** No se incluye un
> script SNES para ellos. Consulta **[`psx_games_guide.md`](psx_games_guide.md)**
> para saber cómo adaptarlos manteniendo esta misma arquitectura.

> 📝 **Nota sobre direcciones RAM / integraciones:** las direcciones RAM de los
> juegos NES, Killer Instinct y Battletoads son valores **de referencia** y
> deben verificarse con un memory scanner (igual que el resto del proyecto).
> Los juegos NES y KI/Battletoads normalmente requieren una **integración
> custom** en gym-retro. Ver `requirements.txt`.

---

## 🧩 Arquitectura (presente en CADA script)

Cada archivo `train_*.py` implementa, de forma autocontenida:

1. **PPO** (Proximal Policy Optimization) con red **Actor-Critic CNN** (GAE, clipping, entropía).
2. **Action Masking** dependiente del estado del jugador (se enmascaran logits inválidos).
3. **RAM Detection / Injection** — clase `RAM` con direcciones de memoria específicas del juego.
4. **Reward Shaping** específico del juego en `StateAnalyzer.get_reward(...)`.
5. **Curriculum Learning** — lista `STAGES` con etapas progresivas y su `skill`.
6. **Parallel Training** — `SubprocVecEnv` casero con N workers en procesos separados.
7. **League Training** — `LeagueManager`, pool de snapshots especializados por habilidad.
8. **Prioritized Curriculum Scheduler** — `PrioritizedCurriculumScheduler`, rebalancea workers según tasa de fallo.

Mapa de secciones dentro de cada script (busca los comentarios `SECCION N`):

```
SECCION 1  Mapa de RAM (RAM Detection)
SECCION 2  StateAnalyzer (Action Masking + Reward Shaping)
SECCION 3  Curriculum (STAGES + LEAGUE_SKILLS)
SECCION 4  PrioritizedCurriculumScheduler
SECCION 5  LeagueManager
SECCION 6  ActorCritic (PPO)
SECCION 7  RolloutBuffer + PPOTrainer
SECCION 8  Entorno gym-retro + wrapper
SECCION 9  SubprocVecEnv (Parallel Training)
SECCION 10 Bucle de entrenamiento
SECCION 11 CLI
```

---

## ⚙️ Instalación

```bash
# Python 3.8 - 3.10 recomendado (gym-retro NO soporta 3.11+)
python3.9 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

### Importar tus ROMs (gym-retro no incluye ROMs)

```bash
python3 -m retro.import /ruta/a/tus/roms/
# Verificar juegos disponibles:
python3 -c "import retro; print(retro.data.list_games())"
```

Los nombres de integración que esperan los scripts son:
`DonkeyKongCountry-Snes`, `DonkeyKongCountry2-Snes`, `DonkeyKongCountry3-Snes`,
`SuperMarioWorld-Snes`, `MegaManX-Snes`,
`MegaManX2-Snes`, `MegaManX3-Snes`. Si tu instalación usa otro nombre, edita
la constante `RETRO_GAME` al inicio del script correspondiente.

---

## 🚀 Uso

### Entrenamiento

Cada script se ejecuta **por separado**:

```bash
# Entrenamiento real (requiere gym-retro + ROM importada)
python3 train_dkc2.py --timesteps 2000000 --workers 8

python3 train_mmx2.py --timesteps 3000000 --workers 12 --rollout 128
```

### Probar la arquitectura SIN ROM (modo simulado)

Útil para validar que todo funciona antes de tener las ROMs/estados:

```bash
python3 train_smw.py --dry-run --workers 4 --timesteps 6000 --rollout 64
```

En `--dry-run` se usa un entorno simulado con RAM aleatoria: el bucle PPO,
los workers paralelos, el scheduler y la liga funcionan igual, pero **no hay
aprendizaje real del juego** (sirve solo de prueba de integración).

### Ver el curriculum / habilidades de un juego

```bash
python3 train_mmx3.py --list-stages
```

---

### 🎮 Evaluación / Visualización (Uso en emulador)

Una vez entrenado un modelo, usa **`play.py`** para verlo jugar en tiempo real:

```bash
# Ver el modelo jugando DKC2 (abre ventana del emulador)
python3 play.py --game dkc2 --model model_dkc2.pt

# Jugar 3 episodios de Mega Man X desde un checkpoint de liga
python3 play.py --game mmx --model league_mmx/boss_1024.pt --episodes 3

# Grabar video del gameplay
python3 play.py --game smw --model model_smw.pt --record gameplay_smw.mp4

# Modo no determinista (el agente explora, no siempre toma la mejor acción)
python3 play.py --game dkc1 --model model_dkc1.pt --no-deterministic

# Ver desde un save state específico
python3 play.py --game mmx2 --model model_mmx2.pt --state mmx2_sigma.state

# Listar juegos disponibles
python3 play.py --list-games
```

#### Argumentos de `play.py`

| Argumento | Descripción |
|---|---|
| `--game` | ID del juego (`dkc1`, `dkc2`, `dkc3`, `smw`, `mmx`, `mmx2`, `mmx3`) |
| `--model` | Ruta al modelo `.pt` (usa el default del juego si no se especifica) |
| `--state` | Save state opcional (archivo `.state`) |
| `--episodes` | Número de episodios a jugar (default: 1) |
| `--fps` | Frames por segundo / velocidad (default: 60) |
| `--no-deterministic` | Modo exploratorio (muestrea acciones en vez de tomar la mejor) |
| `--record` | Grabar video en esta ruta (`.mp4`) - requiere `opencv-python` |
| `--device` | `cpu` o `cuda` (auto-detecta si no se especifica) |

#### Conexión a RetroArch

Para usuarios avanzados que quieren usar **RetroArch** en lugar de `gym-retro`, consulta la guía detallada:

📖 **[`retroarch_connection_guide.md`](retroarch_connection_guide.md)**

> **Recomendación:** `play.py` con `gym-retro` es la opción más simple y funcional. RetroArch requiere configuración avanzada y tiene limitaciones en la API de scripting.

---

### 📊 Evaluación Avanzada y Benchmarking

Para análisis detallado del rendimiento de tus modelos, usa **`evaluate.py`**:

#### Evaluación por Curriculum

Prueba el modelo en **todos los niveles** del curriculum y genera métricas por nivel:

```bash
# Evaluar en todos los niveles de DKC2
python3 evaluate.py --game dkc2 --model model_dkc2.pt --curriculum

# Con más episodios por nivel
python3 evaluate.py --game mmx --model model_mmx.pt --curriculum --episodes 5
```

**Métricas generadas por nivel:**
- Reward promedio
- Frames promedio (duración)
- Tasa de éxito
- Distribución de acciones

#### Comparación de Modelos

Compara el rendimiento de múltiples modelos en el mismo nivel:

```bash
# Comparar modelo principal vs checkpoints de liga
python3 evaluate.py --game smw --compare model_smw.pt league_smw/yoshi_256.pt league_smw/boss_512.pt

# En un nivel específico
python3 evaluate.py --game dkc1 --compare model_dkc1.pt model_dkc1_old.pt --state dkc1_krool.state
```

Genera un **ranking automático** de modelos por reward promedio.

#### Benchmark de Liga

Evalúa **todos los checkpoints** guardados en el directorio de liga:

```bash
# Benchmark completo de todos los checkpoints
python3 evaluate.py --game mmx2 --benchmark

# Con más episodios y salida JSON
python3 evaluate.py --game dkc3 --benchmark --episodes 5 --output benchmark_dkc3.json --format json
```

#### Reportes de Entrenamiento

Genera reportes visuales de tus sesiones de entrenamiento:

```bash
# Durante el entrenamiento, guarda el log
python3 train_dkc2.py --timesteps 500000 --workers 8 2>&1 | tee training_dkc2.log

# Genera el reporte
python3 training_session_reporter.py training_dkc2.log --output session_report.md
```

El reporte incluye:
- Progreso de loss y reward
- Snapshots de liga generados por skill
- Evolución temporal del entrenamiento

---

### Argumentos de la CLI (entrenamiento)

| Argumento | Defecto | Descripción |
|---|---|---|
| `--timesteps` | 2000000 | Pasos totales de entorno a recolectar |
| `--workers` | 8 | Nº de entornos paralelos (procesos) |
| `--rollout` | 128 | Pasos por worker antes de cada update PPO |
| `--save` | `model_<juego>.pt` | Ruta del modelo de salida |
| `--dry-run` | off | Entorno simulado, sin ROM |
| `--list-stages` | off | Lista etapas y habilidades y sale |

---

## 💾 Save states (curriculum)

El curriculum referencia archivos `.state` (p.ej. `mmx2_zero1.state`). Debes
crearlos tú con gym-retro/RetroArch en los puntos del juego correspondientes y
colocarlos donde gym-retro pueda encontrarlos (carpeta de integración del juego).
Si un `.state` no existe, crea ese punto de guardado o ajusta la lista `STAGES`.

> Las **direcciones de RAM** de cada juego ya están definidas dentro del script
> (clase `RAM`). Ajústalas si tu versión/región de la ROM difiere.

---

## 🧠 Notas

- **Un modelo por juego** (no hay modelo universal): cada `model_<juego>.pt`
  se especializa solo en su título.
- Snapshots de la liga se guardan en `league_<juego>/`.
- Sin GPU funciona, pero es lento; instala el wheel CUDA de PyTorch para acelerar.
- Los scripts fueron generados con `_generate_train_scripts.py` (incluido). Si
  quieres regenerarlos tras editar la plantilla común:
  `python3 _generate_train_scripts.py`.
