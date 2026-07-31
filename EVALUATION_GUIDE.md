# 📊 Guía de Evaluación y Análisis de Modelos

Esta guía detalla el sistema completo de evaluación, benchmarking y análisis de modelos entrenados.

---

## 🎯 Herramientas Disponibles

### 1. `play.py` — Visualización en tiempo real

**Propósito:** Ver el modelo jugando en el emulador con render.

```bash
python3 play.py --game dkc2 --model model_dkc2.pt
```

**Uso típico:**
- Demo visual del modelo
- Verificación rápida de comportamiento
- Grabación de videos para compartir

---

### 2. `evaluate.py` — Análisis profundo y benchmarking

**Propósito:** Métricas detalladas, comparación de modelos y evaluación sistemática.

#### Casos de uso:

##### A) Evaluación por Curriculum Completo

Prueba el modelo en **todos los niveles** del juego:

```bash
python3 evaluate.py --game dkc2 --model model_dkc2.pt --curriculum
```

**Output:**
```
[1/5] Pirate Panic (movement)... ✓ R= 245.3 F=  892 OK=100.0%
[2/5] Hornet Hole (animal_buddy)... ✓ R= 189.1 F= 1245 OK=66.7%
[3/5] Bramble Blast (barrel_cannon)... ✓ R= 156.8 F= 1534 OK=33.3%
[4/5] Kleever Boss (boss)... ✓ R=  98.2 F=  678 OK=66.7%
[5/5] K. Rool Final (boss)... ✓ R=  45.7 F=  456 OK=33.3%
```

**Métricas generadas:**
- Reward promedio por nivel
- Frames (duración) promedio
- Tasa de éxito (% episodios con reward > 0)
- Distribución de acciones
- Entropía de acciones (diversidad)

##### B) Comparación de Modelos

Compara diferentes versiones o checkpoints:

```bash
python3 evaluate.py --game mmx \
  --compare model_mmx.pt league_mmx/boss_1024.pt league_mmx/armor_512.pt
```

**Output:**
```
Evaluando model_mmx.pt... R= 324.5±45.2 F= 2341
Evaluando boss_1024.pt... R= 298.1±38.9 F= 2156
Evaluando armor_512.pt... R= 267.3±52.1 F= 2089

🏆 RANKING:
  1. model_mmx.pt                      →  324.5
  2. boss_1024.pt                      →  298.1
  3. armor_512.pt                      →  267.3
```

##### C) Benchmark de Liga

Evalúa **todos** los checkpoints guardados:

```bash
python3 evaluate.py --game smw --benchmark --episodes 5
```

Encuentra automáticamente todos los archivos `.pt` en `league_smw/` y los evalúa.

##### D) Generar Reportes

```bash
# Reporte Markdown
python3 evaluate.py --game dkc1 --model model_dkc1.pt --curriculum \
  --output evaluation_report.md

# Reporte JSON (para procesamiento automático)
python3 evaluate.py --game mmx2 --benchmark \
  --output benchmark.json --format json
```

---

### 3. `training_session_reporter.py` — Análisis de entrenamiento

**Propósito:** Analizar logs de entrenamiento y generar reportes visuales.

#### Workflow:

**Paso 1:** Entrenar guardando el log

```bash
python3 train_dkc2.py --timesteps 2000000 --workers 8 2>&1 | tee training_session.log
```

**Paso 2:** Generar reporte

```bash
python3 training_session_reporter.py training_session.log \
  --output training_report.md --game DKC2
```

**Reporte generado incluye:**
- Progreso general (pasos, loss, reward)
- Snapshots de liga generados por skill
- Convergencia de loss (inicial → final)
- Evolución temporal de reward

---

## 📈 Flujo de Trabajo Completo

### Ciclo típico de desarrollo:

```bash
# 1. Entrenar el modelo
python3 train_dkc2.py --timesteps 1000000 --workers 8 2>&1 | tee dkc2_training.log

# 2. Generar reporte de entrenamiento
python3 training_session_reporter.py dkc2_training.log \
  --output dkc2_session_report.md

# 3. Evaluación visual rápida
python3 play.py --game dkc2 --model model_dkc2.pt --episodes 3

# 4. Evaluación sistemática por curriculum
python3 evaluate.py --game dkc2 --model model_dkc2.pt --curriculum \
  --output dkc2_curriculum_eval.md

# 5. Comparar con versión anterior
python3 evaluate.py --game dkc2 \
  --compare model_dkc2.pt model_dkc2_old.pt \
  --episodes 10

# 6. Benchmark de todos los checkpoints de liga
python3 evaluate.py --game dkc2 --benchmark \
  --output dkc2_league_benchmark.json --format json
```

---

## 🎓 Interpretación de Métricas

### Reward Promedio
- **> 200:** Excelente, el agente domina el nivel
- **50-200:** Bueno, progresa consistentemente
- **0-50:** Básico, sobrevive pero no avanza mucho
- **< 0:** Problema, el agente no aprende

### Tasa de Éxito
- **> 80%:** Muy consistente
- **50-80%:** Razonablemente estable
- **< 50%:** Inestable, alto variance

### Entropía de Acciones
- **> 2.0:** Muy diverso (puede estar explorando demasiado)
- **1.0-2.0:** Balanceado
- **< 1.0:** Muy determinista (puede sobreajustarse a pocas acciones)

### Frames
- **Más frames:** Agente sobrevive más tiempo (bueno en niveles difíciles)
- **Menos frames:** Termina rápido (puede ser bueno en speedrun o malo si muere)

---

## 💡 Tips y Mejores Prácticas

### Para Evaluación Confiable

1. **Usa múltiples episodios:** `--episodes 10` reduce variance
2. **Modo determinista:** Por defecto está activado (mejor para benchmarking)
3. **Evalúa en curriculum completo:** Identifica debilidades por nivel
4. **Compara versiones:** Siempre guarda el modelo anterior antes de sobreescribir

### Para Debugging

```bash
# Modo no determinista (para ver exploración)
python3 evaluate.py --game mmx --model model_mmx.pt --no-deterministic

# Evaluar un nivel específico que falla
python3 play.py --game dkc2 --model model_dkc2.pt --state dkc2_bramble.state

# Ver distribución de acciones en detalle
python3 evaluate.py --game smw --model model_smw.pt --episodes 1 --output metrics.json --format json
# Luego inspecciona metrics.json → "action_distribution"
```

### Para Publicación/Sharing

```bash
# Grabar video del mejor episodio
python3 play.py --game dkc2 --model model_dkc2.pt --record gameplay.mp4 --episodes 3

# Generar reporte completo
python3 evaluate.py --game dkc2 --model model_dkc2.pt --curriculum --output public_eval.md

# Benchmark para comparar con otros investigadores
python3 evaluate.py --game dkc2 --benchmark --episodes 10 --output benchmark_results.json --format json
```

---

## 🔍 Troubleshooting

### "ERROR: gym-retro no está instalado"
```bash
pip install gym-retro
python3 -m retro.import /ruta/a/tus/roms/
```

### "ERROR: modelo no encontrado"
Verifica la ruta:
```bash
ls -la model_*.pt league_*/
```

### Evaluación muy lenta
- Reduce `--episodes` de 10 a 3
- Usa `--state` para evaluar solo un nivel específico
- Verifica que no estés usando `--render` (solo play.py lo hace por defecto)

### Resultados inconsistentes
- Aumenta `--episodes` para mejor estimación
- Verifica que estés usando el mismo `--state`
- Usa modo determinista (por defecto)

---

## 📚 Recursos Adicionales

- **README.md:** Documentación principal
- **play.py:** Código fuente de visualización
- **evaluate.py:** Código fuente de evaluación
- **retroarch_connection_guide.md:** Para usuarios de RetroArch
- **psx_games_guide.md:** Para adaptar a PlayStation

---

**¡Feliz entrenamiento y evaluación!** 🎮🤖
