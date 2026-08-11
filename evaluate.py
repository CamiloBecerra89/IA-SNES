# -*- coding: utf-8 -*-
# =============================================================================
# EVALUATE.PY — Sistema de evaluación y benchmarking de modelos entrenados
# =============================================================================
# Genera métricas detalladas, evalúa por niveles y compara modelos.
#
# Uso:
#   # Evaluar un modelo en todos los niveles del curriculum
#   python3 evaluate.py --game dkc2 --model model_dkc2.pt --curriculum
#
#   # Comparar múltiples modelos
#   python3 evaluate.py --game mmx --compare model_mmx.pt league_mmx/boss_1024.pt
#
#   # Benchmark completo (todos los checkpoints de liga)
#   python3 evaluate.py --game smw --benchmark --output report_smw.json
#
#   # Evaluar modelo específico con métricas detalladas
#   python3 evaluate.py --game dkc1 --model model_dkc1.pt --episodes 10 --metrics
# =============================================================================
import os
import sys
import json
import time
import argparse
from collections import defaultdict
from datetime import datetime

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


# =============================================================================
# CONFIGURACIÓN (importada desde play.py conceptualmente)
# =============================================================================
from play import (
    ActorCritic, GAMES, N_ACTIONS, FRAME_STACK, FRAME_SIZE,
    _preprocess, _logical_to_buttons
)

# Curriculum stages por juego (simplificado)
CURRICULUM = {
    "dkc1": [
        {"name": "Jungle Hijinxs", "state": "dkc1_jungle.state", "skill": "movement"},
        {"name": "Reptile Rumble", "state": "dkc1_reptile.state", "skill": "animal_buddy"},
        {"name": "Mine Cart Carnage", "state": "dkc1_minecart.state", "skill": "minecart"},
        {"name": "Barrel Cannon Canyon", "state": "dkc1_barrel.state", "skill": "barrel_cannon"},
        {"name": "Master Necky", "state": "dkc1_necky.state", "skill": "boss"},
        {"name": "K. Rool Final", "state": "dkc1_krool.state", "skill": "boss"},
    ],
    "dkc2": [
        {"name": "Pirate Panic", "state": "dkc2_pirate.state", "skill": "movement"},
        {"name": "Hornet Hole", "state": "dkc2_hornet.state", "skill": "animal_buddy"},
        {"name": "Bramble Blast", "state": "dkc2_bramble.state", "skill": "barrel_cannon"},
        {"name": "Kleever Boss", "state": "dkc2_kleever.state", "skill": "boss"},
        {"name": "K. Rool Final", "state": "dkc2_krool.state", "skill": "boss"},
    ],
    "dkc3": [
        {"name": "Lakeside Limbo", "state": "dkc3_lakeside.state", "skill": "movement"},
        {"name": "Doorstop Dash", "state": "dkc3_doorstop.state", "skill": "helicopter"},
        {"name": "Tidal Trouble", "state": "dkc3_tidal.state", "skill": "animal_buddy"},
        {"name": "Squeals on Wheels", "state": "dkc3_squeals.state", "skill": "barrel_cannon"},
        {"name": "Belcha Boss", "state": "dkc3_belcha.state", "skill": "boss"},
        {"name": "KAOS/Baron Final", "state": "dkc3_kaos.state", "skill": "boss"},
    ],
    "smw": [
        {"name": "Yoshi Island 1", "state": "smw_yi1.state", "skill": "movement"},
        {"name": "Yoshi Island 2", "state": "smw_yi2.state", "skill": "yoshi"},
        {"name": "Cape Flight", "state": "smw_cape.state", "skill": "cape_flight"},
        {"name": "Donut Plains", "state": "smw_donut.state", "skill": "powerup"},
        {"name": "Bowser Castle", "state": "smw_bowser.state", "skill": "boss"},
    ],
    "mmx": [
        {"name": "Intro Highway", "state": "mmx_intro.state", "skill": "movement"},
        {"name": "Chill Penguin", "state": "mmx_chill.state", "skill": "boss"},
        {"name": "Storm Eagle", "state": "mmx_eagle.state", "skill": "boss"},
        {"name": "Armor Hunt", "state": "mmx_armor.state", "skill": "armor"},
        {"name": "Sigma Stage 1", "state": "mmx_sigma1.state", "skill": "advanced_movement"},
        {"name": "Sigma Final", "state": "mmx_sigma_f.state", "skill": "boss"},
    ],
    "mmx2": [
        {"name": "Intro Stage", "state": "mmx2_intro.state", "skill": "movement"},
        {"name": "Overdrive Ostrich", "state": "mmx2_ostrich.state", "skill": "boss"},
        {"name": "Wire Sponge", "state": "mmx2_sponge.state", "skill": "boss"},
        {"name": "Zero Parts", "state": "mmx2_zero1.state", "skill": "zero_parts"},
        {"name": "Shoryuken Room", "state": "mmx2_shory.state", "skill": "shoryuken"},
        {"name": "X-Hunter Stage", "state": "mmx2_xh1.state", "skill": "advanced_movement"},
        {"name": "Sigma Final", "state": "mmx2_sigma.state", "skill": "boss"},
    ],
    "mmx3": [
        {"name": "Intro Stage", "state": "mmx3_intro.state", "skill": "movement"},
        {"name": "Toxic Seahorse", "state": "mmx3_seahorse.state", "skill": "boss"},
        {"name": "Blast Hornet", "state": "mmx3_hornet.state", "skill": "boss"},
        {"name": "Vile Encounter", "state": "mmx3_vile.state", "skill": "vile"},
        {"name": "Ride Armor Frog", "state": "mmx3_frog.state", "skill": "ride_armor"},
        {"name": "Hyper Chip Room", "state": "mmx3_hyper.state", "skill": "hyper_chip"},
        {"name": "Zero Playable", "state": "mmx3_zero.state", "skill": "zero"},
        {"name": "Doppler Stage", "state": "mmx3_dopA.state", "skill": "advanced_movement"},
        {"name": "Sigma Final", "state": "mmx3_sigma.state", "skill": "boss"},
    ],
    "ki": [
        {"name": "Jago (spar)", "state": "ki_jago.state", "skill": "neutral"},
        {"name": "Combo Trials", "state": "ki_combo.state", "skill": "combo"},
        {"name": "Fulgore Duel", "state": "ki_fulgore.state", "skill": "zoning"},
        {"name": "Eyedol Boss", "state": "ki_eyedol.state", "skill": "boss"},
    ],
    "battletoads": [
        {"name": "Ragnarok Canyon", "state": "bt_ragnarok.state", "skill": "movement"},
        {"name": "Wookie Hole", "state": "bt_wookie.state", "skill": "combat"},
        {"name": "Turbo Tunnel", "state": "bt_turbo.state", "skill": "speeder"},
        {"name": "Rat Race", "state": "bt_ratrace.state", "skill": "timing"},
        {"name": "Dark Queen Boss", "state": "bt_queen.state", "skill": "boss"},
    ],
    "mm1": [
        {"name": "Stage Start", "state": "mm1_start.state", "skill": "movement"},
        {"name": "Mid Platforming", "state": "mm1_mid.state", "skill": "platforming"},
        {"name": "Robot Master", "state": "mm1_rm.state", "skill": "boss"},
        {"name": "Wily Stage", "state": "mm1_wily.state", "skill": "platforming"},
        {"name": "Wily Boss", "state": "mm1_wilyb.state", "skill": "boss"},
    ],
    "mm2": [
        {"name": "Stage Start", "state": "mm2_start.state", "skill": "movement"},
        {"name": "Mid Platforming", "state": "mm2_mid.state", "skill": "platforming"},
        {"name": "Robot Master", "state": "mm2_rm.state", "skill": "boss"},
        {"name": "Wily Stage", "state": "mm2_wily.state", "skill": "platforming"},
        {"name": "Wily Boss", "state": "mm2_wilyb.state", "skill": "boss"},
    ],
    "mm3": [
        {"name": "Stage Start", "state": "mm3_start.state", "skill": "movement"},
        {"name": "Mid Platforming", "state": "mm3_mid.state", "skill": "platforming"},
        {"name": "Robot Master", "state": "mm3_rm.state", "skill": "boss"},
        {"name": "Wily Stage", "state": "mm3_wily.state", "skill": "platforming"},
        {"name": "Wily Boss", "state": "mm3_wilyb.state", "skill": "boss"},
    ],
    "mm4": [
        {"name": "Stage Start", "state": "mm4_start.state", "skill": "movement"},
        {"name": "Mid Platforming", "state": "mm4_mid.state", "skill": "platforming"},
        {"name": "Robot Master", "state": "mm4_rm.state", "skill": "boss"},
        {"name": "Wily Stage", "state": "mm4_wily.state", "skill": "platforming"},
        {"name": "Wily Boss", "state": "mm4_wilyb.state", "skill": "boss"},
    ],
    "mm5": [
        {"name": "Stage Start", "state": "mm5_start.state", "skill": "movement"},
        {"name": "Mid Platforming", "state": "mm5_mid.state", "skill": "platforming"},
        {"name": "Robot Master", "state": "mm5_rm.state", "skill": "boss"},
        {"name": "Wily Stage", "state": "mm5_wily.state", "skill": "platforming"},
        {"name": "Wily Boss", "state": "mm5_wilyb.state", "skill": "boss"},
    ],
    "mm6": [
        {"name": "Stage Start", "state": "mm6_start.state", "skill": "movement"},
        {"name": "Mid Platforming", "state": "mm6_mid.state", "skill": "platforming"},
        {"name": "Robot Master", "state": "mm6_rm.state", "skill": "boss"},
        {"name": "Wily Stage", "state": "mm6_wily.state", "skill": "platforming"},
        {"name": "Wily Boss", "state": "mm6_wilyb.state", "skill": "boss"},
    ],
}


# =============================================================================
# ENTORNO DE EVALUACIÓN (sin render por defecto)
# =============================================================================
class EvalEnv:
    """Entorno de evaluación sin visualización (más rápido)."""
    
    def __init__(self, game_id, state=None, platform="snes"):
        from collections import deque
        self.game_id = game_id
        self.state = state
        self.platform = platform
        self.frames = deque(maxlen=FRAME_STACK)
        
        if not _HAS_RETRO:
            raise RuntimeError("gym-retro no está instalado")
        
        kwargs = {"game": game_id}
        if state:
            kwargs["state"] = state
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
# SISTEMA DE MÉTRICAS
# =============================================================================
class EpisodeMetrics:
    """Recolecta métricas detalladas de un episodio."""
    
    def __init__(self):
        self.reset()
    
    def reset(self):
        self.frames = 0
        self.total_reward = 0.0
        self.rewards = []
        self.actions = []
        self.start_time = time.time()
        self.action_counts = defaultdict(int)
    
    def record_step(self, action, reward):
        self.frames += 1
        self.total_reward += reward
        self.rewards.append(reward)
        self.actions.append(action)
        self.action_counts[action] += 1
    
    def finalize(self):
        elapsed = time.time() - self.start_time
        return {
            "frames": self.frames,
            "duration_sec": elapsed,
            "fps": self.frames / elapsed if elapsed > 0 else 0,
            "total_reward": self.total_reward,
            "avg_reward": np.mean(self.rewards) if self.rewards else 0.0,
            "max_reward": np.max(self.rewards) if self.rewards else 0.0,
            "min_reward": np.min(self.rewards) if self.rewards else 0.0,
            "action_distribution": dict(self.action_counts),
            "action_entropy": self._calculate_entropy(),
            "unique_actions": len(self.action_counts),
        }
    
    def _calculate_entropy(self):
        """Calcula la entropía de la distribución de acciones (diversidad)."""
        if not self.actions:
            return 0.0
        counts = np.array(list(self.action_counts.values()), dtype=np.float32)
        probs = counts / counts.sum()
        return -np.sum(probs * np.log(probs + 1e-10))


# =============================================================================
# EVALUADOR
# =============================================================================
class ModelEvaluator:
    """Evalúa modelos y genera métricas."""
    
    def __init__(self, game_key, device=None):
        if game_key not in GAMES:
            raise ValueError(f"Juego '{game_key}' no válido")
        
        self.game_key = game_key
        self.game_info = GAMES[game_key]
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = None
    
    def load_model(self, model_path):
        """Carga un modelo desde disco."""
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Modelo no encontrado: {model_path}")
        
        self.model = ActorCritic(N_ACTIONS).to(self.device)
        self.model.load_state_dict(torch.load(model_path, map_location=self.device))
        self.model.eval()
        return model_path
    
    def evaluate_episode(self, state=None, deterministic=True, max_steps=10000):
        """Evalúa un episodio y retorna métricas."""
        if self.model is None:
            raise RuntimeError("Debes cargar un modelo primero con load_model()")
        
        env = EvalEnv(self.game_info["retro_game"], state=state,
                      platform=self.game_info.get("platform", "snes"))
        metrics = EpisodeMetrics()
        
        obs = env.reset()
        done = False
        steps = 0
        
        while not done and steps < max_steps:
            obs_t = torch.as_tensor(obs[None], dtype=torch.float32, device=self.device)
            
            with torch.no_grad():
                logits, value = self.model.forward(obs_t)
                probs = torch.softmax(logits, dim=-1)
                
                if deterministic:
                    action = torch.argmax(probs, dim=-1)
                else:
                    dist = torch.distributions.Categorical(probs=probs)
                    action = dist.sample()
            
            action = int(action.item())
            obs, reward, done, info = env.step(action)
            metrics.record_step(action, reward)
            steps += 1
        
        env.close()
        return metrics.finalize()
    
    def evaluate_curriculum(self, model_path, episodes_per_stage=3, deterministic=True):
        """Evalúa el modelo en todos los niveles del curriculum."""
        self.load_model(model_path)
        
        if self.game_key not in CURRICULUM:
            print(f"AVISO: No hay curriculum definido para {self.game_key}")
            return {}
        
        results = {}
        stages = CURRICULUM[self.game_key]
        
        print(f"\n{'='*72}")
        print(f"  EVALUACIÓN DE CURRICULUM — {self.game_info['name']}")
        print(f"  Modelo: {model_path}")
        print(f"  Etapas: {len(stages)}, Episodios por etapa: {episodes_per_stage}")
        print(f"{'='*72}\n")
        
        for i, stage in enumerate(stages):
            print(f"[{i+1}/{len(stages)}] {stage['name']} ({stage['skill']})...", end=" ", flush=True)
            
            stage_metrics = []
            for ep in range(episodes_per_stage):
                try:
                    metrics = self.evaluate_episode(
                        state=stage["state"],
                        deterministic=deterministic
                    )
                    stage_metrics.append(metrics)
                except Exception as e:
                    print(f"\n  ERROR: {e}")
                    continue
            
            if stage_metrics:
                avg_reward = np.mean([m["total_reward"] for m in stage_metrics])
                avg_frames = np.mean([m["frames"] for m in stage_metrics])
                success_rate = sum(1 for m in stage_metrics if m["total_reward"] > 0) / len(stage_metrics)
                
                results[stage["name"]] = {
                    "skill": stage["skill"],
                    "episodes": len(stage_metrics),
                    "avg_reward": float(avg_reward),
                    "avg_frames": float(avg_frames),
                    "success_rate": float(success_rate),
                    "all_episodes": stage_metrics,
                }
                
                print(f"✓ R={avg_reward:7.1f} F={avg_frames:5.0f} OK={success_rate:.1%}")
            else:
                print("✗ (falló)")
        
        return results
    
    def compare_models(self, model_paths, state=None, episodes=5, deterministic=True):
        """Compara múltiples modelos en el mismo nivel."""
        results = {}
        
        print(f"\n{'='*72}")
        print(f"  COMPARACIÓN DE MODELOS — {self.game_info['name']}")
        print(f"  Nivel: {state or 'default'}")
        print(f"  Episodios por modelo: {episodes}")
        print(f"{'='*72}\n")
        
        for model_path in model_paths:
            print(f"Evaluando {os.path.basename(model_path)}...", end=" ", flush=True)
            
            try:
                self.load_model(model_path)
                episode_results = []
                
                for ep in range(episodes):
                    metrics = self.evaluate_episode(state=state, deterministic=deterministic)
                    episode_results.append(metrics)
                
                avg_reward = np.mean([m["total_reward"] for m in episode_results])
                std_reward = np.std([m["total_reward"] for m in episode_results])
                avg_frames = np.mean([m["frames"] for m in episode_results])
                
                results[model_path] = {
                    "avg_reward": float(avg_reward),
                    "std_reward": float(std_reward),
                    "avg_frames": float(avg_frames),
                    "episodes": episode_results,
                }
                
                print(f"R={avg_reward:7.1f}±{std_reward:5.1f} F={avg_frames:5.0f}")
                
            except Exception as e:
                print(f"ERROR: {e}")
                results[model_path] = {"error": str(e)}
        
        # Ranking
        valid = {k: v for k, v in results.items() if "error" not in v}
        if valid:
            ranked = sorted(valid.items(), key=lambda x: x[1]["avg_reward"], reverse=True)
            print("\n🏆 RANKING:")
            for rank, (path, res) in enumerate(ranked, 1):
                print(f"  {rank}. {os.path.basename(path):30} → {res['avg_reward']:7.1f}")
        
        return results


# =============================================================================
# GENERADOR DE REPORTES
# =============================================================================
def generate_report(results, output_path=None, format="markdown"):
    """Genera reporte en Markdown o JSON."""
    
    if format == "json":
        if output_path:
            with open(output_path, "w") as f:
                json.dump(results, f, indent=2)
            print(f"\n✅ Reporte JSON guardado en: {output_path}")
        else:
            print(json.dumps(results, indent=2))
    
    elif format == "markdown":
        lines = []
        lines.append(f"# 📊 Reporte de Evaluación")
        lines.append(f"\n**Generado:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        
        if "curriculum" in results:
            lines.append("## Evaluación por Curriculum\n")
            lines.append("| Nivel | Skill | Episodios | Reward Promedio | Frames Promedio | Tasa de Éxito |")
            lines.append("|-------|-------|-----------|-----------------|-----------------|---------------|")
            
            for level, data in results["curriculum"].items():
                lines.append(
                    f"| {level} | {data['skill']} | {data['episodes']} | "
                    f"{data['avg_reward']:.1f} | {data['avg_frames']:.0f} | "
                    f"{data['success_rate']:.1%} |"
                )
        
        if "comparison" in results:
            lines.append("\n## Comparación de Modelos\n")
            lines.append("| Modelo | Reward Promedio | Desv. Est. | Frames |")
            lines.append("|--------|-----------------|------------|--------|")
            
            for model, data in results["comparison"].items():
                if "error" not in data:
                    lines.append(
                        f"| {os.path.basename(model)} | {data['avg_reward']:.1f} | "
                        f"{data['std_reward']:.1f} | {data['avg_frames']:.0f} |"
                    )
        
        report = "\n".join(lines)
        
        if output_path:
            with open(output_path, "w") as f:
                f.write(report)
            print(f"\n✅ Reporte Markdown guardado en: {output_path}")
        else:
            print("\n" + report)
    
    return results


# =============================================================================
# CLI
# =============================================================================
def main():
    p = argparse.ArgumentParser(
        description="Evaluación y benchmarking de modelos de RL",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Ejemplos:
  # Evaluar en todos los niveles del curriculum
  python3 evaluate.py --game dkc2 --model model_dkc2.pt --curriculum
  
  # Comparar múltiples modelos
  python3 evaluate.py --game mmx --compare model_mmx.pt league_mmx/boss_1024.pt league_mmx/armor_512.pt
  
  # Benchmark de todos los checkpoints de liga
  python3 evaluate.py --game smw --benchmark
  
  # Generar reporte JSON
  python3 evaluate.py --game dkc1 --model model_dkc1.pt --curriculum --output report.json --format json
        """
    )
    
    p.add_argument("--game", type=str, required=True, 
                   help="ID del juego (dkc1, dkc2, dkc3, smw, mmx, mmx2, mmx3)")
    p.add_argument("--model", type=str, help="Ruta al modelo .pt")
    p.add_argument("--curriculum", action="store_true",
                   help="Evaluar en todos los niveles del curriculum")
    p.add_argument("--compare", nargs="+", help="Comparar múltiples modelos")
    p.add_argument("--benchmark", action="store_true",
                   help="Benchmark de todos los checkpoints de liga")
    p.add_argument("--episodes", type=int, default=3,
                   help="Episodios por evaluación (default: 3)")
    p.add_argument("--state", type=str, help="Save state específico para comparación")
    p.add_argument("--output", type=str, help="Archivo de salida para el reporte")
    p.add_argument("--format", type=str, choices=["markdown", "json"], default="markdown",
                   help="Formato del reporte")
    p.add_argument("--no-deterministic", action="store_true",
                   help="Modo no determinista (exploratorio)")
    p.add_argument("--device", type=str, choices=["cpu", "cuda"])
    
    args = p.parse_args()
    
    if not _HAS_RETRO:
        print("ERROR: gym-retro no está instalado. pip install gym-retro")
        sys.exit(1)
    
    evaluator = ModelEvaluator(args.game, device=args.device)
    results = {"game": args.game, "timestamp": datetime.now().isoformat()}
    deterministic = not args.no_deterministic
    
    # Evaluación de curriculum
    if args.curriculum:
        if not args.model:
            print("ERROR: --curriculum requiere --model")
            sys.exit(1)
        
        curriculum_results = evaluator.evaluate_curriculum(
            args.model,
            episodes_per_stage=args.episodes,
            deterministic=deterministic
        )
        results["curriculum"] = curriculum_results
        results["model"] = args.model
    
    # Comparación de modelos
    elif args.compare:
        comparison_results = evaluator.compare_models(
            args.compare,
            state=args.state,
            episodes=args.episodes,
            deterministic=deterministic
        )
        results["comparison"] = comparison_results
    
    # Benchmark de liga
    elif args.benchmark:
        league_dir = f"league_{args.game}"
        if not os.path.exists(league_dir):
            print(f"ERROR: Directorio de liga no encontrado: {league_dir}")
            sys.exit(1)
        
        checkpoints = [
            os.path.join(league_dir, f) 
            for f in os.listdir(league_dir) 
            if f.endswith(".pt")
        ]
        
        if not checkpoints:
            print(f"ERROR: No se encontraron checkpoints en {league_dir}")
            sys.exit(1)
        
        print(f"📊 Benchmark de {len(checkpoints)} checkpoints de liga")
        comparison_results = evaluator.compare_models(
            checkpoints,
            state=args.state,
            episodes=args.episodes,
            deterministic=deterministic
        )
        results["benchmark"] = comparison_results
    
    # Evaluación simple
    elif args.model:
        print(f"Evaluando {args.model} en {args.episodes} episodios...")
        evaluator.load_model(args.model)
        
        episode_results = []
        for i in range(args.episodes):
            print(f"  Episodio {i+1}/{args.episodes}...", end=" ", flush=True)
            metrics = evaluator.evaluate_episode(
                state=args.state,
                deterministic=deterministic
            )
            episode_results.append(metrics)
            print(f"R={metrics['total_reward']:7.1f} F={metrics['frames']}")
        
        avg_reward = np.mean([m["total_reward"] for m in episode_results])
        print(f"\n✅ Reward promedio: {avg_reward:.1f}")
        
        results["episodes"] = episode_results
        results["model"] = args.model
    
    else:
        print("ERROR: Debes especificar --model, --curriculum, --compare o --benchmark")
        sys.exit(1)
    
    # Generar reporte
    if args.output or args.curriculum or args.compare or args.benchmark:
        generate_report(results, output_path=args.output, format=args.format)


if __name__ == "__main__":
    main()
