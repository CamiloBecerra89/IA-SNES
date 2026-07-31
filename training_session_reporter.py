#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Training Session Reporter — Genera reportes visuales de sesiones de entrenamiento.

Parsea los logs de entrenamiento y genera un reporte en Markdown con:
- Progreso de reward por skill
- Estado del scheduler (distribución de workers)
- Snapshots de la liga generados
- Estadísticas de convergencia

Uso:
  python3 train_dkc2.py --timesteps 500000 --workers 8 2>&1 | tee training.log
  python3 training_session_reporter.py training.log --output session_report.md
"""
import re
import sys
import argparse
from collections import defaultdict
from datetime import datetime


def parse_training_log(log_path):
    """Parsea el archivo de log de entrenamiento."""
    with open(log_path, "r") as f:
        lines = f.readlines()
    
    data = {
        "steps": [],
        "updates": [],
        "losses": [],
        "avg_rewards": [],
        "scheduler_snapshots": [],
        "league_snapshots": [],
    }
    
    for line in lines:
        # Parsear línea de progreso: [DKC2] step=... upd=... loss=... avg_skill_R=...
        match = re.search(r'\[(\w+)\] step=\s*(\d+,?\d*)\s+upd=\s*(\d+)\s+loss=\s*([\d.]+)\s+avg_skill_R=\s*([\d.-]+)', line)
        if match:
            game, step, upd, loss, avg_r = match.groups()
            data["steps"].append(int(step.replace(",", "")))
            data["updates"].append(int(upd))
            data["losses"].append(float(loss))
            data["avg_rewards"].append(float(avg_r))
        
        # Parsear snapshots de liga: [LEAGUE] nueva snapshot skill='...' score=...
        match = re.search(r'\[LEAGUE\] nueva snapshot skill=\'(\w+)\'\s+score=([\d.-]+)', line)
        if match:
            skill, score = match.groups()
            data["league_snapshots"].append({"skill": skill, "score": float(score)})
    
    return data


def generate_report(data, game="DKC2"):
    """Genera reporte en Markdown."""
    lines = []
    
    lines.append(f"# 📈 Reporte de Sesión de Entrenamiento — {game}")
    lines.append(f"\n**Generado:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
    
    if data["steps"]:
        lines.append("## 📊 Progreso General\n")
        lines.append(f"- **Total de pasos:** {data['steps'][-1]:,}")
        lines.append(f"- **Actualizaciones PPO:** {data['updates'][-1]:,}")
        lines.append(f"- **Loss final:** {data['losses'][-1]:.4f}")
        lines.append(f"- **Reward promedio final:** {data['avg_rewards'][-1]:.2f}\n")
    
    if data["league_snapshots"]:
        lines.append("## 🏆 Snapshots de Liga Generados\n")
        
        skill_best = defaultdict(lambda: {"score": float("-inf"), "count": 0})
        for snap in data["league_snapshots"]:
            skill = snap["skill"]
            score = snap["score"]
            skill_best[skill]["count"] += 1
            if score > skill_best[skill]["score"]:
                skill_best[skill]["score"] = score
        
        lines.append("| Skill | Snapshots | Mejor Score |")
        lines.append("|-------|-----------|-------------|")
        for skill, info in sorted(skill_best.items()):
            lines.append(f"| {skill} | {info['count']} | {info['score']:.2f} |")
        lines.append("")
    
    if data["losses"]:
        lines.append("## 📉 Convergencia de Loss\n")
        lines.append("```")
        lines.append(f"Inicial: {data['losses'][0]:.4f}")
        if len(data['losses']) > 1:
            mid = len(data['losses']) // 2
            lines.append(f"Medio:   {data['losses'][mid]:.4f}")
        lines.append(f"Final:   {data['losses'][-1]:.4f}")
        lines.append("```\n")
    
    if data["avg_rewards"]:
        lines.append("## 🎯 Evolución de Reward\n")
        lines.append("```")
        for i in range(0, len(data["avg_rewards"]), max(1, len(data["avg_rewards"]) // 10)):
            step = data["steps"][i]
            reward = data["avg_rewards"][i]
            lines.append(f"Step {step:>8,}: {reward:>8.2f}")
        lines.append("```\n")
    
    lines.append("---\n")
    lines.append("*Generado automáticamente por `training_session_reporter.py`*")
    
    return "\n".join(lines)


def main():
    p = argparse.ArgumentParser(description="Genera reporte de sesión de entrenamiento")
    p.add_argument("log_file", help="Archivo de log (.log o .txt)")
    p.add_argument("--output", "-o", help="Archivo de salida (.md)")
    p.add_argument("--game", default="DKC2", help="Nombre del juego")
    
    args = p.parse_args()
    
    try:
        data = parse_training_log(args.log_file)
        report = generate_report(data, game=args.game)
        
        if args.output:
            with open(args.output, "w") as f:
                f.write(report)
            print(f"✅ Reporte guardado en: {args.output}")
        else:
            print(report)
    
    except FileNotFoundError:
        print(f"ERROR: Archivo no encontrado: {args.log_file}")
        sys.exit(1)
    except Exception as e:
        print(f"ERROR: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
