"""Informe de evaluación a partir de logs/intentos.csv.

    python src/evaluar.py [--log ruta.csv]

Para tener datos, se arranca la app con una etiqueta y se hacen intentos
reales, por ejemplo:

    python src/main.py --etiqueta genuino        # el propio usuario
    python src/main.py --etiqueta impostor       # otra persona que dice ser el usuario
    python src/main.py --etiqueta foto           # foto del usuario en el móvil o impresa
    python src/main.py --etiqueta video          # vídeo del usuario en otra pantalla
    python src/main.py --etiqueta audio_grabado  # el usuario delante, pero la voz sale de una grabación
    python src/main.py --etiqueta clon_voz       # voz clonada (p. ej. con XTTS, práctica 5)

Genera resultados/evaluacion.md, resultados/evaluacion.json y las gráficas.
"""
import argparse
import json
import sys
from collections import Counter, defaultdict

import numpy as np

import config
import metrics
import session_log

GRANTED = ("concedido", "concedido_limitado")
ATTACKS = ("foto", "video", "audio_grabado", "clon_voz")


def fnum(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return float("nan")


def mean_or_nan(values):
    values = [v for v in values if v == v]
    return float(np.mean(values)) if values else float("nan")


def pct(x):
    return "—" if x != x else f"{100 * x:.0f} %"


def by_label(rows):
    groups = defaultdict(list)
    for r in rows:
        groups[r.get("etiqueta") or "sin_etiqueta"].append(r)
    return groups


def summarize(rows):
    groups = by_label(rows)
    out = {"total": len(rows), "etiquetas": {}}
    for label, rs in sorted(groups.items()):
        dec = Counter(r["decision"] for r in rs)
        granted = [r["decision"] in GRANTED for r in rs]
        total_t = [fnum(r["t_reto_s"]) + (fnum(r["t_frase_s"]) if r["t_frase_s"] else 0) + fnum(r["t_analisis_s"])
                   for r in rs]
        out["etiquetas"][label] = {
            "n": len(rs),
            "aceptados": int(sum(granted)),
            "tasa_aceptacion": metrics.rate(granted),
            "decisiones": dict(dec),
            "motivos_rechazo": dict(Counter(r["motivo"] for r in rs if r["decision"] not in GRANTED)),
            "cara_media": float(np.nanmean([fnum(r["cara_puntuacion"]) for r in rs])) if rs else float("nan"),
            "voz_media": mean_or_nan([fnum(r["voz_puntuacion"]) for r in rs]),
            "t_analisis": metrics.percentiles([fnum(r["t_analisis_s"]) for r in rs]),
            "t_total": metrics.percentiles(total_t),
            "fps": float(np.nanmean([fnum(r["fps_medio"]) for r in rs])),
        }
    gen = groups.get("genuino", [])
    imp = groups.get("impostor", [])
    for key, col in (("cara", "cara_puntuacion"), ("voz", "voz_puntuacion")):
        g = [fnum(r[col]) for r in gen if fnum(r[col]) == fnum(r[col])]
        i = [fnum(r[col]) for r in imp if fnum(r[col]) == fnum(r[col])]
        if g and i:
            e, t = metrics.eer(g, i)
            thr = (config.load().cara.umbral_identidad if key == "cara" else config.load().voz.umbral_identidad)
            frr, far = metrics.error_rates(g, i, thr)
            out[f"umbral_{key}"] = {"eer": e, "umbral_eer": t, "umbral_actual": thr, "frr": frr, "far": far,
                                    "n_genuino": len(g), "n_impostor": len(i)}
    return out


def plots(rows, folder):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return []
    files = []
    groups = by_label(rows)
    for col, name, thr in (("cara_puntuacion", "cara", config.load().cara.umbral_identidad),
                           ("voz_puntuacion", "voz", config.load().voz.umbral_identidad)):
        fig, ax = plt.subplots(figsize=(7, 3.5))
        drawn = False
        for label, rs in sorted(groups.items()):
            vals = [fnum(r[col]) for r in rs if fnum(r[col]) == fnum(r[col])]
            if vals:
                ax.hist(vals, bins=20, range=(-0.2, 1.0), alpha=0.55, label=f"{label} (n={len(vals)})")
                drawn = True
        if not drawn:
            plt.close(fig)
            continue
        ax.axvline(thr, color="k", linestyle="--", label=f"umbral {thr:.2f}")
        ax.set_xlabel(f"similitud de {name} (coseno)")
        ax.set_ylabel("intentos")
        ax.legend(fontsize=8)
        fig.tight_layout()
        path = folder / f"evaluacion_{name}.png"
        fig.savefig(path, dpi=130)
        plt.close(fig)
        files.append(path.name)
    return files


def report(summary, figures):
    lines = ["# Evaluación del verificador", "",
             f"Intentos registrados: {summary['total']}. Datos de logs/intentos.csv (intentos reales).", ""]
    lines += ["## Resultados por tipo de intento", "",
              "| tipo | n | aceptados | tasa de aceptación | t. análisis p50 | t. total p50 | t. total p90 | fps |",
              "|---|---|---|---|---|---|---|---|"]
    for label, s in summary["etiquetas"].items():
        lines.append(f"| {label} | {s['n']} | {s['aceptados']} | {pct(s['tasa_aceptacion'])} | "
                     f"{s['t_analisis'][50]:.2f} s | {s['t_total'][50]:.1f} s | {s['t_total'][90]:.1f} s | {s['fps']:.0f} |")
    lines += ["", "Para «genuino», 1 − tasa de aceptación es la tasa de falso rechazo (FRR). "
              "Para los ataques, la tasa de aceptación es la tasa de ataques que se cuelan.", ""]
    lines += ["## Por qué se rechazó cada intento", ""]
    for label, s in summary["etiquetas"].items():
        if s["motivos_rechazo"]:
            lines.append(f"**{label}**")
            for motivo, n in sorted(s["motivos_rechazo"].items(), key=lambda x: -x[1]):
                lines.append(f"- {motivo}: {n}")
            lines.append("")
    for key in ("cara", "voz"):
        u = summary.get(f"umbral_{key}")
        if u:
            lines += [f"## Umbral de {key} (genuino frente a impostor)", "",
                      f"- Intentos: {u['n_genuino']} genuinos, {u['n_impostor']} de impostor",
                      f"- Con el umbral actual ({u['umbral_actual']:.3f}): FRR {pct(u['frr'])}, FAR {pct(u['far'])}",
                      f"- EER {pct(u['eer'])} con umbral {u['umbral_eer']:.3f}", ""]
    missing = [a for a in ("genuino", "impostor") + ATTACKS if a not in summary["etiquetas"]]
    if missing:
        lines += ["## Tipos sin datos", "", "No hay intentos de: " + ", ".join(missing) + ".", ""]
    for f in figures:
        lines += [f"![{f}]({f})", ""]
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--log", default=None)
    args = ap.parse_args()
    rows = session_log.read(args.log)
    if not rows:
        print("No hay intentos en el registro. Arranca la app con --etiqueta y haz intentos reales primero.")
        return 1
    config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    summary = summarize(rows)
    figures = plots(rows, config.RESULTS_DIR)
    (config.RESULTS_DIR / "evaluacion.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2),
                                                         encoding="utf-8")
    text = report(summary, figures)
    (config.RESULTS_DIR / "evaluacion.md").write_text(text, encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
