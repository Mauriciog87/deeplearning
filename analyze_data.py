"""Read-only descriptive reports, with independent histories per session."""

import argparse
import sqlite3
from collections import Counter, defaultdict
from contextlib import closing
from itertools import groupby, pairwise
from pathlib import Path
from statistics import mean

from src.console import configure_console
from src.database.models import DEFAULT_DB_PATH, Spin
from src.settlement import validate_number
from src.utils.analysis import compute_chi_square


def read_sessions(path=DEFAULT_DB_PATH, session_id=None):
    """Read exactly one ordered snapshot without initializing or modifying a database."""
    query = """
        SELECT s.id, s.name, s.source, sp.number
        FROM sessions s LEFT JOIN spins sp ON sp.session_id = s.id
    """
    params = ()
    if session_id is not None:
        query += " WHERE s.id = ?"
        params = (session_id,)
    query += " ORDER BY s.id, sp.timestamp, sp.id"
    with closing(sqlite3.connect(Path(path).resolve().as_uri() + "?mode=ro", uri=True)) as db:
        for session, rows in groupby(db.execute(query, params), key=lambda row: row[:3]):
            yield session, [validate_number(row[3]) for row in rows if row[3] is not None]


def transitions(values):
    result = defaultdict(Counter)
    for previous, current in pairwise(values):
        result[previous][current] += 1
    return result


def format_transitions(values, label):
    lines = [f"Transiciones de {label}"]
    for previous, counts in sorted(transitions(values).items()):
        total = sum(counts.values())
        cells = [f"{value}={count}/{total} ({count / total:.1%})" for value, count in sorted(counts.items())]
        lines.append(f"  {previous} -> " + ", ".join(cells))
    return lines


def format_uniformity(numbers):
    test = compute_chi_square(numbers)
    conclusion = ("Se rechaza la uniformidad al 5 %." if test['p_value'] < .05
                  else "La muestra no permite rechazar la uniformidad al 5 %.")
    return [
        f"Uniformidad por sesión, n={len(numbers)}, método={test['method']}",
        f"Chi² = {test['chi_square']:.2f}, p={test['p_value']:.6g}. {conclusion}",
        "La prueba supone giros independientes y un tamaño de muestra fijado de antemano.",
        "Los resultados de cada sesión se informan por separado, sin ajuste entre sesiones.",
    ]


def data_report(numbers):
    if not numbers:
        return "Sesión sin giros."
    n = len(numbers)
    counts = Counter(numbers)
    ordered = sorted(range(37), key=lambda number: (-counts[number], number))
    lines = [f"Giros registrados  {n}", "Frecuencias de mayor a menor"]
    for number in ordered:
        lines.append(f"  {number:2d}   {counts[number]} ({counts[number] / n:.1%})")
    components = [Spin.get_components_from_number(number) for number in numbers]
    for key, label in (("color", "Color"), ("parity", "Paridad"), ("high_low", "Mitad"),
                       ("dozen", "Docena"), ("column", "Columna")):
        categories = [spin[key] for spin in components]
        lines.append(label)
        lines.extend(f"  {value}   {count} ({count / n:.1%})" for value, count in sorted(Counter(categories).items()))
        if key in ("color", "dozen"):
            streaks = [sum(1 for _ in run) for value, run in groupby(categories) if value not in (0, 'green')]
            repeated = [length for length in streaks if length > 1]
            lines.append(f"Rachas de {label.lower()} de dos o más giros  {len(repeated)}")
            if repeated:
                lines.append(f"  Máxima {max(repeated)}, media {mean(repeated):.2f}")
        if key == "dozen":
            lines.extend(format_transitions(categories, "docena"))
    lines.append(f"Números ausentes  {[number for number in range(37) if not counts[number]]}")
    lines.extend(format_uniformity(numbers))
    return "\n".join(lines)


def run_reports(report, argv=None):
    configure_console()
    parser = argparse.ArgumentParser(description="Análisis descriptivo por sesión")
    parser.add_argument("--database", type=Path, default=DEFAULT_DB_PATH)
    parser.add_argument("--session", type=int)
    args = parser.parse_args(argv)
    printed = False
    try:
        for (session_id, name, source), numbers in read_sessions(args.database, args.session):
            print(f"\nSesión {session_id} · {name} ({source})")
            print(report(numbers))
            printed = True
    except (sqlite3.Error, ValueError, OSError) as exc:
        print(f"No se pudo analizar la base de datos. {exc}")
        return 1
    if not printed:
        print("No hay sesiones para analizar.")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(run_reports(data_report))
