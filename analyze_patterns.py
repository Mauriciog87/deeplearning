"""Within-session temporal diagnostics. All results are computed from the selected history."""

from collections import Counter
from itertools import pairwise

from analyze_data import format_transitions, format_uniformity, run_reports
from src.database.models import Spin
from src.utils.near_miss import EUROPEAN_WHEEL_ORDER, get_wheel_distance


def pattern_report(numbers, window=20):
    if window < 1:
        raise ValueError("La ventana debe ser positiva")
    if not numbers:
        return "Sesión sin giros."

    counts = Counter(numbers)
    spins = [Spin(number=number) for number in numbers]
    colors = [spin.color for spin in spins]
    lines = [f"Giros registrados  {len(numbers)}", "Repeticiones según la distancia temporal"]
    for lag in (1, 2, 3):
        pairs = len(numbers) - lag
        if pairs > 0:
            matches = sum(a == b for a, b in zip(numbers, numbers[lag:]))
            lines.append(f"  Retardo {lag}   {matches}/{pairs} ({matches / pairs:.1%}), "
                         f"esperado bajo uniformidad independiente {1 / 37:.1%}")

    lines.extend(format_transitions(colors, "color"))
    lines.extend(format_transitions([spin.dozen for spin in spins], "docena"))
    lines.append("Resultados tras rachas de color, con ventanas solapadas")
    for color in ("red", "black"):
        for length in (2, 3, 4):
            next_colors = Counter(colors[i] for i in range(length, len(colors))
                                  if colors[i - length:i] == [color] * length)
            total = sum(next_colors.values())
            if total:
                lines.append(f"  {length} de {color}   continúan {next_colors[color]}/{total}, "
                             f"cero {next_colors['green']}/{total}")

    lines.append("Sectores de la rueda")
    for offset in range(0, 37, 5):
        sector = EUROPEAN_WHEEL_ORDER[offset:offset + 5]
        hits = sum(counts[number] for number in sector)
        lines.append(f"  {sector}   {hits}/{len(numbers)} ({hits / len(numbers):.1%}), "
                     f"esperado {len(sector) / 37:.1%}")

    if len(numbers) > 1:
        hits = sum(1 <= get_wheel_distance(a, b) <= 2 for a, b in pairwise(numbers))
        lines.append(f"Vecinos a distancia 1 o 2, sin repeticiones  {hits}/{len(numbers) - 1}, "
                     f"esperado {4 / 37:.1%}")
    if len(numbers) > window:
        hits = sum(numbers[i] not in numbers[i - window:i] for i in range(window, len(numbers)))
        total = len(numbers) - window
        lines.append(f"Número ausente en los {window} giros anteriores  {hits}/{total} ({hits / total:.2%}), "
                     f"esperado bajo uniformidad independiente {(36 / 37) ** window:.2%}")
    lines.append(f"Números más frecuentes y sus conteos  {counts.most_common(5)}")
    lines.append("Las frecuencias, rachas y transiciones anteriores son descriptivas.")
    lines.extend(format_uniformity(numbers))
    return "\n".join(lines)


if __name__ == "__main__":
    raise SystemExit(run_reports(pattern_report))
