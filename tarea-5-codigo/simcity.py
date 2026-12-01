# Equipo (nombre del grupo): Cyberleak
# Integrantes (nombre y cédula, uno por línea):
# - Luis Rivera, 27.773.794
# - Andres Arrieta, 30.496.624
# - Richard Yrady, 30.715.365

# haga su tarea aqui

import json
import math
import re
import sys
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

BASE_DIR = Path(__file__).resolve().parent

ROWS = 15
COLS = 29
COLUMN_LABELS: List[str] = [chr(ord("A") + i) for i in range(26)] + ["AA", "AB", "AC"]
COL_TO_INDEX: Dict[str, int] = {label: idx for idx, label in enumerate(COLUMN_LABELS)}

ZONE_SIZE = 3
MAX_ZONE_LEVEL = 27
NEARBY_DISTANCE = 10
COORD_REGEX = re.compile(r"^([A-Za-z]+)(\d+)$")


class Zone:
    """Represents a 3x3 residential, commercial, or industrial zone."""

    def __init__(
        self,
        kind: str,
        col: int,
        row: int,
        level: int = 0,
        decreased_last_tick: bool = False,
    ):
        self.kind = kind.lower()  # 'r', 'c', or 'i'
        self.col = col
        self.row = row
        self.level = max(0, min(MAX_ZONE_LEVEL, int(level)))
        self.decreased_last_tick = bool(decreased_last_tick)

    def occupied_cells(self) -> List[Tuple[int, int]]:
        """Returns all 9 (row, col) cells covered by this 3x3 zone."""
        return [
            (self.row + dr, self.col + dc)
            for dr in range(ZONE_SIZE)
            for dc in range(ZONE_SIZE)
        ]

    def adjacent_cells(self) -> List[Tuple[int, int]]:
        """Returns the orthogonal (non-diagonal) perimeter cells around the 3x3 zone."""
        adj: List[Tuple[int, int]] = []
        # Top and bottom edges
        for dc in range(ZONE_SIZE):
            c = self.col + dc
            if self.row - 1 >= 0:
                adj.append((self.row - 1, c))
            if self.row + ZONE_SIZE < ROWS:
                adj.append((self.row + ZONE_SIZE, c))
        # Left and right edges
        for dr in range(ZONE_SIZE):
            r = self.row + dr
            if self.col - 1 >= 0:
                adj.append((r, self.col - 1))
            if self.col + ZONE_SIZE < COLS:
                adj.append((r, self.col + ZONE_SIZE))
        return adj

    def render_cell(self, row: int, col: int) -> str:
        """Renders the 3-character string for cell (row, col) inside this zone."""
        dr = row - self.row
        dc = col - self.col
        start_idx = dr * 9 + dc * 3
        upper_ch = self.kind.upper()
        lower_ch = self.kind.lower()
        return "".join(
            upper_ch if (start_idx + offset) < self.level else lower_ch
            for offset in range(3)
        )

    def to_dict(self) -> Dict[str, object]:
        return {
            "kind": self.kind,
            "col": self.col,
            "row": self.row,
            "level": self.level,
            "decreased_last_tick": self.decreased_last_tick,
        }


class RoadCell:
    """Represents a single grid cell occupied by a road segment or intersection."""

    def __init__(
        self,
        row: int,
        col: int,
        horizontal: bool = False,
        vertical: bool = False,
        traffic: int = 0,
        decreased_last_tick: bool = False,
    ):
        self.row = row
        self.col = col
        self.horizontal = bool(horizontal)
        self.vertical = bool(vertical)
        self.traffic = max(0, int(traffic))
        self.decreased_last_tick = bool(decreased_last_tick)

    @property
    def is_intersection(self) -> bool:
        return self.horizontal and self.vertical

    def render(self) -> str:
        """Renders the 3-character representation of this road cell with traffic."""
        if self.traffic <= 1:
            if self.is_intersection:
                return ":+:"
            if self.horizontal:
                return "==="
            return "| |"

        if self.traffic < 10:
            digit = str(self.traffic)
            if self.is_intersection:
                return f":{digit}:"
            if self.horizontal:
                return f"={digit}="
            return f"|{digit}|"

        if self.traffic < 100:
            digits = str(self.traffic)
            if self.is_intersection:
                return f":{digits}"
            if self.horizontal:
                return f"={digits}"
            return f"|{digits}"

        return f"{min(self.traffic, 999):>3}"

    def to_dict(self) -> Dict[str, object]:
        return {
            "row": self.row,
            "col": self.col,
            "horizontal": self.horizontal,
            "vertical": self.vertical,
            "traffic": self.traffic,
            "decreased_last_tick": self.decreased_last_tick,
        }


def zone_manhattan_distance(zone_a: Zone, zone_b: Zone) -> int:
    """Computes minimum Manhattan distance between the borders of two 3x3 zones."""
    a_r0, a_r1 = zone_a.row, zone_a.row + ZONE_SIZE - 1
    a_c0, a_c1 = zone_a.col, zone_a.col + ZONE_SIZE - 1
    b_r0, b_r1 = zone_b.row, zone_b.row + ZONE_SIZE - 1
    b_c0, b_c1 = zone_b.col, zone_b.col + ZONE_SIZE - 1

    if a_r1 < b_r0:
        dr = b_r0 - a_r1
    elif b_r1 < a_r0:
        dr = a_r0 - b_r1
    else:
        dr = 0

    if a_c1 < b_c0:
        dc = b_c0 - a_c1
    elif b_c1 < a_c0:
        dc = a_c0 - b_c1
    else:
        dc = 0

    return dr + dc


class CityGrid:
    """Manages zones, roads, rendering, persistence, and cellular automaton ticks."""

    def __init__(self) -> None:
        self.zones: List[Zone] = []
        self.zone_cell_map: Dict[Tuple[int, int], Zone] = {}
        self.roads: Dict[Tuple[int, int], RoadCell] = {}
        self.tick_count: int = 0

    def add_zone(self, kind: str, col: int, row: int) -> Optional[str]:
        """Adds a 3x3 zone if valid; returns Spanish error string on failure."""
        if kind not in ("r", "c", "i"):
            return "Error: tipo de zona inválido."
        if col < 0 or row < 0 or col + ZONE_SIZE > COLS or row + ZONE_SIZE > ROWS:
            return "Error: la zona se sale de los límites de la cuadrícula."

        new_zone = Zone(kind=kind, col=col, row=row, level=0, decreased_last_tick=False)
        cells = new_zone.occupied_cells()

        for cell in cells:
            if cell in self.zone_cell_map or cell in self.roads:
                return "Error: la celda está ocupada."

        self.zones.append(new_zone)
        for cell in cells:
            self.zone_cell_map[cell] = new_zone
        return None

    def add_road(
        self, start_col: int, start_row: int, end_col: int, end_row: int, orientation: str
    ) -> Optional[str]:
        """Adds a horizontal ('h') or vertical ('v') road atomically; returns error on failure."""
        if not (0 <= start_col < COLS and 0 <= end_col < COLS):
            return "Error: la arteria vial se sale de las columnas válidas (A-AC)."
        if not (0 <= start_row < ROWS and 0 <= end_row < ROWS):
            return "Error: la arteria vial se sale de las filas válidas (1-15)."

        segment_cells: List[Tuple[int, int]] = []
        if orientation == "h":
            if start_row != end_row:
                return "Error: una arteria horizontal debe estar en la misma fila."
            c_min, c_max = min(start_col, end_col), max(start_col, end_col)
            segment_cells = [(start_row, c) for c in range(c_min, c_max + 1)]
        elif orientation == "v":
            if start_col != end_col:
                return "Error: una arteria vertical debe estar en la misma columna."
            r_min, r_max = min(start_row, end_row), max(start_row, end_row)
            segment_cells = [(r, start_col) for r in range(r_min, r_max + 1)]
        else:
            return "Error: orientación de arteria vial inválida."

        # Validate all cells before mutating the grid
        for cell in segment_cells:
            if cell in self.zone_cell_map:
                return "Error: la celda está ocupada por una zona."
            existing_road = self.roads.get(cell)
            if existing_road is not None:
                if existing_road.is_intersection:
                    return "Error: ya existe una intersección en esa celda."
                if orientation == "h" and existing_road.horizontal:
                    return "Error: ya existe una arteria vial horizontal en esa celda."
                if orientation == "v" and existing_road.vertical:
                    return "Error: ya existe una arteria vial vertical en esa celda."

        # Commit road cells
        for r, c in segment_cells:
            existing_road = self.roads.get((r, c))
            if existing_road is None:
                self.roads[(r, c)] = RoadCell(
                    row=r,
                    col=c,
                    horizontal=(orientation == "h"),
                    vertical=(orientation == "v"),
                    traffic=0,
                    decreased_last_tick=False,
                )
            else:
                if orientation == "h":
                    existing_road.horizontal = True
                else:
                    existing_road.vertical = True

        # Update traffic immediately without changing historical decay flags
        self._recompute_traffic(update_decay_flags=False)
        return None

    def _compute_raw_traffic_map(self) -> Dict[Tuple[int, int], int]:
        """Computes integer traffic for every road cell from adjacent zones + 1-hop road propagation."""
        direct_traffic: Dict[Tuple[int, int], float] = {}
        for (r, c) in self.roads:
            seen_zones: Set[int] = set()
            total = 0.0
            for nr, nc in ((r - 1, c), (r + 1, c), (r, c - 1), (r, c + 1)):
                zone = self.zone_cell_map.get((nr, nc))
                if zone is not None and id(zone) not in seen_zones:
                    seen_zones.add(id(zone))
                    total += math.sqrt(zone.level)
            direct_traffic[(r, c)] = total

        final_traffic: Dict[Tuple[int, int], int] = {}
        for (r, c) in self.roads:
            total = direct_traffic[(r, c)]
            for nr, nc in ((r - 1, c), (r + 1, c), (r, c - 1), (r, c + 1)):
                if (nr, nc) in direct_traffic:
                    adj_direct = direct_traffic[(nr, nc)]
                    if adj_direct > 0.0:
                        total += math.sqrt(adj_direct)
            final_traffic[(r, c)] = int(round(total))
        return final_traffic

    def _recompute_traffic(self, update_decay_flags: bool) -> None:
        new_traffic = self._compute_raw_traffic_map()
        for coord, road in self.roads.items():
            prev_t = road.traffic
            curr_t = new_traffic[coord]
            if update_decay_flags:
                road.decreased_last_tick = curr_t < prev_t
            road.traffic = curr_t

    def step_tick(self) -> None:
        """Advances the simulation by one tick synchronously evaluating all zones and road traffic."""
        # Snapshot current state for synchronous evaluation
        zone_deltas: List[int] = []

        for zone in self.zones:
            adj_roads: List[RoadCell] = [
                self.roads[coord]
                for coord in zone.adjacent_cells()
                if coord in self.roads
            ]

            nearby_res: List[Zone] = []
            nearby_com: List[Zone] = []
            nearby_ind: List[Zone] = []
            for other in self.zones:
                if other is zone:
                    continue
                if zone_manhattan_distance(zone, other) <= NEARBY_DISTANCE:
                    if other.kind == "r":
                        nearby_res.append(other)
                    elif other.kind == "c":
                        nearby_com.append(other)
                    elif other.kind == "i":
                        nearby_ind.append(other)

            growth_votes = 0
            decay_votes = 0
            sqrt_level = math.sqrt(zone.level)

            if zone.kind == "r":
                # Residential growth (+1 each)
                growth_votes += len(adj_roads)
                growth_votes += sum(1 for z in nearby_ind if z.level < 18)
                growth_votes += sum(1 for z in nearby_com if z.level > sqrt_level)

                # Residential decay (+2 each)
                decay_votes += 2 * sum(1 for road in adj_roads if road.traffic > 5)
                if len(nearby_ind) > 10:
                    decay_votes += 2 * (len(nearby_ind) - 10)
                decay_votes += 2 * sum(1 for z in nearby_com if z.decreased_last_tick)

            elif zone.kind == "c":
                # Commercial growth (+1 each)
                growth_votes += sum(1 for road in adj_roads if road.traffic > 5)
                growth_votes += len(nearby_res)
                growth_votes += sum(1 for z in nearby_ind if z.level > sqrt_level)

                # Commercial decay (+2 each)
                decay_votes += 2 * sum(
                    1 for road in adj_roads if road.decreased_last_tick
                )
                decay_votes += 2 * sum(1 for z in nearby_res if z.decreased_last_tick)
                decay_votes += 2 * sum(1 for z in nearby_ind if z.decreased_last_tick)

            elif zone.kind == "i":
                # Industrial growth (+1 each)
                growth_votes += len(adj_roads)
                growth_votes += len(nearby_res)
                growth_votes += sum(1 for z in nearby_com if z.level > sqrt_level)

                # Industrial decay (+2 each)
                nearby_all = nearby_res + nearby_com + nearby_ind
                decay_votes += 2 * sum(1 for z in nearby_all if z.decreased_last_tick)

            if growth_votes > decay_votes:
                zone_deltas.append(1)
            elif decay_votes > growth_votes:
                zone_deltas.append(-1)
            else:
                zone_deltas.append(0)

        # Apply zone updates synchronously
        for zone, delta in zip(self.zones, zone_deltas):
            old_level = zone.level
            new_level = max(0, min(MAX_ZONE_LEVEL, old_level + delta))
            zone.level = new_level
            zone.decreased_last_tick = new_level < old_level

        # Recalculate road traffic based on updated zone levels
        self._recompute_traffic(update_decay_flags=True)
        self.tick_count += 1

    def render(self) -> str:
        """Renders the full 16-line grid (column header + 15 numbered rows)."""
        header_cells = "".join(
            f" {label} " if len(label) == 1 else f"{label} "
            for label in COLUMN_LABELS
        )
        lines: List[str] = [("  " + header_cells).rstrip()]

        for r in range(ROWS):
            row_cells: List[str] = []
            for c in range(COLS):
                zone = self.zone_cell_map.get((r, c))
                if zone is not None:
                    row_cells.append(zone.render_cell(r, c))
                elif (r, c) in self.roads:
                    row_cells.append(self.roads[(r, c)].render())
                else:
                    row_cells.append("   ")
            line = f"{r + 1:<2}" + "".join(row_cells)
            lines.append(line.rstrip())

        return "\n".join(lines)

    def save_to_file(self, filepath: Path) -> None:
        payload = {
            "version": 1,
            "tick_count": self.tick_count,
            "zones": [z.to_dict() for z in self.zones],
            "roads": [
                self.roads[coord].to_dict() for coord in sorted(self.roads.keys())
            ],
        }
        filepath.parent.mkdir(parents=True, exist_ok=True)
        with open(filepath, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)

    @classmethod
    def load_from_file(cls, filepath: Path) -> "CityGrid":
        with open(filepath, "r", encoding="utf-8") as f:
            data = json.load(f)

        if not isinstance(data, dict) or "zones" not in data or "roads" not in data:
            raise ValueError("Formato de archivo inválido.")

        grid = cls()
        grid.tick_count = int(data.get("tick_count", 0))

        for raw_z in data["zones"]:
            kind = str(raw_z["kind"]).lower()
            col = int(raw_z["col"])
            row = int(raw_z["row"])
            level = int(raw_z.get("level", 0))
            decreased = bool(raw_z.get("decreased_last_tick", False))
            if kind not in ("r", "c", "i"):
                raise ValueError(f"Tipo de zona inválido: {kind}")
            if col < 0 or row < 0 or col + ZONE_SIZE > COLS or row + ZONE_SIZE > ROWS:
                raise ValueError("Zona fuera de los límites de la cuadrícula.")
            zone = Zone(kind=kind, col=col, row=row, level=level, decreased_last_tick=decreased)
            for cell in zone.occupied_cells():
                if cell in grid.zone_cell_map:
                    raise ValueError("Zonas solapadas en el archivo.")
                grid.zone_cell_map[cell] = zone
            grid.zones.append(zone)

        has_explicit_traffic = False
        for raw_r in data["roads"]:
            row = int(raw_r["row"])
            col = int(raw_r["col"])
            horizontal = bool(raw_r.get("horizontal", False))
            vertical = bool(raw_r.get("vertical", False))
            if not (0 <= row < ROWS and 0 <= col < COLS):
                raise ValueError("Arteria vial fuera de los límites de la cuadrícula.")
            if not horizontal and not vertical:
                raise ValueError("Celda de arteria sin orientación.")
            if (row, col) in grid.zone_cell_map:
                raise ValueError("Arteria solapada con una zona en el archivo.")
            if "traffic" in raw_r:
                has_explicit_traffic = True
            grid.roads[(row, col)] = RoadCell(
                row=row,
                col=col,
                horizontal=horizontal,
                vertical=vertical,
                traffic=int(raw_r.get("traffic", 0)),
                decreased_last_tick=bool(raw_r.get("decreased_last_tick", False)),
            )

        if not has_explicit_traffic:
            grid._recompute_traffic(update_decay_flags=False)

        return grid


def resolve_path(raw_path: str) -> Path:
    """Resolves relative paths against the directory containing simcity.py."""
    cleaned = raw_path.strip().strip('"').strip("'")
    path = Path(cleaned)
    if path.is_absolute():
        return path
    return BASE_DIR / path


def parse_col_row(col_str: str, row_str: str) -> Tuple[int, int]:
    """Parses column label (A-AC) and 1-based row number (1-15) into 0-based indices."""
    col_key = col_str.upper()
    if col_key not in COL_TO_INDEX:
        raise ValueError(f"columna inválida '{col_str}' (use A-AC).")
    if not row_str.isdigit():
        raise ValueError(f"fila inválida '{row_str}' (use 1-15).")
    row_num = int(row_str)
    if not (1 <= row_num <= ROWS):
        raise ValueError(f"fila fuera de rango '{row_num}' (use 1-15).")
    return COL_TO_INDEX[col_key], row_num - 1


def parse_cell_tokens(tokens: List[str]) -> Tuple[int, int]:
    """Parses either ['C', '4'] or ['C4'] into 0-based (col, row)."""
    if len(tokens) == 2:
        return parse_col_row(tokens[0], tokens[1])
    if len(tokens) == 1:
        match = COORD_REGEX.match(tokens[0])
        if not match:
            raise ValueError(f"coordenada inválida '{tokens[0]}'.")
        return parse_col_row(match.group(1), match.group(2))
    raise ValueError("cantidad de argumentos inválida para la coordenada.")


def parse_road_command(args: List[str]) -> Tuple[int, int, int, int, str]:
    """Parses road arguments supporting 'c 7 p', 'F 4 9', 'C7 P', 'F4 9', 'C7 P7', 'F4 F9'."""
    if len(args) == 3:
        start_col, start_row = parse_col_row(args[0], args[1])
        end_token = args[2]
    elif len(args) == 2:
        start_col, start_row = parse_cell_tokens([args[0]])
        end_token = args[1]
    else:
        raise ValueError("uso esperado: a <columna> <fila> <fin> (ej. 'a c 7 p' o 'a F 4 9').")

    if end_token.isalpha():
        end_key = end_token.upper()
        if end_key not in COL_TO_INDEX:
            raise ValueError(f"columna destino inválida '{end_token}' (use A-AC).")
        return start_col, start_row, COL_TO_INDEX[end_key], start_row, "h"

    if end_token.isdigit():
        end_row_num = int(end_token)
        if not (1 <= end_row_num <= ROWS):
            raise ValueError(f"fila destino fuera de rango '{end_token}' (use 1-15).")
        return start_col, start_row, start_col, end_row_num - 1, "v"

    match = COORD_REGEX.match(end_token)
    if match:
        end_col, end_row = parse_col_row(match.group(1), match.group(2))
        if end_row == start_row:
            return start_col, start_row, end_col, end_row, "h"
        if end_col == start_col:
            return start_col, start_row, end_col, end_row, "v"
        raise ValueError("las arterias viales deben ser estrictamente horizontales o verticales.")

    raise ValueError(f"destino de arteria inválido '{end_token}'.")


def main() -> None:
    city = CityGrid()
    is_tty = sys.stdin.isatty()
    print(city.render())

    while True:
        try:
            raw_line = input("> ")
            if not is_tty:
                print()
        except (EOFError, KeyboardInterrupt):
            break

        line = raw_line.strip()

        # Empty input -> advance 1 tick and print updated grid
        if not line:
            city.step_tick()
            print(city.render())
            continue

        parts = line.split()
        cmd = parts[0].lower()

        if cmd == "salir":
            break

        if cmd in ("r", "c", "i"):
            try:
                col, row = parse_cell_tokens(parts[1:])
            except ValueError as exc:
                print(f"Error: {exc}")
                continue

            err = city.add_zone(cmd, col, row)
            if err:
                print(err)
            else:
                print(city.render())

        elif cmd == "a":
            try:
                sc, sr, ec, er, orient = parse_road_command(parts[1:])
            except ValueError as exc:
                print(f"Error: {exc}")
                continue

            err = city.add_road(sc, sr, ec, er, orient)
            if err:
                print(err)
            else:
                print(city.render())

        elif cmd == "guardar":
            rest = line.split(maxsplit=1)
            if len(rest) < 2 or not rest[1].strip():
                print("Error: debe indicar la ruta del archivo para guardar.")
                continue
            target = resolve_path(rest[1])
            try:
                city.save_to_file(target)
                print(f"Ciudad guardada en '{rest[1].strip()}'.")
            except OSError as exc:
                print(f"Error: no se pudo guardar el archivo ({exc}).")

        elif cmd == "cargar":
            rest = line.split(maxsplit=1)
            if len(rest) < 2 or not rest[1].strip():
                print("Error: debe indicar la ruta del archivo a cargar.")
                continue
            target = resolve_path(rest[1])
            if not target.exists():
                print(f"Error: el archivo '{rest[1].strip()}' no existe.")
                continue
            try:
                city = CityGrid.load_from_file(target)
                print(city.render())
            except (OSError, ValueError, KeyError, json.JSONDecodeError) as exc:
                print(f"Error: no se pudo cargar el archivo ({exc}).")

        else:
            print(
                "Error: comando inválido. Use: r <celda>, c <celda>, i <celda>, "
                "a <celda> <fin>, guardar <archivo>, cargar <archivo>, Enter (tick) o salir."
            )


if __name__ == "__main__":
    main()