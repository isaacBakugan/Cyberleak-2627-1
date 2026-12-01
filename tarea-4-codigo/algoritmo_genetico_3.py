# Nombre del integrante: Luis Rivera 
# Cédula del integrante: 27.773.794

# haga su tarea aqui

import importlib.util
import json
import math
import random
import statistics
import sys
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

STUDENT_NUMBER = 3
BASE_DIR = Path(__file__).resolve().parent
BITS_PER_VARIABLE = 24
STAGNATION_WINDOW = 30


class FunctionSpec:
    """Container for a dynamically loaded objective function module."""

    def __init__(
        self,
        filename: str,
        bounds: Tuple[float, float],
        variable_count: int,
        fitness_fn: Callable[..., float],
    ):
        self.filename = filename
        self.bounds = (float(bounds[0]), float(bounds[1]))
        self.variable_count = int(variable_count)
        self.fitness_fn = fitness_fn

    def evaluate(self, variables: List[float]) -> float:
        return float(self.fitness_fn(*variables))


def resolve_local_path(filename: str) -> Path:
    """Resolves a relative filename against the directory containing this script."""
    path = Path(filename)
    if path.is_absolute():
        return path
    if (BASE_DIR / path.name).exists() and path.parent == Path("."):
        return BASE_DIR / path.name
    if (BASE_DIR / path).exists():
        return BASE_DIR / path
    return BASE_DIR / path.name


def load_function_file(filename: str) -> FunctionSpec:
    """Dynamically imports a function file adhering to the BOUNDS / VARIABLE_COUNT / fitness contract."""
    target = resolve_local_path(filename)
    if not target.exists():
        raise FileNotFoundError(f"Function file not found: '{target.name}'")

    module_name = f"ga_target_fn_{target.stem}_{random.randint(1000, 999999)}"
    spec = importlib.util.spec_from_file_location(module_name, str(target))
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load module specification from '{target.name}'")

    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    if not hasattr(module, "BOUNDS") or not hasattr(module, "VARIABLE_COUNT") or not hasattr(module, "fitness"):
        raise AttributeError(
            f"'{target.name}' must define BOUNDS, VARIABLE_COUNT, and fitness(*variables)."
        )

    return FunctionSpec(
        filename=target.name,
        bounds=module.BOUNDS,
        variable_count=module.VARIABLE_COUNT,
        fitness_fn=module.fitness,
    )


def clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


def encode_binary(variables: List[float], bounds: Tuple[float, float]) -> str:
    """Encodes a list of real variables into a concatenated binary bitstring."""
    low, high = bounds
    span = high - low
    max_int = (1 << BITS_PER_VARIABLE) - 1
    chunks: List[str] = []
    for val in variables:
        norm = 0.0 if span == 0 else clamp((val - low) / span, 0.0, 1.0)
        int_val = int(round(norm * max_int))
        chunks.append(format(int_val, f"0{BITS_PER_VARIABLE}b"))
    return "".join(chunks)


def decode_binary(bitstring: str, variable_count: int, bounds: Tuple[float, float]) -> List[float]:
    """Decodes a concatenated binary bitstring into real variables within bounds."""
    low, high = bounds
    span = high - low
    max_int = (1 << BITS_PER_VARIABLE) - 1
    variables: List[float] = []
    for idx in range(variable_count):
        start = idx * BITS_PER_VARIABLE
        end = start + BITS_PER_VARIABLE
        segment = bitstring[start:end]
        int_val = int(segment, 2) if segment else 0
        val = low + (int_val / max_int) * span
        variables.append(clamp(val, low, high))
    return variables


def infer_representation(members: List[Dict[str, Any]]) -> str:
    """Infers whether loaded members use 'binary' or 'real' chromosome representation."""
    if not members:
        return "real"
    sample_genes = members[0].get("genes")
    if isinstance(sample_genes, str) and sample_genes and set(sample_genes) <= {"0", "1"}:
        return "binary"
    return "real"


def create_random_individual(fn_spec: FunctionSpec, representation: str) -> Dict[str, Any]:
    """Generates a single random individual using the chosen representation."""
    low, high = fn_spec.bounds
    variables = [random.uniform(low, high) for _ in range(fn_spec.variable_count)]
    if representation == "binary":
        genes: Any = encode_binary(variables, fn_spec.bounds)
        variables = decode_binary(genes, fn_spec.variable_count, fn_spec.bounds)
    else:
        genes = list(variables)
    fit = fn_spec.evaluate(variables)
    return {
        "variables": variables,
        "fitness": fit,
        "genes": genes,
    }


def sort_population(members: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Sorts members from best (highest fitness) to worst (lowest fitness)."""
    return sorted(members, key=lambda m: float(m["fitness"]), reverse=True)


def tournament_select(sorted_members: List[Dict[str, Any]], k: int = 3) -> Dict[str, Any]:
    """Selects a parent via tournament selection."""
    contestants = random.sample(sorted_members, min(k, len(sorted_members)))
    return max(contestants, key=lambda m: float(m["fitness"]))


def crossover_and_mutate_real(
    parent_a: Dict[str, Any],
    parent_b: Dict[str, Any],
    fn_spec: FunctionSpec,
    mutation_variability: float,
) -> Dict[str, Any]:
    """Produces an offspring under real-valued representation using BLX-alpha + multi-scale Gaussian mutation."""
    low, high = fn_spec.bounds
    span = high - low
    vars_a = [float(v) for v in parent_a["variables"]]
    vars_b = [float(v) for v in parent_b["variables"]]

    child_vars: List[float] = []
    alpha = 0.35
    for va, vb in zip(vars_a, vars_b):
        c_min = min(va, vb)
        c_max = max(va, vb)
        interval = c_max - c_min
        gene = random.uniform(c_min - alpha * interval, c_max + alpha * interval)

        # Mutation scaled by mutation_variability (< 1 favors local exploitation; > 1 favors broad exploration)
        if random.random() < 0.85:
            if mutation_variability <= 1.0:
                sigma = mutation_variability * 0.08 * span
            else:
                # High variability combines wide exploration jumps with occasional fine refinement
                sigma = (
                    mutation_variability * 0.18 * span
                    if random.random() < 0.75
                    else 0.015 * span
                )
            gene += random.gauss(0.0, sigma)

        child_vars.append(clamp(gene, low, high))

    fit = fn_spec.evaluate(child_vars)
    return {
        "variables": child_vars,
        "fitness": fit,
        "genes": list(child_vars),
    }


def crossover_and_mutate_binary(
    parent_a: Dict[str, Any],
    parent_b: Dict[str, Any],
    fn_spec: FunctionSpec,
    mutation_variability: float,
) -> Dict[str, Any]:
    """Produces an offspring under binary representation using two-point crossover and bit-flip mutation."""
    bits_a = str(parent_a["genes"])
    bits_b = str(parent_b["genes"])
    total_bits = len(bits_a)

    if total_bits > 2:
        p1, p2 = sorted(random.sample(range(1, total_bits), 2))
        child_bits_list = list(bits_a[:p1] + bits_b[p1:p2] + bits_a[p2:])
    else:
        child_bits_list = list(bits_a)

    # Bit flip probability proportional to mutation_variability
    flip_prob = clamp(mutation_variability / max(1, total_bits), 0.005, 0.45)
    for idx in range(total_bits):
        if random.random() < flip_prob:
            child_bits_list[idx] = "1" if child_bits_list[idx] == "0" else "0"

    child_bits = "".join(child_bits_list)
    child_vars = decode_binary(child_bits, fn_spec.variable_count, fn_spec.bounds)
    fit = fn_spec.evaluate(child_vars)
    return {
        "variables": child_vars,
        "fitness": fit,
        "genes": child_bits,
    }


def is_too_close(
    candidate_vars: List[float], existing_members: List[Dict[str, Any]], min_dist: float
) -> bool:
    """Checks if candidate variables are closer than min_dist to any existing member."""
    if min_dist <= 0.0:
        return False
    for member in existing_members:
        dist = math.sqrt(
            sum((a - b) ** 2 for a, b in zip(candidate_vars, member["variables"]))
        )
        if dist < min_dist:
            return True
    return False


def display_population_summary(state: Dict[str, Any], representation: str) -> None:
    """Displays all parameters and the full population ordered from best to worst."""
    params = state["parameters"]
    members = sort_population(state["members"])
    state["members"] = members

    print("\n" + "=" * 72)
    print("RESUMEN DE PARÁMETROS Y POBLACIÓN (ORDENADA DE MEJOR A PEOR)")
    print("=" * 72)
    print(f"Archivo de función         : {state['function']}")
    print(f"Representación             : {representation}")
    print(f"Tamaño de la población     : {params['population_size']}")
    print(f"Umbral de diferencia       : {params['difference_threshold']}")
    print(f"Máximo de generaciones     : {params['max_generations']}")
    print(f"Generaciones transcurridas : {params['generations_elapsed']}")
    print(f"Variabilidad de mutación   : {params['mutation_variability']}")
    print("-" * 72)
    print(f"{'Pos':<5} {'Variables':<34} {'Valor función (fitness)':>26}")
    print("-" * 72)
    for rank, member in enumerate(members, start=1):
        vars_fmt = "[" + ", ".join(f"{v:.6f}" for v in member["variables"]) + "]"
        print(f"#{rank:<4} {vars_fmt:<34} {member['fitness']:>26.8f}")
    print("=" * 72)


def run_evolution(
    state: Dict[str, Any],
    fn_spec: FunctionSpec,
    representation: str,
    verbose: bool = True,
) -> Dict[str, Any]:
    """Evolves the population up to max_generations, respecting difference_threshold convergence."""
    params = state["parameters"]
    pop_size = int(params["population_size"])
    diff_threshold = float(params["difference_threshold"])
    max_gens = int(params["max_generations"])
    mut_var = float(params["mutation_variability"])
    start_gen = int(params.get("generations_elapsed", 0))

    members = sort_population(state["members"])
    # Ensure genes match the active representation
    for member in members:
        if representation == "binary":
            if not isinstance(member.get("genes"), str) or len(member["genes"]) != fn_spec.variable_count * BITS_PER_VARIABLE:
                member["genes"] = encode_binary(member["variables"], fn_spec.bounds)
                member["variables"] = decode_binary(member["genes"], fn_spec.variable_count, fn_spec.bounds)
                member["fitness"] = fn_spec.evaluate(member["variables"])
        else:
            member["genes"] = list(member["variables"])
            member["fitness"] = fn_spec.evaluate(member["variables"])

    members = sort_population(members)
    best_history: List[float] = [float(members[0]["fitness"])]
    elite_count = 2 if (mut_var < 1.0 and pop_size >= 4) else 1
    min_diversity_dist = diff_threshold * 1e-3

    for step in range(1, max_gens + 1):
        current_gen = start_gen + step
        next_gen: List[Dict[str, Any]] = [
            {
                "variables": list(m["variables"]),
                "fitness": float(m["fitness"]),
                "genes": list(m["genes"]) if isinstance(m["genes"], list) else m["genes"],
            }
            for m in members[:elite_count]
        ]

        while len(next_gen) < pop_size:
            parent_a = tournament_select(members, k=3)
            parent_b = tournament_select(members, k=3)
            if representation == "binary":
                child = crossover_and_mutate_binary(parent_a, parent_b, fn_spec, mut_var)
            else:
                child = crossover_and_mutate_real(parent_a, parent_b, fn_spec, mut_var)

            # Apply diversity guard based on difference_threshold
            if is_too_close(child["variables"], next_gen, min_diversity_dist):
                low, high = fn_spec.bounds
                nudged = [
                    clamp(v + random.uniform(-min_diversity_dist * 5.0, min_diversity_dist * 5.0), low, high)
                    for v in child["variables"]
                ]
                if representation == "binary":
                    child["genes"] = encode_binary(nudged, fn_spec.bounds)
                    child["variables"] = decode_binary(child["genes"], fn_spec.variable_count, fn_spec.bounds)
                else:
                    child["variables"] = nudged
                    child["genes"] = list(nudged)
                child["fitness"] = fn_spec.evaluate(child["variables"])

            next_gen.append(child)

        members = sort_population(next_gen)
        fitness_values = [float(m["fitness"]) for m in members]
        max_fit = fitness_values[0]
        med_fit = statistics.median(fitness_values)
        min_fit = fitness_values[-1]
        best_history.append(max_fit)

        params["generations_elapsed"] = current_gen

        if verbose:
            print(
                f"Generación {current_gen:4d} | "
                f"Máximo: {max_fit:12.6f} | "
                f"Mediana: {med_fit:12.6f} | "
                f"Mínimo: {min_fit:12.6f}"
            )

        # Convergence check using difference_threshold
        spread = max_fit - min_fit
        if len(best_history) > STAGNATION_WINDOW:
            window_gain = max_fit - best_history[-1 - STAGNATION_WINDOW]
            if spread <= diff_threshold and window_gain <= diff_threshold * 1e-3:
                if verbose:
                    print(
                        f"[INFO] Convergencia alcanzada en la generación {current_gen} "
                        f"(dispersión={spread:.6f} <= umbral={diff_threshold})."
                    )
                break

    state["members"] = members
    return state


def save_population_json(state: Dict[str, Any], filename: str) -> Path:
    """Saves the population dictionary strictly following the JSON contract."""
    target = resolve_local_path(filename)
    ordered_members = sort_population(state["members"])
    payload = {
        "function": state["function"],
        "parameters": {
            "population_size": int(state["parameters"]["population_size"]),
            "difference_threshold": float(state["parameters"]["difference_threshold"]),
            "max_generations": int(state["parameters"]["max_generations"]),
            "mutation_variability": float(state["parameters"]["mutation_variability"]),
            "generations_elapsed": int(state["parameters"]["generations_elapsed"]),
        },
        "members": [
            {
                "variables": [float(v) for v in m["variables"]],
                "fitness": float(m["fitness"]),
                "genes": m["genes"],
            }
            for m in ordered_members
        ],
    }
    with open(target, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print(f"[INFO] Population saved to '{target.name}'.")
    return target


def load_population_json(filename: str) -> Tuple[Dict[str, Any], FunctionSpec, str]:
    """Loads a population JSON file, imports its function file, and re-evaluates fitness."""
    target = resolve_local_path(filename)
    if not target.exists():
        raise FileNotFoundError(f"Population file not found: '{target.name}'")

    with open(target, "r", encoding="utf-8") as f:
        data = json.load(f)

    fn_spec = load_function_file(data["function"])
    representation = infer_representation(data.get("members", []))

    members: List[Dict[str, Any]] = []
    for raw_member in data.get("members", []):
        vars_list = [float(v) for v in raw_member["variables"]]
        genes = raw_member.get("genes")
        if genes is None:
            genes = (
                encode_binary(vars_list, fn_spec.bounds)
                if representation == "binary"
                else list(vars_list)
            )
        fit = fn_spec.evaluate(vars_list)
        members.append(
            {
                "variables": vars_list,
                "fitness": fit,
                "genes": genes,
            }
        )

    params = data["parameters"]
    state = {
        "function": fn_spec.filename,
        "parameters": {
            "population_size": int(params.get("population_size", len(members))),
            "difference_threshold": float(params.get("difference_threshold", 0.05)),
            "max_generations": int(params.get("max_generations", 500)),
            "mutation_variability": float(params.get("mutation_variability", 1.0)),
            "generations_elapsed": int(params.get("generations_elapsed", 0)),
        },
        "members": sort_population(members),
    }
    print(f"[INFO] Population loaded from '{target.name}'.")
    return state, fn_spec, representation


def generate_required_populations() -> None:
    """Generates and saves the 4 required trained population JSON files for student N."""
    configs = [
        {
            "fn_file": f"funcion_a_{STUDENT_NUMBER}.py",
            "out_file": f"population_{STUDENT_NUMBER}_a_low.json",
            "mutation_variability": 0.35,
            "representation": "real",
            "seed": 101,
        },
        {
            "fn_file": f"funcion_a_{STUDENT_NUMBER}.py",
            "out_file": f"population_{STUDENT_NUMBER}_a_high.json",
            "mutation_variability": 2.20,
            "representation": "real",
            "seed": 202,
        },
        {
            "fn_file": f"funcion_b_{STUDENT_NUMBER}.py",
            "out_file": f"population_{STUDENT_NUMBER}_b_low.json",
            "mutation_variability": 0.35,
            "representation": "real",
            "seed": 303,
        },
        {
            "fn_file": f"funcion_b_{STUDENT_NUMBER}.py",
            "out_file": f"population_{STUDENT_NUMBER}_b_high.json",
            "mutation_variability": 2.20,
            "representation": "real",
            "seed": 404,
        },
    ]

    for cfg in configs:
        random.seed(cfg["seed"])
        fn_spec = load_function_file(cfg["fn_file"])
        pop_size = 10
        members = [
            create_random_individual(fn_spec, cfg["representation"])
            for _ in range(pop_size)
        ]
        state = {
            "function": fn_spec.filename,
            "parameters": {
                "population_size": pop_size,
                "difference_threshold": 0.05,
                "max_generations": 500,
                "mutation_variability": cfg["mutation_variability"],
                "generations_elapsed": 0,
            },
            "members": sort_population(members),
        }
        print(
            f"\n[INFO] Evolving {cfg['out_file']} "
            f"(function={fn_spec.filename}, mutation_variability={cfg['mutation_variability']})..."
        )
        run_evolution(state, fn_spec, cfg["representation"], verbose=False)
        best = state["members"][0]
        print(
            f"[INFO] Completed {cfg['out_file']} -> best variables={best['variables']}, "
            f"fitness={best['fitness']:.6f}, generations={state['parameters']['generations_elapsed']}"
        )
        save_population_json(state, cfg["out_file"])


def prompt_int(prompt: str, default: int, min_val: int = 1) -> int:
    raw = input(f"{prompt} [{default}]: ").strip()
    if not raw:
        return default
    val = int(raw)
    if val < min_val:
        raise ValueError(f"El valor debe ser >= {min_val}.")
    return val


def prompt_float(prompt: str, default: float, min_val: float = 0.0) -> float:
    raw = input(f"{prompt} [{default}]: ").strip()
    if not raw:
        return default
    val = float(raw)
    if val < min_val:
        raise ValueError(f"El valor debe ser >= {min_val}.")
    return val


def create_population_wizard() -> Tuple[Dict[str, Any], FunctionSpec, str]:
    print("\n--- Crear nueva población ---")
    default_fn = f"funcion_a_{STUDENT_NUMBER}.py"
    fn_input = input(f"Archivo de función (.py) [{default_fn}]: ").strip()
    fn_filename = fn_input if fn_input else default_fn
    fn_spec = load_function_file(fn_filename)

    rep_input = input(
        "Representación de la población (1 = Real, 2 = Binaria) [1]: "
    ).strip()
    representation = "binary" if rep_input == "2" else "real"

    pop_size = prompt_int("Tamaño de la población", default=10, min_val=2)
    diff_threshold = prompt_float("Umbral de diferencia", default=0.05, min_val=0.0)
    max_generations = prompt_int("Número máximo de generaciones", default=500, min_val=1)
    mut_variability = prompt_float(
        "Variabilidad de la mutación (< 1 baja, > 1 alta)", default=1.0, min_val=0.0001
    )

    members = [
        create_random_individual(fn_spec, representation) for _ in range(pop_size)
    ]
    state = {
        "function": fn_spec.filename,
        "parameters": {
            "population_size": pop_size,
            "difference_threshold": diff_threshold,
            "max_generations": max_generations,
            "mutation_variability": mut_variability,
            "generations_elapsed": 0,
        },
        "members": sort_population(members),
    }
    return state, fn_spec, representation


def active_population_menu(
    state: Dict[str, Any], fn_spec: FunctionSpec, representation: str
) -> bool:
    """Submenu for an active population. Returns True to return to main menu, False to exit."""
    while True:
        print("\n--- Opciones de la población activa ---")
        print("1. Ejecutar evolución (por número máximo de generaciones)")
        print("2. Guardar población en un archivo .json")
        print("3. Cambiar archivo de función objetivo (.py)")
        print("4. Cambiar representación (real / binaria)")
        print("5. Mostrar parámetros y miembros actuales")
        print("6. Volver al menú principal")
        print("7. Salir")

        choice = input("Seleccione una opción [1-7]: ").strip()

        if choice == "1":
            try:
                new_max = prompt_int(
                    "Número máximo de generaciones a ejecutar",
                    default=int(state["parameters"]["max_generations"]),
                    min_val=1,
                )
                state["parameters"]["max_generations"] = new_max
                run_evolution(state, fn_spec, representation, verbose=True)
                display_population_summary(state, representation)
            except Exception as exc:
                print(f"[ERROR] Evolution failed: {exc}")

        elif choice == "2":
            default_out = f"population_{STUDENT_NUMBER}_custom.json"
            out_raw = input(f"Nombre del archivo .json [{default_out}]: ").strip()
            out_name = out_raw if out_raw else default_out
            if not out_name.endswith(".json"):
                out_name += ".json"
            try:
                save_population_json(state, out_name)
            except Exception as exc:
                print(f"[ERROR] Save failed: {exc}")

        elif choice == "3":
            fn_raw = input("Nombre del nuevo archivo de función (.py): ").strip()
            if not fn_raw:
                print("Debe indicar un archivo de función.")
                continue
            try:
                new_spec = load_function_file(fn_raw)
                if new_spec.variable_count != fn_spec.variable_count:
                    print(
                        f"[INFO] La nueva función usa {new_spec.variable_count} variables "
                        f"(anterior: {fn_spec.variable_count}). Reinicializando individuos."
                    )
                    pop_size = int(state["parameters"]["population_size"])
                    state["members"] = sort_population(
                        [create_random_individual(new_spec, representation) for _ in range(pop_size)]
                    )
                    state["parameters"]["generations_elapsed"] = 0
                else:
                    for m in state["members"]:
                        m["fitness"] = new_spec.evaluate(m["variables"])
                    state["members"] = sort_population(state["members"])
                fn_spec = new_spec
                state["function"] = fn_spec.filename
                display_population_summary(state, representation)
            except Exception as exc:
                print(f"[ERROR] Could not switch function file: {exc}")

        elif choice == "4":
            rep_raw = input("Nueva representación (1 = Real, 2 = Binaria): ").strip()
            if rep_raw == "2":
                representation = "binary"
                for m in state["members"]:
                    m["genes"] = encode_binary(m["variables"], fn_spec.bounds)
                    m["variables"] = decode_binary(m["genes"], fn_spec.variable_count, fn_spec.bounds)
                    m["fitness"] = fn_spec.evaluate(m["variables"])
                state["members"] = sort_population(state["members"])
                print("Representación cambiada a binaria.")
            elif rep_raw == "1":
                representation = "real"
                for m in state["members"]:
                    m["genes"] = list(m["variables"])
                print("Representación cambiada a real.")
            else:
                print("Opción inválida.")

        elif choice == "5":
            display_population_summary(state, representation)

        elif choice == "6":
            return True

        elif choice == "7":
            return False

        else:
            print("Opción inválida. Seleccione entre 1 y 7.")


def main_menu() -> None:
    try:
        while True:
            print("\n" + "=" * 60)
            print("MENÚ PRINCIPAL — ALGORITMO GENÉTICO")
            print("=" * 60)
            print("1. Crear una nueva población")
            print("2. Cargar una población desde archivo (.json)")
            print("3. Generar y guardar automáticamente las 4 poblaciones requeridas")
            print("4. Salir")

            option = input("Seleccione una opción [1-4]: ").strip()

            if option == "1":
                try:
                    state, fn_spec, representation = create_population_wizard()
                    run_evolution(state, fn_spec, representation, verbose=True)
                    display_population_summary(state, representation)
                    if not active_population_menu(state, fn_spec, representation):
                        break
                except Exception as exc:
                    print(f"[ERROR] Could not create population: {exc}")

            elif option == "2":
                filepath = input("Nombre del archivo .json a cargar: ").strip()
                if not filepath:
                    print("Debe indicar un archivo .json.")
                    continue
                try:
                    state, fn_spec, representation = load_population_json(filepath)
                    display_population_summary(state, representation)
                    if not active_population_menu(state, fn_spec, representation):
                        break
                except Exception as exc:
                    print(f"[ERROR] Could not load population: {exc}")

            elif option == "3":
                try:
                    generate_required_populations()
                except Exception as exc:
                    print(f"[ERROR] Failed generating required populations: {exc}")

            elif option == "4":
                print("Saliendo del programa.")
                break

            else:
                print("Opción inválida. Intente nuevamente.")
    except (KeyboardInterrupt, EOFError):
        print("\n[INFO] Program interrupted by user.")


if __name__ == "__main__":
    if "--generate-all" in sys.argv:
        generate_required_populations()
    else:
        main_menu()