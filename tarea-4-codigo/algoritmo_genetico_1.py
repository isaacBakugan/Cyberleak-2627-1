# Nombre del integrante: Andres Arrieta
# Cédula del integrante: 30496624

"""Genetic algorithm that finds the maximum of a function loaded from a separate .py file.

Function file contract: BOUNDS = (low, high), VARIABLE_COUNT = n and fitness(*variables),
where a higher fitness is better. The same code works for 1 variable (function a),
2 variables (function b) or any other count.

Representation: each member is a list of real-valued genes, one per variable, always
kept inside BOUNDS.

One generation:
  1. The 2 best members that are not near-duplicates of each other pass unchanged to the
     next generation (elitism).
  2. The rest are children: two parents chosen by tournament (3 random members, the best
     wins), blend crossover (BLX-0.5) and Gaussian mutation. Each gene mutates with
     probability MUTATION_RATE by adding N(0, mutation_variability * s), where s is a
     random scale between 10^-FINE_STEP_DECADES and 1 (log-uniform). So the variability is
     the largest standard deviation of the mutation, in the same units as the variables:
     a high variability explores the whole interval, a low one searches close to the
     parents, and the small scales let both refine the optimum precisely.

Difference threshold: the minimum distance (Euclidean, in variable space) between two
members of the next generation. A child closer than the threshold to a member is a
near-duplicate: if it is better, it replaces that member (so the optimum can still be
refined); if not, it is mutated again (up to MAX_RETRIES times). This keeps diversity and
prevents the population from collapsing into copies of one point too early. The algorithm
always runs the requested number of generations.
"""
import importlib.util
import json
import math
import os
import random
import statistics

ELITE_COUNT = 2
TOURNAMENT_SIZE = 3
BLEND_ALPHA = 0.5
MUTATION_RATE = 0.5
MAX_RETRIES = 10
FINE_STEP_DECADES = 3

DEFAULTS = {
    "population_size": 10,
    "difference_threshold": 0.05,
    "max_generations": 500,
    "mutation_variability": 1.0,
}

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))


def find_file(path, extra_dirs=()):
    """Return an existing path: as given, or relative to extra_dirs or to this script."""
    for base in ("", *extra_dirs, SCRIPT_DIR):
        candidate = os.path.join(base, path) if base else path
        if os.path.isfile(candidate):
            return candidate
    raise FileNotFoundError(path)


def load_function(path, extra_dirs=()):
    """Import a function file and return the module (BOUNDS, VARIABLE_COUNT, fitness)."""
    full_path = find_file(path, extra_dirs)
    spec = importlib.util.spec_from_file_location("fitness_module", full_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    for name in ("BOUNDS", "VARIABLE_COUNT", "fitness"):
        if not hasattr(module, name):
            raise ValueError(f"{path} does not define {name}")
    return module


class Population:
    def __init__(self, function_path, function, parameters, genes=None):
        self.function_path = function_path
        self.function = function
        self.size = int(parameters["population_size"])
        self.threshold = float(parameters["difference_threshold"])
        self.max_generations = int(parameters["max_generations"])
        self.variability = float(parameters["mutation_variability"])
        self.generations_elapsed = int(parameters.get("generations_elapsed", 0))
        self.low, self.high = function.BOUNDS
        self.n = function.VARIABLE_COUNT
        if genes is None:
            genes = [[random.uniform(self.low, self.high) for _ in range(self.n)]
                     for _ in range(self.size)]
        self.members = self.sort([list(g) for g in genes])

    # --- evaluation ---
    def evaluate(self, genes):
        try:
            value = float(self.function.fitness(*genes))
        except (ZeroDivisionError, ValueError, OverflowError):
            return -math.inf
        return value if math.isfinite(value) else -math.inf

    def sort(self, members):
        return sorted(members, key=self.evaluate, reverse=True)

    def clip(self, value):
        return min(self.high, max(self.low, value))

    # --- genetic operators ---
    def tournament(self):
        return max(random.sample(self.members, min(TOURNAMENT_SIZE, self.size)), key=self.evaluate)

    def crossover(self, a, b):
        child = []
        for x, y in zip(a, b):
            spread = abs(x - y) * BLEND_ALPHA
            child.append(self.clip(random.uniform(min(x, y) - spread, max(x, y) + spread)))
        return child

    def mutate(self, genes, force=False):
        result = list(genes)
        for i in range(self.n):
            if force or random.random() < MUTATION_RATE:
                scale = 10 ** random.uniform(-FINE_STEP_DECADES, 0)
                result[i] = self.clip(result[i] + random.gauss(0, self.variability * scale))
        return result

    def closest_within_threshold(self, genes, others):
        """Index of the nearest member closer than the threshold, or None."""
        best_index, best_distance = None, self.threshold
        for index, other in enumerate(others):
            distance = math.dist(genes, other)
            if distance < best_distance:
                best_index, best_distance = index, distance
        return best_index

    def step(self):
        """Build the next generation."""
        new_members = []
        for member in self.members:              # elites, skipping near-duplicates of each other
            if len(new_members) == min(ELITE_COUNT, self.size):
                break
            if self.closest_within_threshold(member, new_members) is None:
                new_members.append(list(member))
        attempts = 0
        while len(new_members) < self.size:
            attempts += 1
            child = self.mutate(self.crossover(self.tournament(), self.tournament()))
            for _ in range(MAX_RETRIES):
                close = self.closest_within_threshold(child, new_members)
                if close is None:
                    new_members.append(child)
                    break
                if self.evaluate(child) > self.evaluate(new_members[close]) and attempts < 50 * self.size:
                    new_members[close] = child   # better near-duplicate replaces the old one
                    break
                child = self.mutate(child, force=True)
            else:
                new_members.append(child)        # give up on diversity for this child
        self.members = self.sort(new_members)
        self.generations_elapsed += 1

    def summary(self):
        """Return (max, median, min) of the fitness values."""
        values = [self.evaluate(m) for m in self.members]
        return max(values), statistics.median(values), min(values)

    def train(self, generations, verbose=True):
        for _ in range(generations):
            self.step()
            if verbose:
                best, median, worst = self.summary()
                print(f"Generation {self.generations_elapsed:4d} | max = {best:.6f} | "
                      f"median = {median:.6f} | min = {worst:.6f}")

    # --- display and files ---
    def show(self):
        print("\n=== Parámetros ===")
        print(f"Función:                    {self.function_path}")
        print(f"Tamaño de la población:     {self.size}")
        print(f"Umbral de diferencia:       {self.threshold}")
        print(f"Generaciones máximas:       {self.max_generations}")
        print(f"Generaciones transcurridas: {self.generations_elapsed}")
        print(f"Variabilidad de mutación:   {self.variability}")
        print("\n=== Población (de mejor a peor) ===")
        names = ["x", "y"]
        for rank, genes in enumerate(self.members, 1):
            labels = ", ".join(f"{names[i] if i < len(names) else 'v' + str(i + 1)} = {v:.6f}"
                               for i, v in enumerate(genes))
            print(f"{rank:3d}. {labels} -> f = {self.evaluate(genes):.6f}")

    def save(self, path):
        data = {
            "function": self.function_path,
            "parameters": {
                "population_size": self.size,
                "difference_threshold": self.threshold,
                "max_generations": self.max_generations,
                "mutation_variability": self.variability,
                "generations_elapsed": self.generations_elapsed,
            },
            "members": [
                {"variables": list(genes), "fitness": self.evaluate(genes), "genes": list(genes)}
                for genes in self.members
            ],
        }
        with open(path, "w", encoding="utf-8") as file:
            json.dump(data, file, indent=2)

    @staticmethod
    def load(path):
        full_path = find_file(path)
        with open(full_path, encoding="utf-8") as file:
            data = json.load(file)
        json_dir = os.path.dirname(os.path.abspath(full_path))
        function = load_function(data["function"], (json_dir,))
        genes = [m.get("genes") or m["variables"] for m in data["members"]]
        return Population(data["function"], function, data["parameters"], genes)


# --- menu (Spanish, it is read by the user) ---
def ask(message, default, cast):
    while True:
        text = input(f"{message} [{default}]: ").strip()
        if not text:
            return default
        try:
            return cast(text)
        except ValueError:
            print("Valor inválido, intenta de nuevo.")


def create_population():
    while True:
        function_path = input("Archivo de la función [funcion_a_1.py]: ").strip() or "funcion_a_1.py"
        try:
            function = load_function(function_path)
            break
        except (FileNotFoundError, ValueError, SyntaxError) as error:
            print(f"No se pudo cargar la función: {error}")
    parameters = {
        "population_size": ask("Tamaño de la población", DEFAULTS["population_size"], int),
        "difference_threshold": ask("Umbral de diferencia", DEFAULTS["difference_threshold"], float),
        "max_generations": ask("Número máximo de generaciones", DEFAULTS["max_generations"], int),
        "mutation_variability": ask("Variabilidad de la mutación", DEFAULTS["mutation_variability"], float),
    }
    population = Population(function_path, function, parameters)
    population.train(population.max_generations)
    population.show()
    return population


def main():
    population = None
    while population is None:
        option = input("\n1) Crear una nueva población\n2) Cargar una población desde un archivo\n"
                       "3) Salir\nOpción: ").strip()
        if option == "1":
            population = create_population()
        elif option == "2":
            try:
                population = Population.load(input("Archivo de la población: ").strip())
                population.show()
            except (OSError, ValueError, KeyError, SyntaxError) as error:
                print(f"No se pudo cargar la población: {error}")
        elif option == "3":
            return
        else:
            print("Opción inválida.")

    while True:
        option = input("\n1) Seguir entrenando\n2) Mostrar la población\n3) Guardar\n4) Salir\nOpción: ").strip()
        if option == "1":
            generations = ask("Generaciones a entrenar", population.max_generations, int)
            population.train(generations)
            population.show()
        elif option == "2":
            population.show()
        elif option == "3":
            path = input("Nombre del archivo donde guardar la población: ").strip()
            if path:
                population.save(path)
                print(f"Población guardada en {path}")
        elif option == "4":
            return
        else:
            print("Opción inválida.")


if __name__ == "__main__":
    main()
