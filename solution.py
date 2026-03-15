"""Реализация метаэвристики посредством имитации отжига"""
from itertools import product
from json import dump
from math import exp, hypot, sqrt
from multiprocessing import Pool, cpu_count
from pathlib import Path
from random import choice, randint, random, sample, seed, shuffle
from re import IGNORECASE, search
from time import time
from typing import Any, Final, Optional, Sequence, cast
from warnings import warn

from matplotlib.pyplot import (
    figure,  # pyright: ignore[reportUnknownVariableType]
    grid,  # pyright: ignore[reportUnknownVariableType]
    legend,  # pyright: ignore[reportUnknownVariableType]
    savefig,  # pyright: ignore[reportUnknownVariableType]
    scatter,  # pyright: ignore[reportUnknownVariableType]
    show,  # pyright: ignore[reportUnknownVariableType]
    title,  # pyright: ignore[reportUnknownVariableType]
    xlabel,  # pyright: ignore[reportUnknownVariableType]
    ylabel,  # pyright: ignore[reportUnknownVariableType]
)
from numpy import array, floating, mean, std, zeros
from numpy.random import default_rng
from numpy.typing import NDArray
from pandas import DataFrame
from vrplib import read_instance  # pyright: ignore[reportUnknownVariableType]

# Конфигурация путей и основные настройки:
DATA_ROOT: Final[Path] = Path("data")
"""Корневая папка с данными"""
RESULTS_DIR: Final[Path] = Path("results")
"""Папка для сохранения результатов"""
TUNING_DIR: Final[Path] = Path("tuning")
"""Папка для сохранения настроек параметров"""

SEED: Final[int] = 42
"""Базовое зерно для генератора случайных чисел"""

N_JOBS: Final[int] = min(8, cpu_count())
"""Количество параллельных процессов (до 8)"""
TIME_LIMIT_TUNING: Final[int] = 300
"""Лимит времени на задачу при подборе параметров (сек)"""
TIME_LIMIT_EXP: Final[int] = 300
"""Лимит времени на задачу в экспериментах (сек)"""
NUM_RUNS_TUNING: Final[int] = 2
"""Число прогонов при подборе параметров"""
NUM_RUNS_EXP: Final[int] = 3
"""Число прогонов в экспериментах"""
MAX_NO_IMPROVE: Final[int] = 30000
"""Максимальное число итераций без улучшения"""

# Параметры для операций соседства:
MIN_ROUTE_LENGTH_FOR_2OPT: Final[int] = 3
"""Минимальная длина маршрута для применения 2-opt"""
MIN_ROUTES_FOR_CROSS_EXCHANGE: Final[int] = 2
"""Минимальное число маршрутов для cross-exchange"""
MIN_ROUTE_LENGTH_FOR_CROSS_EXCHANGE: Final[int] = 2
"""Минимальная длина маршрута для cross-exchange"""
MIN_ROUTES_FOR_TWO_OPT_STAR: Final[int] = 2
"""Минимальное число маршрутов для 2-opt*"""
MIN_ROUTES_FOR_EXCHANGE: Final[int] = 2
"""Минимальное число маршрутов для exchange"""
MARKOV_LEN_DIVISOR: Final[int] = 20
"""Делитель для расчёта длины цепи Маркова"""

# Пороговые значения и лимиты времени для задач разного размера:
THRESHOLD_SMALL: Final[int] = 50
"""Максимальное число клиентов для маленькой задачи"""
THRESHOLD_MEDIUM: Final[int] = 100
"""Максимальное число клиентов для средней задачи"""
TIME_SMALL: Final[int] = 120
"""Лимит времени для маленькой задачи (сек)"""
TIME_MEDIUM: Final[int] = 300
"""Лимит времени для средней задачи (сек)"""
TIME_LARGE: Final[int] = 600
"""Лимит времени для большой задачи (сек)"""

# Вероятности выбора различных операций соседства:
PROB_TWO_OPT_MOVE: Final[float] = 0.2
"""Вероятность выбора 2-opt внутри маршрута"""
PROB_RELOCATE_MOVE: Final[float] = 0.4
"""Вероятность выбора relocate"""
PROB_EXCHANGE_MOVE: Final[float] = 0.6
"""Вероятность выбора exchange"""
PROB_TWO_OPT_STAR: Final[float] = 0.8
"""Вероятность выбора 2-opt*"""

# Настройки визуализации
PLOT_ALPHA: Final[float] = 0.7
"""Прозрачность точек на графике"""
PLOT_DPI: Final[int] = 150
"""Разрешение сохраняемого графика (точек на дюйм)"""

RESULTS_DIR.mkdir(exist_ok = True, parents = True)
TUNING_DIR.mkdir(exist_ok = True, parents = True)

seed(SEED)
_ = default_rng(SEED)


def clarke_wright(
    demands: Sequence[int],
    capacity: int,
    num_vehicles: int,
    dist_matrix: NDArray[floating[Any]]
) -> list[list[int]]:
    """
    Построение допустимого решения методом Кларка-Райта
    с фиксированным числом машин

    Args:
        demands (Sequence[int]):
            Список спроса для каждого узла (индекс 0 - депо)
        capacity (int): Грузоподъёмность одного транспортного средства
        num_vehicles (int): Требуемое количество транспортных средств
        dist_matrix (NDArray[floating[Any]]):
            Матрица расстояний между узлами
    Returns:
        list[list[int]]:
            Список маршрутов (каждый маршрут - список клиентов без депо)
    """

    n = len(demands) - 1
    clients = list(range(1, n + 1))
    # Начальные маршруты:
    routes = [[c] for c in clients]
    loads = [demands[c] for c in clients]

    # Вычисляем savings:
    savings: list[tuple[int, int, int]] = []
    for i, clients_i in enumerate(clients):
        for j in range(i + 1, len(clients)):
            c_i = clients_i
            c_j = clients[j]
            saving = dist_matrix[0][c_i] + dist_matrix[0][c_j] - dist_matrix[c_i][c_j]
            savings.append((saving, i, j))
    savings.sort(reverse = True)  # По убыванию экономии

    # Объединяем маршруты, пока не получим нужное число машин:
    while len(routes) > num_vehicles:
        merged = False
        for _, i, j in savings:
            if i >= len(routes) or j >= len(routes) or i == j:
                continue
            # Проверяем, можно ли объединить маршруты i и j:
            route_i = routes[i]
            route_j = routes[j]

            if loads[i] + loads[j] <= capacity:  # Проверяем вместимость
                new_route = route_i + route_j  # Объединяем, сохраняя порядок
                # Удаляем старые и добавляем новый:
                _ = routes.pop(max(i, j))
                _ = routes.pop(min(i, j))
                routes.append(new_route)
                loads.append(loads[i] + loads[j])
                _ = loads.pop(max(i, j))
                _ = loads.pop(min(i, j))
                merged = True
                break
        if not merged:
            break  # Не можем больше объединять без перегруза – выход

    while len(routes) < num_vehicles:  # Если получилось меньше машин, чем нужно, добавляем пустые
        routes.append([])
        loads.append(0)

    # Улучшаем каждый маршрут 2-opt:
    for r in routes:
        if len(r) >= MIN_ROUTE_LENGTH_FOR_2OPT:
            r[:] = two_opt(r, dist_matrix)  # noqa: WPS362

    return routes


def cross_exchange(
        routes: list[list[int]],
        demands: Sequence[int],
        capacity: int
    ) -> Optional[list[list[int]]]:
    """
    Обмен двумя подмаршрутами между двумя разными маршрутами

    Args:
        routes (list[list[int]]): Текущее решение (список маршрутов)
        demands (Sequence[int]): Список спроса для каждого узла
        capacity (int): Грузоподъёмность транспортного средства
    Returns:
        Optional[list[list[int]]]:
            Новое решение или `None`, если операция невозможна
    """

    if len(routes) < MIN_ROUTES_FOR_CROSS_EXCHANGE:
        return None
    # Выбираем два разных непустых маршрута:
    nonempty = [i for i, r in enumerate(routes) if r]
    if len(nonempty) < MIN_ROUTES_FOR_CROSS_EXCHANGE:
        return None
    i, j = sample(nonempty, MIN_ROUTES_FOR_CROSS_EXCHANGE)
    r1 = routes[i]
    r2 = routes[j]
    if len(r1) < MIN_ROUTE_LENGTH_FOR_CROSS_EXCHANGE or len(r2) < MIN_ROUTE_LENGTH_FOR_CROSS_EXCHANGE:
        return None
    # Выбираем точки разрыва:
    pos1 = randint(0, len(r1) - 1)  # noqa: S311
    pos2 = randint(0, len(r2) - 1)  # noqa: S311
    # Меняем местами концы после этих позиций:
    new_r1 = r1[:pos1 + 1] + r2[pos2 + 1:]
    new_r2 = r2[:pos2 + 1] + r1[pos1 + 1:]
    # Проверка вместимости:
    load1 = sum(demands[c] for c in new_r1)
    load2 = sum(demands[c] for c in new_r2)
    if load1 <= capacity and load2 <= capacity:
        routes[i] = new_r1
        routes[j] = new_r2
        return routes
    return None


def two_opt(
    route: list[int],
    dist_matrix: NDArray[floating[Any]]
) -> list[int]:
    """
    Улучшение маршрута 2-opt до локального минимума

    Args:
        route (list[int]): Исходный маршрут (список клиентов)
        dist_matrix (NDArray[floating[Any]]): Матрица расстояний
    Returns:
        list[int]: Улучшенный маршрут
    """

    improved = True
    while improved:
        improved = False
        for i in range(1, len(route) - 2):
            for j in range(i + 1, len(route)):
                if j - i == 1:
                    continue
                # Стоимость до разворота:
                a, b = route[i - 1], route[i]
                c, d = route[j - 1], route[j] if j < len(route) else route[0]
                before = dist_matrix[a][b] + dist_matrix[c][d]
                after = dist_matrix[a][c] + dist_matrix[b][d]
                if after < before:
                    route[i:j] = reversed(route[i:j])  # noqa: WPS362
                    improved = True
    return route


def two_opt_star(
    routes: list[list[int]],
    demands: Sequence[int],
    capacity: int
) -> Optional[list[list[int]]]:
    """
    2-opt* обмен концами двух маршрутов

    Args:
        routes (list[list[int]]): Текущее решение (список маршрутов)
        demands (Sequence[int]): Список спроса для каждого узла
        capacity (int): Грузоподъёмность транспортного средства
    Returns:
        Optional[list[list[int]]]:
            Новое решение или `None`, если операция невозможна
    """

    if len(routes) < MIN_ROUTES_FOR_TWO_OPT_STAR:
        return None
    nonempty = [i for i, r in enumerate(routes) if r]
    if len(nonempty) < MIN_ROUTES_FOR_TWO_OPT_STAR:
        return None
    i, j = sample(nonempty, MIN_ROUTES_FOR_TWO_OPT_STAR)
    r1 = routes[i]
    r2 = routes[j]
    if len(r1) < 1 or len(r2) < 1:
        return None
    pos1 = randint(0, len(r1) - 1)  # noqa: S311
    pos2 = randint(0, len(r2) - 1)  # noqa: S311
    new_r1 = r1[:pos1 + 1] + r2[pos2 + 1:]
    new_r2 = r2[:pos2 + 1] + r1[pos1 + 1:]
    if sum(demands[c] for c in new_r1) <= capacity and sum(demands[c] for c in new_r2) <= capacity:
        new_routes = [r[:] for r in routes]
        new_routes[i] = new_r1
        new_routes[j] = new_r2
        return new_routes

    return None


def two_opt_move(routes: list[list[int]]) -> list[list[int]]:
    """
    2-opt внутри одного случайного маршрута (без изменения вместимости)

    Args:
        routes (list[list[int]]): Текущее решение (список маршрутов)
    Returns:
        list[list[int]]: Новое решение с применённым 2-opt
    """

    new_routes = [r[:] for r in routes]
    # Выбираем маршрут с длиной >= 3:
    valid = [i for i, r in enumerate(new_routes) if len(r) >= MIN_ROUTE_LENGTH_FOR_2OPT]
    if not valid:
        return routes
    idx = choice(valid)  # noqa: S311
    route = new_routes[idx]
    i = randint(0, len(route) - 2)  # noqa: S311
    j = randint(i + 1, len(route) - 1)  # noqa: S311
    route[i:j + 1] = reversed(route[i:j + 1])  # noqa: WPS362

    return new_routes


def relocate_move(
    routes: list[list[int]],
    demands: Sequence[int],
    capacity: int
) -> list[list[int]]:
    """
    Перемещение одного клиента внутри или между маршрутами

    Args:
        routes (list[list[int]]): Текущее решение (список маршрутов)
        demands (Sequence[int]): Список спроса для каждого узла
        capacity (int): Грузоподъёмность транспортного средства
    Returns:
        list[list[int]]: Новое решение после перемещения клиента
    """

    new_routes = [r[:] for r in routes]
    # Выбираем непустой маршрут:
    donor_indices = [i for i, r in enumerate(new_routes) if r]
    if not donor_indices:
        return routes
    donor_idx = choice(donor_indices)  # noqa: S311
    donor_route = new_routes[donor_idx]
    client_idx = randint(0, len(donor_route) - 1)  # noqa: S311
    client = donor_route[client_idx]

    # Выбираем цель:
    target_indices = [i for i, r in enumerate(new_routes) if r]  # Тоже непустые
    if not target_indices:
        return routes
    target_idx = choice(target_indices)  # noqa: S311
    target_route = new_routes[target_idx]

    if donor_idx == target_idx:
        # Перемещение внутри:
        _ = donor_route.pop(client_idx)
        if donor_route:
            pos = randint(0, len(donor_route))  # noqa: S311
            donor_route.insert(pos, client)
        else:
            donor_route.append(client)
        return new_routes
    if route_load(target_route, demands) + demands[client] <= capacity:  # Проверка вместимости цели
        _ = donor_route.pop(client_idx)
        pos = randint(0, len(target_route))  # noqa: S311
        target_route.insert(pos, client)
        if not donor_route:
            _ = new_routes.pop(donor_idx)
        return new_routes
    return routes


def exchange_move(
    routes: list[list[int]],
    demands: Sequence[int],
    capacity: int
) -> list[list[int]]:
    """
    Обмен клиентами между двумя разными маршрутами

    Args:
        routes (list[list[int]]): Текущее решение (список маршрутов)
        demands (Sequence[int]): Список спроса для каждого узла
        capacity (int): Грузоподъёмность транспортного средства
    Returns:
        list[list[int]]: Новое решение после обмена клиентами
    """

    new_routes = [r[:] for r in routes]
    nonempty = [i for i, r in enumerate(new_routes) if r]
    if len(nonempty) < MIN_ROUTES_FOR_EXCHANGE:
        return routes
    i, j = sample(nonempty, MIN_ROUTES_FOR_EXCHANGE)
    route_i = new_routes[i]
    route_j = new_routes[j]
    idx_i = randint(0, len(route_i) - 1)  # noqa: S311
    idx_j = randint(0, len(route_j) - 1)  # noqa: S311
    client_i = route_i[idx_i]
    client_j = route_j[idx_j]

    load_i = route_load(route_i, demands) - demands[client_i] + demands[client_j]
    load_j = route_load(route_j, demands) - demands[client_j] + demands[client_i]
    if load_i <= capacity and load_j <= capacity:
        route_i[idx_i], route_j[idx_j] = client_j, client_i
        return new_routes
    return routes


def parse_optimal_value(comment: str) -> Optional[int]:
    """
    Извлечение оптимального значения стоимости из комментария к задаче

    Args:
        comment (str): Комментарий из файла задачи
    Returns:
        Optional[int]:
            Оптимальное значение стоимости или `None` - если не найдено
    """

    patterns = [
        r"Optimal value:\s*(\d+)",
        r"Best value:\s*(\d+)"
    ]
    for pat in patterns:
        match = search(pat, comment, IGNORECASE)
        if match:
            return int(match.group(1))

    return None


def get_distance_matrix(instance: dict[str, Any]) -> NDArray[floating[Any]]:
    """
    Вычисление матрицы расстояний из данных экземпляра задачи

    Args:
        instance (dict[str, Any]): Словарь с данными задачи от vrplib
    Returns:
        NDArray[floating[Any]]:
            Матрица расстояний (n x n) с целочисленными значениями
    Raises:
        KeyError: Если в instance нет ни 'node_coord', ни 'edge_weight'
    """

    if "node_coord" in instance:
        coords = cast(list[list[float]], instance.get("node_coord"))
        n = len(coords)
        dist = zeros((n, n), dtype = int)
        for i in range(n):
            for j in range(i, n):
                dx = coords[i][0] - coords[j][0]
                dy = coords[i][1] - coords[j][1]
                d = int(hypot(dx, dy) + 0.5)
                dist[i][j] = dist[j][i] = d
        return dist
    if "edge_weight" in instance:
        dist = array(instance.get("edge_weight"), dtype = int)
        if dist.ndim == 1:
            # Если одномерный:
            n = int((1 + sqrt(1 + 8 * len(dist))) // 2)
            full_d = zeros((n, n), dtype = int)
            idx = 0
            for i in range(1, n):
                for j in range(i):
                    full_d[i][j] = full_d[j][i] = dist[idx]
                    idx += 1
            return full_d
        return dist
    raise KeyError("Instance has neither 'node_coord' nor 'edge_weight'")


def total_distance(
    routes: list[list[int]],
    dist_matrix: NDArray[floating[Any]]
) -> int:
    """
    Вычисление общей длины всех маршрутов (с учётом возврата в депо)

    Args:
        routes (list[list[int]]):
            Список маршрутов (каждый - список клиентов)
        dist_matrix (NDArray[floating[Any]]): Матрица расстояний
    Returns:
        int: Общая длина всех маршрутов
    """

    total = 0
    for route in routes:
        if not route:
            continue
        prev = 0
        for node in route:
            total += dist_matrix[prev][node]
            prev = node
        total += dist_matrix[prev][0]
    return total


def route_load(route: list[int], demands: Sequence[int]) -> int:
    """
    Вычисление суммарного спроса на маршруте

    Args:
        route (list[int]): Маршрут (список клиентов)
        demands (Sequence[int]): Список спроса для каждого узла
    Returns:
        int: Суммарный спрос на маршруте
    """

    return sum(demands[node] for node in route)


def build_initial_solution(
    demands: Sequence[int],
    capacity: int,
    num_vehicles: int,
    dist_matrix: NDArray[floating[Any]]
) -> list[list[int]]:
    """
    Попытка построения допустимого решения с фиксированным числом машин

    Args:
        demands (Sequence[int]): Список спроса для каждого узла
        capacity (int): Грузоподъёмность транспортного средства
        num_vehicles (int): Требуемое количество транспортных средств
        dist_matrix (NDArray[floating[Any]]): Матрица расстояний
    Returns:
        list[list[int]]: Допустимое начальное решение
    """

    # Сначала пробуем Clarke-Wright
    routes = clarke_wright(demands, capacity, num_vehicles, dist_matrix)
    # Проверяем, что все клиенты назначены и нет перегрузок
    all_clients = set(range(1, len(demands)))
    assigned: set[int] = set()
    for route in routes:
        assigned.update(route)
    if len(assigned) == len(all_clients) and all(route_load(r, demands) <= capacity for r in routes if r):
        # Допустимо, возвращаем
        return routes

    # Иначе используем простую эвристику:
    return build_initial_solution_simple(demands, capacity, num_vehicles, dist_matrix)


def build_initial_solution_simple(
    demands: Sequence[int],
    capacity: int,
    num_vehicles: int,
    dist_matrix: NDArray[floating[Any]],
    max_attempts: int = 100
) -> list[list[int]]:
    """
    Простая эвристика для построения начального решения

    Args:
        demands (Sequence[int]): Список спроса для каждого узла
        capacity (int): Грузоподъёмность транспортного средства
        num_vehicles (int): Требуемое количество транспортных средств
        dist_matrix (NDArray[floating[Any]]): Матрица расстояний
        max_attempts (int): Максимальное число попыток
    Returns:
        list[list[int]]: Начальное решение (возможно, с перегрузками)
    """

    n = len(demands) - 1
    clients = list(range(1, n + 1))
    clients.sort(key=lambda x: demands[x], reverse=True)  # вне цикла, можно оставить
    routes: list[list[int]] = []
    for attempt in range(max_attempts):
        if attempt > 0:
            shuffle(clients)
        routes = [[] for _ in range(num_vehicles)]
        loads = [0] * num_vehicles
        feasible = True
        for c in clients:
            placed = False
            for i in range(num_vehicles):
                if loads[i] + demands[c] <= capacity:
                    routes[i].append(c)
                    loads[i] += demands[c]
                    placed = True
                    break
            if not placed:
                # Явный поиск индекса с минимальной загрузкой:
                min_load_idx = 0
                min_load = loads[0]
                for idx in range(1, num_vehicles):
                    if loads[idx] < min_load:
                        min_load = loads[idx]
                        min_load_idx = idx
                j = min_load_idx
                routes[j].append(c)
                loads[j] += demands[c]
                feasible = False
        if feasible:
            ordered_routes: list[list[int]] = []
            for route in routes:
                if not route:
                    ordered_routes.append([])
                    continue
                unvisited = set(route)
                current = 0
                ordered: list[int] = []
                while unvisited:
                    # Явный поиск ближайшего клиента:
                    best_node = None
                    best_dist = float("inf")
                    for node in unvisited:
                        d = dist_matrix[current][node]
                        if d < best_dist:
                            best_dist = d
                            best_node = node
                    next_node = best_node
                    ordered.append(cast(int, next_node))
                    unvisited.remove(cast(int, next_node))
                    current = next_node
                ordered_routes.append(ordered)
            return ordered_routes
    warn(
        "Warning: could not build feasible initial solution, using last attempt with possible overloads",
        stacklevel = 2
    )
    ordered_routes = []
    for route in routes:
        if not route:
            ordered_routes.append([])
            continue
        unvisited = set(route)
        current = 0
        ordered = []
        while unvisited:
            best_node = None
            best_dist = float("inf")
            for node in unvisited:
                d = dist_matrix[current][node]
                if d < best_dist:
                    best_dist = d
                    best_node = node
            next_node = best_node
            ordered.append(cast(int, next_node))
            unvisited.remove(cast(int, next_node))
            current = next_node
        ordered_routes.append(ordered)

    return ordered_routes


def get_scaled_params(
    instance: dict[str, Any],
    base_params: dict[str, float]
) -> dict[str, float | floating[Any]]:
    """
    Масштабирование параметров отжига в зависимости от размера задачи

    Args:
        instance (dict[str, Any]): Данные экземпляра задачи
        base_params (dict[str, float]): Базовые параметры
    Returns:
        dict[str, float | floating[Any]]: Масштабированные параметры
    """

    n = instance["dimension"] - 1
    # Среднее расстояние от депо до клиентов:
    dist_matrix = get_distance_matrix(instance)
    avg_dist = mean([dist_matrix[0][i] for i in range(1, n + 1)])
    t0 = base_params.get("T0", 1000) * avg_dist / 100  # Подбираем коэффициент
    markov_len = base_params.get("markov_len", 100) * max(1, n // MARKOV_LEN_DIVISOR)

    return {"T0": t0, "alpha": base_params["alpha"], "markov_len": markov_len, "T_min": base_params["T_min"]}


def get_time_limit(n_clients: int) -> int:
    """
    Определение лимита времени в зависимости от размера задачи

    Args:
        n_clients (int): Количество клиентов
    Returns:
        int: Лимит времени в секундах
    """

    if n_clients <= THRESHOLD_SMALL:
        return TIME_SMALL
    if n_clients <= THRESHOLD_MEDIUM:
        return TIME_MEDIUM
    return TIME_LARGE


def random_neighbor(
    routes: list[list[int]],
    demands: Sequence[int],
    capacity: int
) -> list[list[int]]:
    """
    Генерация случайного соседнего решения, применяя одну из операций

    Args:
        routes (list[list[int]]): Текущее решение
        demands (Sequence[int]): Список спроса
        capacity (int): Грузоподъёмность
    Returns:
        list[list[int]]: Соседнее решение
    """

    new_routes = [r[:] for r in routes]
    op = random()  # noqa: S311
    if op < PROB_TWO_OPT_MOVE:
        return two_opt_move(new_routes)
    if op < PROB_RELOCATE_MOVE:
        return relocate_move(new_routes, demands, capacity)
    if op < PROB_EXCHANGE_MOVE:
        return exchange_move(new_routes, demands, capacity)
    if op < PROB_TWO_OPT_STAR:
        res = two_opt_star(new_routes, demands, capacity)
        return new_routes if res is None else res
    res = cross_exchange(new_routes, demands, capacity)

    return new_routes if res is None else res


def simulated_annealing(
    instance: dict[str, Any],
    params: dict[str, float],
    time_limit: Optional[float] = None,
    verbose: bool = False
) -> tuple[list[list[int]], int, float]:
    """
    Запуск алгоритма имитации отжига для решения задачи

    Args:
        instance (dict[str, Any]): Данные экземпляра задачи
        params (dict[str, float]):
            Параметры алгоритма (T0, alpha, markov_len, T_min)
        time_limit (Optional[float]):
            Максимальное время работы в секундах
        verbose (bool): Если `True` - выводит отладочную информацию
    Returns:
        tuple[list[list[int]], int, float]:
            Кортеж (лучший найденный маршрут,
            его стоимость, затраченное время
    """

    demands = instance["demand"]
    capacity = instance["capacity"]
    filename = instance.get("filename", "")
    m = search(r"k(\d+)", filename)
    num_vehicles = int(m.group(1)) if m else 10

    dist_matrix = get_distance_matrix(instance)

    # Начальное решение:
    routes = build_initial_solution(demands, capacity, num_vehicles, dist_matrix)
    current_cost = total_distance(routes, dist_matrix)
    best_routes = [r[:] for r in routes]
    best_cost = current_cost

    # Применяем масштабирование:
    scaled = get_scaled_params(instance, params)
    t0 = scaled["T0"]
    alpha = scaled["alpha"]
    t_min = scaled["T_min"]
    markov_len = cast(int, scaled["markov_len"])

    t = t0
    iteration = 0
    no_improve = 0
    start_time = time()
    max_no_improve = MAX_NO_IMPROVE

    if verbose:
        opt = parse_optimal_value(instance["comment"])
        print(f"Start SA: initial cost = {current_cost}, best known = {opt}")  # noqa: T201

    while t > t_min and (time_limit is None or time() - start_time < time_limit):
        for _ in range(markov_len):
            if time_limit and time() - start_time >= time_limit:
                break
            new_routes = random_neighbor(routes, demands, capacity)
            if new_routes == routes:
                continue
            new_cost = total_distance(new_routes, dist_matrix)

            delta = new_cost - current_cost
            if delta < 0 or random() < exp(-delta / t):  # noqa: S311
                routes = new_routes
                current_cost = new_cost
                if current_cost < best_cost:
                    best_cost = current_cost
                    best_routes = [r[:] for r in routes]
                    no_improve = 0
                else:
                    no_improve += 1
            else:
                no_improve += 1

            if no_improve > max_no_improve:
                break

        t *= alpha
        iteration += 1
        if verbose and iteration % 10 == 0:
            print(f"Iter {iteration}, T={t:.2f}, best={best_cost}")  # noqa: T201

    return best_routes, best_cost, time() - start_time


def evaluate_params(
    params: dict[str, float],
    task_files: list[Path],
    num_runs: int
) -> tuple[float | floating[Any], floating[Any]]:
    """
    Оценка качества параметров на заданных файлах

    Args:
        params (dict[str, float]): Параметры для оценки
        task_files (list[Path]): Список путей к файлам задач
        num_runs (int): Количество прогонов на каждой задаче
    Returns:
        tuple[float | floating[Any], floating[Any]]:
            Кортеж (среднее отклонение в %, среднее время работы)
    """

    deviations: list[float] = []
    times: list[float] = []
    for vrp_file in task_files:
        instance = read_instance(vrp_file)
        opt = parse_optimal_value(instance["comment"])
        if opt is None:
            continue
        for _ in range(num_runs):
            _, cost, elapsed = simulated_annealing(instance, params, time_limit = TIME_LIMIT_TUNING)
            dev = (cost - opt) / opt * 100
            deviations.append(dev)
            times.append(elapsed)

    return mean(deviations) if deviations else 100.0, mean(times)


def init_pool(seed_value: int) -> None:
    """
    Инициализация генераторов случайных чисел для процессов в пуле

    Args:
        seed_value (int): Значение для инициализации генераторов
    """

    seed(seed_value)
    _ = default_rng(seed_value)


def grid_search_parallel(
    param_grid: dict[str, list[float | int]],
    task_files: list[Path],
    num_runs: int,
    n_jobs: Optional[int] = None
) -> dict[str, float | int]:
    """
    Осуществление параллельного перебора по сетке параметров

    Args:
        param_grid (dict[str, list[float | int]]):
            Сетка параметров
        task_files (list[Path]): Список файлов для оценки
        num_runs (int): Количество прогонов на каждой задаче
        n_jobs (Optional[int]):
            Количество процессов. `None` - использовать все CPU
    Returns:
        dict[str, float | int]: Лучшие найденные параметры
    """

    keys = param_grid.keys()
    combinations = [dict(zip(keys, vals, strict = True)) for vals in product(*param_grid.values())]
    total = len(combinations)
    print(f"Total combinations: {total}")  # noqa: T201

    args = [(params, task_files, num_runs) for params in combinations]
    best_dev = float("inf")
    best_params_val = None

    with Pool(processes = n_jobs or cpu_count(), initializer = init_pool, initargs = (SEED,)) as pool:
        for i, (params, (dev, t)) in enumerate(
            zip(
                combinations,
                pool.starmap(evaluate_params, args),
                strict = True
            )
        ):
            print(  # noqa: T201
                f"Progress: {i + 1}/{total} | Params {params} ->",
                f"dev={dev:.2f}%, time={t:.2f}s | Best so far: {best_dev:.2f}%"
            )
            if dev < best_dev:
                best_dev = dev
                best_params_val = params

    print(f"\nBest params: {best_params_val} with avg deviation {best_dev:.2f}%")  # noqa: T201

    return cast(dict[str, float | int], best_params_val)


def multi_start_sa(
    instance: dict[str, Any],
    params: dict[str, float],
    time_limit: Optional[float] = None,
    num_starts: int = 3,
    verbose: bool = False
) -> tuple[Optional[list[list[int]]], int | float, float]:
    """
    Запуск имитации отжига несколько раз с разными seed
    и поиск лучшего решения

    Args:
        instance (dict[str, Any]): Данные экземпляра задачи
        params (dict[str, float]): Параметры алгоритма
        time_limit (Optional[float]): Общий лимит времени на все старты
        num_starts (int): Количество запусков
        verbose (bool): Если `True` - выводит отладочную информацию
    Returns:
        tuple[Optional[list[list[int]]], int | float, float]:
            Кортеж (лучший маршрут, его стоимость,
            общее затраченное время)
    """

    best_cost = float("inf")
    best_routes = None
    total_time = 0
    for start in range(num_starts):
        # Меняем seed для разнообразия
        seed(SEED + start)
        _ = default_rng(SEED + start)
        start_time = time()
        routes, cost, _ = simulated_annealing(
            instance,
            params,
            time_limit = time_limit / num_starts if time_limit else None, verbose = verbose
        )
        elapsed = time() - start_time
        total_time += elapsed
        if cost < best_cost:
            best_cost = cost
            best_routes = routes

    return best_routes, best_cost, total_time


def run_experiments(
    instance_files: list[Path],
    params: dict[str, float],
    num_runs: int
) -> DataFrame:
    """
    Проведение экспериментов на всех задачах и собор статистики

    Args:
        instance_files (list[Path]): Список путей к файлам задач
        params (dict[str, float]): Параметры алгоритма
        num_runs (int): Количество прогонов на каждой задаче
    Returns:
        DataFrame: Таблица с результатами экспериментов
    """

    rows: list[dict[str, str | int | float | floating[Any]]] = []
    for vrp_file in instance_files:
        instance = read_instance(vrp_file)
        opt = parse_optimal_value(instance["comment"])
        if opt is None:
            print(f"Skipping {vrp_file!s} (no optimal value)")  # noqa: T201
            continue
        n_clients = instance["dimension"] - 1
        costs: list[int | float] = []
        times: list[float] = []
        time_limit = get_time_limit(n_clients)
        for _ in range(num_runs):
            _, cost, elapsed = multi_start_sa(instance, params, time_limit=time_limit)
            costs.append(cost)
            times.append(elapsed)
        best = min(costs)
        avg = mean(costs)
        worst = max(costs)
        std_value = std(costs)
        avg_dev = (avg - opt) / opt * 100
        best_dev = (best - opt) / opt * 100
        worst_dev = (worst - opt) / opt * 100
        rows.append({
            "file": vrp_file.name,
            "set": vrp_file.parent.name,
            "n_clients": n_clients,
            "opt": opt,
            "best": best,
            "avg": avg,
            "worst": worst,
            "std": std_value,
            "avg_dev": avg_dev,
            "best_dev": best_dev,
            "worst_dev": worst_dev,
            "avg_time": mean(times),
            "std_time": std(times)
        })

    return DataFrame(rows)


def collect_instance_files(sets: Optional[list[str]] = None) -> list[Path]:
    """
    Сбор всех файлов `.vrp` из указанных наборов,
    исключая `E-n31-k7.vrp`

    Args:
        sets (Optional[list[str]], optional):
            Список имён папок (E, F, M, P).
            Если `None` - используются все подпапки в `DATA_ROOT`
    Returns:
        list[Path]: Список путей к файлам задач
    """

    if sets is None:
        sets = [d.name for d in DATA_ROOT.iterdir() if d.is_dir()]
    files: list[Path] = []
    for set_path in sets:
        folder = DATA_ROOT / set_path
        if not folder.is_dir():
            continue

        files.extend(
            f for f in folder.iterdir() if f.is_file() and f.suffix.lower() == ".vrp"
        )

    return files


def plot_results(df: DataFrame, metric: str = "avg_dev", save_path: Optional[Path] = None):
    """
    Построение графика зависимости метрики
    от размера задачи с разбивкой по набору

    Args:
        df (DataFrame): Таблица с результатами экспериментов
        metric (str, optional): Название колонки для отображения
        save_path (Optional[Path], optional):
            Путь для сохранения графика.  
            Если `None` - график отображается на экране
    """

    _ = figure(figsize = (10, 6))
    for s in df["set"].unique():
        subset = cast(DataFrame, df[df["set"] == s])
        _ = scatter(subset["n_clients"], subset[metric], label = s, alpha = PLOT_ALPHA)
    _ = xlabel("Number of clients")
    _ = ylabel(f"{metric.replace("_", " ").title()} (%)")
    _ = title(f"Dependence of {metric} on problem size")
    _ = legend()
    grid(True)
    if save_path:
        savefig(save_path, dpi = PLOT_DPI)
    show()



if __name__ == "__main__":
    # Запуск реализации:

    print("Parameter tuning:")  # noqa: T201
    # Для тюнинга берём по одной задаче из каждого набора (самые маленькие):
    tuning_sets = {"E": "E-n13-k4.vrp", "F": "F-n45-k4.vrp", "M": "M-n101-k10.vrp", "P": "P-n16-k8.vrp"}
    tuning_files: list[Path] = []
    for tuning_set, fname in tuning_sets.items():
        full = DATA_ROOT / tuning_set / fname
        if full.exists():
            tuning_files.append(full)
    print("Tuning files:", list(map(str, tuning_files)))  # noqa: T201

    params_grid: dict[str, list[int | float]] = {
        "T0": [500, 1000, 2000],
        "alpha": [0.95, 0.99, 0.995],
        "markov_len": [50, 100, 200],
        "T_min": [1e-3]
    }

    best_params = grid_search_parallel(params_grid, tuning_files, NUM_RUNS_TUNING, n_jobs = N_JOBS)
    print("Best params:", best_params)  # noqa: T201

    with (TUNING_DIR / "best_params.json").open("w") as f:
        dump(best_params, f)

    print("\nRunning experiments on all instances")  # noqa: T201
    all_files = collect_instance_files(["E", "F", "M", "P"])
    print(f"Total instances: {len(all_files)}")  # noqa: T201

    df_results = run_experiments(all_files, best_params, NUM_RUNS_EXP)
    df_results.to_csv(RESULTS_DIR / "experiments.csv", index = False)
    print(df_results)  # noqa: T201

    overall_avg_dev = df_results["avg_dev"].mean()
    print(f"\nOverall average deviation: {overall_avg_dev:.2f}%")  # noqa: T201

    plot_results(df_results, metric = "avg_dev", save_path = RESULTS_DIR / "avg_dev_vs_size.png")
    plot_results(df_results, metric = "avg_time", save_path = RESULTS_DIR / "time_vs_size.png")