import random
import numpy as np
import matplotlib.pyplot as plt


class PowerPlant:
    """Клас для представлення електростанції"""

    def __init__(self, name, min_power, max_power, a, b, c):
        self.name = name
        self.min_power = min_power  # Мінімальна потужність (МВт)
        self.max_power = max_power  # Максимальна потужність (МВт)
        # Коефіцієнти функції витрат: Cost = a*P^2 + b*P + c
        self.a = a
        self.b = b
        self.c = c

    def cost(self, power):
        """Розрахунок вартості виробництва для заданої потужності"""
        return self.a * power ** 2 + self.b * power + self.c


class GeneticAlgorithmPowerDispatch:
    """Генетичний алгоритм для розподілу електроенергії"""

    def __init__(self, power_plants, total_demand, population_size=100,
                 generations=200, mutation_rate=0.1, crossover_rate=0.8):
        self.power_plants = power_plants
        self.total_demand = total_demand
        self.population_size = population_size
        self.generations = generations
        self.mutation_rate = mutation_rate
        self.crossover_rate = crossover_rate
        self.n_plants = len(power_plants)

        # Для зберігання історії
        self.best_costs_history = []
        self.avg_costs_history = []

    def create_individual(self):
        """Створення одного розв'язку (особини)"""
        # Генеруємо випадкові потужності в межах можливостей кожної станції
        individual = []
        for plant in self.power_plants:
            power = random.uniform(plant.min_power, plant.max_power)
            individual.append(power)

        # Нормалізуємо, щоб сума дорівнювала попиту
        total = sum(individual)
        individual = [p * self.total_demand / total for p in individual]

        # Перевіряємо обмеження та коригуємо
        individual = self.repair_individual(individual)
        return individual

    def repair_individual(self, individual):
        """Виправлення розв'язку, щоб задовольняв обмеження"""
        # Обмежуємо кожну станцію її межами
        for i in range(self.n_plants):
            if individual[i] < self.power_plants[i].min_power:
                individual[i] = self.power_plants[i].min_power
            elif individual[i] > self.power_plants[i].max_power:
                individual[i] = self.power_plants[i].max_power

        # Балансуємо загальну потужність
        total = sum(individual)
        diff = self.total_demand - total

        # Розподіляємо різницю пропорційно можливостям
        if abs(diff) > 0.01:
            for i in range(self.n_plants):
                capacity = self.power_plants[i].max_power - individual[i]
                if diff > 0 and capacity > 0:
                    add = min(diff, capacity)
                    individual[i] += add
                    diff -= add
                elif diff < 0:
                    reduce = min(-diff, individual[i] - self.power_plants[i].min_power)
                    individual[i] -= reduce
                    diff += reduce

        return individual

    def fitness(self, individual):
        """Функція пристосованості (чим менша вартість, тим краще)"""
        total_cost = sum(plant.cost(power) for plant, power in
                         zip(self.power_plants, individual))

        # Штраф за невідповідність попиту
        demand_penalty = abs(sum(individual) - self.total_demand) * 10000

        # Повертаємо від'ємне значення, бо ми мінімізуємо
        return -(total_cost + demand_penalty)

    def create_population(self):
        """Створення початкової популяції"""
        return [self.create_individual() for _ in range(self.population_size)]

    def selection(self, population):
        """Турнірний відбір"""
        tournament_size = 5
        tournament = random.sample(population, tournament_size)
        return max(tournament, key=self.fitness)

    def crossover(self, parent1, parent2):
        """Однопунктовий кросовер"""
        if random.random() < self.crossover_rate:
            point = random.randint(1, self.n_plants - 1)
            child1 = parent1[:point] + parent2[point:]
            child2 = parent2[:point] + parent1[point:]
            return self.repair_individual(child1), self.repair_individual(child2)
        return parent1[:], parent2[:]

    def mutate(self, individual):
        """Мутація - зміна випадкової потужності"""
        if random.random() < self.mutation_rate:
            idx = random.randint(0, self.n_plants - 1)
            plant = self.power_plants[idx]
            individual[idx] = random.uniform(plant.min_power, plant.max_power)
            individual = self.repair_individual(individual)
        return individual

    def evolve(self):
        """Основний цикл еволюції"""
        population = self.create_population()

        for generation in range(self.generations):
            # Оцінка популяції
            fitness_scores = [self.fitness(ind) for ind in population]

            # Зберігаємо найкращого
            best_idx = fitness_scores.index(max(fitness_scores))
            best_individual = population[best_idx]
            best_cost = -fitness_scores[best_idx]
            avg_cost = -sum(fitness_scores) / len(fitness_scores)

            self.best_costs_history.append(best_cost)
            self.avg_costs_history.append(avg_cost)

            # Виводимо прогрес
            if generation % 20 == 0:
                print(f"Покоління {generation}: "
                      f"Найкраща вартість = {best_cost:.2f} грн, "
                      f"Середня вартість = {avg_cost:.2f} грн")

            # Створення нового покоління
            new_population = [best_individual]  # Елітизм

            while len(new_population) < self.population_size:
                parent1 = self.selection(population)
                parent2 = self.selection(population)

                child1, child2 = self.crossover(parent1, parent2)

                child1 = self.mutate(child1)
                child2 = self.mutate(child2)

                new_population.extend([child1, child2])

            population = new_population[:self.population_size]

        # Повертаємо найкращий розв'язок
        fitness_scores = [self.fitness(ind) for ind in population]
        best_idx = fitness_scores.index(max(fitness_scores))
        return population[best_idx]

    def plot_convergence(self):
        """Візуалізація збіжності алгоритму"""
        plt.figure(figsize=(10, 6))
        plt.plot(self.best_costs_history, label='Найкраща вартість', linewidth=2)
        plt.plot(self.avg_costs_history, label='Середня вартість', alpha=0.7)
        plt.xlabel('Покоління')
        plt.ylabel('Вартість (грн)')
        plt.title('Збіжність генетичного алгоритму')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.show()


# Приклад використання
def main():
    print("=" * 60)
    print("ОПТИМІЗАЦІЯ РОЗПОДІЛУ ЕЛЕКТРОЕНЕРГІЇ")
    print("=" * 60)

    # Створюємо електростанції
    # Параметри: назва, min_power, max_power, a, b, c
    # де вартість = a*P^2 + b*P + c
    plants = [
        PowerPlant("ТЕС-1", 50, 300, 0.008, 20, 100),
        PowerPlant("ТЕС-2", 100, 400, 0.006, 25, 150),
        PowerPlant("ГЕС-1", 30, 200, 0.005, 15, 80),
        PowerPlant("АЕС-1", 200, 600, 0.004, 18, 200),
        PowerPlant("ВЕС-1", 0, 150, 0.003, 12, 50),
    ]

    # Загальний попит
    total_demand = 1200  # МВт

    print(f"\nЗагальний попит: {total_demand} МВт\n")
    print("Електростанції:")
    for plant in plants:
        print(f"  {plant.name}: {plant.min_power}-{plant.max_power} МВт, "
              f"Вартість: {plant.a}*P² + {plant.b}*P + {plant.c}")

    # Запускаємо генетичний алгоритм
    print("\n" + "=" * 60)
    print("ЗАПУСК ГЕНЕТИЧНОГО АЛГОРИТМУ")
    print("=" * 60 + "\n")

    ga = GeneticAlgorithmPowerDispatch(
        power_plants=plants,
        total_demand=total_demand,
        population_size=100,
        generations=200,
        mutation_rate=0.15,
        crossover_rate=0.85
    )

    best_solution = ga.evolve()

    # Виводимо результати
    print("\n" + "=" * 60)
    print("РЕЗУЛЬТАТИ ОПТИМІЗАЦІЇ")
    print("=" * 60 + "\n")

    total_cost = 0
    total_generated = 0

    print(f"{'Електростанція':<15} {'Потужність (МВт)':<18} {'Вартість (грн)':<15}")
    print("-" * 60)

    for plant, power in zip(plants, best_solution):
        cost = plant.cost(power)
        total_cost += cost
        total_generated += power
        print(f"{plant.name:<15} {power:>15.2f}   {cost:>15.2f}")

    print("-" * 60)
    print(f"{'ЗАГАЛОМ':<15} {total_generated:>15.2f}   {total_cost:>15.2f}")
    print(f"\nВідхилення від попиту: {abs(total_generated - total_demand):.4f} МВт")
    print(f"Загальна вартість виробництва: {total_cost:.2f} грн")

    # Візуалізація
    ga.plot_convergence()

    # Діаграма розподілу
    plt.figure(figsize=(10, 6))
    colors = ['#FF6B6B', '#4ECDC4', '#45B7D1', '#FFA07A', '#98D8C8']
    plt.bar([plant.name for plant in plants], best_solution, color=colors)
    plt.axhline(y=total_demand / len(plants), color='r', linestyle='--',
                label=f'Середній попит ({total_demand / len(plants):.1f} МВт)')
    plt.xlabel('Електростанція')
    plt.ylabel('Потужність (МВт)')
    plt.title('Оптимальний розподіл навантаження')
    plt.legend()
    plt.grid(True, alpha=0.3, axis='y')
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
