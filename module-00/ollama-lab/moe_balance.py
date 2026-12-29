import random
from collections import Counter

NUM_EXPERTS = 256
EXPERTS_PER_TOKEN = 8
NUM_GPUS = 4
BATCH_SIZE = 1024

random.seed(42)


def route_token(biased=False):
    if not biased:
        return random.sample(
            range(NUM_EXPERTS),
            EXPERTS_PER_TOKEN,
        )

    experts = set()

    while len(experts) < EXPERTS_PER_TOKEN:
        if random.random() < 0.8:
            expert = random.randrange(0, 32)
        else:
            expert = random.randrange(32, NUM_EXPERTS)

        experts.add(expert)

    return list(experts)


def contiguous_placement(expert):
    return expert // (NUM_EXPERTS // NUM_GPUS)


def round_robin_placement(expert):
    return expert % NUM_GPUS


def simulate(routes, placement, name):
    gpu_load = Counter()

    for experts in routes:
        for expert in experts:
            gpu = placement(expert)
            gpu_load[gpu] += 1

    total = sum(gpu_load.values())
    average = total / NUM_GPUS

    print(f"\n{name}")

    for gpu in range(NUM_GPUS):
        calls = gpu_load[gpu]
        percentage = calls / total * 100

        print(
            f"GPU {gpu}: {calls:5d} calls "
            f"({percentage:5.1f}%)"
        )

    imbalance = max(gpu_load.values()) / average

    print(f"Imbalance ratio: {imbalance:.2f}x")


uniform = [
    route_token(biased=False)
    for _ in range(BATCH_SIZE)
]

biased = [
    route_token(biased=True)
    for _ in range(BATCH_SIZE)
]

simulate(
    uniform,
    contiguous_placement,
    "Uniform routing, contiguous placement",
)

simulate(
    biased,
    contiguous_placement,
    "Biased routing, contiguous placement",
)

simulate(
    biased,
    round_robin_placement,
    "Biased routing, round-robin placement",
)