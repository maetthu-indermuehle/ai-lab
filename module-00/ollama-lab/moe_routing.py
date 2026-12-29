import random

NUM_EXPERTS = 256
EXPERTS_PER_TOKEN = 8

BATCH_SIZES = [1, 4, 16, 32, 64, 128, 256, 1024]

random.seed(42)

print(
    f"{'Batch size':>12} "
    f"{'Expert calls':>14} "
    f"{'Unique experts':>16} "
    f"{'Coverage':>10}"
)

for batch_size in BATCH_SIZES:
    selected_experts = []

    for _ in range(batch_size):
        experts = random.sample(
            range(NUM_EXPERTS),
            EXPERTS_PER_TOKEN,
        )

        selected_experts.extend(experts)

    unique_experts = len(set(selected_experts))
    coverage = unique_experts / NUM_EXPERTS * 100

    print(
        f"{batch_size:>12} "
        f"{len(selected_experts):>14} "
        f"{unique_experts:>16} "
        f"{coverage:>9.1f}%"
    )