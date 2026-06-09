import time
import numpy as np
import torch

from layer4_model import EngagementModel

device = torch.device(
    "cuda"
    if torch.cuda.is_available()
    else "cpu"
)

model = EngagementModel()
model.eval()
model.to(device)

dummy_frames = torch.randn(
    1,
    30,
    3,
    224,
    224
).to(device)

dummy_features = torch.randn(
    1,
    58
).to(device)

times = []

for _ in range(100):

    start = time.perf_counter()

    with torch.no_grad():
        model(
            dummy_frames,
            dummy_features
        )

    end = time.perf_counter()

    times.append(
        end - start
    )

avg = np.mean(times)

print(
    f"Average Inference Time = "
    f"{avg*1000:.2f} ms"
)

print(
    f"FPS = "
    f"{1/avg:.2f}"
)
