# CAT-Flow
This is the official implementation of paper: [CAT-Flow: Curvature-Adaptive sTeps for Flow Matching](https://arxiv.org/abs/2609.01746)
## Example usage:
```python
import torch
from diffusers import StableDiffusion3Pipeline

from Opti_diff_test.scheduling_cat_flow import CATFlowScheduler


pipe = StableDiffusion3Pipeline.from_pretrained(
    "stabilityai/stable-diffusion-3.5-medium",
    torch_dtype=torch.bfloat16,
)
pipe.enable_model_cpu_offload()

pipe.scheduler = CATFlowScheduler.from_config(
    pipe.scheduler.config,
    adaptation_method="cat-ov",
    min_step_size=0.01,
    moment_decay=0.3,
    adaptivity_scale=3.0,
    warmup_steps=2,
)


def stop_when_cat_flow_finishes(pipe, step_index, timestep, callback_kwargs):
    if pipe.scheduler.is_last_step:
        pipe._interrupt = True
    return callback_kwargs


image = pipe(
    prompt="A cinematic photograph of a lighthouse during a storm",
    guidance_scale=7.0,
    height=1024,
    width=1024,
    num_inference_steps=100,  # maximum evaluation budget, not a fixed count
    generator=torch.Generator(device="cuda").manual_seed(863),
    callback_on_step_end=stop_when_cat_flow_finishes,
).images[0]

image.save("cat_flow_output.png")
```
