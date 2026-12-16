# Copyright 2026 The CAT-Flow authors and The HuggingFace Team.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0

"""CAT-OV, RMSProp CAT-OV, and CAT-OT schedulers for flow matching."""

from dataclasses import dataclass
from typing import List, Optional, Tuple, Union

import torch

from diffusers.configuration_utils import register_to_config
from diffusers.schedulers.scheduling_flow_match_euler_discrete import FlowMatchEulerDiscreteScheduler
from diffusers.utils import BaseOutput


@dataclass
class CATFlowSchedulerOutput(BaseOutput):
    """Output of one CAT-Flow integration step.

    Args:
        prev_sample:
            The updated latent sample.
        next_timestep:
            Timestep to pass to the model on the next iteration.
        step_size:
            Accepted integration-step magnitude in sigma space.
        is_last_step:
            Whether the integration endpoint has been reached.
    """

    prev_sample: torch.FloatTensor
    next_timestep: torch.FloatTensor
    step_size: float
    is_last_step: bool


class CATFlowScheduler(FlowMatchEulerDiscreteScheduler):
    """Adaptive first-order solver for flow-matching inference.

    Centered CAT-OV uses the centered temporal variance of the
    remaining-time-weighted velocity. RMSProp CAT-OV uses only its uncentered
    second moment. CAT-OT uses the finite-difference acceleration of
    consecutive model velocities. All methods use a first-order Euler sample
    update.

    CAT-Flow chooses a step after observing the current model velocity. The
    scheduler writes the resulting next timestep into ``self.timesteps`` in
    place, so pipelines that iterate over the tensor returned by
    ``set_timesteps`` observe the adaptive timestep on their next iteration.

    A pipeline still needs one early-exit check after ``step``::

        latents = scheduler.step(model_output, t, latents).prev_sample
        if scheduler.is_last_step:
            break

    ``num_inference_steps`` is interpreted as a maximum number of model
    evaluations rather than a fixed number of accepted steps.
    """

    order = 1

    @register_to_config
    def __init__(
        self,
        num_train_timesteps: int = 1000,
        shift: float = 1.0,
        use_dynamic_shifting: bool = False,
        base_shift: Optional[float] = 0.5,
        max_shift: Optional[float] = 1.15,
        base_image_seq_len: Optional[int] = 256,
        max_image_seq_len: Optional[int] = 4096,
        invert_sigmas: bool = False,
        shift_terminal: Optional[float] = None,
        use_karras_sigmas: bool = False,
        use_exponential_sigmas: bool = False,
        use_beta_sigmas: bool = False,
        time_shift_type: str = "exponential",
        stochastic_sampling: bool = False,
        adaptation_method: str = "cat-ov",
        min_step_size: float = 0.01,
        moment_decay: float = 0.3,
        adaptivity_scale: float = 3.0,
        acceleration_scale: float = 300.0,
        acceleration_epsilon: float = 1e-12,
        warmup_steps: int = 2,
        variance_epsilon: float = 1e-12,
        endpoint_tolerance: float = 1e-5,
    ):
        super().__init__(
            num_train_timesteps=num_train_timesteps,
            shift=shift,
            use_dynamic_shifting=use_dynamic_shifting,
            base_shift=base_shift,
            max_shift=max_shift,
            base_image_seq_len=base_image_seq_len,
            max_image_seq_len=max_image_seq_len,
            invert_sigmas=invert_sigmas,
            shift_terminal=shift_terminal,
            use_karras_sigmas=use_karras_sigmas,
            use_exponential_sigmas=use_exponential_sigmas,
            use_beta_sigmas=use_beta_sigmas,
            time_shift_type=time_shift_type,
            stochastic_sampling=stochastic_sampling,
        )
        if min_step_size <= 0:
            raise ValueError("`min_step_size` must be positive.")
        if not 0 <= moment_decay < 1:
            raise ValueError("`moment_decay` must be in [0, 1).")
        if adaptivity_scale <= 0:
            raise ValueError("`adaptivity_scale` must be positive.")
        if warmup_steps < 0:
            raise ValueError("`warmup_steps` must be non-negative.")
        normalized_method = adaptation_method.lower().replace("_", "-")
        method_aliases = {
            "cat-ov": "cat-ov",
            "cat-ot": "cat-ot",
            "rmsprop": "cat-ov-rmsprop",
            "cat-rmsprop": "cat-ov-rmsprop",
            "cat-ov-rmsprop": "cat-ov-rmsprop",
            "cat-ov-uncentered": "cat-ov-rmsprop",
        }
        if normalized_method not in method_aliases:
            raise ValueError(
                "`adaptation_method` must be 'cat-ov', 'cat-ov-rmsprop', or 'cat-ot'."
            )
        if acceleration_scale <= 0:
            raise ValueError("`acceleration_scale` must be positive.")
        if acceleration_epsilon <= 0:
            raise ValueError("`acceleration_epsilon` must be positive.")

        self._adaptation_method = method_aliases[normalized_method]

        self._reset_adaptive_state()

    def _reset_adaptive_state(self) -> None:
        self._cat_step_index = 0
        self._current_sigma = None
        self._terminal_sigma = None
        self._first_moment = None
        self._second_moment = None
        self._previous_velocity = None
        self._is_last_step = False
        self._last_step_size = 0.0

    @property
    def is_last_step(self) -> bool:
        """Whether CAT-Flow has reached its terminal sigma."""

        return self._is_last_step

    @property
    def is_finished(self) -> bool:
        """Alias for :attr:`is_last_step`."""

        return self._is_last_step

    @property
    def is_last_stop(self) -> bool:
        """Backward-compatible alias for the requested early-stop flag."""

        return self._is_last_step

    @property
    def current_timestep(self) -> torch.FloatTensor:
        """The timestep that should be supplied to the model."""

        if self._current_sigma is None:
            raise ValueError("Call `set_timesteps` before reading `current_timestep`.")
        return self._current_sigma * self.config.num_train_timesteps

    @property
    def last_step_size(self) -> float:
        """Magnitude of the most recently accepted sigma-space step."""

        return self._last_step_size

    @property
    def adaptation_method(self) -> str:
        """Normalized adaptive rule name."""

        return self._adaptation_method

    def set_timesteps(
        self,
        num_inference_steps: Optional[int] = None,
        device: Union[str, torch.device] = None,
        sigmas: Optional[List[float]] = None,
        mu: Optional[float] = None,
        timesteps: Optional[List[float]] = None,
    ):
        if num_inference_steps is None:
            if sigmas is not None:
                num_inference_steps = len(sigmas)
            elif timesteps is not None:
                num_inference_steps = len(timesteps)
            else:
                raise ValueError("CAT-Flow requires `num_inference_steps` as a maximum step budget.")

        super().set_timesteps(
            num_inference_steps=num_inference_steps,
            device=device,
            sigmas=sigmas,
            mu=mu,
            timesteps=timesteps,
        )

        self._reset_adaptive_state()
        self._current_sigma = self.sigmas[0].detach().clone()
        self._terminal_sigma = self.sigmas[-1].detach().clone()

        # Keep a fixed-capacity tensor for compatibility with existing pipeline
        # loops. Each call to step writes the next adaptive timestep into it.
        self.timesteps[0] = self.current_timestep.to(self.timesteps)
        return self.timesteps

    def _update_moments(self, velocity: torch.FloatTensor) -> torch.FloatTensor:
        remaining = torch.clamp(self._current_sigma - self._terminal_sigma, min=0.0)
        # Match the reference callback: its moment tensors inherit the model
        # output dtype (bfloat16 for FLUX/SD3) rather than being upcast.
        scaled_velocity = velocity.detach() * float(remaining.detach().cpu())
        decay = self.config.moment_decay

        if self._first_moment is None:
            self._first_moment = (1.0 - decay) * scaled_velocity
            self._second_moment = (1.0 - decay) * scaled_velocity.square()
        else:
            # Keep the same out-of-place evaluation order as the notebook.
            # This matters for bfloat16 rounding.
            self._first_moment = (
                decay * self._first_moment + (1.0 - decay) * scaled_velocity
            )
            self._second_moment = (
                decay * self._second_moment
                + (1.0 - decay) * scaled_velocity.square()
            )

        variance = (self._second_moment - self._first_moment.square()).clamp_min(
            self.config.variance_epsilon
        )
        return variance

    def _update_uncentered_second_moment(
        self, velocity: torch.FloatTensor
    ) -> torch.FloatTensor:
        remaining = torch.clamp(self._current_sigma - self._terminal_sigma, min=0.0)
        scaled_velocity = velocity.detach() * float(remaining.detach().cpu())
        decay = self.config.moment_decay

        if self._second_moment is None:
            self._second_moment = (1.0 - decay) * scaled_velocity.square()
        else:
            self._second_moment = (
                decay * self._second_moment
                + (1.0 - decay) * scaled_velocity.square()
            )

        return self._second_moment

    def _select_cat_ov_step_size(self, model_output: torch.FloatTensor) -> float:
        variance = self._update_moments(model_output)
        denominator = variance.norm().sqrt().item()
        proposed = self.config.adaptivity_scale / max(denominator, self.config.variance_epsilon)
        return max(proposed, self.config.min_step_size)

    def _select_cat_ov_rmsprop_step_size(self, model_output: torch.FloatTensor) -> float:
        second_moment = self._update_uncentered_second_moment(model_output)
        denominator = second_moment.norm().sqrt().item()
        proposed = self.config.adaptivity_scale / max(denominator, self.config.variance_epsilon)
        return max(proposed, self.config.min_step_size)

    def _select_cat_ot_step_size(self, model_output: torch.FloatTensor) -> float:
        if self._previous_velocity is None or self._last_step_size <= 0:
            return self.config.min_step_size

        acceleration = (
            model_output.detach().to(torch.float32) - self._previous_velocity
        ) / self._last_step_size
        acceleration_norm = acceleration.norm().item()
        return max(
            self.config.acceleration_scale
            / max(acceleration_norm, self.config.acceleration_epsilon),
            self.config.min_step_size,
        )

    def _select_step_size(self, model_output: torch.FloatTensor) -> float:
        remaining = float((self._current_sigma - self._terminal_sigma).detach().cpu())
        if remaining <= self.config.endpoint_tolerance:
            return 0.0

        # Guarantee arrival at the endpoint before the maximum evaluation
        # budget is exhausted.
        if self._cat_step_index == len(self.timesteps) - 1:
            if self.adaptation_method == "cat-ov":
                self._update_moments(model_output)
            elif self.adaptation_method == "cat-ov-rmsprop":
                self._update_uncentered_second_moment(model_output)
            return remaining

        if self._cat_step_index < self.config.warmup_steps:
            if self.adaptation_method == "cat-ov":
                self._update_moments(model_output)
            elif self.adaptation_method == "cat-ov-rmsprop":
                self._update_uncentered_second_moment(model_output)
            proposed = self.config.min_step_size
        elif self.adaptation_method == "cat-ov":
            proposed = self._select_cat_ov_step_size(model_output)
        elif self.adaptation_method == "cat-ov-rmsprop":
            proposed = self._select_cat_ov_rmsprop_step_size(model_output)
        else:
            proposed = self._select_cat_ot_step_size(model_output)

        return min(proposed, remaining)

    def step(
        self,
        model_output: torch.FloatTensor,
        timestep: Union[float, torch.FloatTensor],
        sample: torch.FloatTensor,
        generator: Optional[torch.Generator] = None,
        return_dict: bool = True,
        **kwargs,
    ) -> Union[CATFlowSchedulerOutput, Tuple]:
        """Advance the flow and choose the next model-evaluation timestep."""

        del timestep, generator, kwargs
        if self._current_sigma is None:
            raise ValueError("Call `set_timesteps` before `step`.")
        if self._is_last_step:
            raise ValueError("CAT-Flow has already reached the terminal sigma.")

        proposed_step_size = self._select_step_size(model_output)
        next_sigma = torch.clamp(
            self._current_sigma - proposed_step_size,
            min=float(self._terminal_sigma.detach().cpu()),
        )

        # The notebook first stores the next sigma in the scheduler's float32
        # sigma tensor and then obtains dt from those two stored values.  Use
        # that representable difference, not the unquantized Python proposal.
        effective_step = self._current_sigma - next_sigma
        step_size = float(effective_step.detach().cpu())

        # Preserve Diffusers' Euler arithmetic order. A float32 scalar tensor
        # multiplied by a bfloat16 model output produces a bfloat16 product;
        # only the sample is upcast before the addition/subtraction.
        prev_sample = sample.to(torch.float32) - effective_step.to(model_output.device) * model_output
        prev_sample = prev_sample.to(model_output.dtype)

        self._previous_velocity = model_output.detach().to(torch.float32).clone()
        self._current_sigma = next_sigma
        self._last_step_size = step_size
        self._cat_step_index += 1
        remaining = float((self._current_sigma - self._terminal_sigma).abs().detach().cpu())
        budget_exhausted = self._cat_step_index >= len(self.timesteps)
        self._is_last_step = remaining <= self.config.endpoint_tolerance or budget_exhausted

        # The reference pipelines cast the transformer timestep to the latent
        # dtype. Quantize here before storing it so an unmodified Diffusers
        # pipeline observes the same effective bfloat16 timestep while the
        # scheduler keeps its internal sigma in float32.
        next_timestep = self.current_timestep.to(
            device=self.timesteps.device, dtype=model_output.dtype
        ).to(dtype=self.timesteps.dtype)
        if self._cat_step_index < len(self.timesteps):
            # The pipeline's local `timesteps` variable aliases this tensor in
            # standard Diffusers pipelines, so its next iteration sees this value.
            self.timesteps[self._cat_step_index] = next_timestep

        if not return_dict:
            return (prev_sample, next_timestep, step_size, self._is_last_step)

        return CATFlowSchedulerOutput(
            prev_sample=prev_sample,
            next_timestep=next_timestep,
            step_size=step_size,
            is_last_step=self._is_last_step,
        )
