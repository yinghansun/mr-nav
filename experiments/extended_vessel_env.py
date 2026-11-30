import torch

from env.vessel_env import VesselEnv


class ExtendedVesselEnv(VesselEnv):

    def __init__(
        self,
        env_cfg,
        flow_x=0.0,
        flow_y=0.0,
        actuation_strength=1.0,
        strength_range=None,
    ):

        self.flow_x = flow_x
        self.flow_y = flow_y
        self.actuation_strength = actuation_strength
        self.strength_range = strength_range

        super().__init__(env_cfg)

    def _init_buffers(self):

        super()._init_buffers()

        self.actuation_multiplier = torch.full(
            (self.num_envs,),
            self.actuation_strength,
            dtype=torch.float32,
            device=self.device,
        )

    def reset(self, reset_ids):

        super().reset(reset_ids)

        if len(reset_ids) == 0:
            return

        # Sample unknown actuation strength once per episode
        if self.strength_range is not None:

            low, high = self.strength_range

            self.actuation_multiplier[reset_ids] = (
                low
                + (high - low)
                * torch.rand(
                    len(reset_ids),
                    device=self.device,
                )
            )

        else:

            self.actuation_multiplier[reset_ids] = (
                self.actuation_strength
            )

    def step(self, actions):

        self.step_counter += 1

        # Original action processing
        self._process_actions(actions)

        alpha = self.actions[:, 0]

        # Preserve original Gaussian disturbance
        disturbance = torch.randn_like(self.vel) * (
            self.mu
            * self.frequency
            * self.env_cfg.noise_level
        )

        # Modified actuation speed
        speed = (
            self.mu
            * self.frequency
            * self.actuation_multiplier
        )

        # Modified dynamics: actuation + background flow
        self.vel[:, 0] = (
            speed * torch.sin(alpha)
            + self.flow_x
        )

        self.vel[:, 1] = (
            speed * torch.cos(alpha)
            + self.flow_y
        )

        self.vel += disturbance

        # Update robot position
        self.pos += self.vel * self.dt

        # Preserve original position history
        self.pos_history = torch.roll(
            self.pos_history,
            shifts=-1,
            dims=1,
        )

        self.pos_history[:, -1, :] = self.pos

        # Preserve original observation, reward and termination
        self.compute_observation()

        self.check_termination()

        self._compute_reward()

        reset_ids = (
            self.reset_buffer
            .nonzero(as_tuple=False)
            .flatten()
        )

        self.reset(reset_ids)

        self.last_actions[:] = self.actions[:]

        return (
            self.obs,
            self.rewards,
            self.reset_buffer,
            self.extras,
        )
