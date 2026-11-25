import cv2
import copy
import gymnasium as gym
import numpy as np
import pygame
import pymunk
import pymunk.pygame_util
from gymnasium import spaces
from pymunk.vec2d import Vec2d

from stable_worldmodel import spaces as swm_spaces
from ..utils import DrawOptions, pymunk_to_shapely


DEFAULT_VARIATIONS = (
    'agent.start_position',
    'block.start_position',
    'block.angle',
)


class PushT(gym.Env):
    metadata = {
        'render_modes': ['human', 'rgb_array'],
        'video.frames_per_second': 10,
        'render_fps': 10,
    }
    reward_range = (0.0, 1.0)

    def __init__(
        self,
        block_cog=None,
        damping=None,
        render_action=False,
        resolution=224,
        with_target=True,
        render_mode='rgb_array',
        relative=True,
        init_value=None,
        action_rotation_degrees=0.0,
        action_rotation_choices_degrees=None,
        action_rotation_state_split_x=None,
        action_rotation_left_degrees=30.0,
        action_rotation_right_degrees=-30.0,
        state_dependent_oracle_compensation=False,
        command_compensation_degrees=0.0,
        command_compensation_choices_degrees=None,
        command_compensation_warmup_steps=0,
        response_context_steps=0,
        contact_response_context_steps=0,
        command_compensation_requires_contact_context=False,
        contact_motion_rotation_degrees=0.0,
        contact_motion_compensation_degrees=0.0,
    ):
        self._seed = None
        self.window_size = ws = 512  # The size of the PyGame window
        self.render_size = resolution
        self.relative = relative
        self.action_scale = 100
        # Deployment dynamics shift used by JEPA-TTT: the commanded planar
        # action is rotated before it reaches the controller.  The optional
        # compensation is privileged and is used only for the capacity oracle;
        # both default to zero, preserving every existing PushT experiment.
        self._configured_action_rotation_degrees = float(
            action_rotation_degrees
        )
        self.action_rotation_degrees = self._configured_action_rotation_degrees
        self.action_rotation_choices_degrees = (
            None
            if action_rotation_choices_degrees is None
            else tuple(float(x) for x in action_rotation_choices_degrees)
        )
        if self.action_rotation_choices_degrees == ():
            raise ValueError('action_rotation_choices_degrees cannot be empty')
        self.action_rotation_state_split_x = (
            None
            if action_rotation_state_split_x is None
            else float(action_rotation_state_split_x)
        )
        self.action_rotation_left_degrees = float(
            action_rotation_left_degrees
        )
        self.action_rotation_right_degrees = float(
            action_rotation_right_degrees
        )
        self.state_dependent_oracle_compensation = bool(
            state_dependent_oracle_compensation
        )
        self._configured_command_compensation_degrees = float(
            command_compensation_degrees
        )
        self.command_compensation_degrees = (
            self._configured_command_compensation_degrees
        )
        self.command_compensation_choices_degrees = (
            None
            if command_compensation_choices_degrees is None
            else tuple(float(x) for x in command_compensation_choices_degrees)
        )
        if self.command_compensation_choices_degrees == ():
            raise ValueError('command_compensation_choices_degrees cannot be empty')
        self.command_compensation_warmup_steps = int(
            command_compensation_warmup_steps
        )
        self.response_context_steps = int(response_context_steps)
        self.contact_response_context_steps = int(contact_response_context_steps)
        self.command_compensation_requires_contact_context = bool(
            command_compensation_requires_contact_context
        )
        if self.command_compensation_warmup_steps < 0:
            raise ValueError('command_compensation_warmup_steps must be >= 0')
        if self.response_context_steps < 0:
            raise ValueError('response_context_steps must be >= 0')
        if self.contact_response_context_steps < 0:
            raise ValueError('contact_response_context_steps must be >= 0')
        # JEPA-TTT's second PushT shift leaves the agent controller unchanged
        # and rotates only the block displacement produced by contact physics.
        # The compensation parameter is privileged and is used only by the
        # recoverability oracle.  Zero defaults preserve upstream dynamics.
        self.contact_motion_rotation_degrees = float(
            contact_motion_rotation_degrees
        )
        self.contact_motion_compensation_degrees = float(
            contact_motion_compensation_degrees
        )

        # physics
        self.control_hz = self.metadata['render_fps']
        self.k_p, self.k_v = 100, 20
        self.dt = 0.01

        self.goal_state = None

        self.shapes = ['o', 'L', 'T', 'Z', 'square', 'I', 'small_tee', '+']

        # Velocities are last two components of proprio and state; they can be negative
        # (Pymunk). Declaring low=0 made passive_env_checker reject valid observations.
        self.observation_space = spaces.Dict(
            {
                'proprio': spaces.Box(
                    low=np.array([0, 0, -ws, -ws]),
                    high=np.array([ws, ws, ws, ws]),
                    dtype=np.float64,
                ),
                'state': spaces.Box(
                    low=np.array([0, 0, 0, 0, 0, -ws, -ws]),
                    high=np.array([ws, ws, ws, ws, np.pi * 2, ws, ws]),
                    dtype=np.float64,
                ),
            }
        )

        # positional goal for agent
        self.action_space = spaces.Box(
            low=-1.0, high=1.0, shape=(2,), dtype=np.float32
        )

        self.variation_space = swm_spaces.Dict(
            {
                'agent': swm_spaces.Dict(
                    {
                        # "shape": swm_spaces.Categorical(
                        #     categories=["circle", "square", "triangle"],   SHOULD IMPLEMENT THIS
                        #     init_value="circle",
                        # ),
                        'color': swm_spaces.RGBBox(
                            init_value=np.array(
                                pygame.Color('RoyalBlue')[:3], dtype=np.uint8
                            )
                        ),
                        'scale': swm_spaces.Box(
                            low=20,
                            high=60,
                            init_value=40,
                            shape=(),
                            dtype=np.float32,
                        ),
                        'shape': swm_spaces.Discrete(
                            len(self.shapes), start=0, init_value=0
                        ),
                        'angle': swm_spaces.Box(
                            low=-2 * np.pi,
                            high=2 * np.pi,
                            init_value=0.0,
                            shape=(),
                            dtype=np.float64,
                        ),
                        'start_position': swm_spaces.Box(
                            low=50,
                            high=450,
                            init_value=np.array((256, 400), dtype=np.float64),
                            shape=(2,),
                            dtype=np.float64,
                        ),
                        'velocity': swm_spaces.Box(
                            low=0,
                            high=ws,
                            init_value=np.array((0.0, 0.0), dtype=np.float64),
                            shape=(2,),
                            dtype=np.float64,
                        ),
                    }
                ),
                'block': swm_spaces.Dict(
                    {
                        'color': swm_spaces.RGBBox(
                            init_value=np.array(
                                pygame.Color('LightSlateGray')[:3],
                                dtype=np.uint8,
                            )
                        ),
                        'scale': swm_spaces.Box(
                            low=20,
                            high=60,
                            init_value=40,
                            shape=(),
                            dtype=np.float32,
                        ),
                        'shape': swm_spaces.Discrete(
                            len(self.shapes) - 1, start=1, init_value=2
                        ),
                        'angle': swm_spaces.Box(
                            low=-2 * np.pi,
                            high=2 * np.pi,
                            init_value=0.0,
                            shape=(),
                            dtype=np.float64,
                        ),
                        'start_position': swm_spaces.Box(
                            low=100,
                            high=400,
                            init_value=np.array((400, 100), dtype=np.float64),
                            shape=(2,),
                            dtype=np.float64,
                        ),
                    }
                ),
                'goal': swm_spaces.Dict(
                    {
                        'color': swm_spaces.RGBBox(
                            init_value=np.array(
                                pygame.Color('LightGreen')[:3], dtype=np.uint8
                            )
                        ),
                        'scale': swm_spaces.Box(
                            low=20,
                            high=60,
                            init_value=40,
                            shape=(),
                            dtype=np.float32,
                        ),
                        'angle': swm_spaces.Box(
                            low=-2 * np.pi,
                            high=2 * np.pi,
                            init_value=np.pi / 4,
                            shape=(),
                            dtype=np.float64,
                        ),
                        'position': swm_spaces.Box(
                            low=50,
                            high=450,
                            init_value=np.array([256, 256], dtype=np.float64),
                            shape=(2,),
                            dtype=np.float64,
                        ),
                    }
                ),
                'background': swm_spaces.Dict(
                    {
                        'color': swm_spaces.RGBBox(
                            init_value=np.array(
                                np.array([255, 255, 255], dtype=np.uint8)
                            )
                        ),
                    }
                ),
                'rendering': swm_spaces.Dict(
                    {'render_goal': swm_spaces.Discrete(2, init_value=1)}
                ),
            },
            sampling_order=[
                'background',
                'goal',
                'block',
                'agent',
                'rendering',
            ],
        )
        if init_value is not None:
            self.variation_space.set_init_value(init_value)

        # TODO ADD CONSTRAINT TO NOT SAMPLE OVERLAPPING START POSITIONS (block and agent)

        self.block_cog = block_cog
        self.damping = damping
        self.render_action = render_action
        self.render_mode = render_mode

        """
        If human-rendering is used, `self.window` will be a reference
        to the window that we draw to. `self.clock` will be a clock that is used
        to ensure that the environment is rendered at the correct framerate in
        human-mode. They will remain `None` until human-mode is used for the
        first time.
        """
        self.window = None
        self.clock = None
        self.screen = None

        self.space = None
        self.render_buffer = None
        self.latest_action = None
        self._episode_step = 0
        self._response_actions = []
        self._response_displacements = []
        self._contact_response_actions = []
        self._contact_response_agent_displacements = []
        self._contact_response_block_displacements = []
        self._contact_response_counts = []

        self.with_target = with_target
        self.coverage_arr = []
        self.env_name = 'PushT'

    def reset(self, seed=None, options=None):
        super().reset(seed=seed, options=options)

        self.rng = np.random.default_rng(seed)
        # Sample the deployment mechanism from an independent RNG so choosing
        # a hidden dynamics regime cannot perturb initial-state randomness.
        # The selected value is deliberately not included in observations or
        # info; policies must infer it from action--response history.
        if self.action_rotation_choices_degrees is None:
            self.action_rotation_degrees = (
                self._configured_action_rotation_degrees
            )
        else:
            mechanism_rng = np.random.default_rng(
                None if seed is None else int(seed) ^ 0x5EEDC0DE
            )
            self.action_rotation_degrees = float(
                mechanism_rng.choice(self.action_rotation_choices_degrees)
            )
        # Factual-update baselines explore one compensation per deployment
        # episode.  Sampling uses an RNG independent of both the initial state
        # and hidden mechanism; the selected action is recorded for training
        # but is never added to policy observations.
        if self.command_compensation_choices_degrees is None:
            self.command_compensation_degrees = (
                self._configured_command_compensation_degrees
            )
        else:
            action_rng = np.random.default_rng(
                None if seed is None else int(seed) ^ 0xFAC7A1
            )
            self.command_compensation_degrees = float(
                action_rng.choice(self.command_compensation_choices_degrees)
            )
        self._episode_step = 0
        self._response_actions = []
        self._response_displacements = []
        self._contact_response_actions = []
        self._contact_response_agent_displacements = []
        self._contact_response_block_displacements = []
        self._contact_response_counts = []
        options = options or {}

        swm_spaces.reset_variation_space(
            self.variation_space,
            seed,
            options,
            DEFAULT_VARIATIONS,
        )

        ### setup pymunk space
        self._setup()

        if self.block_cog is not None:
            self.block.center_of_gravity = self.block_cog
        if self.damping is not None:
            self.space.damping = self.damping

        ### get the state
        if options is not None and 'goal_state' in options:
            goal_state = options['goal_state']
        else:
            goal_state = np.concatenate(
                [
                    self.variation_space['agent']['start_position']
                    .sample(set_value=False)
                    .tolist(),
                    self.variation_space['block']['start_position']
                    .sample(set_value=False)
                    .tolist(),
                    [
                        self.variation_space['block']['angle'].sample(
                            set_value=False
                        )
                    ],
                    self.variation_space['agent']['velocity'].value.tolist(),
                ]
            )

        ### generate goal
        self._set_state(goal_state)
        self._set_goal_state(goal_state)
        self._goal = self.render()

        # restore original pos
        if options is not None and 'state' in options:
            state = options['state']
        else:
            state = np.concatenate(
                [
                    self.variation_space['agent'][
                        'start_position'
                    ].value.tolist(),
                    self.variation_space['block'][
                        'start_position'
                    ].value.tolist(),
                    [self.variation_space['block']['angle'].value],
                    self.variation_space['agent']['velocity'].value.tolist(),
                ]
            )

        self._set_state(state)

        #### OBS
        state = self._get_obs()
        proprio = np.concatenate((state[:2], state[-2:]))

        observation = {'proprio': proprio, 'state': state}
        info = self._get_info()

        return observation, info

    def step(self, action):
        self.n_contact_points = 0
        n_steps = int(1 / (self.dt * self.control_hz))

        raw_action = np.asarray(action, dtype=np.float64)
        self.latest_action = raw_action.copy()
        agent_position_before = np.asarray(
            self.agent.position, dtype=np.float64
        ).copy()
        block_position_before_action = np.asarray(
            self.block.position, dtype=np.float64
        ).copy()

        def rotate(value, degrees):
            radians = np.deg2rad(degrees)
            matrix = np.array(
                [[np.cos(radians), -np.sin(radians)],
                 [np.sin(radians), np.cos(radians)]],
                dtype=np.float64,
            )
            return matrix @ value

        contact_context_ready_before_action = (
            self.contact_response_context_steps > 0
            and len(self._contact_response_actions)
            >= self.contact_response_context_steps
        )
        compensation_ready = (
            self._episode_step >= self.command_compensation_warmup_steps
            and (
                not self.command_compensation_requires_contact_context
                or contact_context_ready_before_action
            )
        )
        applied_rotation = self.action_rotation_degrees
        if self.action_rotation_state_split_x is not None:
            applied_rotation = (
                self.action_rotation_left_degrees
                if float(self.agent.position.x)
                < self.action_rotation_state_split_x
                else self.action_rotation_right_degrees
            )
        compensation = self.command_compensation_degrees if compensation_ready else 0.0
        if self.state_dependent_oracle_compensation and compensation_ready:
            compensation -= applied_rotation
        action = rotate(raw_action, compensation)
        action = rotate(action, applied_rotation)

        if self.relative:
            action = self.agent.position + action * self.action_scale
            # action = np.clip(action, 0, self.window_size)

        for _ in range(n_steps):
            # Step PD control.
            acceleration = self.k_p * (
                action - self.agent.position
            ) + self.k_v * (Vec2d(0, 0) - self.agent.velocity)
            self.agent.velocity += acceleration * self.dt

            # Step physics.  Under the contact-response shift, replace only
            # the resulting planar block displacement dq by R(alpha)dq.  The
            # agent still follows the original command, matching the PushT
            # contact-rotation definition in JEPA-TTT's Appendix 8.1.
            block_position_before = np.asarray(
                self.block.position, dtype=np.float64
            ).copy()
            self.space.step(self.dt)
            contact_degrees = (
                self.contact_motion_compensation_degrees
                + self.contact_motion_rotation_degrees
            )
            if contact_degrees != 0.0:
                block_position_after = np.asarray(
                    self.block.position, dtype=np.float64
                )
                block_displacement = (
                    block_position_after - block_position_before
                )
                self.block.position = (
                    block_position_before
                    + rotate(block_displacement, contact_degrees)
                ).tolist()

        # make the observation
        state = self._get_obs()
        proprio = np.concatenate((state[:2], state[-2:]))
        observation = {'proprio': proprio, 'state': state}

        if len(self._response_actions) < self.response_context_steps:
            self._response_actions.append(raw_action.copy())
            self._response_displacements.append(
                np.asarray(self.agent.position, dtype=np.float64)
                - agent_position_before
            )
        agent_displacement = (
            np.asarray(self.agent.position, dtype=np.float64)
            - agent_position_before
        )
        block_displacement = (
            np.asarray(self.block.position, dtype=np.float64)
            - block_position_before_action
        )
        # Contact-response evidence is collected only on actions that moved
        # the block or registered contact.  Non-contact motion cannot identify
        # a shift that changes only contact dynamics and must not consume the
        # fixed evidence budget.
        contact_observed = (
            self.n_contact_points > 0
            or np.linalg.norm(block_displacement) > 1e-8
        )
        if (
            contact_observed
            and len(self._contact_response_actions)
            < self.contact_response_context_steps
        ):
            self._contact_response_actions.append(raw_action.copy())
            self._contact_response_agent_displacements.append(
                agent_displacement.copy()
            )
            self._contact_response_block_displacements.append(
                block_displacement.copy()
            )
            self._contact_response_counts.append(float(self.n_contact_points))
        self._episode_step += 1

        # collect info
        info = self._get_info()

        # compute reward and termination
        terminated, distance = self.eval_state(self.goal_state, state)
        reward = -distance  # the closer the better

        truncated = False
        return observation, reward, terminated, truncated, info

    def eval_state(self, goal_state, cur_state):
        # success if position difference is < 20, and angle difference < np.pi/9
        pos_diff = np.linalg.norm(goal_state[:4] - cur_state[:4])
        angle_diff = np.abs(goal_state[4] - cur_state[4])
        angle_diff = np.minimum(angle_diff, 2 * np.pi - angle_diff)
        success = pos_diff < 20 and angle_diff < np.pi / 9
        state_dist = np.linalg.norm(goal_state - cur_state)

        return success, state_dist

    def _get_coverage(self):
        """Return the PushT block/target overlap in ``[0, 1]``.

        This is the task score used by the canonical PushT evaluation and by
        JEPA-TTT.  It is exposed as a diagnostic only: the legacy reward and
        termination definitions above remain unchanged so existing LeWM
        experiments keep exactly the same control semantics.
        """
        # Dataset-driven LeWM evaluation changes ``goal_state`` after reset.
        # Derive the scored target directly from that state instead of the
        # separately rendered variation target in ``goal_pose``.
        goal_pose = (
            np.asarray(self.goal_state[2:5], dtype=np.float64)
            if self.goal_state is not None and len(self.goal_state) >= 5
            else self.goal_pose
        )
        goal_body = self._get_goal_pose_body(goal_pose)
        goal_geom = pymunk_to_shapely(goal_body, self.block.shapes)
        block_geom = pymunk_to_shapely(self.block, self.block.shapes)
        goal_area = float(goal_geom.area)
        if goal_area <= 0.0:
            return 0.0
        coverage = float(goal_geom.intersection(block_geom).area) / goal_area
        return float(np.clip(coverage, 0.0, 1.0))

    def render(self):
        return self._render_frame(self.render_mode)

    def _get_obs(self):
        obs = (
            tuple(self.agent.position)
            + tuple(self.block.position)
            + (self.block.angle % (2 * np.pi),)
            + tuple(self.agent.velocity)
        )

        return np.array(obs, dtype=np.float64)

    def _get_goal_pose_body(self, pose):
        mass = 1
        inertia = pymunk.moment_for_box(mass, (50, 100))
        body = pymunk.Body(mass, inertia)
        # preserving the legacy assignment order for compatibility
        # the order here doesn't matter somehow, maybe because CoM is aligned with body origin
        body.position = pose[:2].tolist()
        body.angle = pose[2]
        return body

    def _get_info(self):
        n_steps = int(1 / self.dt * self.control_hz)
        n_contact_points_per_step = int(
            np.ceil(self.n_contact_points / n_steps)
        )
        goal_proprio = np.concatenate(
            (self.goal_state[:2], self.goal_state[-2:])
        )

        # Full Markov state used only by DOPPLER's state-conditioned
        # measurement/reranking head.  The legacy seven-dimensional ``state``
        # observation omits block velocity and angular velocity.
        doppler_state = np.concatenate(
            [
                np.asarray(self.agent.position, dtype=np.float64),
                np.asarray(self.agent.velocity, dtype=np.float64),
                np.asarray([self.agent.angle, self.agent.angular_velocity]),
                np.asarray(self.block.position, dtype=np.float64),
                np.asarray(self.block.velocity, dtype=np.float64),
                np.asarray([self.block.angle, self.block.angular_velocity]),
                np.asarray(self.goal_state[2:5], dtype=np.float64),
            ]
        )

        response_context = np.zeros(
            (self.response_context_steps, 4), dtype=np.float32
        )
        response_mask = np.zeros(
            self.response_context_steps, dtype=np.float32
        )
        for i, (command, displacement) in enumerate(
            zip(self._response_actions, self._response_displacements)
        ):
            response_context[i, :2] = command
            response_context[i, 2:] = displacement
            response_mask[i] = 1.0

        contact_response_context = np.zeros(
            (self.contact_response_context_steps, 7), dtype=np.float32
        )
        contact_response_mask = np.zeros(
            self.contact_response_context_steps, dtype=np.float32
        )
        for i, (command, agent_displacement, block_displacement, count) in enumerate(
            zip(
                self._contact_response_actions,
                self._contact_response_agent_displacements,
                self._contact_response_block_displacements,
                self._contact_response_counts,
            )
        ):
            contact_response_context[i, :2] = command
            contact_response_context[i, 2:4] = agent_displacement
            contact_response_context[i, 4:6] = block_displacement
            contact_response_context[i, 6] = count
            contact_response_mask[i] = 1.0

        info = {
            'env_name': self.env_name,
            'pos_agent': np.array(self.agent.position),
            'vel_agent': np.array(self.agent.velocity),
            'block_pose': np.array(
                list(self.block.position) + [self.block.angle]
            ),
            'goal_pose': self.goal_pose,
            'goal_state': self.goal_state,
            'goal_proprio': goal_proprio,
            'n_contacts': n_contact_points_per_step,
            'goal': self._goal,
            # Canonical PushT planning score.  Evaluators aggregate its peak
            # over an episode rather than the final value.
            'task_score': np.float32(self._get_coverage()),
            'doppler_state': doppler_state,
            # Observable deployment history only: command and measured agent
            # displacement.  It contains no mechanism identifier or angle.
            'doppler_response_context': response_context.reshape(-1),
            'doppler_response_mask': response_mask,
            'doppler_response_ready': np.bool_(
                self.response_context_steps > 0
                and len(self._response_actions) >= self.response_context_steps
            ),
            # Observable contact evidence for shifts that alter object motion
            # while leaving the agent controller unchanged.  No hidden angle
            # or mechanism identifier is exposed.
            'doppler_contact_response_context': contact_response_context.reshape(-1),
            'doppler_contact_response_mask': contact_response_mask,
            'doppler_contact_response_ready': np.bool_(
                self.contact_response_context_steps > 0
                and len(self._contact_response_actions)
                >= self.contact_response_context_steps
            ),
        }

        return info

    def get_physics_snapshot(self):
        """Capture all mutable simulator state needed for exact branching.

        ``_get_obs`` is deliberately insufficient for counterfactual replay:
        it omits block velocity/angular velocity and several Pymunk body
        fields.  DOPPLER branch measurements must use this snapshot instead
        of reconstructing the world from the policy observation.
        """

        def body_state(body):
            return {
                'position': np.asarray(body.position, dtype=np.float64).copy(),
                'velocity': np.asarray(body.velocity, dtype=np.float64).copy(),
                'angle': float(body.angle),
                'angular_velocity': float(body.angular_velocity),
                'force': np.asarray(body.force, dtype=np.float64).copy(),
                'torque': float(body.torque),
            }

        return {
            'schema': 'stable_worldmodel.pusht.physics_snapshot.v1',
            'agent': body_state(self.agent),
            'block': body_state(self.block),
            'goal_state': None
            if self.goal_state is None
            else np.asarray(self.goal_state, dtype=np.float64).copy(),
            'latest_action': None
            if self.latest_action is None
            else np.asarray(self.latest_action, dtype=np.float64).copy(),
            'n_contact_points': int(getattr(self, 'n_contact_points', 0)),
            'rng_state': copy.deepcopy(self.rng.bit_generator.state),
            'action_rotation_degrees': float(self.action_rotation_degrees),
            'episode_step': int(self._episode_step),
            'response_actions': [x.copy() for x in self._response_actions],
            'response_displacements': [
                x.copy() for x in self._response_displacements
            ],
            'contact_response_actions': [
                x.copy() for x in self._contact_response_actions
            ],
            'contact_response_agent_displacements': [
                x.copy() for x in self._contact_response_agent_displacements
            ],
            'contact_response_block_displacements': [
                x.copy() for x in self._contact_response_block_displacements
            ],
            'contact_response_counts': list(self._contact_response_counts),
        }

    def set_physics_snapshot(self, snapshot):
        """Restore a snapshot made by :meth:`get_physics_snapshot`.

        No physics step is taken while restoring.  Stepping here would alter
        contact impulses and make nominally identical branches diverge before
        their first intervention.
        """
        if snapshot.get('schema') != 'stable_worldmodel.pusht.physics_snapshot.v1':
            raise ValueError('unsupported PushT physics snapshot schema')

        def restore_body(body, state):
            body.position = np.asarray(state['position'], dtype=np.float64).tolist()
            body.velocity = np.asarray(state['velocity'], dtype=np.float64).tolist()
            body.angle = float(state['angle'])
            body.angular_velocity = float(state['angular_velocity'])
            body.force = np.asarray(state['force'], dtype=np.float64).tolist()
            body.torque = float(state['torque'])

        restore_body(self.agent, snapshot['agent'])
        restore_body(self.block, snapshot['block'])
        if snapshot['goal_state'] is not None:
            self.goal_state = np.asarray(
                snapshot['goal_state'], dtype=np.float64
            ).copy()
        self.latest_action = (
            None
            if snapshot['latest_action'] is None
            else np.asarray(snapshot['latest_action'], dtype=np.float64).copy()
        )
        self.n_contact_points = int(snapshot['n_contact_points'])
        self.rng.bit_generator.state = copy.deepcopy(snapshot['rng_state'])
        self.action_rotation_degrees = float(
            snapshot.get(
                'action_rotation_degrees',
                self._configured_action_rotation_degrees,
            )
        )
        self._episode_step = int(snapshot.get('episode_step', 0))
        self._response_actions = [
            np.asarray(x, dtype=np.float64).copy()
            for x in snapshot.get('response_actions', [])
        ]
        self._response_displacements = [
            np.asarray(x, dtype=np.float64).copy()
            for x in snapshot.get('response_displacements', [])
        ]
        self._contact_response_actions = [
            np.asarray(x, dtype=np.float64).copy()
            for x in snapshot.get('contact_response_actions', [])
        ]
        self._contact_response_agent_displacements = [
            np.asarray(x, dtype=np.float64).copy()
            for x in snapshot.get('contact_response_agent_displacements', [])
        ]
        self._contact_response_block_displacements = [
            np.asarray(x, dtype=np.float64).copy()
            for x in snapshot.get('contact_response_block_displacements', [])
        ]
        self._contact_response_counts = [
            float(x) for x in snapshot.get('contact_response_counts', [])
        ]
        self.space.reindex_shapes_for_body(self.agent)
        self.space.reindex_shapes_for_body(self.block)

        state = self._get_obs()
        proprio = np.concatenate((state[:2], state[-2:]))
        return {'proprio': proprio, 'state': state}, self._get_info()

    def _render_frame(self, mode):
        if self.window is None and mode == 'human':
            pygame.init()
            pygame.display.init()
            self.window = pygame.display.set_mode(
                (self.window_size, self.window_size)
            )
        if self.clock is None and mode == 'human':
            self.clock = pygame.time.Clock()

        canvas = pygame.Surface((self.window_size, self.window_size))
        canvas.fill(self.variation_space['background']['color'].value)

        self.screen = canvas

        draw_options = DrawOptions(canvas)

        # Draw goal pose (optional).
        render_goal = (
            bool(self.variation_space['rendering']['render_goal'].value)
            and self.with_target
        )
        if render_goal:
            # Dataset-driven evaluation may replace ``goal_state`` after the
            # variation-space goal pose is sampled.  Render the goal that is
            # actually used by eval_state, otherwise videos show a stale
            # marker at a different pose from the evaluated target.
            rendered_goal_pose = (
                np.asarray(self.goal_state[2:5], dtype=np.float64)
                if self.goal_state is not None and len(self.goal_state) >= 5
                else self.goal_pose
            )
            goal_body = self._get_goal_pose_body(rendered_goal_pose)
            for shape in self.block.shapes:
                if isinstance(shape, pymunk.Circle):
                    center_pg = pymunk.pygame_util.to_pygame(
                        goal_body.local_to_world(shape.offset),
                        draw_options.surface,
                    )
                    pygame.draw.circle(
                        canvas,
                        self.variation_space['goal']['color'].value,
                        (int(center_pg[0]), int(center_pg[1])),
                        int(shape.radius),
                    )

                else:
                    goal_points = [
                        pymunk.pygame_util.to_pygame(
                            goal_body.local_to_world(v), draw_options.surface
                        )
                        for v in shape.get_vertices()
                    ]
                    goal_points += [goal_points[0]]
                    pygame.draw.polygon(
                        canvas,
                        self.variation_space['goal']['color'].value,
                        goal_points,
                    )

        # change agent color
        self._set_body_color(
            self.agent, self.variation_space['agent']['color'].value.tolist()
        )

        # change block color
        self._set_body_color(
            self.block, self.variation_space['block']['color'].value.tolist()
        )

        # Draw agent and block.
        self.space.debug_draw(draw_options)

        if mode == 'human':
            # The following line copies our drawings from `canvas` to the visible window
            self.window.blit(canvas, canvas.get_rect())
            pygame.event.pump()
            pygame.display.update()

            # the clock is already ticked during in step for "human"

        img = np.transpose(
            np.array(pygame.surfarray.pixels3d(canvas)), axes=(1, 0, 2)
        )
        img = cv2.resize(img, (self.render_size, self.render_size))
        if self.render_action:
            if self.render_action and (self.latest_action is not None):
                action = np.array(self.latest_action)
                coord = (action / 512 * 96).astype(np.int32)
                marker_size = int(8 / 96 * self.render_size)
                thickness = int(1 / 96 * self.render_size)
                cv2.drawMarker(
                    img,
                    coord,
                    color=(255, 0, 0),
                    markerType=cv2.MARKER_CROSS,
                    markerSize=marker_size,
                    thickness=thickness,
                )
        return img

    def _set_body_color(self, body, color):
        color = (
            pygame.Color(*color)
            if not isinstance(color, pygame.Color)
            else color
        )
        for s in body.shapes:
            s.color = color

    def close(self):
        if self.window is not None:
            pygame.display.quit()
            pygame.quit()

    def _handle_collision(self, arbiter, space, data):
        self.n_contact_points += len(arbiter.contact_point_set.points)

    def _set_state(self, state):
        if isinstance(state, np.ndarray):
            state = state.tolist()
        pos_agent = state[:2]
        pos_block = state[2:4]
        rot_block = state[4]
        vel_block = tuple(state[-2:]) if len(state) == 7 else (0.0, 0.0)
        self.agent.velocity = vel_block
        self.agent.position = pos_agent
        self.block.angle = rot_block
        self.block.position = pos_block

        # Run physics to take effect
        self.space.step(self.dt)

    def _set_goal_state(self, goal_state):
        self.goal_state = goal_state

    def _setup(self):
        ## create the space with physics
        self.space = pymunk.Space()
        self.space.gravity = 0, 0  # TODO add physics support
        self.space.damping = 0
        self.render_buffer = []

        # Add walls.
        walls = [
            self._add_segment((5, 506), (5, 5), 2),
            self._add_segment((5, 5), (506, 5), 2),
            self._add_segment((506, 5), (506, 506), 2),
            self._add_segment((5, 506), (506, 506), 2),
        ]

        self.space.add(*walls)

        #### agent ####

        agent_params = {
            'position': self.variation_space['agent'][
                'start_position'
            ].value.tolist(),
            'angle': self.variation_space['agent']['angle'].value,
            'scale': self.variation_space['agent']['scale'].value,
            'color': self.variation_space['agent']['color'].value.tolist(),
            'shape': self.shapes[self.variation_space['agent']['shape'].value],
        }

        self.agent = self.add_shape(**agent_params)

        #### block ####

        block_params = {
            'position': self.variation_space['block'][
                'start_position'
            ].value.tolist(),
            'angle': self.variation_space['block']['angle'].value,
            'scale': self.variation_space['block']['scale'].value,
            'color': self.variation_space['block']['color'].value.tolist(),
            'shape': self.shapes[self.variation_space['block']['shape'].value],
        }

        self.block = self.add_shape(**block_params)

        self.goal_pose = np.concatenate(
            [
                self.variation_space['goal']['position'].value,
                [self.variation_space['goal']['angle'].value],
            ]
        )

        # Add collision handling
        self.space.on_collision(0, 0, post_solve=self._handle_collision)
        self.n_contact_points = 0

        self.max_score = 50 * 100
        self.success_threshold = 0.95  # 95% coverage.

    def _add_segment(self, a, b, radius):
        shape = pymunk.Segment(self.space.static_body, a, b, radius)
        shape.color = pygame.Color(
            'LightGray'
        )  # https://htmlcolorcodes.com/color-names
        return shape

    def add_circle(
        self,
        position,
        angle=0,
        scale=1,
        color='RoyalBlue',
    ):
        base_radius = 0.375
        body = pymunk.Body(body_type=pymunk.Body.KINEMATIC)
        body.position = position
        body.friction = 1
        shape = pymunk.Circle(body, base_radius * scale)
        shape.color = pygame.Color(color)
        self.space.add(body, shape)
        return body

    def add_box(
        self, position, height, width, color='LightSlateGray', scale=1, angle=0
    ):
        mass = 1
        inertia = pymunk.moment_for_box(mass, (height * scale, width * scale))
        body = pymunk.Body(mass, inertia)
        body.position = position
        shape = pymunk.Poly.create_box(body, (height * scale, width * scale))
        shape.color = pygame.Color(color)
        self.space.add(body, shape)
        return body

    def add_tee(
        self,
        position,
        angle,
        scale=30,
        color='LightSlateGray',
        mask=pymunk.ShapeFilter.ALL_MASKS(),
    ):
        scale = 30
        mass = 1
        length = 4
        vertices1 = [
            (-length * scale / 2, scale),
            (length * scale / 2, scale),
            (length * scale / 2, 0),
            (-length * scale / 2, 0),
        ]
        inertia1 = pymunk.moment_for_poly(mass, vertices=vertices1)
        vertices2 = [
            (-scale / 2, scale),
            (-scale / 2, length * scale),
            (scale / 2, length * scale),
            (scale / 2, scale),
        ]
        inertia2 = pymunk.moment_for_poly(mass, vertices=vertices1)
        body = pymunk.Body(mass, inertia1 + inertia2)
        shape1 = pymunk.Poly(body, vertices1)
        shape2 = pymunk.Poly(body, vertices2)
        shape1.color = pygame.Color(color)
        shape2.color = pygame.Color(color)
        shape1.filter = pymunk.ShapeFilter(mask=mask)
        shape2.filter = pymunk.ShapeFilter(mask=mask)
        body.center_of_gravity = (
            shape1.center_of_gravity + shape2.center_of_gravity
        ) / 2
        body.position = position
        body.angle = angle
        body.friction = 1
        self.space.add(body, shape1, shape2)
        return body

    def add_small_tee(
        self,
        position,
        angle,
        scale=30,
        color='LightSlateGray',
        mask=pymunk.ShapeFilter.ALL_MASKS(),
    ):
        mass = 1
        vertices1 = [
            (-3 * scale / 2, scale),
            (3 * scale / 2, scale),
            (3 * scale / 2, 0),
            (-3 * scale / 2, 0),
        ]
        inertia1 = pymunk.moment_for_poly(mass, vertices=vertices1)
        vertices2 = [
            (-scale / 2, scale),
            (-scale / 2, 2 * scale),
            (scale / 2, 2 * scale),
            (scale / 2, scale),
        ]
        inertia2 = pymunk.moment_for_poly(mass, vertices=vertices2)
        body = pymunk.Body(mass, inertia1 + inertia2)
        shape1 = pymunk.Poly(body, vertices1)
        shape2 = pymunk.Poly(body, vertices2)
        shape1.color = pygame.Color(color)
        shape2.color = pygame.Color(color)
        shape1.filter = pymunk.ShapeFilter(mask=mask)
        shape2.filter = pymunk.ShapeFilter(mask=mask)
        body.center_of_gravity = (
            shape1.center_of_gravity + shape2.center_of_gravity
        ) / 2
        body.position = position
        body.angle = angle
        body.friction = 1
        self.space.add(body, shape1, shape2)
        return body

    def add_plus(
        self,
        position,
        angle,
        scale=30,
        color='LightSlateGray',
        mask=pymunk.ShapeFilter.ALL_MASKS(),
    ):
        mass = 1
        vertices1 = [
            (-3 * scale / 2, scale / 2),
            (3 * scale / 2, scale / 2),
            (3 * scale / 2, -scale / 2),
            (-3 * scale / 2, -scale / 2),
        ]
        inertia1 = pymunk.moment_for_poly(mass, vertices=vertices1)
        vertices2 = [
            (-scale / 2, scale / 2),
            (-scale / 2, 3 * scale / 2),
            (scale / 2, scale / 2),
            (scale / 2, 3 * scale / 2),
        ]
        vertices3 = [
            (-scale / 2, -scale / 2),
            (-scale / 2, -3 * scale / 2),
            (scale / 2, -scale / 2),
            (scale / 2, -3 * scale / 2),
        ]
        inertia2 = pymunk.moment_for_poly(mass, vertices=vertices1)
        inertia3 = pymunk.moment_for_poly(mass, vertices=vertices1)
        body = pymunk.Body(mass, inertia1 + inertia2 + inertia3)
        shape1 = pymunk.Poly(body, vertices1)
        shape2 = pymunk.Poly(body, vertices2)
        shape3 = pymunk.Poly(body, vertices3)
        shape1.color = pygame.Color(color)
        shape2.color = pygame.Color(color)
        shape3.color = pygame.Color(color)
        shape1.filter = pymunk.ShapeFilter(mask=mask)
        shape2.filter = pymunk.ShapeFilter(mask=mask)
        shape3.filter = pymunk.ShapeFilter(mask=mask)
        body.center_of_gravity = (
            shape1.center_of_gravity
            + shape2.center_of_gravity
            + shape3.center_of_gravity
        ) / 3
        body.position = position
        body.angle = angle
        body.friction = 1
        self.space.add(body, shape1, shape2, shape3)
        return body

    def add_L(
        self,
        position,
        angle,
        scale=30,
        color='LightSlateGray',
        mask=pymunk.ShapeFilter.ALL_MASKS(),
    ):
        mass = 1
        length = 2
        vertices1 = [
            (0, 0),
            (0, scale * length),
            (scale * length / 2, scale * length),
            (scale * length / 2, 0),
        ]
        inertia1 = pymunk.moment_for_poly(mass, vertices=vertices1)
        vertices2 = [
            (0, 0),
            (scale * length, 0),
            (scale * length, -scale * length / 2),
            (0, -scale * length / 2),
        ]
        inertia2 = pymunk.moment_for_poly(mass, vertices=vertices2)
        body = pymunk.Body(mass, inertia1 + inertia2)
        shape1 = pymunk.Poly(body, vertices1)
        shape2 = pymunk.Poly(body, vertices2)
        shape1.color = pygame.Color(color)
        shape2.color = pygame.Color(color)
        shape1.filter = pymunk.ShapeFilter(mask=mask)
        shape2.filter = pymunk.ShapeFilter(mask=mask)
        body.center_of_gravity = (
            shape1.center_of_gravity + shape2.center_of_gravity
        ) / 2
        body.position = position
        body.angle = angle
        body.friction = 1
        self.space.add(body, shape1, shape2)
        return body

    def add_Z(
        self,
        position,
        angle,
        scale=30,
        color='LightSlateGray',
        mask=pymunk.ShapeFilter.ALL_MASKS(),
    ):
        mass = 1
        length = 2
        vertices1 = [
            (0, 0),
            (0, length * scale / 2),
            (length * scale, length * scale / 2),
            (length * scale, 0),
        ]
        inertia1 = pymunk.moment_for_poly(mass, vertices=vertices1)
        vertices2 = [
            (-length * scale / 2, 0),
            (length * scale / 2, 0),
            (length * scale / 2, -length * scale / 2),
            (-length * scale / 2, -length * scale / 2),
        ]
        inertia2 = pymunk.moment_for_poly(mass, vertices=vertices2)
        body = pymunk.Body(mass, inertia1 + inertia2)
        shape1 = pymunk.Poly(body, vertices1)
        shape2 = pymunk.Poly(body, vertices2)
        shape1.color = pygame.Color(color)
        shape2.color = pygame.Color(color)
        shape1.filter = pymunk.ShapeFilter(mask=mask)
        shape2.filter = pymunk.ShapeFilter(mask=mask)
        body.center_of_gravity = (
            shape1.center_of_gravity + shape2.center_of_gravity
        ) / 2
        body.position = position
        body.angle = angle
        body.friction = 1
        self.space.add(body, shape1, shape2)
        return body

    def add_square(
        self,
        position,
        angle,
        scale=30,
        color='LightSlateGray',
        mask=pymunk.ShapeFilter.ALL_MASKS(),
    ):
        mass = 1
        vertices1 = [
            (-scale, -scale),
            (-scale, scale),
            (scale, scale),
            (scale, -scale),
        ]
        inertia1 = pymunk.moment_for_poly(mass, vertices=vertices1)
        body = pymunk.Body(mass, inertia1)
        shape1 = pymunk.Poly(body, vertices1)
        shape1.color = pygame.Color(color)
        shape1.filter = pymunk.ShapeFilter(mask=mask)
        body.center_of_gravity = shape1.center_of_gravity
        body.position = position
        body.angle = angle
        body.friction = 1
        self.space.add(body, shape1)
        return body

    def add_I(
        self,
        position,
        angle,
        scale=30,
        color='LightSlateGray',
        mask=pymunk.ShapeFilter.ALL_MASKS(),
    ):
        mass = 1
        vertices1 = [
            (-scale / 2, -scale * 2),
            (-scale / 2, scale * 2),
            (scale / 2, scale * 2),
            (scale / 2, -scale * 2),
        ]
        inertia1 = pymunk.moment_for_poly(mass, vertices=vertices1)
        body = pymunk.Body(mass, inertia1)
        shape1 = pymunk.Poly(body, vertices1)
        shape1.color = pygame.Color(color)
        shape1.filter = pymunk.ShapeFilter(mask=mask)
        body.center_of_gravity = shape1.center_of_gravity
        body.position = position
        body.angle = angle
        body.friction = 1
        self.space.add(body, shape1)
        return body

    def add_shape(self, shape, *args, **kwargs):
        # Dispatch method based on the 'shape' parameter

        if shape == 'L':
            return self.add_L(*args, **kwargs)
        elif shape == 'T':
            return self.add_tee(*args, **kwargs)
        elif shape == 'Z':
            return self.add_Z(*args, **kwargs)
        elif shape == 'o':
            return self.add_circle(*args, **kwargs)
        elif shape == 'square':
            return self.add_square(*args, **kwargs)
        elif shape == 'I':
            return self.add_I(*args, **kwargs)
        elif shape == 'small_tee':
            return self.add_small_tee(*args, **kwargs)
        if shape == '+':
            return self.add_plus(*args, **kwargs)
        else:
            raise ValueError(f'Unknown shape type: {shape}')
