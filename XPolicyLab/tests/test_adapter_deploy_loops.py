"""Exercise adapter deployment entry points without importing their model environments."""
from pathlib import Path
import runpy
import unittest
from unittest.mock import Mock

import numpy as np

from XPolicyLab.utils.action_chunks import validate_action_batch


POLICIES = Path(__file__).resolve().parents[1] / "policy"


class Environment:
    deploy_cfg = {"evaluation_id": "chunk-test"}

    def __init__(self, ids=(3, 7)):
        self.ids = ids
        self.steps = []

    def is_episode_end(self):
        return len(self.steps) >= 2

    def get_running_env_idx_list(self):
        # First environment finishes one step earlier.
        return list(self.ids[1:] if len(self.ids) > 1 and self.steps else self.ids)

    def get_obs(self, env_idx=0):
        return {"env_idx": env_idx, "vision": {name: {"color": np.zeros((2, 2, 3), np.uint8)}
                for name in ("cam_head", "cam_left_wrist", "cam_right_wrist")}}

    def get_obs_batch(self, ids):
        return [self.get_obs(i) for i in ids]

    def take_action(self, action):
        self.steps.append(action)

    def take_action_batch(self, actions, ids):
        self.steps.append((list(ids), list(actions)))


class Client:
    def __init__(self, *responses):
        self.responses = iter(responses)
        self.calls = []
        self.observations = []

    def call(self, func_name, obs=None):
        self.calls.append(func_name)
        self.observations.append(obs)
        if func_name in {"get_action", "get_action_batch", "step"}:
            # Unexpected re-poll fails immediately, even if the loop never advances.
            return next(self.responses)


class AdapterDeployTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Load deploy.py directly: some adapter package initializers also import model weights.
        cls.loops = {p.parent.name: runpy.run_path(str(p))
                     for p in sorted(POLICIES.glob("*/deploy.py"))}
        template = POLICIES.parent / "templates" / "demo_policy" / "deploy.py"
        cls.loops["demo_policy"] = runpy.run_path(str(template))

    def test_empty_single_chunk_cannot_repoll_or_step(self):
        for name, module in self.loops.items():
            with self.subTest(policy=name):
                env = Environment()
                with self.assertRaises((ValueError, RuntimeError)):
                    module["eval_one_episode"](env, Client([]))
                self.assertEqual(env.steps, [])

    def test_invalid_batch_rejected_before_first_step(self):
        action = {"arm_joint_state": [0]}
        for name, module in self.loops.items():
            ids = (3, 7)
            cases = [[[] for _ in ids], [[action] for _ in range(len(ids) + 1)]]
            cases.append([[action]])
            cases.extend([[[action, action], [action]], [[action], [action, action]]])
            cases.append([])
            for chunks in cases:
                with self.subTest(policy=name, lengths=list(map(len, chunks))):
                    env = Environment(ids)
                    with self.assertRaises((ValueError, RuntimeError)):
                        module["eval_one_episode_batch"](env, Client(chunks))
                    self.assertEqual(env.steps, [])

    def test_no_active_envs_at_entry_or_after_first_step(self):
        for name, module in self.loops.items():
            for initial_ids in ([], [3]):
                with self.subTest(policy=name, initial_ids=initial_ids):
                    env = Environment()
                    env.get_running_env_idx_list = lambda: [] if env.steps else initial_ids
                    env.get_obs_batch = Mock(wraps=env.get_obs_batch)
                    horizon = 2
                    client = Client([[{"step": step} for step in range(horizon)]])
                    module["eval_one_episode_batch"](env, client)
                    self.assertEqual(len(env.steps), len(initial_ids))
                    self.assertEqual(client.calls.count("get_action_batch"), len(initial_ids))
                    for args, _ in env.get_obs_batch.call_args_list:
                        self.assertEqual(args[0], [3])

    def test_invalid_late_action_never_advances_the_environment(self):
        good = {"arm_joint_state": [0., 1.], "ee_joint_state": [0.]}
        for bad in (dict(good, arm_joint_state=[0., np.nan]),
                    dict(good, ee_joint_state=[np.inf]), dict(good, arm_joint_state=[1.]),
                    dict(good, unexpected=[0]), {"arm_joint_state": [0., 1.]}):
            for batch in (False, True):
                with self.subTest(bad=bad, batch=batch):
                    env = Environment()
                    env.robot_action_dim_info = {"arm_dim": [2], "ee_dim": [1]}
                    env.action_type = "joint"
                    chunk = [good, bad]
                    if batch:
                        loop = self.loops["demo_policy"]["eval_one_episode_batch"]
                        client = Client([[good, good], chunk])
                    else:
                        loop = self.loops["demo_policy"]["eval_one_episode"]
                        client = Client(chunk)
                    with self.assertRaises((KeyError, ValueError)):
                        loop(env, client)
                    self.assertEqual(env.steps, [])

        invalid_dict = [{"arm_joint_state": [0.]}, {"arm_joint_state": ["bad"]}]
        packed = np.array([[0., 0.], [0., np.inf]])
        for chunks in ([invalid_dict] * 2, [packed.tolist()] * 2,
                       [packed] * 2, np.stack([packed, packed])):
            env = Environment()
            with self.assertRaises(ValueError):
                self.loops["demo_policy"]["eval_one_episode_batch"](env, Client(chunks))
            self.assertEqual(env.steps, [])

    def test_reference_loop_preserves_packed_numpy_batches(self):
        env = Environment(ids=(7, 3))
        chunks = np.arange(12).reshape(2, 3, 2)
        self.loops["demo_policy"]["eval_one_episode_batch"](env, Client(chunks))
        self.assertEqual([ids for ids, _ in env.steps], [[7, 3], [3]])
        np.testing.assert_array_equal(env.steps[0][1], chunks[:, 0])
        np.testing.assert_array_equal(env.steps[1][1], chunks[1:, 1])
        for array in (chunks[:1], chunks[:, :0], chunks[:, :, :0], chunks[0],
                      chunks.astype(str)):
            with self.subTest(shape=array.shape, dtype=array.dtype), self.assertRaises(ValueError):
                validate_action_batch(array, 2)

    def test_all_standard_loops_validate_the_whole_response(self):
        good = {"arm_joint_state": [0., 1.], "ee_joint_state": [0.]}
        invalid = [dict(good, arm_joint_state=[0., np.nan]),
                   dict(good, ee_joint_state=[np.inf]),
                   dict(good, arm_joint_state=[1.]),
                   dict(good, unexpected=[0.]), {"arm_joint_state": [0., 1.]}]
        for name, module in self.loops.items():
            for batch in (False, True):
                horizon = 2
                for bad in invalid:
                    with self.subTest(policy=name, batch=batch, bad=bad):
                        env = Environment(ids=(3, 7))
                        env.robot_action_dim_info = {"arm_dim": [2], "ee_dim": [1]}
                        env.action_type = "joint"
                        chunk = [good] * (horizon - 1) + [bad]
                        response = [[good] * horizon for _ in env.ids] if batch else chunk
                        if batch:
                            response[-1] = chunk
                        loop = module["eval_one_episode_batch" if batch else "eval_one_episode"]
                        with self.assertRaises((KeyError, ValueError)):
                            loop(env, Client(response))
                        self.assertEqual(env.steps, [])

    def test_single_stops_mid_chunk_and_batch_keeps_active_indices_aligned(self):
        for name, module in self.loops.items():
            with self.subTest(policy=name):
                env = Environment()
                actions = [{"step": i} for i in range(3)]
                replies = [actions]
                module["eval_one_episode"](env, Client(*replies))
                self.assertEqual(env.steps, actions[:2])
                ids = (3, 7)
                env = Environment(ids)
                horizon = 3
                chunks = [[{"env": i, "step": s} for s in range(horizon)] for i in ids]
                active = ids[-1]
                replies = [chunks]
                module["eval_one_episode_batch"](env, Client(*replies))
                self.assertEqual(env.steps, [
                    (list(ids), [c[0] for c in chunks]),
                    ([active], [chunks[-1][1]]),
                ])
