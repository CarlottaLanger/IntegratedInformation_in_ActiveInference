"""Active inference agent built on pymdp (version >= 1.0, JAX), with the same interface as agent.Agent.

It can replace agent.Agent in the main loop (see main_pymdp.py). The environment, the sampled
distributions and the measures in Measures.py are used unchanged, because this agent has the same
methods and keeps A, B and the belief as joint arrays over all 2^n hidden states.

Generative model (same structure as agent.py)
- n binary hidden-state factors S^1..S^n. Each factor's transition depends on ALL factors at t-1
  and on the action: p(s_t | s_{t-1}, a) = prod_i p(s^i_t | s_{t-1}, a)
  (pymdp: B_dependencies[i] = [0, ..., n-1]).
- One control factor with 4 actions, shared by all hidden-state factors
  (pymdp: B_action_dependencies[i] = [0]).
- One observation modality with 8 outcomes that depends on the joint hidden state
  (pymdp: A_dependencies[0] = [0, ..., n-1]).
- Log-preferences log softmax(C); policies of length plan_num_steps_ahead; expected free energy =
  utility + information gain about the hidden states (no parameter information gain).

What pymdp does differently from agent.py
- Beliefs are mean-field: pymdp keeps one marginal per factor, so the joint belief passed to the
  measures is the product of the marginals (agent.py keeps the exact joint belief).
- State inference is pymdp's fixed-point iteration ('fpi'); predictions and planning also work
  with the product of the marginals.
- B is learned with pymdp's Dirichlet update, which uses the outer product of the marginals
  (agent.py uses the exact joint belief over s_{t-1}).

The likelihood A = p(o | s) is learned as in agent.py by default (A_learning='sample'): each
observation is counted for the most probable joint hidden state. A_learning='dirichlet' uses
pymdp's standard Dirichlet update instead (in our tests the hidden states then did not become
informative about the observations), and A_learning='fixed' uses the near-identity likelihood of
agent.py (3 factors only).

Action selection is the same as in agent.py: a policy is sampled from q(pi) = softmax(-G); once
sample_maximum is True, the policy with the lowest G is taken with probability 0.95.

Requires pymdp >= 1.0 (pip install inferactively-pymdp); with the current JAX this needs
Python >= 3.12 and numpy >= 2.2.
"""
import math

import equinox as eqx
import jax.numpy as jnp
import numpy as np
from pymdp.agent import Agent as PymdpAgent
from scipy.special import entr, log_softmax


# pymdp's Agent methods run eagerly; compiling them once makes every step much faster.
@eqx.filter_jit
def _infer_states(agent, observations, empirical_prior):
    return agent.infer_states(observations, empirical_prior=empirical_prior)


@eqx.filter_jit
def _infer_policies(agent, qs):
    return agent.infer_policies(qs)


@eqx.filter_jit
def _update_empirical_prior(agent, action, qs):
    return agent.update_empirical_prior(action, qs)


@eqx.filter_jit
def _infer_parameters(agent, beliefs_A, observations, actions, beliefs_B):
    return agent.infer_parameters(beliefs_A, observations, actions, beliefs_B=beliefs_B)


class Agent:

    def __init__(self, C, num_obs_per_dim, num_states_per_dim, num_actions, plan_num_steps_ahead=1,
                 info_gain=True, sample=True, A_learning=None):
        if A_learning is None:
            A_learning = 'sample' if sample else 'fixed'
        if A_learning not in ('sample', 'dirichlet', 'fixed'):
            raise ValueError("A_learning must be 'sample', 'dirichlet' or 'fixed'")
        if any(k != 2 for k in num_states_per_dim):
            raise ValueError('every hidden-state factor must be binary')

        self.A_learning = A_learning
        self.info_gain = info_gain
        self.num_factors = n = len(num_states_per_dim)
        self.num_states = S = 2 ** n
        self.num_obs = O = int(np.prod(num_obs_per_dim))
        self.num_actions = num_actions
        self.log_C = log_softmax(np.asarray(C, dtype=float))

        # initial parameters, drawn as in agent.py
        pA = np.ones((O, S)) + np.random.normal(0, .1, (O, S))
        if A_learning == 'fixed':
            if S != O:
                raise ValueError("A_learning='fixed' needs as many joint hidden states as observations (3 factors)")
            self.A = np.identity(O) * 0.92 + 0.01
        else:
            self.A = pA / pA.sum(axis=0)
        pBs = [np.ones((2, S, num_actions)) + np.random.normal(0, .1, (2, S, num_actions)) for _ in range(n)]

        # joint state index = binary number of the factor values with factor 1 first, as in agent.py,
        # which matches pymdp's axis order when the joint index is reshaped to one axis per factor
        axes = (2,) * n
        self._agent = PymdpAgent(
            A=[jnp.asarray(self.A.reshape((O,) + axes))],
            B=[jnp.asarray((p / p.sum(axis=0)).reshape((2,) + axes + (num_actions,))) for p in pBs],
            C=[jnp.asarray(self.log_C)],
            D=[jnp.ones(2) / 2 for _ in range(n)],
            pA=[jnp.asarray(pA.reshape((O,) + axes))] if A_learning == 'dirichlet' else None,
            pB=[jnp.asarray(p.reshape((2,) + axes + (num_actions,))) for p in pBs],
            A_dependencies=[list(range(n))],
            B_dependencies=[list(range(n)) for _ in range(n)],
            B_action_dependencies=[[0] for _ in range(n)],
            num_controls=[num_actions],
            policy_len=plan_num_steps_ahead,
            gamma=1.0,
            use_utility=True,
            use_states_info_gain=info_gain,
            use_param_info_gain=False,
            inference_algo='fpi',
            learn_A=(A_learning == 'dirichlet'),
            learn_B=True,
        )
        # action sequence of every policy (every factor receives the same action)
        self.policies = np.asarray(self._agent.policies.policy_arr)[:, :, 0]

        self._n_s = np.ones(S)                                   # counts of the 'sample' rule (n_s in agent.py)
        self.qs = [jnp.ones((1, 1, 2)) / 2 for _ in range(n)]    # posterior marginals (batch, time, level)
        self.qs_last = self.qs
        self.prior = None                                        # predicted marginals for the next step
        self.belief_current_state = np.ones(S) / S               # joint belief = product of the marginals
        self.belief_last_state = self.belief_current_state
        self.B = self._joint_B()
        self.last_action = None
        self._action = None
        self._obs = None
        self.sample_maximum = False
        self.utility = 0.0
        self.info_gain_val = 0.0

    def sample_action(self):
        q_pi, neg_efe = _infer_policies(self._agent, self.qs)
        q_pi = np.asarray(q_pi[0], dtype=float)
        neg_efe = np.asarray(neg_efe[0], dtype=float)
        q_pi = q_pi / q_pi.sum()

        if self.sample_maximum and np.random.choice(2, 1, p=[0.05, 0.95]) == 1:
            idx = int(neg_efe.argmax())
        else:
            idx = int(np.random.choice(len(q_pi), p=q_pi))

        policy = tuple(int(a) for a in self.policies[idx])
        action = policy[0]
        self.last_action = action
        self._action = jnp.full((1, self.num_factors), action, dtype=jnp.int32)
        # predicted hidden state for the next step: used for the free energy and as prior in inference
        self.prior = _update_empirical_prior(self._agent, self._action, self.qs)
        # utility and information gain of the selected policy (saved by main_pymdp.py)
        self.utility, self.info_gain_val = self._policy_terms(policy)
        return action, float(neg_efe.max()), policy

    def get_log_evidence(self, obs, policy=None):
        """-log2 q(o_t | o_{1:t-1}, a_{1:t-1}) for the action chosen in sample_action, in bits."""
        q_o = self.A @ self._joint([p[0] for p in self.prior])
        return -math.log2(q_o[obs])

    def update_belief_current_state(self, observation, action=None):
        """pymdp's state inference for the new observation (the action is already in self.prior)."""
        self._obs = int(observation)
        qs = _infer_states(self._agent, [jnp.array([self._obs])], self.prior)
        self.qs_last, self.qs = self.qs, qs
        self.belief_last_state = self.belief_current_state
        self.belief_current_state = self._joint([q[0, -1] for q in qs])

    def sample_A(self, state, obs):
        """Count rule of agent.py: the observation is counted for the most probable joint hidden state."""
        if self.A_learning != 'sample':
            return
        s = int(np.argmax(state))
        k = self._n_s[s]
        self.A[:, s] *= k / (k + 1)
        self.A[obs, s] += 1 / (k + 1)
        self._n_s[s] += 1
        new_A = jnp.asarray(self.A.reshape((1, self.num_obs) + (2,) * self.num_factors))
        self._agent = eqx.tree_at(lambda agent: agent.A[0], self._agent, new_A)

    def update_B(self):
        """pymdp's Dirichlet update of B (and of A if A_learning='dirichlet') for the last transition."""
        beliefs_B = [jnp.concatenate([q_last, q], axis=1) for q_last, q in zip(self.qs_last, self.qs)]
        self._agent = _infer_parameters(self._agent, self.qs, [jnp.array([[self._obs]])],
                                        self._action[:, None, :], beliefs_B)
        self.B = self._joint_B()
        if self.A_learning == 'dirichlet':
            self.A = np.asarray(self._agent.A[0][0], dtype=float).reshape(self.num_obs, self.num_states)

    def _joint_B(self):
        """p(s_t | s_{t-1}, a) over joint hidden states, shape (2^n, 2^n, num_actions), like agent.B."""
        S, nA = self.num_states, self.num_actions
        B = None
        for b in self._agent.B:
            b = np.asarray(b[0], dtype=float).reshape(2, S, nA)
            B = b if B is None else (B[:, None] * b[None]).reshape(-1, S, nA)
        return B

    @staticmethod
    def _joint(marginals):
        """Product of per-factor marginals as a joint distribution (factor 1 = most significant bit)."""
        joint = np.ones(1)
        for m in marginals:
            joint = np.multiply.outer(joint, np.asarray(m, dtype=float)).reshape(-1)
        return joint

    def _marginals(self, joint):
        q = joint.reshape((2,) * self.num_factors)
        return [q.sum(axis=tuple(j for j in range(self.num_factors) if j != i)) for i in range(self.num_factors)]

    def _policy_terms(self, policy):
        """Utility and information gain of a policy, computed as pymdp does (mean-field predictions)."""
        ambiguity = entr(self.A).sum(axis=0)
        belief, utility, info_gain = self.belief_current_state, 0.0, 0.0
        for a in policy:
            belief = self._joint(self._marginals(self.B[:, :, a] @ belief))
            q_o = self.A @ belief
            utility += q_o @ self.log_C
            info_gain += entr(q_o).sum() - belief @ ambiguity
        return float(utility), (float(info_gain) if self.info_gain else 0.0)
