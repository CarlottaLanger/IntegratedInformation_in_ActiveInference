import numpy as np
from scipy.special import softmax, log_softmax, entr
import itertools
import math

global n_s


class Agent:

    def __init__(self, C, A=None, B=None, num_obs_per_dim=None, num_states_per_dim=None, num_actions=None,
                 plan_num_steps_ahead=1, info_gain=True, sample=True):

        # log-preferences over the observations: log softmax(C) = C minus a constant, computed exactly.
        # (log(softmax(C) + epsilon) floored every probability below epsilon at log(epsilon), which made
        # all outcomes with wall contact equally preferred.)
        self.log_C = log_softmax(C)
        global n_s
        n_s = np.ones(pow(2,len(num_states_per_dim)))

        if A and B:
            self.A = A
            self.B = B

        else:
            self.num_states_per_dim = num_states_per_dim
            self.multi_idx_list_states = self.get_multi_idx_list(num_states_per_dim)
            self.multi_idx_list_obs = self.get_multi_idx_list(num_obs_per_dim)

            self.num_obs = len(self.multi_idx_list_obs)
            self.num_states = len(self.multi_idx_list_states)
            self.num_factors = len(num_states_per_dim)
            self.num_actions = num_actions
            if sample:
                self.pA = np.ones((self.num_obs, self.num_states)) + np.random.normal(0, .1, (self.num_obs, self.num_states))
                self.A = np.zeros((self.num_obs, self.num_states))
                self.update_A()
            else:
                self.A = np.identity(self.num_obs)*0.92 + np.ones(self.num_obs)*0.01 #+ np.random.normal(0, .1, (self.num_obs, self.num_obs))
                # print("A", self.A, np.sum(self.A, axis=0), np.sum(self.A, axis=1))
                # #self.update_A()
                # print("A", self.A)

            self.pAs = [np.ones((num_obs_dim, self.num_states)) + np.random.normal(0, .1, (num_obs_dim, self.num_states)) for num_obs_dim in num_obs_per_dim]
            self.pBs = [np.ones((num_states_dim, self.num_states, num_actions)) + np.random.normal(0, .1, (num_states_dim, self.num_states, num_actions)) for num_states_dim in num_states_per_dim]

            self.Bs = []
            self.update_Bs()

            self.B = self.flatten_Bs()
            self.info_gain = info_gain

        self.belief_current_state = self.uniform_distribution(num_states=self.num_states)

        self.belief_last_state = self.belief_current_state

        self.last_action = None

        self.policy_space = self.make_policy_space(num_actions=self.B.shape[2], plan_num_steps_ahead=plan_num_steps_ahead)

        self.sample_maximum = False

        self.info_gain_val = 0.0
        self.utility = 0.0


    def update_B(self):
        self.update_pBs()
        self.update_Bs()
        self.B = self.flatten_Bs()

    def flatten_Bs(self):
        B = np.zeros((self.num_states, self.num_states, self.num_actions))

        for idx_action in range(self.num_actions):

            for single_idx_state_tau, multi_idx_state_tau in enumerate(self.multi_idx_list_states):
                for single_idx_state_tau_prev in range(self.num_states):
                    list_probs = [self.Bs[f][multi_idx_state_tau[f], single_idx_state_tau_prev, idx_action] for f in
                                  range(self.num_factors)]
                    joint_prob = self.product_of_elements(list_probs)

                    B[single_idx_state_tau, single_idx_state_tau_prev, idx_action] = joint_prob

        return B

    def update_A(self, observation=None):
        if observation:
            self.update_pA(observation)
        self.A = self.pA / self.pA.sum(axis=0)

    def update_pA(self, observation):
        self.pA[observation, :] += self.belief_current_state

    def update_Bs(self):
        self.Bs = []
        for pB in self.pBs:
             self.Bs.append(pB / pB.sum(axis=0))
    def update_pBs(self):
        for i, pB in enumerate(self.pBs):
            marginal_belief_current_state = self.marginalize_belief(self.belief_current_state, i)
            self.pBs[i][:, :, self.last_action] += np.outer(marginal_belief_current_state, self.belief_last_state)

    def marginalize_belief(self, joint_belief, dim):
        num_states_dim = self.num_states_per_dim[dim]
        marginal_belief = np.zeros(num_states_dim)
        for state in range(num_states_dim):
            for single_idx_state, multi_idx_state in enumerate(self.multi_idx_list_states):
                if multi_idx_state[dim] == state:
                    marginal_belief[state] += joint_belief[single_idx_state]
        return marginal_belief

    def sample_action(self):
        efes = np.zeros(len(self.policy_space))
        for idx, policy in enumerate(self.policy_space):
            belief_next_states = self.get_belief_next_states(policy)
            efes[idx] = self.compute_expected_free_energy(belief_next_states,
                                                          self.get_belief_next_observations(belief_next_states))

        q_pi = softmax(efes)
    #    print("policy", q_pi, q_pi.shape)

        if self.sample_maximum:
            sample = np.random.choice(2, 1, p =[0.05,0.95])
            if sample ==0:
                sampled_policy = self.policy_space[np.random.choice(len(self.policy_space), p=q_pi)]
               # print("sampled policy")
            else:
                sampled_policy = self.policy_space[efes.argmax()]
             #   print("max policy")
        else:
            sampled_policy = self.policy_space[np.random.choice(len(self.policy_space), p=q_pi)]

        action = sampled_policy[0]
        self.last_action = action

        return action, efes.max(), sampled_policy

    def sample_A(self, state, obs):
     #   print(state, np.max(state), np.argmax(state), obs)
     #   print("A matrix", self.A)
        state = np.argmax(state)
        global n_s
        for i in range(pow(2,3)):
            for j in range(int(pow(2,math.log2(len(n_s))))):
                if j == state:
                    if i == obs:
                        self.A[i,j] = (n_s[j]/(n_s[j]+1))*self.A[i,j] + 1/(n_s[j] +1)
                    else:
                        self.A[i,j] = (n_s[j]/(n_s[j]+1))*self.A[i,j]

        n_s[state] = n_s[state] + 1
     #   print(n_s, self.A)

    def update_belief_current_state(self, observation, action=None):
        self.belief_last_state = self.belief_current_state

        if action is None:
            prior = self.belief_current_state
        else:
            prior = np.matmul(self.B[:, :, action], self.belief_current_state)

        posterior = prior * self.A[observation, :]

        # A and B are strictly positive, so the evidence np.sum(posterior) is > 0 and no epsilon is needed
        posterior /= np.sum(posterior)

        self.belief_current_state = posterior

    def get_belief_next_states(self, policy):

        belief_next_states = []
        belief_prev_state = self.belief_current_state

        for tau, action in enumerate(policy):
            belief_next_state = np.matmul(self.B[:, :, action], belief_prev_state)

            belief_next_states.append(belief_next_state)

            belief_prev_state = belief_next_state

        return belief_next_states

    def get_belief_next_observations(self, belief_next_states):
        return [np.matmul(self.A, belief_next_state) for belief_next_state in belief_next_states]

    def get_log_evidence(self, obs, policy):
        belief_next_state = self.get_belief_next_states(policy)
        next_observation = self.get_belief_next_observations(belief_next_state)
        next_observation = next_observation[0][obs]
        return - math.log2(next_observation)

    def compute_expected_free_energy(self, belief_next_states, belief_next_observations):

        utility = self.compute_utility(belief_next_observations)
        self.utility = utility
        if self.info_gain:
            info_gain = self.compute_info_gain(belief_next_states, belief_next_observations)
            self.info_gain_val = info_gain
            efe = utility + info_gain

        else:
            efe = utility
      #  print('efe', efe)
        return efe

    def compute_utility(self, belief_next_observations):
        utility = 0
        for belief_next_observation in belief_next_observations:
            utility += np.dot(belief_next_observation, self.log_C)
        return utility

    def compute_info_gain(self, belief_next_states, belief_next_observations):
        """Expected information gain about the hidden states, summed over the planning horizon.

        Same quantity as before, E_q(o)[KL(q(s|o) || q(s))], written as the mutual information
        I(S;O) = H[q(o)] - E_q(s)[H[p(o|s)]]. entr() uses 0 log 0 = 0, so no epsilon is needed.
        """
        ambiguity = entr(self.A).sum(axis=0)  # entropy of p(o|s) for each hidden state

        info_gain = 0
        for belief_next_state, belief_next_observation in zip(belief_next_states, belief_next_observations):
            info_gain += entr(belief_next_observation).sum() - np.dot(belief_next_state, ambiguity)
        return info_gain

    def get_multi_idx_list(self, num_elements_per_dim):
        multi_idx_list = list(itertools.product(*[range(s) for s in num_elements_per_dim]))
        return multi_idx_list

    @staticmethod
    def make_policy_space(num_actions, plan_num_steps_ahead):
        return list(itertools.product(*[range(s) for s in [num_actions] * plan_num_steps_ahead]))

    @staticmethod
    def uniform_distribution(num_states):
        return np.ones(num_states) / num_states

    @staticmethod
    def product_of_elements(lst):
        result = 1
        for num in lst:
            result *= num
        return result









