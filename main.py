import numpy as np
import Environment as environment
from agent import Agent

def main():
    np.random.seed()
    C = np.array([5, 30, -20, 20, -20, 20, -30, 20])
    num_states_per_dim=[2,2]
    info_gain = True
    plan_num_steps_ahead = 2
    sens_length = 1.5
    T = 50002  # number of time steps
    t1 = 3000 # in the first t1 time steps the agent acts randomly
    save = False
    plot = True
    sample = True

    if save:
        path1 = 'results/results_fixed_A'+ "num_s"+ str(len(num_states_per_dim))+'.py'
        path2 = 'results/IITmeasure_fixed_A'+ "num_s"+ str(len(num_states_per_dim))+'.py'
        path3 = 'results/results_log_evidence_average_num_s_fixed_A' + str(len(num_states_per_dim))+'.py'

    #define active inference agent, with 8 observations, num_states_per_dir internal nodes and  4 actions
    agent = Agent(C=C, num_obs_per_dim=[8], num_states_per_dim=num_states_per_dim, num_actions=4,
                      plan_num_steps_ahead=plan_num_steps_ahead, info_gain=info_gain, sample=sample)

    # define the environment with the plotting option "trajectory".
    env = environment.Agent(0, True, len(num_states_per_dim), sensor_length=sens_length, plot = plot)
    env.reset(0)
    B_old = agent.B
    if save:
        output1 = open(path1, 'a')
        output1.write('\n')
        output1.write('np.array([')

        output2 = open(path2, 'a')
        output2.write('\n')
        output2.write('np.array([')

        output3 = open(path3, 'a')
        output3.write('\n')
        output3.write('np.array([')

    save_interm = True
    save_interm_10 = True
    if not save:
        save_interm = False
        save_interm_10 = False
    else:
        log_evidence_average = 0.0
        set_to_true = np.arange(0,50001,1000)
        set_to_true_small = np.arange(45,50001,1000)
        set_to_false = np.arange(100,50001,1000)
        set_to_false_small = np.arange(55,50001,1000)

    for t in range(T):
        if t == t1:
         #  the first 3000 steps the actions are selected randomly
            agent.sample_maximum = True

        action, efe, policy = agent.sample_action()

        if action == 0:
            actions = np.array([0, 0])
        if action == 1:
            actions = np.array([0, 1])
        if action == 2:
            actions = np.array([1, 0])
        if action == 3:
            actions = np.array([1, 1])

        # get observation from actions
        obs_binary = env.step(actions, plot)

        # use action and observation to update sampled distributions
        env.controller.sampling(obs_binary, agent.belief_current_state, actions)

        obs_binary_list = ''.join([str(int(item)) for item in obs_binary])
        obs = int(obs_binary_list, 2)

        # get the VFE
        log_evidence = agent.get_log_evidence(obs, policy)

        # update agents belief over the current state
        agent.update_belief_current_state(obs, action)

        # update the sampled distribution p(o_t | a_t)
        if sample: agent.sample_A(agent.belief_current_state, obs)
        agent.update_B()

        if save:
            if t in set_to_true:
                save_interm = True
                log_evidence_average = 0.0
                goal_average = 0.0

            if t in set_to_true_small:
                save_interm_10 = True

            if t in set_to_false_small:
                save_interm_10 = False

            if t in set_to_false:
                output3.write('([')
                output3.write(str(log_evidence_average/100))
                output3.write(',')
                output3.write(str(goal_average/100))
                output3.write(']),')
                save_interm = False
        if save_interm_10:
            d = env.measures(agent.belief_current_state, agent.A, agent.B, B_old)
            B_old = agent.B
            e, f, g = env.iitmeasures(agent.B, agent.belief_current_state)
            output1.write('np.array([')
            d = np.append(d, efe)
            d = np.append(d, agent.utility)
            d = np.append(d, agent.info_gain_val)
            d = np.append(d, log_evidence)
            d_write = ','.join(map(str,d))
            output1.write(d_write)
            output1.write(']),',)
                #iit measures
            output2.write('[')
            output2.write('np.array([')
            for i in range(len(e)):
                output2.write('([')
                output2.write(','.join(map(str,e[i])))
                output2.write(']),')
            output2.write(']),np.array([')
            for i in range(len(f)):
                output2.write('([')
                output2.write(','.join(map(str, f[i])))
                output2.write(']),')
            output2.write(']),np.array([')
            output2.write(','.join(map(str, g)))
            output2.write('])],')
        if save_interm:
            log_evidence_average += log_evidence
            if obs_binary[2] == 0:
                goal_average+= 1
        if plot:
            environment.plot(env, t, agent.sample_maximum, log_evidence, agent.B)


    if save:
        output3.write(']),')
        output1.write(']),')
        output2.write('],')
        output1.close()
        output2.close()
        output3.close()
               # t = t+1
               # print(t)

main()













