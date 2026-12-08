import numpy as np
from math import log2
from scipy.stats import entropy



def calc_meas_A(A, current_belief, p_oa):
    #mutual information between observation and internal state:
    #calculate joint distribution p(ot, st) by multiplying A with the belief over the internal states:
    p_os_joint = np.zeros(8*len(current_belief))
    num_s = int(log2(len(current_belief)))
    for i in range(len(p_os_joint)):
        p_os_joint[i] = A[i//pow(2,num_s)][i%pow(2,num_s)]*current_belief[i%pow(2,num_s)]
    #marginalize for p(ot)
    p_ot = np.zeros(8)
    for i in range(len(p_os_joint)):
        p_ot[i//pow(2,num_s)] =  p_ot[i//pow(2,num_s)] +p_os_joint[i]
#    print("p_o",p_ot, current_belief, np.sum(p_ot), p_os_joint)
    #calculate mutual information
    mutual_inf = 0.0
    for i in range(len(p_os_joint)):
        mutual_inf = mutual_inf + p_os_joint[i] * ( log2(A[i//pow(2,num_s)][i%pow(2,num_s)]) - log2(p_ot[i//pow(2,num_s)] ) )

    #KL-divergence between predicted observation in actual observation:
    #calculate actual observation from p_oa
    p_actual_o = np.zeros(8)
    for i in range(4*8):
        p_actual_o[i//4] = p_actual_o[i//4] + p_oa[i]
    #KL-divergence:
    kl_prec = 0.0
    kl_prec2 = 0.0
    entropy_sampled = entropy(p_actual_o, base=2)
    entropy_observation_A = entropy(p_ot, base=2)
    A_joint_entropy = entropy(p_os_joint, base=2)
    A_conditional_entropy = A_joint_entropy - entropy(current_belief, base=2)
    for i in range(8):
        kl_prec = kl_prec + p_ot[i] * (log2(p_ot[i])- log2(p_actual_o[i]))
        kl_prec2 = kl_prec2 + p_actual_o[i] * (log2(p_actual_o[i])- log2(p_ot[i]))
    return mutual_inf, kl_prec, kl_prec2, entropy_sampled, entropy_observation_A, A_joint_entropy, A_conditional_entropy

def calc_meas_B(B,B_old, p_a, p_s_cond_a):
    # calculate memory: the mutual information between s_t+1 and s_t given a_t
    # structure of B: s_t+1, s_t, a_t
    #calculate joints:
    num_s = int(log2(len(B[0])))
    p_s_joint_sa = np.zeros(pow(2,2*num_s+2))
    p_joint_sa = np.zeros(pow(2, num_s +2))
#    print(p_s_cond_a, num_s, B.shape)
    for i in range(pow(2,2*num_s+2)):
        p_s_joint_sa[i] = B[i//pow(2,num_s+2),(i//pow(2,2))%pow(2,num_s),i%4] * p_s_cond_a[i%4, (i//4)%pow(2,num_s)]*p_a[i%4]
    for i in range(pow(2,num_s+2)):
        p_joint_sa[i] = p_s_cond_a[i%4, (i//4)%pow(2,num_s)]*p_a[i%4]


    #calculate conditional p(s_t+1 | a_t) and p(s_t+1 | s_t)
    p_snext_cond_a = np.zeros((4,pow(2,num_s)))
    p_snext_cond_s = np.zeros((pow(2,num_s),pow(2,num_s)))
    for i in range(pow(2,2*num_s+2)):
        p_snext_cond_a[i%4, (i//pow(2,num_s+2))] = p_snext_cond_a[i%4,(i//pow(2,num_s+2))] + p_s_joint_sa[i]
        #p_snext_cond_s[i%pow(2,num_s),  (i//pow(2,num_s+2))] =   p_snext_cond_s[i%pow(2,num_s),  (i//pow(2,num_s+2))] + p_s_joint_sa[i]
        p_snext_cond_s[(i // 4) % pow(2, num_s), (i // pow(2, num_s + 2))] = p_snext_cond_s[(i // 4) % pow(2, num_s), ( i // pow(2, num_s + 2))] + p_s_joint_sa[i]
    for j in range(pow(2,num_s)):
        for i in range(4):
            if p_a[i%4] !=0:
                p_snext_cond_a[i][j] = p_snext_cond_a[i][j] / p_a[i%4]
    # normalise p(s_t+1, s_t) to p(s_t+1 | s_t): divide each row (fixed s_t) by p(s_t)
    for s_t in range(pow(2, num_s)):
        p_s_t = p_snext_cond_s[s_t].sum()
        if p_s_t > 0:
            p_snext_cond_s[s_t] = p_snext_cond_s[s_t] / p_s_t
        else:
            p_snext_cond_s[s_t] = 1 / pow(2, num_s)  # state never visited, its weight in the sums is 0

    #KL-divergence between old and new B:
    kl_Bs = 0.0
    for i in range(pow(2, 2 * num_s + 2)):
        kl_Bs = kl_Bs + p_s_joint_sa[i]*(log2(B[i//pow(2,num_s+2),(i//pow(2,2))%pow(2,num_s),i%4])- log2(B_old[i//pow(2,num_s+2),(i//pow(2,2))%pow(2,num_s),i%4]))
    #calculate mutual information I(S_t+1; S_t | A_t): and the effect of the action (I(S_t+1 ; A_t | S_t))
    memory = 0.0
    action_e = 0.0
    for i in range(pow(2,2*num_s+2)):
        memory = memory+ p_s_joint_sa[i]* (log2(B[i//pow(2,num_s+2),(i//pow(2,2))%pow(2,num_s),i%4])- log2(p_snext_cond_a[i%4][(i//pow(2,num_s +2))]))
        action_e = action_e + p_s_joint_sa[i] * (
                    log2(B[i // pow(2, num_s + 2), (i // pow(2, 2)) % pow(2, num_s), i % 4]) - log2(
                p_snext_cond_s[(i // 4) % pow(2, num_s)][(i // pow(2, num_s + 2))]))
        entropy_B = entropy(p_s_joint_sa, base=2)
    cond_entropy_B = entropy(p_s_joint_sa,base =2) -entropy(p_joint_sa,base=2)

    #calculate causal information integration
    #calculate p(s_t+1^j | s_t^j, a_t)
    p_s_j_s_j_a = np.zeros((num_s, pow(2, 2 * num_s + 2)))
    for i in range(num_s):
        p_s_j1_s_j1_a = np.zeros(pow(2, 4))
        p_s_j1_a = np.zeros(pow(2, 3))
        for j in range(pow(2,2*num_s+2)):
            p_s_j1_s_j1_a[j%4 + 4*((j//(pow(2,2+i)))%2) + 8*((j//pow(2,2+num_s+i))%2)] = p_s_j1_s_j1_a[j%4 + 4*((j//(pow(2,2+i)))%2) + 8*((j//pow(2,2+num_s+i))%2)] + p_s_joint_sa[j]
            p_s_j1_a[j%4 + 4*((j//(pow(2,2+i)))%2) ] = p_s_j1_a[j%4 + 4*((j//(pow(2,2+i)))%2) ] + p_s_joint_sa[j]
  #      print("test", np.sum(p_s_j1_s_j1_a), np.sum(p_s_j1_a))
        for j in range(pow(2,4)):
            if p_s_j1_a[j%8] !=0:
                p_s_j_s_j_a[i][j] = p_s_j1_s_j1_a[j] / p_s_j1_a[j%8]
            else:
                p_s_j_s_j_a[i][j] = 1/8


    int_inf = 0.0
    for i in range(pow(2,2*num_s+2)):
        int_inf = int_inf+ p_s_joint_sa[i]*(log2(B[i//pow(2,num_s+2),(i//pow(2,2))%pow(2,num_s),i%4]) )
        for j in range(num_s):
            int_inf = int_inf - p_s_joint_sa[i]*(log2(p_s_j_s_j_a[j][i%4 + 4*((i//(pow(2,2+j)))%2) + 8*((i//pow(2,2+num_s+j))%2)]))
   # print("sum joint B",memory,  np.sum(p_s_joint_sa), np.sum(B), np.sum(p_a), np.sum(p_s_cond_a), np.sum(p_snext_cond_a), np.sum(p_snext_cond_a, axis=1))

    return memory, entropy_B, int_inf, action_e, cond_entropy_B, kl_Bs

def multiinformation(B, A, p_s_cond_a, p_a):
    multi = 0.0
    num_s = int(log2(len(B[0])))
    p_joint = np.zeros(pow(2,2*num_s+ 4+3 )) # Order:   O_t+1 S_t+1, A_t+1, S_t, A_t
    for i in range(pow(2,2*num_s+ 4+3 )):
        p_joint[i] = p_a[i%4]* p_s_cond_a[i%4][(i//4)%pow(2,num_s)] *p_a[(i//(pow(2,num_s+2)))%4] *B[(i//pow(2,num_s+4))%pow(2,num_s)][(i//4)%pow(2,num_s)][i%4] * A[(i//pow(2,2*num_s+4))][(i//pow(2,num_s+4))%pow(2,num_s)]
  #  print("joint",entropy(p_joint), np.sum(p_joint), np.sum(A), np.sum(p_s_cond_a), np.sum(p_a), np.sum(B))
    p_indiv = np.zeros((7+2*num_s,2))
    for i in range(pow(2,2*num_s +7)):
        for j in range(2*num_s +7):
            p_indiv[j][(i//(pow(2, j)))%2] =  p_indiv[j][(i//(pow(2, j)))%2] + p_joint[i]
 #   print(np.sum(p_indiv), p_indiv, np.sum(p_indiv, axis=1), np.sum(p_joint))
    for j in range(2*num_s +7):
        multi = multi + entropy(p_indiv[j],base=2)
    multi = multi - entropy(p_joint,base=2)
  #  print("multi", multi)
    return multi

def iitmeasures(B,current_belief, p_s_cond_a, p_a):
    num_s = int(log2(len(B[0])))

    p_s_joint_sa = np.zeros(pow(2, 2 * num_s + 2))
    #    print(p_s_cond_a, num_s, B.shape)
    for i in range(pow(2, 2 * num_s + 2)):
        p_s_joint_sa[i] = B[i // pow(2, num_s + 2), (i // pow(2, 2)) % pow(2, num_s), i % 4] * p_s_cond_a[
            i % 4, (i // 4) % pow(2, num_s)] * p_a[i % 4]

    # calculate p(s_t+1 | s_t)
    p_snext_cond_s = np.zeros((num_s, pow(2, num_s + 1)))
    p_s = np.zeros(pow(2, num_s))
    for i in range(len(p_s_joint_sa)):
        p_s[(i // 4) % pow(2, num_s)] = p_s[(i // 4) % pow(2, num_s)] + p_s_joint_sa[i]
        for j in range(num_s):

            p_snext_cond_s[j][(i // 4) % pow(2, num_s) + pow(2, num_s) * ((i // pow(2, num_s + 1 + num_s - j)) % 2)] = \
            p_snext_cond_s[j][(i // 4) % pow(2, num_s) + pow(2, num_s) * ((i // pow(2, num_s + 1 + num_s - j)) % 2)] + \
            p_s_joint_sa[i]

    for i in range(pow(2, num_s + 1)):
        if p_s[i % pow(2, num_s)] != 0:
            for j in range(num_s):
                p_snext_cond_s[j][i] = p_snext_cond_s[j][i] / p_s[(i) % pow(2, num_s)]
        else:
            for j in range(num_s):
                p_snext_cond_s[j][i] = 0.5  # state never visited: p(s_t+1^j = 1 | s_t) uniform for a binary node
    state = np.argmax(current_belief)
    state = tuple(int((state >> (num_s - 1 - n)) & 1) for n in range(num_s))
    # translate p(st+1 |s_t) to the TPM form for IIT
    tpm = np.ones((pow(2, num_s), num_s))
    for i in range(pow(2, num_s)):
        for j in range(num_s):
            tpm[i, j] = p_snext_cond_s[j, pow(2, num_s) + i]

    tpm_old = np.copy(tpm)
    for i in range(pow(2, num_s)):
        for j in range(num_s):
            tpm[i, j] = tpm_old[reverse_bits(i, num_s),j] #pyphi.convert.be2le(i, num_s), j]
    cm = np.ones((num_s, num_s))
    return cm, tpm, state



def reverse_bits(i, n):
    return int(bin(i)[2:].zfill(n)[::-1], 2)

# morphological computation measures
def calc_meas_morph(p_sa, p_s):

    p_sn_a = np.zeros(pow(2,5))
    p_sn_s = np.zeros(pow(2,6))

    p_full = np.zeros(pow(2,8))

    p_at = np.zeros(pow(2,2))
    p_st = np.zeros(pow(2,3))

    for i in range(pow(2,8)):
        p_full[i] = p_sa[i//pow(2,3)]*p_s[i]

    for i in range(pow(2,5)):
        p_at[i%pow(2,2)] = p_at[i%pow(2,2)] + p_sa[i]
        p_st[i//pow(2,2)] = p_st[i//pow(2,2)] + p_sa[i]

    #distr on both var
    for i in range(pow(2,8)):
        p_sn_a[i  % pow(2, 5)] = p_sn_a[i  % pow(2, 5)] + p_full[i]
        p_sn_s[i  % pow(2, 3) + pow(2,3)*(i//pow(2,5))] = p_sn_s[i  % pow(2, 3) + pow(2,3)*(i//pow(2,5))] + p_full[i]

    p_sn_a_joint = np.copy(p_sn_a)
    p_sn_s_joint = np.copy(p_sn_s)

    for i in range(pow(2,5)):
        if p_at[i//pow(2,3)] > 0:
            p_sn_a[i] = p_sn_a[i] / p_at[i//pow(2,3)]
        else:
            p_sn_a[i] = 1/8

    for i in range(pow(2,6)):
        if p_st[i//pow(2,3)] > 0:
            p_sn_s[i] = p_sn_s[i] / p_st[i//pow(2,3)]
        else:
            p_sn_s[i] = 1/8

    morph = 0.0
    actione = 0.0
    for i in range(pow(2,8)):
         if  p_s[i] > 0:
            morph = morph + p_full[i] * (log2(p_s[i])-log2(p_sn_a[(i)%pow(2,5)] ) )
            actione = actione + p_full[i] *(log2(p_s[i]) - log2(p_sn_s[i  % pow(2, 3) + pow(2,3)*(i//pow(2,5))]))
  #  print("Morph", morph, actione, np.sum(p_full), np.sum(p_s), np.sum(p_sn_a), np.sum(p_sn_s))

    syn = 0.0
    pit = np.ones(pow(2,8))/pow(2,8)
    for j in range(100):
        pit_sn_a = np.zeros(pow(2,5))
        for i in range(pow(2, 8)):
            pit_sn_a[i % pow(2, 5)] = pit_sn_a[i % pow(2, 5)] + pit[i]
        for i in range(pow(2, 8)):
            if pit_sn_a[i % pow(2, 5)] > 0:
                pit[i] = pit[i] * (p_sn_a_joint[i % pow(2, 5)] / pit_sn_a[i % pow(2, 5)])


        pit_sn_s = np.zeros(pow(2,6))
        for i in range(pow(2, 8)):
            pit_sn_s[i % pow(2, 3) + pow(2, 3) * (i // pow(2, 5))] = pit_sn_s[i % pow(2, 3) + pow(2, 3) * (i // pow(2, 5))] + pit[i]
        for i in range(pow(2, 8)):
            if  pit_sn_s[i % pow(2, 3) + pow(2, 3) * (i // pow(2, 5))] > 0:
                pit[i] = pit[i] * (p_sn_s_joint[i % pow(2, 3) + pow(2, 3) * (i // pow(2, 5))] / pit_sn_s[i % pow(2, 3) + pow(2, 3) * (i // pow(2, 5))])

        pit_s_a = np.zeros(pow(2,5))
        for i in range(pow(2,8)):
            pit_s_a[i//pow(2,3)] = pit_s_a[i//pow(2,3)] + pit[i]
        for i in range(pow(2, 8)):
            if pit_s_a[i // pow(2, 3)] > 0:
                pit[i] = pit[i] * (p_sa[i // pow(2, 3)] / pit_s_a[i // pow(2, 3)])

    for i in range(pow(2,8)):
        if p_s[i]>0:
            syn = syn + p_full[i] * (log2(p_full[i])- log2(pit[i]))

    return morph, actione, syn
