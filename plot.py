import numpy as np
import matplotlib.pyplot as plt

#load all data
test_all = np.load("all_results.npz")
results_2 = test_all['arr_0']
results_3 = test_all['arr_1']
results_4 = test_all['arr_2']
#each of the results files have the shape (1000, 50, 14), 1000 agents for 50000 steps with 14 saved measures each 1000th step

measures = np.array(
    ["Free Energy", "Success Rate", "Multiinformation",r'$\Phi_{T}$', r'$\Phi_{3.0}$', r'$\Phi_{4.0}$',  r'$\phi_{4.0}^s$',
     "D(O*||O)", "D(O||O*)", r'$ H_{\tilde{P},P}(O)$', r'$ H_{P, \tilde{P}}(O)$', "H(O,S)","H(O)","H(O*)"])

start_n = 0
fontsize2 = 15
logscale = False
cmap = 'nipy_spectral'
# sort via the Free energy
test_sort_2 = np.mean(results_2[:, :, 0], axis=1)
test_sort_3 = np.mean(results_3[:, :, 0], axis=1)
test_sort_4 = np.mean(results_4[:, :, 0], axis=1)
test_sort_2 = np.argsort(test_sort_2)
test_sort_3 = np.argsort(test_sort_3)
test_sort_4 = np.argsort(test_sort_4)

for i in range(len(measures)):
    fig2, ((ax1, ax2, ax3)) = plt.subplots(1, 3, sharey='all')
    pos1 = ax1.imshow(results_2[test_sort_2, start_n:, i], cmap=cmap, aspect="auto")
    pos2 = ax2.imshow(results_3[test_sort_3, start_n:, i], cmap=cmap, aspect="auto")
    pos3 = ax3.imshow(results_4[test_sort_4, start_n:, i], cmap=cmap, aspect="auto")
    fig2.suptitle(measures[i])
    ax1.set_title("n = 2")
    ax2.set_title("n = 3")
    ax3.set_title("n = 4")
    ax1.set_xlabel('Steps', fontsize=fontsize2)
    ax2.set_xlabel('Steps', fontsize=fontsize2)
    ax1.set_ylabel('Agents', fontsize=fontsize2)
    ax2.set_yticks([])
    ax1.set_xticks(np.arange(0, np.shape(results_2)[1]-start_n,10), labels = np.arange(start_n, np.shape(results_2)[1],10)*1000)
    ax2.set_xticks(np.arange(0, np.shape(results_3)[1]-start_n,10), labels = np.arange(start_n, np.shape(results_3)[1],10)*1000)
    ax3.set_xticks(np.arange(0, np.shape(results_4)[1]-start_n,10), labels = np.arange(start_n, np.shape(results_4)[1],10)*1000)
    fig2.colorbar(pos1, ax=ax1, location='bottom')
    fig2.colorbar(pos2, ax=ax2, location='bottom')
    fig2.colorbar(pos3, ax=ax3, location='bottom')
plt.show()