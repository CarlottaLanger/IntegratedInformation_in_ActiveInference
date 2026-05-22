
import pyphi
pyphi.config.PROGRESS_BARS = False
pyphi.config.PARALLEL = False
pyphi.config.SHORTCIRCUIT_SIA = False

from results.test3 import IITmeasure_stepwise_log_test_newnum_s4_d as iitmeas


path =  "results/test3/stepwise_test_s4_40_d.py"
path2 =  "results/test3/stepwise_test_s4_40_systemphi_d.py"
#print(os.path.dirname(iitmeas.__name__))
output = open(path, 'a')
output2 = open(path2, 'a')
output.write('import numpy as np')
output2.write('import numpy as np')
output.write('\n')
output2.write('\n')
output.write('np.array([')
output2.write('np.array([')

results = iitmeas.res
for j in range(0, len(results)):
    output.write('np.array([')
    output2.write('np.array([')
    for i in range(len(results[j])):
        cm = results[j][i][0]
        tpm = results[j][i][1]
        #print(tpm)
        state = results[j][i][2]
        #print("state", cm, tpm, state)
        network = pyphi.Network(tpm, cm=cm)

        subsystem = pyphi.Subsystem(network, state)
        #print(network, state)
        #print("sia", subsystem.sia() )
        phi_structure = pyphi.new_big_phi.phi_structure(subsystem)
        #phi_structure
        #print(phi_structure.big_phi)
        output.write(str(phi_structure.big_phi))
        output2.write(str(phi_structure.phi))
        output.write(',')
        output2.write(',')
        #print(phi_structure.big_phi, phi_structure.phi , phi_structure)
    output.write(']),')
    output.write('\n')
    output2.write(']),')
    output2.write('\n')
output.write('])')
output2.write('])')