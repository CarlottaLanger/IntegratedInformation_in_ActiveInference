import inspect

import numpy as np
import pyphi
from results.test3 import IITmeasure_stepwise_log_test_newnum_s4_d as iitmeas
pyphi.config.WELCOME_OFF = True
pyphi.config.PROGRESS_BARS = False
import os
#pyphi.config.PARALLEL = False
#pyphi.config.SHORTCIRCUIT_SIA = False


results = iitmeas.res
path = "results/stepwise_test_s4_30_d.py"
#print(os.path.dirname(iitmeas.__name__))
output = open(path, 'a')
output.write('import numpy as np')
output.write('\n')
output.write('np.array([')

for j in range(len(results)):
    output.write('np.array([')
    for i in range(len(results[j])):
        cm = results[j][i][0]
        tpm = results[j][i][1]
        state = results[j][i][2]
        network = pyphi.Network(tpm, cm=cm)
        major_complex = pyphi.compute.major_complex(network, state)
        output.write(str(major_complex.phi))
        output.write(',')
    output.write(']),')
    output.write('\n')
output.write('])')
