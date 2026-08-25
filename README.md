# Integrated Information in the Active Inference Framework

This is the code and data corresponding to the article "Integrated Information in the Active Inference Framework". The agent.py file with the active inference derived learning algorithm was implemented by  [Jesse van Oostrum](https://jessevoostrum.github.io/).

There we analyze the behavior of measures related to the Integrated Information theory of consciousness, while agents are trained using algorithms from the active inference framework.  This framework treads action selection and perception in a unified way, where agents equipped with an internal generative model that they adapt to reflect the dynamics of the world. The movement
of the agents is demonstrated in the video below. If their body touches a wall they are stuck, as long as at least one of the sensors is still detecting a wall. The color of the body of the agent indicates the selected next action. The first 3000 steps the agent moves randomly and thereby samples the sensory inputs from the environment. Then the actions are selected via optimizing the expected free energy. 

The video below shows in the beginning an agent moving randomly from time point ~2900 to ~3200. Then the same agent is shown during 4085-4546, where it starts to learn to turn right (green) and left (yellow). The last part of the video depicts this agent between the time points 7400 and 7800, where it learned to turn left if the body and only the right sensor touch the wall and right otherwise. 

https://github.com/user-attachments/assets/74631ec7-7286-4af1-8471-883ed8d85004


In the main.py document one can adjust the length of the sensors, the total number of steps and the number of steps the agent moves randomly. The number of internal states of the agent can be adjested in "num_states_per_dim". Is this value set to [2,2,2,2], then this translates to four binary states. 

# Requirements
The code requires a python version 3 and it was tested on python 3.8 with the following packages: 
1. matplotlib 3.7.1 
2. shapely 1.8.5 
3. scipy 1.10.1 
4. descartes 1.1.0. 

# Results

The program saves for every 1000th step the measures in the files with the paths given in line 18-20 of the main.py, which is the results folder. 
The program saves in IITmeasure the quantities that are necessary to calculate the measures corresponding to IIT 3.0 and 4.0. 

The results discussed in the article are saved in the all_results.npz file and an example of how to access and plot them can be found in plot.py. 


The program saves more measures than are discussed in the article. The saved measures in order are the following ones:

0. Morphological Computation
1. Action Effect
2. Synergistic Morphological Information
3. Success Rate
4. Entropy belief current state
5. Mutual information between observation and internal states
6. KL-divergence between sampled observation and inferred observations
7. Entropy of the inferred observations
8. Conditional entropy of the A matrix
9. KL-divergence between the inferred observation and the sampled observation
10. Entropy of the sampled observations
11. Joint entropy of A
12. Memory: conditional mutual information between the internal states given the action
13. Conditional mutual information between the internal state and the action given the last internal state
14. Entropy of the joint of the generative model
15. Conditional entropy of the B matrix
16. KL-divergence describing the changes in B
17. Phi_T
18. Position of the agent on the x-axis
19. Position of the agent on the y-axis
20. Probability of movement a0
21. Probability of movement a1
22. Probability of movement a2
23. Multiinformation
24. Expected free energy
25. Utility
26. Info-gain
27. log-evidence

# Questions
If there are questions or suggestions, don't hesitate to contact me at clanger@mpi-cbg.de .
