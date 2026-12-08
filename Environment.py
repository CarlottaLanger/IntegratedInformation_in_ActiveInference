import shapely.geometry as sg
import shapely.affinity as sa
import AuxiliaryFunctions as af
import numpy as np
import Measures as me
from scipy.stats import entropy

#Here we define the agent with the corresponding movement and the environment

from collections import deque
import matplotlib.pyplot as plt
from descartes.patch import PolygonPatch

plt.rcParams["figure.figsize"] = (16, 8)

# Left: the arena (ax). Right: log evidence (top) and goal (bottom) over time.
fig = plt.figure()
_gs = fig.add_gridspec(3, 2, width_ratios=[2, 1], wspace=0.25, hspace=0.6)
ax = fig.add_subplot(_gs[:, 0])
ax_le = fig.add_subplot(_gs[0, 1])
ax_goal = fig.add_subplot(_gs[1, 1], sharex=ax_le)
ax_ii = fig.add_subplot(_gs[2, 1], sharex=ax_le)

AVG_WINDOW = 100   # the log evidence is shown as the mean over the last AVG_WINDOW steps
SIDE_EVERY = 10    # the side plots get one point every SIDE_EVERY steps (keeps redrawing fast)

ax_le.set_title(f'Log evidence $-\\log_2 p(o_t)$ (bits), {AVG_WINDOW}-step mean', fontsize=11)
ax_goal.set_title('Goal: sampled probability of reaching the goal', fontsize=11)
ax_ii.set_title('Integrated information (int_inf, bits)', fontsize=11)
ax_ii.set_xlabel('Time step')
ax_goal.set_ylim(0, 1)
(line_le,) = ax_le.plot([], [], color='#003C97', linewidth=1.5)
(line_goal,) = ax_goal.plot([], [], color='#228b22', linewidth=1.5)
(line_ii,) = ax_ii.plot([], [], color='#93091F', linewidth=1.5)

# histories for the side plots
_recent_le = deque(maxlen=AVG_WINDOW)
hist_t, hist_le_avg, hist_goal, hist_ii = [], [], [], []


COLOR = {
    True: '#6699cc',
    False: '#ff3333'
}

colorGoal = '#E6C200'
colorRe = '#93091F'
colorBlu = '#003C97'
ForestGreen = '#228b22'
colorT = '#2DA0A1'
tau = 2*np.pi

# define the environment
arena = sg.box(-10,-10,10,10)
hole = sg.box(-7,-7,-5,7)
hole = hole.union(sg.box(-7,4,7,7))
hole = hole.union(sg.box(-7,-4,7,-7))
hole = hole.union(sg.box(-2,-1,12,1))
hole = hole.union(sg.box(10,-11,11,11))
hole = hole.union(sg.box(-10,-11,-11,11))
hole = hole.union(sg.box(-11,-10,11,-11))
hole = hole.union(sg.box(11,10,-11, 11))
arena = arena.difference(hole)

walls = arena.boundary
iters = 0

bodySize = 0.55

def rotate_origin(obj, theta):
    return sa.rotate(obj,theta,use_radians=True,origin=(0,0))

# for plotting only
bodyPoly = sg.Point(0,0).buffer(bodySize, resolution=2)
bodyPoly = bodyPoly.union(sg.box(-0.01,-1,0.01,0))


class AgentBody:
    def __init__(self, x=0.0, y=0.0, theta=0.0, sensor_length = 1.25, env_sens_legth = 1.25):
        self.pos = sg.Point(x, y)
        self.theta = theta
        self.sens_length = sensor_length
        self.env_sens_length = env_sens_legth


    def randomValidPosition(self):
        while True:
            x, y = np.random.random(2) * 24 - 12
            self.pos = sg.Point(x, y)
            self.theta = np.random.random() * tau
            if self.isfree():
                return self

    def isfree(self):
        return arena.contains(self.pos) and (self.pos.distance(walls) > bodySize)


    def sensorValues(self, action, plot=False, plot_sensors=False):
     #   print("ACTION", action)
        sensors = [
            rotate_origin(sg.LineString([(0, bodySize), (0, bodySize + self.sens_length)]), -0.1 * tau),
            rotate_origin(sg.LineString([(0, bodySize), (0, bodySize + self.sens_length)]), 0.1 * tau),
        ]
        mySensors = [
            sa.translate(rotate_origin(s, self.theta), self.pos.x, self.pos.y)
            for s in sensors
        ]
        result = np.zeros(len(mySensors) + 1)
        for i in range(len(mySensors)):
            if hole.intersects(mySensors[i]):
                result[i] = 1
        if plot:
            if plot_sensors:
                for i in range(len(mySensors)):
                    if result[i]:
                        col = '#00ff00'
                    else:
                        col = '#000000'
                    plot_line(ax, mySensors[i], col)
            if plot:
                if action == 0:
                    col = '#6699CC'
                if action == 1:
                    col = '#00FF00'
                if action == 2:
                    col = '#ffff00'
                if action == 3:
                    col = '#ff0000'
                body = sa.translate(rotate_origin(bodyPoly, self.theta), self.pos.x, self.pos.y)
                plot_poly_fill(body, col)
        result[len(mySensors)] = self.isfree()
        return result

    def update(self, actions, dt=1.0):

        turnLeft, turnRight = actions
        speed = (np.sum(actions) + 1) * 0.2
        turning = 0.04 * tau * (turnRight - turnLeft)
        self.theta += turning
        self.pos = sa.translate(self.pos, -speed * np.sin(self.theta) * dt, speed * np.cos(self.theta))

    # here the agent is stuck at a wall
    def stick(self, controllerValues, dt=1.0):
        action = 0
        turnLeft, turnRight = controllerValues
        if turnLeft == 0 and turnRight == 0:
            action = 0
        if turnLeft == 1 and turnRight == 0:
            action = 1
        if turnLeft == 0 and turnRight == 1:
            action = 2
        if turnLeft == 1 and turnRight == 1:
            action = 3

        left, right, alive = self.sensorValues(action=action)
        if left == 0 and right == 0:
            turning = 0.04 * tau * (turnRight - turnLeft)
            self.theta += turning
            speed = (np.sum(controllerValues) + 1) * 0.2
            self.pos = sa.translate(self.pos, -speed * np.sin(self.theta) * dt, speed * np.cos(self.theta))
        else:
            turning = 0.04 * tau * (turnRight - turnLeft)
            self.theta += turning


class Controller:
    # Inner workings of the agent, here the num_states_per_dim is the number of the internal nodes S,
    # inputs are the observations and outputs the action commands
    def __init__(self, num_states_per_dim, n_inputs=3, n_outputs=2):
        self.n = 0
        self.n_a = np.zeros(4)+1
        self.n_pred = 0
        self.n_oa = np.zeros(pow(2, n_inputs + n_outputs))

        #saving the last observation
        self.last_o = np.array([0, 0, 1])

        #sampling the success rate
        self.goal = np.array([0.5, 0.5])

        #sampling p(o_t, a_t), p(s_t | a_t), p(a_t) and p(o_t+1 | o_t, a_t)
        self.p_oa = np.zeros(2 ** (n_inputs + n_outputs)) + (1 / 2 ** (n_inputs + n_outputs))
        self.p_s_cond_a = np.zeros((4, 2**(num_states_per_dim))) + (1 / 2**(num_states_per_dim))
        self.p_a = np.zeros(4) +0.25
        self.p_o = np.ones(pow(2, n_inputs + n_inputs + n_outputs)) / pow(2, n_inputs)

    # calculate the next step and update the sampled distributions
    def sampling(self, inputValues, belief_internal_state, actions):
        # update the sampled probability for reaching the goal
        if inputValues[2] == 0:
            self.goal[0] = self.goal[0] * (self.n / (self.n + 1)) + (1 / (self.n + 1))
            self.goal[1] = self.goal[1] * (self.n / (self.n + 1))
        else:
            self.goal[1] = self.goal[1] * (self.n / (self.n + 1)) + (1 / (self.n + 1))
            self.goal[0] = self.goal[0] * (self.n / (self.n + 1))
        self.n = self.n + 1

        # update sampling for p(o_t , a_t)
        index_sa = int(af.getIndex(self.last_o, actions, []))
        for i in range(len(self.p_oa)):
            self.p_oa[i] = self.p_oa[i] * (self.n / (self.n + 1))
        self.p_oa[index_sa] = self.p_oa[index_sa] + (1 / (self.n + 1))

        # update sampling for p(o_t+1 | o_t, a_t)
        index_ssa = int(af.getIndex(self.last_o, actions, inputValues))
        for i in range(len(self.p_o)):
            if int((i // (pow(2, len(inputValues))))) == index_sa:
                if i == index_ssa:
                    self.p_o[i] = ((self.n_oa[index_sa]) / (self.n_oa[index_sa] + 1)) * self.p_o[i] + (
                            1 / (self.n_oa[index_sa] + 1))
                else:
                    self.p_o[i] = ((self.n_oa[index_sa]) / (self.n_oa[index_sa] + 1)) * self.p_o[i]
            else:
                self.p_o[i] = self.p_o[i]

        self.last_o = inputValues
        self.n_oa[index_sa] = self.n_oa[index_sa] + 1

        # update p(a_t)
        index_a = int(af.getIndex(actions, [], []))
        # update p(s_t | a_t): running average of the beliefs held when action a_t was taken
        # (n_a[a] = number of times a was taken + 1, the uniform initialisation counts as one sample)
        self.p_s_cond_a[index_a] = (self.n_a[index_a] * self.p_s_cond_a[index_a] + belief_internal_state) / (self.n_a[index_a] + 1)
        # update p(a_t): running frequency over all steps (self.n was already incremented above,
        # the initial uniform p_a counts as one sample)
        for i in range(4):
            if i == index_a:
                self.p_a[i] = (self.n / (self.n + 1)) * self.p_a[i] + 1 / (self.n + 1)
            else:
                self.p_a[i] = (self.n / (self.n + 1)) * self.p_a[i]

        self.n_a[index_a] = self.n_a[index_a] +1
        return  0 #outputValues



class Agent:
    def __init__(self, it, trajectory=False, num_states_per_dim=2 , sensor_length = 1.25, env_sensor_length = 1.25, plot = False,   x=0.0, y=0.0, theta=0.0):
        self.body = AgentBody(x, y, theta, sensor_length, env_sensor_length)
        self.controller = Controller(num_states_per_dim)
        self.it = it
        self.c = [0,0,0,0,0,0,0,0,0,0,0,0]
        self.trajectory = trajectory


    def alive(self):
        return self.body.touchingWall()

    def set(self, it):
        self.it = it

    def reset(self, it):
        self.body.randomValidPosition()
        self.it = it
        return self

    def step(self, actions, plot):
        if plot:
            plot_sensors = True
        else:
            plot_sensors = False
       # print("actions", actions)
        if actions[1] == 0 and actions[0] == 0:
            action = 0
        if actions[1] == 0 and actions[0] == 1:
            action = 2
        if actions[1] == 1 and actions[0] == 0:
            action = 1
        if actions[1] == 1 and actions[0] == 1:
            action = 3
        # sensors before moving: only used to check whether the body touches the wall, so nothing is drawn
        sensorValues = self.body.sensorValues(action=action)

        if sensorValues[2]:
            self.body.update(actions)
        else:
            self.body.stick(actions)
        sensorValues = self.body.sensorValues(action=action, plot=plot, plot_sensors=plot_sensors)

        return sensorValues

    def measures(self, belief_current_state, A, B, last_B):
        d = me.calc_meas_morph(self.controller.p_oa, self.controller.p_o)

        d = np.append(d, self.controller.goal[1])
        d = np.append(d, entropy(belief_current_state, base=2))
        e, f, e1,f1,e2,f2,e3 = me.calc_meas_A(A, belief_current_state, self.controller.p_oa)
        g, h,  intinf ,g1, h1, h2= me.calc_meas_B(B, last_B, self.controller.p_a, self.controller.p_s_cond_a)
        j = me.multiinformation(B,A,self.controller.p_s_cond_a, self.controller.p_a)
        d = np.append(d, e)
        d = np.append(d, e1)
        d = np.append(d, e2)
        d = np.append(d, e3)
        d = np.append(d, f)
        d = np.append(d, f1)
        d = np.append(d, f2)
        d = np.append(d, g)
        d = np.append(d, g1)
        d = np.append(d, h)
        d = np.append(d, h1)
        d = np.append(d, h2)
        d = np.append(d, intinf)
        d = np.append(d, self.body.pos.x)
        d = np.append(d, self.body.pos.y)
        d = np.append(d,self.controller.p_a[0:3])
        d = np.append(d,j)
        return d

    def iitmeasures(self,  B,  belief_current_state):
        d, e, f = me.iitmeasures(B, belief_current_state, self.controller.p_s_cond_a, self.controller.p_a, )
        return d, e, f

def v_color(ob):
            return COLOR[ob.is_valid]
def plot_poly(polygon, col=None):
            if not col:
                col = v_color(polygon)
        #	patch = PolygonPatch(polygon, facecolor=col, edgecolor=col, alpha=1, zorder=2)
            patch = PolygonPatch(polygon, fill=False, edgecolor=col, alpha=1, zorder=2)
            ax.add_patch(patch)


def plot_poly_fill(polygon, col=None):
        if not col:
            col = v_color(polygon)
        #	patch = PolygonPatch(polygon, facecolor=col, edgecolor=col, alpha=1, zorder=2)
        patch = PolygonPatch(polygon, fill=True, edgecolor=col, color = col, alpha=1, zorder=2)
        ax.add_patch(patch)

def plot_line(ax, ob, col='#000000'):
            x, y = ob.xy
            ax.plot(x, y, color=col, alpha=1, linewidth=1, solid_capstyle='round', zorder=2)


def plot_arena(iteration, sample_maximum):
        plot_poly(arena)
       # #print(walls.bounds)
        x_range = walls.bounds[0]-2,walls.bounds[2]+2
        y_range = walls.bounds[1]-2,walls.bounds[3]+2
        if sample_maximum:
            ax.set_title( 'Active Inference Agent, time step '+str(iteration), fontsize = 15)
        else:
            ax.set_title('Active Inference Agent, random movement, time step ' + str(iteration), fontsize = 15)
        ax.set_xlim(*x_range)
        ax.set_ylim(*y_range)
        ax.set_aspect(1)



def plot_history(self, iteration, log_evidence, B):
        _recent_le.append(log_evidence)
        if iteration % SIDE_EVERY != 0:
            return
        # int_inf is the third value returned by calc_meas_B. Only the current B matters here,
        # so it is also passed as the "old" B (which only enters the KL term we do not use).
        int_inf = me.calc_meas_B(B, B, self.controller.p_a, self.controller.p_s_cond_a)[2]
        # self.controller.goal[0] is the sampled probability of reaching the goal
        hist_t.append(iteration)
        hist_le_avg.append(np.mean(_recent_le))
        hist_goal.append(1-self.controller.goal[0])
        hist_ii.append(int_inf)
        line_le.set_data(hist_t, hist_le_avg)
        line_goal.set_data(hist_t, hist_goal)
        line_ii.set_data(hist_t, hist_ii)
        # the three side axes share their x-axis, so autoscaling ax_le updates all of them
        ax_le.relim()
        ax_le.autoscale_view()
        ax_ii.relim()
        ax_ii.autoscale_view()


def plot(self, iteration, sample_maximum, log_evidence, B):
        plot_arena(iteration, sample_maximum)
        plot_history(self, iteration, log_evidence, B)
        fig.canvas.draw()
        fig.canvas.flush_events()
        fig.show()
        # if (iteration + 100) % 1000 == 0:
        #     self.trajectory = True
        if (iteration - 100) % 1000 == 0:
            self.trajectory = False
        if not self.trajectory:
            ax.clear()
        return 0







