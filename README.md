# Deep Reinforcement Learning: Algorithms, Implementations and Projects

**Author:** Sarthak Ahluwalia\
**Repository:**
[deep-reinforcement-learning](https://github.com/sarthakwalia731-ops/deep-reinforcement-learning)\
**Course foundation:** [Udacity Deep Reinforcement Learning
Nanodegree](https://www.udacity.com/course/deep-reinforcement-learning-nanodegree--nd893)

------------------------------------------------------------------------

## 1. About this repository

This repository is a practical study of reinforcement learning (RL),
deep reinforcement learning (DRL), policy optimization, continuous
control, multi-agent learning and an applied financial execution
problem.

It contains: - Algorithm tutorials with exercise and solution
notebooks. - Python implementations of agents, neural networks, replay
buffers and environment interfaces. - Unity ML-Agents project
notebooks. - A financial-market simulator based on the Almgren-Chriss
optimal execution model. - Saved model checkpoints and reference
material.

The repository is based on Udacity's course repository and includes its
original learning materials. It should therefore be understood as a
learning repository containing upstream course content, exercises and
personal study work, not as a claim that every component was
independently authored.

**Completion status:** This is a mixed-state codebase. Some folders
contain worked solution notebooks; others contain starter exercises or
project templates. A notebook or checkpoint being present does not prove
that the current environment can reproduce its results. The status notes
below are based on the files in this repository snapshot.

## 2. Reinforcement learning: the common framework

An RL problem is modeled as an agent interacting with an environment.

At time step (t): 1. The environment provides a state or observation
(s_t). 2. The agent selects an action (a_t) using its policy. 3. The
environment transitions to (s\_{t+1}). 4. The environment returns a
reward (r\_{t+1}) and a terminal indicator. 5. The agent uses this
experience to improve its policy or value estimates.

The standard mathematical model is a Markov Decision Process (MDP):

\[ (`\mathcal{S}`{=tex},`\mathcal{A}`{=tex},P,R,`\gamma`{=tex}) \]

where: - (`\mathcal{S}`{=tex}): state space. - (`\mathcal{A}`{=tex}):
action space. - (P(s'\|s,a)): transition probability. - (R(s,a,s')):
reward function. - (`\gamma`{=tex}): discount factor.

The return from time (t) is:

\[ G_t = `\sum`{=tex}*{k=0}^{T-t-1}`\gamma`{=tex}^k r*{t+k+1} \]

A policy (`\pi`{=tex}(a\|s)) defines how actions are selected. The
state-value function (V\^`\pi`{=tex}(s)) estimates expected return from
a state. The action-value function (Q\^`\pi`{=tex}(s,a)) estimates
expected return after taking action (a) in state (s) and then following
policy (`\pi`{=tex}).

The central learning problem is to improve the policy so that expected
cumulative reward increases.

## 3. Repository map

  ----------------------------------------------------------------------------------------------
  Directory                  Main files                              Purpose
  -------------------------- --------------------------------------- ---------------------------
  `dynamic-programming/`     `Dynamic_Programming.ipynb`,            Policy evaluation, policy
                             `Dynamic_Programming_Solution.ipynb`,   improvement, policy
                             `frozenlake.py`                         iteration and value
                                                                     iteration

  `monte-carlo/`             `Monte_Carlo.ipynb`,                    Episodic return estimation
                             `Monte_Carlo_Solution.ipynb`            and Monte Carlo control

  `temporal-difference/`     `Temporal_Difference.ipynb`,            SARSA, Q-learning and
                             `Temporal_Difference_Solution.ipynb`    Expected SARSA

  `discretization/`          `Discretization.ipynb`,                 Convert continuous
                             `Discretization_Solution.ipynb`         observations into discrete
                                                                     bins and learn with
                                                                     Q-learning

  `tile-coding/`             `Tile_Coding.ipynb`,                    Overlapping tilings for
                             `Tile_Coding_Solution.ipynb`            continuous state
                                                                     representation

  `dqn/`                     `exercise/`, `solution/`                Deep Q-Network agent,
                                                                     neural network and
                                                                     LunarLander-style training
                                                                     notebook

  `hill-climbing/`           `Hill_Climbing.ipynb`                   Stochastic policy search
                                                                     with adaptive noise

  `cross-entropy/`           `CEM.ipynb`, `checkpoint.pth`           Cross-Entropy Method for
                                                                     policy search

  `reinforce/`               `REINFORCE.ipynb`                       Monte Carlo policy-gradient
                                                                     learning

  `ddpg-pendulum/`           `DDPG.ipynb`, `ddpg_agent.py`,          DDPG for continuous
                             `model.py`, actor/critic checkpoints    Pendulum control

  `ddpg-bipedal/`            `DDPG.ipynb`, `ddpg_agent.py`,          DDPG for BipedalWalker
                             `model.py`                              continuous control

  `lab-taxi/`                `agent.py`, `monitor.py`, `main.py`     Tabular agent interface and
                                                                     Taxi training monitor

  `p1_navigation/`           `Navigation.ipynb`,                     Unity banana-collection
                             `Navigation_Pixels.ipynb`               navigation project

  `p2_continuous-control/`   `Continuous_Control.ipynb`,             Unity robotic-arm
                             `Crawler.ipynb`                         continuous-control project
                                                                     templates

  `p3_collab-compet/`        `Tennis.ipynb`, `Soccer.ipynb`          Unity multi-agent
                                                                     collaboration/competition
                                                                     project templates

  `finance/`                 `DRL.ipynb`, `ddpg_agent.py`,           DDPG-based optimal
                             `model.py`, `utils.py`,                 execution in a simulated
                             `syntheticChrissAlmgren.py`             market

  `python/`                  `unityagents/`, `unitytrainers/`,       Legacy Unity ML-Agents
                             `communicator_objects/`, `learn.py`,    Python toolkit used by the
                             config and tests                        project notebooks

  `cheatsheet/`              `cheatsheet.pdf`, `cheatsheet.tex`      RL reference sheet
  ----------------------------------------------------------------------------------------------

The `.ipynb` files are the primary learning interface in many folders.
The Python modules contain reusable implementation logic where provided.

------------------------------------------------------------------------

## 4. Algorithm notes and implementation flow

### 4.1 Dynamic programming

**Files:** `dynamic-programming/Dynamic_Programming.ipynb`,
`Dynamic_Programming_Solution.ipynb`, `frozenlake.py`

Dynamic programming assumes the environment model is available. The
notebook uses a FrozenLake-style environment and builds progressively
from state values to an optimal policy.

**Policy evaluation** repeatedly applies the Bellman expectation update:

\[ V\_{k+1}(s)=`\sum`{=tex}*a
`\pi`{=tex}(a\|s)`\sum`{=tex}*{s',r}p(s',r\|s,a)
\[r+`\gamma `{=tex}V_k(s')\] \]

The update continues until the largest value change is below a threshold
(`\theta`{=tex}).

**Policy improvement** chooses actions with the largest one-step
lookahead value:

\[ `\pi`{=tex}'(s)=`\arg`{=tex}`\max`{=tex}*a
`\sum`{=tex}*{s',r}p(s',r\|s,a) \[r+`\gamma `{=tex}V(s')\] \]

**Policy iteration** alternates evaluation and improvement. **Value
iteration** combines the optimality update directly:

\[ V\_{k+1}(s)=`\max`{=tex}*a`\sum`{=tex}*{s',r}p(s',r\|s,a)
\[r+`\gamma `{=tex}V_k(s')\] \]

The notebook also covers truncated policy evaluation and truncated
policy iteration. The solution notebook provides corresponding worked
implementations.

### 4.2 Monte Carlo methods

**Files:** `monte-carlo/Monte_Carlo.ipynb`, `Monte_Carlo_Solution.ipynb`

Monte Carlo methods learn from complete sampled episodes. They do not
need a transition model and update estimates after observing returns.

The notebook uses Blackjack to demonstrate: - Generating episodes under
a policy. - Estimating state-action values from sampled returns. -
First-visit style prediction/control concepts. - Epsilon-soft action
selection for exploration.

A simple incremental value update is:

\[ Q(s,a)`\leftarrow `{=tex}Q(s,a)+`\alpha[G_t-Q(s,a)]`{=tex}\]

The solution notebook includes episode generation from a Q-table,
epsilon-soft action probabilities, Q updates and a Monte Carlo control
loop.

**Execution flow:** run a policy → collect a full episode → calculate
discounted returns → update visited state-action estimates → improve the
action-selection policy.

### 4.3 Temporal-difference learning

**Files:** `temporal-difference/Temporal_Difference.ipynb`,
`Temporal_Difference_Solution.ipynb`

The notebook uses CliffWalking to compare three TD control algorithms.
Unlike Monte Carlo, TD methods update from a one-step bootstrap target
and do not need to wait for the episode to finish.

**SARSA (on-policy):**

\[ Q(s_t,a_t)`\leftarrow `{=tex}Q(s_t,a_t)+
`\alpha[r_{t+1}+\gamma Q(s_{t+1},a_{t+1})-Q(s_t,a_t)]`{=tex}\]

It learns from the next action actually selected by the current policy.

**Q-learning (off-policy):**

\[ Q(s_t,a_t)`\leftarrow `{=tex}Q(s_t,a_t)+
`\alpha[r_{t+1}+\gamma\max_a Q(s_{t+1},a)-Q(s_t,a_t)]`{=tex}\]

It learns toward the greedy next action even when the behavior policy
explores.

**Expected SARSA** uses the expected next-state action value under the
current policy rather than a sampled next action or a maximum:

\[ Q(s,a)`\leftarrow `{=tex}Q(s,a)+`\alpha[
r+\gamma\sum_{a'}\pi(a'|s')Q(s',a')-Q(s,a)]`{=tex}\]

The solution notebook contains explicit update functions and
epsilon-greedy behavior.

### 4.4 State discretization and tile coding

**Files:** `discretization/`, `tile-coding/`

Many classic tabular methods expect discrete states. Continuous
observations can be mapped to bins.

In `discretization/`, `create_uniform_grid` defines bin boundaries and
`discretize` maps a numeric observation to a discrete index. The
notebook then uses a Q-learning agent over the discretized state
representation.

The limitation is that nearby continuous values can fall into different
bins, while all values inside one bin are treated as equivalent.

Tile coding improves generalization by using several overlapping grids
with different offsets. A state activates one tile in each tiling. The
value estimate can combine the weights of all active tiles:

\[ Q(s,a)=`\sum`{=tex}*{i=1}\^{n}w*{i,`\text{tile}`{=tex}\_i(s),a} \]

This gives nearby states overlapping features instead of a single hard
bin assignment.

**Repository status:** both folders include exercise and solution
notebooks. The exercise notebooks contain implementation prompts; use
the corresponding solution notebook as the reference implementation.

### 4.5 Hill climbing

**File:** `hill-climbing/Hill_Climbing.ipynb`

Hill climbing is a stochastic policy-search method demonstrated with
CartPole.

The notebook defines a parameterized policy. It evaluates the current
policy, perturbs its parameters with noise, and retains a better
candidate when the candidate obtains a higher score. Adaptive noise
scaling changes the perturbation magnitude as the search progresses.

This is a direct policy-parameter search rather than a value-function
method. It is simple but can be sensitive to noisy returns and local
optima.

### 4.6 Cross-Entropy Method (CEM)

**Files:** `cross-entropy/CEM.ipynb`, `cross-entropy/checkpoint.pth`

CEM maintains a distribution over policy parameters. Each iteration: 1.
Samples a population of candidate parameter vectors. 2. Runs each
candidate in the environment. 3. Scores candidates by episode return. 4.
Selects an elite fraction of the population. 5. Updates the sampling
distribution using the elite candidates.

The notebook defines a small neural policy and a `cem` training function
with parameters such as population size, elite fraction, discount factor
and noise scale.

Unlike gradient-based policy optimization, CEM uses selection and
distribution fitting to search the parameter space.

### 4.7 REINFORCE

**File:** `reinforce/REINFORCE.ipynb`

REINFORCE is a Monte Carlo policy-gradient algorithm. The policy network
maps a state to an action distribution. The agent samples actions from
that distribution and stores log probabilities and rewards during an
episode.

After the episode, discounted returns are calculated and used to update
the policy:

\[ `\nabla`{=tex}*`\theta `{=tex}J(`\theta`{=tex})`\approx`{=tex}
`\sum`{=tex}*t
G_t`\nabla`{=tex}*`\theta`{=tex}`\log`{=tex}`\pi`{=tex}*`\theta`{=tex}(a_t\|s_t)
\]

The notebook uses a PyTorch policy network and an optimizer. High-return
actions increase in likelihood; low-return actions have less influence
or are discouraged depending on the loss formulation.

Because the update uses complete returns, REINFORCE has high variance
compared with actor-critic methods.

### 4.8 Deep Q-Network (DQN)

**Files:** `dqn/exercise/`, `dqn/solution/`

DQN combines Q-learning with a neural network. Instead of storing a
separate value for every state-action pair, the network approximates:

\[ Q(s,a;`\theta`{=tex}) \]

The network receives a state and outputs one Q-value per discrete
action.

The exercise and solution agent use the standard DQN components: -
**Local Q-network:** predicts current action values and receives
gradient updates. - **Target Q-network:** provides a more stable
bootstrap target. - **Replay buffer:** stores transitions
((s,a,r,s',done)). - **Random minibatches:** reduce correlation between
consecutive experiences. - **Epsilon-greedy policy:** balances random
exploration with greedy action selection. - **Soft target update:**
slowly copies local-network parameters into the target network.

The target for a sampled transition is:

\[
y=r+`\gamma`{=tex}(1-d)`\max`{=tex}*{a'}Q*{`\text{target}`{=tex}}(s',a')
\]

The local network predicts:

\[ Q\_{`\text{local}`{=tex}}(s,a) \]

The training loss is the mean squared difference between the target and
prediction. The optimizer backpropagates this loss through the local
network. The target network is updated separately.

**Exercise code status:** `dqn/exercise/model.py` contains a TODO
placeholder for the Q-network architecture. `dqn/exercise/dqn_agent.py`
contains a TODO in `Agent.learn` for target calculation and
optimization. The solution versions in `dqn/solution/` provide working
reference code. Do not describe the exercise implementation as complete
until those TODOs are filled and tested.

### 4.9 Deep Deterministic Policy Gradient (DDPG)

**Files:** `ddpg-pendulum/`, `ddpg-bipedal/`

DDPG is an off-policy actor-critic algorithm for continuous action
spaces. It uses four networks:

-   **Actor (local and target):** maps a state to a continuous action.
-   **Critic (local and target):** estimates (Q(s,a)).

The actor's output is scaled to the environment's action range.
Exploration noise is added to the actor action during training.

The replay buffer stores transitions. A minibatch is sampled to train
the critic with a Bellman target:

\[
y=r+`\gamma`{=tex}(1-d)Q\_{`\text{target}`{=tex}}(s',`\mu`{=tex}\_{`\text{target}`{=tex}}(s'))
\]

The critic minimizes the difference between its Q estimate and this
target. The actor is updated to choose actions that the critic evaluates
highly:

\[ `\nabla`{=tex}\_`\theta `{=tex}J`\approx`{=tex}
`\mathbb{E}`{=tex}\[`\nabla`{=tex}*a Q(s,a)\|*{a=`\mu`{=tex}(s)}
`\nabla`{=tex}\_`\theta`{=tex}`\mu`{=tex}(s)\] \]

Target networks are softly updated:

\[ `\theta`{=tex}*{`\text{target}`{=tex}}`\leftarrow`{=tex}
`\tau`{=tex}`\theta`{=tex}*{`\text{local}`{=tex}}+(1-`\tau`{=tex})`\theta`{=tex}\_{`\text{target}`{=tex}}
\]

The shared `ddpg_agent.py` and `model.py` pattern implements the agent
and actor/critic networks. The Pendulum folder includes actor and critic
checkpoint files. The BipedalWalker notebook uses the same algorithmic
family with a different environment and action/state dimensions.

### 4.10 Unity navigation, continuous control and multi-agent projects

These folders primarily contain Unity environment notebooks and project
instructions. They are not self-contained runnable projects in this
archive because the Unity environment binaries are not included.

**Project 1: Navigation --- `p1_navigation/`**

The Banana environment provides a 37-dimensional observation and four
discrete actions: forward, backward, turn left and turn right. Yellow
bananas reward the agent; blue bananas penalize it. The project notebook
examines the Unity environment and provides the project starting point.
`Navigation_Pixels.ipynb` is an optional image-observation variant.

**Project 2: Continuous Control --- `p2_continuous-control/`**

The Reacher environment controls a robotic arm. The observation contains
33 values and the action is a four-dimensional continuous vector. Reward
is earned for keeping the hand near a target. The archive contains
`Continuous_Control.ipynb` and `Crawler.ipynb` project templates. The
environment binary and a complete standalone agent implementation are
not included in this snapshot.

**Project 3: Collaboration and Competition --- `p3_collab-compet/`**

The Tennis environment has two agents with local observations and
continuous actions. The task rewards keeping the ball in play. The
Soccer notebook is an optional multi-agent challenge. Both notebooks are
environment/project templates; the corresponding Unity binaries are not
included.

### 4.11 Taxi lab

**Files:** `lab-taxi/agent.py`, `monitor.py`, `main.py`

This lab separates the agent from the environment interaction loop.

-   `agent.py` defines the agent interface: initialize state, select an
    action and update from a transition.
-   `monitor.py` runs episodes, records rewards and calculates rolling
    average performance.
-   `main.py` launches the interaction experiment.

The intended task is to learn a policy for picking up and dropping off a
passenger in the Taxi environment. The folder README describes a
20,000-episode evaluation and a rolling average over 100 episodes.
Inspect `agent.py` before treating the agent as a finished learning
solution; it is the intended file for implementing the update strategy.

### 4.12 Financial optimal execution with DDPG

**Files:** `finance/DRL.ipynb`, `ddpg_agent.py`, `model.py`, `utils.py`,
`syntheticChrissAlmgren.py`

This project frames the problem of selling a large position over a fixed
time horizon as a sequential decision problem. The objective is to
execute the trade while balancing market impact and price risk.

The simulator in `syntheticChrissAlmgren.py` implements a synthetic
market based on the Almgren-Chriss execution model. Its parameters
include: - Total shares to liquidate. - Starting price. - Trading
horizon and number of trade intervals. - Volatility and bid-ask
spread. - Temporary and permanent market-impact coefficients. -
Risk-aversion parameter (`\lambda`{=tex}).

**State:** the environment constructs an 8-dimensional state from six
recent log returns, normalized remaining time and normalized shares
remaining.

**Action:** a scalar continuous action represents the fraction of
remaining shares to sell at the current step. The environment converts
this fraction into a number of shares and forces liquidation of the
remainder near the end of the horizon.

**Transition:** the simulator evolves the price with random market
noise, applies permanent and temporary market impact, updates shares
remaining and advances the time horizon.

**Reward:** the simulator computes a change in Almgren-Chriss utility
between steps. At completion it records implementation shortfall and
related risk/shortfall quantities.

The DDPG actor selects the continuous trading fraction. The critic
estimates the value of a state-action pair. Replay and target networks
support off-policy learning as described in the DDPG section.

`utils.py` contains helper routines for visualizing trade lists and
trading trajectories. The notebook documents the financial problem,
actor-critic concepts, state/action/reward design and simulation
environment.

**Important status note:** the notebook contains a `Todo` section. Its
presence and the existence of source files do not establish that a
complete training run has been performed or that the learned policy
beats the analytical baseline. The saved checkpoints in other folders
should not be confused with a verified finance result.

------------------------------------------------------------------------

## 5. Code-level components

### Neural networks

The DQN model maps a state vector to discrete action values. The DDPG
actor maps a state vector to a continuous action vector. The DDPG critic
takes state and action information and estimates a scalar Q-value.

The network definitions are in each algorithm's `model.py`. The exact
layer dimensions and activations should be read from those files because
they can differ by project.

### Agent classes

Agent classes coordinate the algorithm: - Select actions for the
environment. - Store transitions in replay memory where applicable. -
Sample training batches. - Compute targets and losses. - Update network
parameters. - Update target networks.

For DQN, the action is discrete and selected from Q-values. For DDPG,
the actor outputs a continuous action and exploration noise is added
during training.

### Replay memory

A replay buffer stores past transitions. Sampling a random batch breaks
the immediate temporal ordering of experience and allows an off-policy
learner to reuse transitions.

### Target networks

Target networks provide slowly changing bootstrap targets. A soft update
interpolates between the current local parameters and target parameters.
This reduces instability from chasing a rapidly moving target.

### Unity ML-Agents support package

The `python/` folder contains a legacy ML-Agents Python package: -
`unityagents/`: environment API and communication. - `unitytrainers/`:
trainer, buffer, model and PPO/behavioral-cloning components. -
`communicator_objects/`: generated protocol message classes. -
`curricula/`: curriculum configuration JSON files. - `tests/`: package
tests. - `learn.py`: command-line entry point that parses training
options and starts `TrainerController`. - `trainer_config.yaml`: trainer
configuration.

This package is infrastructure for communicating with Unity
environments. It is not the same thing as the individual Gym tutorial
agents.

------------------------------------------------------------------------

## 6. How to read and run the repository

There is no single command that runs every folder. Each tutorial uses
its own notebook, environment and dependencies.

Recommended order:

1.  `dynamic-programming/`
2.  `monte-carlo/`
3.  `temporal-difference/`
4.  `discretization/`
5.  `tile-coding/`
6.  `hill-climbing/` and `cross-entropy/`
7.  `reinforce/`
8.  `dqn/`
9.  `ddpg-pendulum/` and `ddpg-bipedal/`
10. Unity projects and the finance project

For an exercise, open the non-solution notebook first. Use the
corresponding solution notebook to compare the algorithm after
attempting the implementation.

Typical notebook launch:

``` bash
jupyter notebook
```

For the Taxi lab, the folder instructions specify:

``` bash
cd lab-taxi
python main.py
```

That command requires a compatible Gym installation and an implemented
agent.

### Environment and dependency compatibility

This is a legacy educational codebase. The original course materials
target older Python, PyTorch, Gym and Unity ML-Agents versions. The
`python/requirements.txt` file includes `tensorflow==1.7.1`, which is
not installable on modern Python versions such as Python 3.14.

Do not install every historical dependency into one modern environment
and assume compatibility. Create isolated environments for individual
projects and pin versions compatible with the notebook or simulator
being used. Gym APIs have changed over time, including reset and step
return values. Unity environment binaries must match the relevant
ML-Agents communication package.

The archive does not include the Unity environment executables. Unity
projects therefore require separately obtaining the correct environment
build before execution.

------------------------------------------------------------------------

## 7. Validation and completion checklist

Use this checklist to track actual implementation and reproducibility. A
checkbox should only be marked after the work has been completed and
verified.

-   [ ] Run the dynamic programming exercise and compare it with its
    solution.
-   [ ] Run Monte Carlo prediction and control.
-   [ ] Run SARSA, Q-learning and Expected SARSA.
-   [ ] Complete and test the discretization exercise.
-   [ ] Complete and test the tile-coding exercise.
-   [ ] Run hill climbing and CEM and record episode/iteration scores.
-   [ ] Run the REINFORCE notebook and record its learning curve.
-   [ ] Complete `dqn/exercise/model.py`.
-   [ ] Complete `Agent.learn` in `dqn/exercise/dqn_agent.py`.
-   [ ] Train and evaluate DQN in a compatible environment.
-   [ ] Run DDPG on Pendulum and record evaluation returns.
-   [ ] Run DDPG on BipedalWalker and record evaluation returns.
-   [ ] Implement and evaluate the Taxi agent.
-   [ ] Obtain matching Unity binaries and complete the Navigation
    project.
-   [ ] Obtain matching Unity binaries and complete the Continuous
    Control project.
-   [ ] Obtain matching Unity binaries and complete the Tennis project.
-   [ ] Complete the finance notebook TODO and compare the learned
    strategy with the analytical Almgren-Chriss schedule.
-   [ ] Record Python and package versions for every reproducible
    experiment.

For each completed experiment, record: - Environment and version. -
State and action dimensions. - Algorithm and hyperparameters. - Number
of episodes or training steps. - Evaluation protocol. - Mean and
variability of evaluation return. - Checkpoint path and random seed.

Do not report a project as solved based only on a saved checkpoint or a
notebook containing training code.

## 8. Limitations and interpretation

-   This repository contains upstream Udacity course material and
    starter templates.
-   Some exercise notebooks intentionally contain TODOs.
-   Some solution notebooks are provided as reference implementations.
-   Unity projects need external simulator binaries.
-   Legacy dependencies may not install on current Python versions.
-   A saved `.pth` file is a model artifact, not proof of reproducible
    performance.
-   Training results depend on environment versions, random seeds and
    hyperparameters.
-   The README describes the code present in this snapshot; update it
    when implementations or validation status change.

## 9. References and attribution

-   [Udacity Deep Reinforcement Learning
    Nanodegree](https://www.udacity.com/course/deep-reinforcement-learning-nanodegree--nd893)
-   [Udacity original
    repository](https://github.com/udacity/deep-reinforcement-learning)
-   [Unity ML-Agents](https://github.com/Unity-Technologies/ml-agents)
-   [Deep Q-Network paper](https://www.nature.com/articles/nature14236)
-   [Deep Deterministic Policy Gradient
    paper](https://arxiv.org/abs/1509.02971)
-   [Proximal Policy Optimization
    paper](https://arxiv.org/abs/1707.06347)
-   [Almgren-Chriss: Optimal Execution of Portfolio
    Transactions](https://doi.org/10.21314/JOR.2001.041)

The original Udacity files remain subject to the license and notices
distributed with this repository. See [`LICENSE`](LICENSE) and preserve
the original attribution when reusing course content.

## 10. Author

**Sarthak Ahluwalia**

-   GitHub:
    [sarthakwalia731-ops](https://github.com/sarthakwalia731-ops)
-   LinkedIn: [Sarthak
    Ahluwalia](https://www.linkedin.com/in/sarthak-ahluwalia-277721380/)
-   Email: <sarthakwalia731@gmail.com>

------------------------------------------------------------------------

*This documentation is intended to evolve with the code. Update
implementation and validation notes whenever an exercise is completed or
an experiment is reproduced.*
