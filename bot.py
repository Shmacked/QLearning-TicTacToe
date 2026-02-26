import numpy as np
import pickle

class QLearner:
    def __init__(self, alpha=0.5, res_factor=0.99, epsilon=0.1):
        self.q_table = {} # The "Brain"
        self.alpha = alpha
        self.res_factor = res_factor
        self.epsilon = epsilon # Exploration rate

    def get_q_value(self, state, action):
        return self.q_table.get((state, action), 0.0)

    def choose_action(self, state, available_moves):
        # Epsilon-greedy strategy: explore vs exploit
        if np.random.uniform(0, 1) < self.epsilon:
            return available_moves[np.random.choice(len(available_moves))]
        
        # Find move with highest Q-value
        qs = [self.get_q_value(state, a) for a in available_moves]
        max_q = max(qs)
        return available_moves[qs.index(max_q)]

    def learn(self, state, action, reward, next_state, next_moves):
        # If reward is None (game still going), treat it as 0
        if reward is None:
            reward = 0
            
        old_q = self.get_q_value(state, action)
        
        # Get the best possible future reward
        if not next_moves:
            next_max_q = 0
        else:
            next_max_q = max([self.get_q_value(next_state, a) for a in next_moves], default=0)
        
        # Now the math is safe from NoneType errors
        new_q = old_q + self.alpha * (reward + self.res_factor * next_max_q - old_q)
        self.q_table[(state, action)] = new_q
