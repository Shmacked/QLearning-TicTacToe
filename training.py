import board
import bot
import pickle

def train(episodes=100000):
    game = board.TicTacToe()
    p1 = bot.QLearner() 
    p2 = bot.QLearner() 

    for i in range(episodes):
        game.reset()
        p1_last_state, p1_last_action = None, None
        p2_last_state, p2_last_action = None, None
        
        while True:
            # --- PLAYER 1'S TURN ---
            state = game.get_state()
            action = p1.choose_action(state, game.get_empty_cells())
            game.make_move(action[0], action[1], 1)
            
            winner = game.check_winner()
            
            # P2 learns from P1's move (If P1 wins, P2 gets a negative reward)
            if p2_last_state:
                p2_reward = -1 if winner == 1 else 0.5 if winner == 0 else 0
                p2.learn(p2_last_state, p2_last_action, p2_reward, state, game.get_empty_cells())

            if winner is not None:
                p1_reward = 1 if winner == 1 else 0.5 if winner == 0 else -1
                p1.learn(state, action, p1_reward, "game_over", [])
                break
            
            p1_last_state, p1_last_action = state, action

            # --- PLAYER 2'S TURN ---
            state = game.get_state()
            action = p2.choose_action(state, game.get_empty_cells())
            game.make_move(action[0], action[1], -1)

            winner = game.check_winner()

            # P1 learns from P2's move
            if p1_last_state:
                p1_reward = -1 if winner == -1 else 0.5 if winner == 0 else 0
                p1.learn(p1_last_state, p1_last_action, p1_reward, state, game.get_empty_cells())

            if winner is not None:
                p2_reward = 1 if winner == -1 else 0.5 if winner == 0 else -1
                p2.learn(state, action, p2_reward, "game_over", [])
                break
            
            p2_last_state, p2_last_action = state, action
        
        if i % 10000 == 0:
            print(f"Training episode {i}...")

    with open("brain.pkl", "wb") as f:
        pickle.dump(p1.q_table, f)
    print("Training complete! brain.pkl created.")

if __name__ == "__main__":
    train()