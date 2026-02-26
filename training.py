import board
import bot
import pickle
import time


def train(episodes=200000):
    game = board.TicTacToe()
    # One brain to rule them all
    master_bot = bot.QLearner()
    padding_width = len(str(episodes))
    round_to = 5
    max_epsilon = 0.5

    start_time = time.time()

    for i in range(episodes):
        # Your epsilon logic (0.01 -> 0.5 -> 0.01)
        epsilon = abs(abs((i / (episodes - 1) ) * 0.98 + 0.01 - 0.5) - 0.5)
        # epsilon = (i / (episodes - 1)) * (-max_epsilon + 0.01) + max_epsilon
        master_bot.epsilon = round(epsilon, round_to)
        
        game.reset()
        
        # Track history for each seat (Player 1 and Player -1)
        last_state = {1: None, -1: None}
        last_action = {1: None, -1: None}
        
        current_player = 1 
        
        while True:
            # 1. Get raw numeric board and flip perspective
            # Bot always sees its own pieces as 1 and opponent as -1
            raw_board = game.board.flatten() 
            perspective_board = raw_board * current_player
            
            # 2. Convert to TUPLE for the Q-Table key (immutable and hashable)
            state_key = tuple(perspective_board)
            
            # 3. Choose action
            available_moves = game.get_empty_cells()
            action = master_bot.choose_action(state_key, available_moves)
            
            # 4. Execute move in the actual game
            game.make_move(action[0], action[1], current_player)
            winner = game.check_winner()

            # 5. Reward the OPPONENT for the move just made
            # (If I just moved and didn't win, did I leave a move that let them win?)
            opponent = -current_player
            if last_state[opponent] is not None:
                # If current player won, opponent gets -1. If draw, 0.5. Otherwise 0.
                opp_reward = -1 if winner == current_player else 0.5 if winner == 0 else 0
                master_bot.learn(last_state[opponent], last_action[opponent], opp_reward, state_key, available_moves)

            # 6. Reward the CURRENT player if the game is over
            if winner is not None:
                reward = 1 if winner == current_player else 0.5 if winner == 0 else -1
                master_bot.learn(state_key, action, reward, "game_over", [])
                break
            
            # 7. Save state/action to reward it after the opponent's next turn
            last_state[current_player] = state_key
            last_action[current_player] = action
            
            # 8. Switch turns
            current_player *= -1
        
        if i % 10_000 == 0:
            print(f"Episode {i:0{padding_width}d} | Epsilon: {master_bot.epsilon:.{round_to}f}")

    print(f"Episode {i:0{padding_width}d} | Epsilon: {master_bot.epsilon:.{round_to}f}")
    end_time = time.time()
    print(f"Training completed in {end_time - start_time:.2f} seconds")

    # Save the master brain
    with open("brain-400K.pkl", "wb") as f:
        pickle.dump(master_bot.q_table, f)
    print("Training complete! brain-400K.pkl created.")

if __name__ == "__main__":
    train(episodes=400_000)