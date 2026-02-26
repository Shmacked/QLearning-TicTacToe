import board
import bot
import os
import pickle

def main():
    game = board.TicTacToe()
    ai = bot.QLearner(epsilon=0) # Epsilon 0 = No more guessing, just use the brain

    # LOAD THE BRAIN
    if os.path.exists("brain-200K.pkl"):
        with open("brain-200K.pkl", "rb") as f:
            ai.q_table = pickle.load(f)
        print("Brain loaded! Prepare to lose.")
    else:
        print("No brain found. AI will play randomly. Run training.py first!")
    
    # Optional: Load the brain if you've already trained it
    # ai.q_table = pickle.load(open("brain.pkl", "rb"))

    while True:
        game.print_board()
        state = str(game.board.reshape(9)) # Convert 2D board to a string key for the Q-Table
        
        # --- AI TURN (Player 1) ---
        print("\nAI is thinking...")
        moves = game.get_empty_cells()
        action = ai.choose_action(state, moves)
        game.make_move(action[0], action[1], 1)
        
        if game.check_winner() is not None:
            game.print_board()
            print("Game Over!")
            break

        # --- HUMAN TURN (Player -1) ---
        game.print_board()
        row = int(input("Enter row (0-2): "))
        col = int(input("Enter col (0-2): "))
        game.make_move(row, col, -1)

        if game.check_winner() is not None:
            game.print_board()
            print("Game Over!")
            break

if __name__ == "__main__":
    main()