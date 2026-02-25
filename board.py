import numpy as np

class TicTacToe:
    def __init__(self):
        self.board = np.zeros((3, 3))

    def reset(self):
        """Clears the board for a new training episode."""
        self.board = np.zeros((3, 3))
        return self.get_state()

    def get_state(self):
        """
        Converts the 3x3 array into a string.
        Q-Tables (dictionaries) cannot use arrays as keys, 
        so we turn it into a flat string like '0.00.01.0...'
        """
        return str(self.board.reshape(9))

    def get_empty_cells(self):
        # Returns a list of (row, col) tuples for all 0s on the board
        return [tuple(pos) for pos in np.argwhere(self.board == 0)]

    def make_move(self, x, y, player):
        self.board[x, y] = player

    def check_winner(self):
        # Check rows and columns
        for i in range(3):
            if abs(sum(self.board[i, :])) == 3: return self.board[i, 0]
            if abs(sum(self.board[:, i])) == 3: return self.board[0, i]
        
        # Check diagonals
        diag1 = self.board[0,0] + self.board[1,1] + self.board[2,2]
        diag2 = self.board[0,2] + self.board[1,1] + self.board[2,0]
        
        if abs(diag1) == 3: return self.board[1, 1]
        if abs(diag2) == 3: return self.board[1, 1]
        
        # Check for Draw
        if len(self.get_empty_cells()) == 0:
            return 0 # 0 represents a draw
        
        return None # Game is still active
    
    def print_board(self):
        # A simple visualizer for your main.py
        chars = {1: 'X', -1: 'O', 0: ' '}
        print("-------------")
        for row in self.board:
            print("| " + " | ".join([chars[x] for x in row]) + " |")
            print("-------------")