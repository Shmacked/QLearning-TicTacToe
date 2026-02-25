import numpy as np

class TicTacToe:
    def __init__(self):
        self.board = np.zeros((3, 3)) # 0 = empty, 1 = AI, -1 = Human
        
    def get_empty_cells(self):
        return [tuple(i) for i in np.argwhere(self.board == 0)]

    def make_move(self, x, y, player):
        if self.board[x, y] == 0:
            self.board[x, y] = player
            return True
        return False

    def check_winner(self):
        # Check rows, cols, and diagonals for a win
        for i in range(3):
            if abs(sum(self.board[i, :])) == 3: return self.board[i, 0]
            if abs(sum(self.board[:, i])) == 3: return self.board[0, i]
        if abs(np.trace(self.board)) == 3: return self.board[1, 1]
        if abs(np.trace(np.fliplr(self.board))) == 3: return self.board[1, 1]
        if len(self.get_empty_cells()) == 0: return 0 # Draw
        return None # Game still going