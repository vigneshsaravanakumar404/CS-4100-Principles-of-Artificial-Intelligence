import time
import numpy as np
from gridgame import *

##############################################################################################################################

# You can visualize what your code is doing by setting the GUI argument in the following line to true.
# The render_delay_sec argument allows you to slow down the animation, to be able to see each step more clearly.

# For your final submission, please set the GUI option to False.

# The gs argument controls the grid size. You should experiment with various sizes to ensure your code generalizes.
# Please do not modify or remove lines 18 and 19.

##############################################################################################################################

game = ShapePlacementGrid(GUI=True, render_delay_sec=0.5, gs=6, num_colored_boxes=5)
shapePos, currentShapeIndex, currentColorIndex, grid, placedShapes, done = game.execute('export')
np.savetxt('initial_grid.txt', grid, fmt="%d")

##############################################################################################################################

# Initialization

# shapePos is the current position of the brush.

# currentShapeIndex is the index of the current brush type being placed (order specified in gridgame.py, and assignment instructions).

# currentColorIndex is the index of the current color being placed (order specified in gridgame.py, and assignment instructions).

# grid represents the current state of the board. 
    
    # -1 indicates an empty cell
    # 0 indicates a cell colored in the first color (indigo by default)
    # 1 indicates a cell colored in the second color (taupe by default)
    # 2 indicates a cell colored in the third color (veridian by default)
    # 3 indicates a cell colored in the fourth color (peach by default)

# placedShapes is a list of shapes that have currently been placed on the board.
    
    # Each shape is represented as a list containing three elements: a) the brush type (number between 0-8), 
    # b) the location of the shape (coordinates of top-left cell of the shape) and c) color of the shape (number between 0-3)

    # For instance [0, (0,0), 2] represents a shape spanning a single cell in the color 2=veridian, placed at the top left cell in the grid.

# done is a Boolean that represents whether coloring constraints are satisfied. Updated by the gridgames.py file.

##############################################################################################################################

shapePos, currentShapeIndex, currentColorIndex, grid, placedShapes, done = game.execute('export')

print(shapePos, currentShapeIndex, currentColorIndex, grid, placedShapes, done)


####################################################
# Timing your code's execution for the leaderboard.
####################################################

start = time.time()  # <- do not modify this.



##########################################
# Write all your code in the area below. 
##########################################

def execute_random_move():
    '''Randomly selects a brush, a color, and an unfilled square, and executes the move if possible
    If the move is impossible (e.g. the brush covers already filled squares), this does nothing
    Note: this does NOT check that the move will produce a legal coloring'''
    shapePos, currentShapeIndex, currentColorIndex, grid, placedShapes, done = game.execute('export')
    '''for _ in range(random.randint(0, 3)):
        game.execute('switchcolor')
    for _ in range(random.randint(0, 8)):
        game.execute('switchshape')'''
    
    if -1 not in grid: #no open squares to fill
        return
    newPos = [random.randint(0, len(grid)-1), random.randint(0, len(grid)-1)]
    while grid[newPos[1]][newPos[0]] != -1: #keep choosing a  new position until one is empty
        newPos = [random.randint(0, len(grid)-1), random.randint(0, len(grid)-1)]

    if shapePos[0] < newPos[0]:
        for _ in range(newPos[0] - shapePos[0]):
            game.execute('right')
    elif shapePos[0] > newPos[0]:
        for _ in range(shapePos[0] - newPos[0]):
            game.execute('left')
    if shapePos[1] < newPos[1]:
        for _ in range(newPos[1] - shapePos[1]):
            game.execute('down')
    elif shapePos[1] > newPos[1]:
        for _ in range(shapePos[1] - newPos[1]):
            game.execute('up')

    game.execute('place')

while -1 in grid:
    execute_random_move()

'''

YOUR CODE HERE


'''



########################################

# Do not modify any of the code below. 

########################################

end=time.time()

np.savetxt('grid.txt', grid, fmt="%d")
with open("shapes.txt", "w") as outfile:
    outfile.write(str(placedShapes))
with open("time.txt", "w") as outfile:
    outfile.write(str(end-start))
