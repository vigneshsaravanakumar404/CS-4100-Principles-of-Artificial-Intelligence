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

game = ShapePlacementGrid(GUI=False, render_delay_sec=0.5, gs=6, num_colored_boxes=5)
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


# First choice hill climbing with random restarts (when no 1x1 move can improve the score, every shape is undone and
# the search starts over).
#
# Before searching, planColors() works out the fewest colors that can finish the grid (with a backtracking
# check). Every brush covers cells of the same checkerboard parity, so coloring even cells one color and odd cells
# another lets big brushes fit next to each other. The checkerboard colors are the pair that clashes least with the
# starting tiles.
#
# Variants on plain first choice hill climbing:
# - Random moves favor the checkerboard color of the cell they cover, and only try 4-cell brushes at first. Smaller
#   brushes are allowed as failed tries pile up.
# - Only the planned colors are used, and forward checking only counts planned colors.

import itertools
import sys

sys.setrecursionlimit(10000)

DIRECTIONS = [(1, 0), (-1, 0), (0, 1), (0, -1)]

def neighbors(g, x, y):
    """Orthogonal neighbors of cell (x, y) that are inside the grid"""
    result = []
    for dx, dy in DIRECTIONS:
        nx = x + dx
        ny = y + dy
        if 0 <= nx < len(g) and 0 <= ny < len(g):
            result.append((nx, ny))
    return result

def domain(g, x, y, palette):
    """Palette colors that no neighbor of cell (x, y) has"""
    usedColors = set()
    for nx, ny in neighbors(g, x, y):
        usedColors.add(g[ny, nx])

    colors = []
    for color in palette:
        if color not in usedColors:
            colors.append(color)
    return colors

def cellPenalty(g, x, y):
    """Future safety penalty for one cell: 0 if filled, otherwise based on how many colors it has left"""
    if g[y, x] != -1:
        return 0

    colors = domain(g, x, y, allowedColors)
    if len(colors) == 0:
        # forward checking: this cell can never be colored
        return np.inf
    elif len(colors) == 1:
        return 300
    elif len(colors) == 2:
        return 50
    else:
        return 0

def forcedColorsOK(g):
    """Forward checking that follows forced colors: a cell with one color left takes that color away from its empty
    neighbors, which can force them too. Returns False if some cell ends up with no colors"""
    colorsLeft = {}
    forced = []
    for y in range(len(g)):
        for x in range(len(g)):
            if g[y, x] == -1:
                colors = set(domain(g, x, y, allowedColors))
                if len(colors) == 0:
                    return False
                if len(colors) == 1:
                    forced.append((x, y))
                colorsLeft[(x, y)] = colors

    while len(forced) > 0:
        x, y = forced.pop()
        color = list(colorsLeft[(x, y)])[0]
        for neighbor in neighbors(g, x, y):
            if neighbor not in colorsLeft or color not in colorsLeft[neighbor]:
                continue

            colorsLeft[neighbor].remove(color)
            if len(colorsLeft[neighbor]) == 0:
                return False
            if len(colorsLeft[neighbor]) == 1:
                forced.append(neighbor)
    return True

def scoreChange(g, newGrid, cells, color):
    """Change in score from placing one shape (+1000 per cell, -150 per shape, -500 for a color new to the grid, minus
    the change in future safety penalty), looking only at the placed cells and their neighbors"""
    affected = set(cells)
    for x, y in cells:
        affected.update(neighbors(g, x, y))

    oldPenalty = 0
    newPenalty = 0
    for x, y in affected:
        oldPenalty += cellPenalty(g, x, y)
        newPenalty += cellPenalty(newGrid, x, y)

    change = 1000 * len(cells)
    change -= 150
    if color not in g:
        change -= 500
    change -= newPenalty - oldPenalty

    # only worth the slower check if the move would be taken
    if change > 0 and not forcedColorsOK(newGrid):
        return -np.inf
    return change

def moveValue(g, shapeIdx, pos, color):
    """Change in score from a move, or -inf if the move is illegal"""
    result = tryMove(g, shapeIdx, pos, color)
    if result is None:
        return -np.inf
    newGrid, cells = result
    return scoreChange(g, newGrid, cells, color)

def randomMove(g, minSize):
    """Picks a random shape with at least minSize cells, positioned so it covers a random empty cell. The color is
    usually the checkerboard color of that cell, otherwise a random planned color"""
    emptyYs, emptyXs = np.where(g == -1)
    k = random.randint(0, len(emptyXs) - 1)
    emptyX = emptyXs[k]
    emptyY = emptyYs[k]

    bigEnough = []
    for i in range(len(game.shapes)):
        if game.shapes[i].sum() >= minSize:
            bigEnough.append(i)
    shapeIdx = random.choice(bigEnough)

    shape = game.shapes[shapeIdx]
    shapeYs, shapeXs = np.where(shape == 1)
    k = random.randint(0, len(shapeXs) - 1)

    # line up that cell of the shape with the empty cell
    pos = [int(emptyX - shapeXs[k]), int(emptyY - shapeYs[k])]

    if random.random() < 0.75:
        color = checkerboardColor(emptyX, emptyY, evenColor, oddColor)
    else:
        color = random.choice(allowedColors)
    return shapeIdx, pos, color

def tryMove(g, shapeIdx, pos, color):
    """Returns the grid after the move and the cells it fills, or None if the move is illegal"""
    if pos[0] < 0 or pos[1] < 0:
        return None

    shape = game.shapes[shapeIdx]
    if not game.canPlace(g, shape, pos):
        return None

    newGrid = g.copy()
    cells = []
    for i in range(len(shape)):
        for j in range(len(shape[i])):
            if not shape[i][j]:
                continue

            x = pos[0] + j
            y = pos[1] + i
            for nx, ny in neighbors(g, x, y):
                if g[ny, nx] == color:
                    # neighbor already has this color
                    return None

            newGrid[y, x] = color
            cells.append((x, y))
    return newGrid, cells

def placeShape(shapeIdx, pos, color):
    """Moves the brush to pos with the given shape and color, then places it, all through execute()"""
    shapePos, currentShapeIndex, currentColorIndex, grid, placedShapes, done = game.execute('export')

    while currentShapeIndex != shapeIdx:
        shapePos, currentShapeIndex, currentColorIndex, grid, placedShapes, done = game.execute('switchshape')

    while currentColorIndex != color:
        shapePos, currentShapeIndex, currentColorIndex, grid, placedShapes, done = game.execute('switchcolor')

    # shapePos is the game's own list, so it updates as the brush moves
    while shapePos[0] < pos[0]:
        game.execute('right')
    while shapePos[0] > pos[0]:
        game.execute('left')
    while shapePos[1] < pos[1]:
        game.execute('down')
    while shapePos[1] > pos[1]:
        game.execute('up')

    shapePos, currentShapeIndex, currentColorIndex, grid, placedShapes, done = game.execute('place')
    return done

def hasImprovingMove(g):
    """True if some 1x1 move would still improve the score, meaning the search is not at a local maximum yet"""
    for y in range(len(g)):
        for x in range(len(g)):
            if g[y, x] != -1:
                continue

            for color in allowedColors:
                if moveValue(g, 0, [x, y], color) > 0:
                    return True
    return False

def restart():
    """Undoes every placed shape so the search can start over"""
    shapePos, currentShapeIndex, currentColorIndex, grid, placedShapes, done = game.execute('export')
    while len(placedShapes) > 0:
        shapePos, currentShapeIndex, currentColorIndex, grid, placedShapes, done = game.execute('undo')

def checkerboardColor(x, y, even, odd):
    """Color of cell (x, y) in the checkerboard pattern with even on even cells and odd on odd cells"""
    if (x + y) % 2 == 0:
        return even
    else:
        return odd

def search(filled, palette, steps):
    """Backtracking search that colors the empty cells of filled using only palette colors. Gives up after a step limit"""
    steps[0] += 1
    if steps[0] > 20000:
        return False

    # pick the empty cell with the fewest options
    bestCell = None
    bestOptions = None
    for y in range(len(filled)):
        for x in range(len(filled)):
            if filled[y, x] != -1:
                continue

            options = domain(filled, x, y, palette)
            if len(options) == 0:
                return False
            if bestOptions is None or len(options) < len(bestOptions):
                bestCell = (x, y)
                bestOptions = options

    if bestCell is None:
        # every cell is colored
        return True

    x, y = bestCell
    for color in bestOptions:
        filled[y, x] = color
        if search(filled, palette, steps):
            return True
    filled[y, x] = -1
    return False

def countClashes(g, even, odd):
    """Number of empty cells whose checkerboard color is already on a neighboring starting tile"""
    clashes = 0
    for y in range(len(g)):
        for x in range(len(g)):
            if g[y, x] != -1:
                continue

            color = checkerboardColor(x, y, even, odd)
            for nx, ny in neighbors(g, x, y):
                if g[ny, nx] == color:
                    clashes += 1
                    break
    return clashes

def smallestPalette(g):
    """Smallest set of colors that can finish the grid. Only decides how many colors to use, the grid itself is still
    filled by the hill climbing below"""
    startColors = set()
    for row in g:
        for cell in row:
            if cell != -1:
                startColors.add(int(cell))

    # the starting colors are already on the grid, and a grid always needs at least 2
    fewest = max(2, len(startColors))
    for size in range(fewest, 4):
        for palette in itertools.combinations(range(4), size):
            if startColors.issubset(palette) and search(g.copy(), palette, [0]):
                return palette
    return (0, 1, 2, 3)

def planColors(g):
    """Finds the smallest set of colors that can finish the grid, and the checkerboard colors with the fewest clashes"""
    palette = smallestPalette(g)

    bestClashes = None
    for even, odd in itertools.permutations(palette, 2):
        clashes = countClashes(g, even, odd)
        if bestClashes is None or clashes < bestClashes:
            bestClashes = clashes
            evenColor = even
            oddColor = odd

    return palette, evenColor, oddColor

allowedColors, evenColor, oddColor = planColors(grid)

fails = 0

while not done:
    # only big brushes at first, smaller ones as failed tries pile up
    minSize = max(1, 4 - fails // 200)
    shapeIdx, pos, color = randomMove(grid, minSize)

    # take the move only if it is legal and improves the score
    if moveValue(grid, shapeIdx, pos, color) > 0:
        done = placeShape(shapeIdx, pos, color)
        fails = 0
    else:
        fails += 1

    # many failed tries in a row
    if fails > 1000:
        if hasImprovingMove(grid):
            # not stuck yet, keep trying with every brush size
            fails = 600
        else:
            # stuck at a local maximum, start over
            restart()
            fails = 0



########################################

# Do not modify any of the code below. 

########################################

end=time.time()

np.savetxt('grid.txt', grid, fmt="%d")
with open("shapes.txt", "w") as outfile:
    outfile.write(str(placedShapes))
with open("time.txt", "w") as outfile:
    outfile.write(str(end-start))
