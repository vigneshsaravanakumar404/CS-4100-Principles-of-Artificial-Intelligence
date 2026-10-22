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


# First choice hill climbing with random restarts (when no legal move can improve the score, every shape is undone
# and the search starts over).
#
# Grid representation. The empty cells and the cells of each color are each stored as the bits of one Python int
# (bit y*N + x is cell (x, y)). Finding the neighbors of a whole shape, or which colors every empty cell has left,
# is then a few shifts and ANDs over the whole grid instead of a loop over cells.
#
# Before searching, smallestPalette() works out the fewest colors that can finish the grid (with a backtracking
# check). Every brush covers cells of the same checkerboard parity, so coloring even cells one color and odd cells
# another lets big brushes fit next to each other. The checkerboard colors are the pair that clashes least with the
# starting tiles.
#
# A move is a legal placement (brush, position, planned color) with every covered cell empty and no orthogonal
# neighbor already in that color. Filling cells can only take moves away, so the legal moves are listed once and
# filtered after each placement.
#
# Objective. +1000 per filled cell, -150 per shape, -500 for a color new to the grid, and -2500 per orphan (an
# empty cell that no multi-cell brush can still cover, so it will cost its own 1x1 shape later). A move is only
# taken if it raises the score and forward checking passes (following forced colors never leaves a cell with no
# color).
#
# Variants on plain first choice hill climbing:
# - Random moves come from the biggest brush size that still has untried legal moves. A random cell those moves
#   can reach is picked first, then a random move covering it, usually in the checkerboard color.
# - Moves are drawn without replacement until one improves the score, so once every legal move has been tried the
#   search knows it is at a local maximum and restarts. Each restart halves the orphan penalty and covers the cells
#   the last attempt got stuck on first.
# - Cells that no color can ever fill (all four colors already next to them) are left out, so an unsolvable grid
#   still gets every other cell colored.

import itertools
import sys

sys.setrecursionlimit(10000)

N = len(grid)
FULL = (1 << (N * N)) - 1

leftColumn = 0
rightColumn = 0
for y in range(N):
    leftColumn |= 1 << (y * N)
    rightColumn |= 1 << (y * N + N - 1)
notLeftColumn = FULL ^ leftColumn
notRightColumn = FULL ^ rightColumn

def neighbors(mask):
    """Cells orthogonally next to some cell of mask (shifting bits by 1 or N moves every cell one step at once)"""
    return (((mask << 1) & notLeftColumn) | ((mask >> 1) & notRightColumn) | (mask << N) | (mask >> N)) & FULL

def diagonals(mask):
    """Cells diagonally next to some cell of mask"""
    return ((((mask << (N + 1)) | (mask >> (N - 1))) & notLeftColumn)
            | (((mask << (N - 1)) | (mask >> (N + 1))) & notRightColumn)) & FULL

def countCells(mask):
    """Number of cells in mask"""
    return bin(mask).count("1")

def coverCounts(masks):
    """For every cell, how many of the masks contain it, kept as a binary counter in bit planes. Returns the cells
    contained exactly once, exactly twice, exactly three times, and at least once"""
    bit0 = bit1 = fourPlus = 0
    for mask in masks:
        carry = bit0 & mask
        bit0 ^= mask
        fourPlus |= bit1 & carry
        bit1 ^= carry
    return bit0 & ~bit1 & ~fourPlus, bit1 & ~bit0 & ~fourPlus, bit0 & bit1 & ~fourPlus, bit0 | bit1 | fourPlus

def colorsLeft(empty, colorCells, palette):
    """For each palette color, the empty cells with no neighbor in that color yet"""
    return [empty & ~neighbors(colorCells[color]) for color in palette]

def randomCell(mask):
    """One cell of mask, picked at random"""
    cells = []
    while mask:
        lowest = mask & -mask
        cells.append(lowest)
        mask ^= lowest
    return random.choice(cells)

def colorable(empty, colorCells, palette, steps):
    """Backtracking search that colors the empty cells using only palette colors. Gives up after a step limit"""
    steps[0] += 1
    if steps[0] > 20000:
        return False
    if not empty:
        return True

    options = colorsLeft(empty, colorCells, palette)
    one, two, three, anyLeft = coverCounts(options)
    if empty & ~anyLeft:
        return False

    # branch on a cell with the fewest colors left
    pick = one or two or empty
    cell = pick & -pick
    for color, cells in zip(palette, options):
        if cells & cell:
            colorCells[color] |= cell
            found = colorable(empty ^ cell, colorCells, palette, steps)
            colorCells[color] ^= cell
            if found:
                return True
    return False

def smallestPalette(empty, colorCells):
    """Smallest set of colors that can finish the grid. Only decides how many colors to use, the grid itself is still
    filled by the hill climbing below"""
    startColors = set()
    for color in range(4):
        if colorCells[color]:
            startColors.add(color)

    # the starting colors are already on the grid, and a grid always needs at least 2
    for size in range(max(2, len(startColors)), 4):
        for palette in itertools.combinations(range(4), size):
            if startColors.issubset(palette) and colorable(empty, list(colorCells), palette, [0]):
                return palette
    return (0, 1, 2, 3)

def checkerboardColors(empty, colorCells, palette):
    """Pair of palette colors for even and odd cells that clashes least with the starting tiles"""
    # a clash is an empty cell whose checkerboard color is already on a neighboring starting tile
    bestClashes = None
    for even, odd in itertools.permutations(palette, 2):
        clashes = (countCells(empty & evenCells & neighbors(colorCells[even]))
                   + countCells(empty & ~evenCells & neighbors(colorCells[odd])))
        if bestClashes is None or clashes < bestClashes:
            bestClashes = clashes
            evenColor = even
            oddColor = odd
    return evenColor, oddColor

def forcedColorsOK(empty, colorCells):
    """Forward checking that follows forced colors: a cell with one color left takes it, which can force its
    neighbors too. Returns False if some cell ends up with no colors or two neighbors are forced to the same color"""
    colorCells = list(colorCells)
    while True:
        options = colorsLeft(empty, colorCells, allowedColors)
        one, two, three, anyLeft = coverCounts(options)
        if empty & ~anyLeft:
            return False
        if not one:
            return True
        for color, cells in zip(allowedColors, options):
            forced = cells & one
            if forced:
                if forced & neighbors(forced):
                    return False
                colorCells[color] |= forced
        empty &= ~one

def orphans(empty, colorCells):
    """Empty cells no multi-cell brush can cover. Every brush is a chain of diagonal steps, so these are the cells
    with no diagonal neighbor that can take one of the same colors"""
    result = empty
    for cells in colorsLeft(empty, colorCells, allowedColors):
        result &= ~(cells & diagonals(cells))
    return result

def futureScore(empty, colorCells, orphanWeight):
    """The part of the score that looks ahead, which is minus the orphan penalty"""
    return -orphanWeight * countCells(orphans(empty, colorCells))

def randomMove(legal, tried, focus):
    """Random untried legal move with the biggest brush size left, covering a random cell (cells in focus first).
    Returns None once every legal move has been tried"""
    for size in (4, 3, 2, 1):
        pool = legal[size]
        if tried:
            pool = [move for move in pool if move[8] not in tried]
        if pool:
            break
    else:
        return None

    reachable = 0
    for move in pool:
        reachable |= move[0]
    if reachable & focus:
        # cells an earlier attempt got stuck on go first
        reachable &= focus
    cell = randomCell(reachable)
    options = [move for move in pool if move[0] & cell]

    if random.random() < 0.75:
        checker = [move for move in options if move[6]]
        if checker:
            options = checker
    return random.choice(options)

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

def restart():
    """Undoes every placed shape so the search can start over"""
    shapePos, currentShapeIndex, currentColorIndex, grid, placedShapes, done = game.execute('export')
    while len(placedShapes) > 0:
        shapePos, currentShapeIndex, currentColorIndex, grid, placedShapes, done = game.execute('undo')

def legalMoves(empty, colorCells):
    """Every legal move on the given grid, grouped by brush size. A move is
    (cells, neighbor cells, shape index, x, y, color, is checkerboard color, size, id)"""
    moves = {1: [], 2: [], 3: [], 4: []}
    moveId = 0
    for shapeIdx, shape in enumerate(game.shapes):
        rows = shape.tolist()
        shapeCells = 0
        for i in range(len(rows)):
            for j in range(len(rows[i])):
                if rows[i][j]:
                    shapeCells |= 1 << (i * N + j)
        size = countCells(shapeCells)

        for y in range(N - len(rows) + 1):
            for x in range(N - len(rows[0]) + 1):
                cells = shapeCells << (y * N + x)
                if cells & ~empty:
                    continue
                around = neighbors(cells)
                checker = evenColor if cells & evenCells else oddColor
                for color in allowedColors:
                    if not (around & colorCells[color]):
                        moves[size].append((cells, around, shapeIdx, x, y, color, color == checker, size, moveId))
                        moveId += 1
    return moves

def hillClimb():
    """First choice hill climbing from the starting grid until every fillable cell is colored"""
    startLegal = legalMoves(startEmpty, startCells)
    orphanWeight = 2500
    safe = True
    restarts = 0

    empty = startEmpty
    colorCells = list(startCells)
    legal = {size: list(moves) for size, moves in startLegal.items()}
    tried = set()
    current = futureScore(empty, colorCells, orphanWeight)
    focus = 0

    while empty:
        move = randomMove(legal, tried, focus)

        if move is None:
            # every legal move was tried and none improves the score
            if not safe:
                break
            restarts += 1
            focus |= empty
            if restarts > 30:
                # the grid is likely unsolvable, so drop the lookahead and just fill what can be filled
                safe = False
                orphanWeight = 0
            else:
                orphanWeight //= 2
            restart()
            empty = startEmpty
            colorCells = list(startCells)
            legal = {size: list(moves) for size, moves in startLegal.items()}
            tried = set()
            current = futureScore(empty, colorCells, orphanWeight)
            continue

        cells, around, shapeIdx, x, y, color, isChecker, size, moveId = move
        newCells = list(colorCells)
        newCells[color] |= cells
        newEmpty = empty ^ cells
        new = futureScore(newEmpty, newCells, orphanWeight)

        change = 1000 * size - 150 + new - current
        if not colorCells[color]:
            change -= 500

        # take the move only if it improves the score (forward checking only runs when it would be taken)
        if change > 0 and (not safe or forcedColorsOK(newEmpty, newCells)):
            placeShape(shapeIdx, (x, y), color)
            empty = newEmpty
            colorCells = newCells
            current = new
            for s in legal:
                legal[s] = [m for m in legal[s] if not (m[0] & cells) and not (m[5] == color and m[1] & cells)]
            tried = set()
        else:
            tried.add(moveId)

# read the starting grid into bit masks
startEmpty = 0
startCells = [0, 0, 0, 0]
for i, value in enumerate(grid.ravel().tolist()):
    if value == -1:
        startEmpty |= 1 << i
    else:
        startCells[value] |= 1 << i

evenCells = 0
for i in range(N * N):
    if (i // N + i % N) % 2 == 0:
        evenCells |= 1 << i

# cells with all four colors next to them can never be filled
deadCells = startEmpty
for color in range(4):
    deadCells &= neighbors(startCells[color])
startEmpty &= ~deadCells

allowedColors = smallestPalette(startEmpty, startCells)
evenColor, oddColor = checkerboardColors(startEmpty, startCells, allowedColors)

hillClimb()
shapePos, currentShapeIndex, currentColorIndex, grid, placedShapes, done = game.execute('export')





########################################

# Do not modify any of the code below. 

########################################

end=time.time()

np.savetxt('grid.txt', grid, fmt="%d")
with open("shapes.txt", "w") as outfile:
    outfile.write(str(placedShapes))
with open("time.txt", "w") as outfile:
    outfile.write(str(end-start))
