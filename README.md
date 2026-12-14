# CS 4100: Principles of Artificial Intelligence

<div align="center">
  <img src="assets/banner.png" width="500" style="background-color: white;">
  <br><br>
  <h2>Principles of Artificial Intelligence</h2>
  <p><strong>4 Credit Hours | Khoury College of Computer Science</strong></p>

  ![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)
  ![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)
  ![NumPy](https://img.shields.io/badge/NumPy-013243?logo=numpy&logoColor=white)
  ![LaTeX](https://img.shields.io/badge/LaTeX-008080?logo=latex&logoColor=white)
</div>

## 📚 Course Overview

**CS 4100** introduces the fundamental problems, theories, and algorithms of the artificial intelligence field. Explores the full breadth of the field, from classical methods to modern, datacentric approaches. Highlights the applications of logic, probability, and continuous mathematics to represent and solve problems in the artificial intelligence domain such as heuristic search, decision making under uncertainty, and machine learning. Includes written and programming assignments. Offers students an opportunity to apply concepts and algorithms from the course to artificial intelligence problems.

## 📋 Course Details

| Category                    | Information |
| :-------------------------- | :---------- |
| **Semester**                | Fall 2026 |
| **Instructor**              | Rose Sloan |
| **Grade Earned**            | [In progress](GRADES.md) |
| **Languages / Tools**       | Python (NumPy, PyTorch, Gymnasium, python-chess), Jupyter, LaTeX |
| **Textbook**                | *Artificial Intelligence: A Modern Approach*, 4th ed. (Russell & Norvig) |

## ⭐ Highlights

- [**Chess engine (final project)**](Projects/P01-chess-engine/): negamax with alpha-beta, iterative deepening, move ordering, quiescence search and a transposition table, with evaluation weights tuned by a genetic algorithm on Magnus Carlsen's games; about 1576 Elo against Stockfish.
- [**Shape placement with local search (PA1)**](Homeworks/HW01-shape-placement/): first-choice hill climbing with random restarts on a bitboard grid, a checkerboard coloring heuristic and forward checking.
- [**Q-learning agent (PA2)**](Homeworks/HW02-q-learning/): tabular Q-learning with epsilon-greedy exploration in a Gymnasium castle-escape environment, with a results write-up.
- [**Neural networks on CIFAR-10 (PA3)**](Homeworks/HW3/): MLP and CNN classifiers in PyTorch, compared across seeds.
- [**Midterm cheat sheet**](Notes/midterm-cheatsheet/cheatsheet.pdf): one-page LaTeX summary of search, CSPs, games and probability.

## 🏛️ Repository Structure

| Folder | Contents |
| :----- | :------- |
| [`Syllabus/`](Syllabus/) | Syllabus PDF, AI-policy update, schedule and readings, office hours |
| [`Lectures/`](Lectures/) | All 19 lecture slide decks with a topic index |
| [`Notes/`](Notes/) | My midterm cheat sheet and study guide |
| [`Homeworks/`](Homeworks/) | Homework 0 and Programming Assignments 1-3 (handouts and my solutions) |
| [`Labs/`](Labs/) | Lab notebooks 1-3 |
| [`Projects/`](Projects/) | Final project: chess engine, with proposal, literature review, progress reports and final paper |
| [`Exams/`](Exams/) | Midterm and final exam prep material |
| [`tools/`](tools/) | `make_grades.py`, which renders [GRADES.md](GRADES.md) from `grades.csv` |
| `assets/` | README images |

## 📝 Assignments

| Item | Topic | Score |
| :--- | :---- | :---- |
| [Homework 0](Homeworks/HW00-intro-to-ai/) | Intro survey, the Turing test | [5/5](GRADES.md) |
| [Lab 1](Labs/LAB01-intro-python/) | Python and NumPy | [25/25](GRADES.md) |
| [Programming Assignment 1](Homeworks/HW01-shape-placement/) | Local search, constraint satisfaction | [50/50](GRADES.md) |
| [Midterm](Exams/Midterm/) | Search, CSPs, games, probability | [42/50](GRADES.md) |
| [Lab 2](Labs/LAB02-gymnasium/) | Gymnasium environments | [25/25](GRADES.md) |
| [Programming Assignment 2](Homeworks/HW02-q-learning/) | Reinforcement learning, Q-learning | [48/50](GRADES.md) |
| [Lab 3](Labs/LAB03-pytorch/) | PyTorch basics | [pending](GRADES.md) |
| [Programming Assignment 3](Homeworks/HW3/) | Neural networks, CIFAR-10 | [pending](GRADES.md) |
| [Final Project](Projects/P01-chess-engine/) | Chess engine: game search, genetic algorithms | [see GRADES.md](GRADES.md) |
| [Final Exam](Exams/Final/) | Cumulative | [pending](GRADES.md) |

## ⚙️ Setup

`pip install -r requirements.txt` covers PA1, PA2, the labs and the final project. PA3 and Lab 3 also need PyTorch and torchvision.

---

<div align="center">
  <p><em>© Vignesh Saravanakumar 2026 | Northeastern University</em></p>
</div>
