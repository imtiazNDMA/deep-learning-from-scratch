<div align="center">

# Deep Learning from Scratch

### What actually happens inside a neural network?

*Build, train, evaluate and debug a neural network with nothing but NumPy.<br>Then rebuild it in PyTorch and see that it was the same thing all along.*

![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-2.2-013243?logo=numpy&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.9_CPU-EE4C2C?logo=pytorch&logoColor=white)
![Jupyter](https://img.shields.io/badge/JupyterLab-4.4-F37626?logo=jupyter&logoColor=white)
![Notebooks](https://img.shields.io/badge/notebooks-17-6f42c1)
![Runs on](https://img.shields.io/badge/runs_on-CPU_only-success)
![License](https://img.shields.io/badge/license-MIT-blue)

[Quick start](#quick-start) ·
[Course map](#course-map) ·
[What makes it different](#what-makes-it-different) ·
[Using the notebooks](#using-the-notebooks) ·
[Repository layout](#repository-layout)

<br>

<img src="docs/images/hero.png" alt="A 2-3-1 neural network, the decision boundary it learned, and its training curves" width="100%">

</div>

---

## The idea

One question drives the whole course:

> **Can a machine learn which room conditions are comfortable, *without being told the rule*?**

Every notebook follows this single problem, from raw temperature and humidity readings to a trained network drawing its own decision boundary. You never meet a concept in isolation. You meet it because the previous step ran into a wall.

Nothing hides behind a library until you have written it yourself. By the end you will have derived and coded **every line** of a neural network, and you will know how to tell whether it really works.

## What you will be able to do

| | |
|---|---|
| **Explain** | features, labels, parameters, predictions, loss and training, using one example |
| **Calculate** | a network's forward pass, loss and every gradient, by hand and with NumPy |
| **Build** | a complete training loop with no automatic differentiation |
| **Validate** | a model with cross-validation, tune it without touching the test set, and spot data leakage |
| **Debug** | shape mismatches, wrong gradient signs, unscaled inputs and stale gradients |
| **Translate** | each PyTorch call (`model(x)`, `loss.backward()`, `optimizer.step()`) into your own NumPy code |

## Quick start

You need [uv](https://docs.astral.sh/uv/). It installs Python 3.12 and the pinned packages into a local `.venv`.

```bash
git clone https://github.com/imtiazNDMA/deep-learning-from-scratch.git
cd deep-learning-from-scratch
uv sync
uv run jupyter lab
```

Then open **`course/0_live_lecture/00_live_lecture.ipynb`**.

<details>
<summary>Prefer pip?</summary>

<br>

Any Python 3.12 or 3.13 environment with `numpy`, `matplotlib`, `ipywidgets`, `jupyterlab` and `torch` will do. The exact versions used are in [`pyproject.toml`](pyproject.toml).

```bash
pip install numpy matplotlib ipywidgets jupyterlab torch
jupyter lab
```

</details>

> CPU only. No GPU, and no internet after installation. Every notebook runs on its own, top to bottom, in a few seconds to about a minute and a half.

## Course map

The course has two layers over the same ground: a **2-hour live lecture** that tells the whole story once, and **16 self-study notebooks** that take each step slowly.

```mermaid
flowchart LR
    A[Foundations<br/>01–05] --> B[How networks learn<br/>06–10]
    B --> C[Deeper and PyTorch<br/>11–12]
    C --> D[Evaluation and tuning<br/>13–15]
    D --> E[Assessment<br/>16]
```

### Part 0: Live lecture · 2 hours
| | Notebook | The story in one line |
|:-:|---|---|
| 00 | [`00_live_lecture`](course/0_live_lecture/00_live_lecture.ipynb) | from raw data to a trained network, on one running example |

### Part 1: Foundations
| | Notebook | You learn to… |
|:-:|---|---|
| 01 | [`01_introduction_to_deep_learning`](course/1_foundations/01_introduction_to_deep_learning.ipynb) | tell writing a rule from learning one, and place AI, ML and deep learning |
| 02 | [`02_data_and_tensors`](course/1_foundations/02_data_and_tensors.ipynb) | read tensor shapes, scale features and split data |
| 03 | [`03_artificial_neuron`](course/1_foundations/03_artificial_neuron.ipynb) | name every part of a neuron and see the line it draws |
| 04 | [`04_activation_functions`](course/1_foundations/04_activation_functions.ipynb) | show why stacked linear layers collapse, and how activations solve XOR |
| 05 | [`05_neural_network_architecture`](course/1_foundations/05_neural_network_architecture.ipynb) | draw a 2 → 3 → 1 network and count its parameters |

### Part 2: How networks learn
| | Notebook | You learn to… |
|:-:|---|---|
| 06 | [`06_forward_propagation`](course/2_how_networks_learn/06_forward_propagation.ipynb) | trace a sample through the network, then a whole batch |
| 07 | [`07_loss_functions`](course/2_how_networks_learn/07_loss_functions.ipynb) | separate error, loss and accuracy; compute MSE and cross-entropy |
| 08 | [`08_gradient_descent`](course/2_how_networks_learn/08_gradient_descent.ipynb) | use derivatives and the learning rate to walk downhill |
| 09 | [`09_backpropagation`](course/2_how_networks_learn/09_backpropagation.ipynb) | apply the chain rule backwards and check it numerically |
| 10 | [`10_training_from_scratch`](course/2_how_networks_learn/10_training_from_scratch.ipynb) | write the training loop with epochs, batches and evaluation |

### Part 3: Deeper and PyTorch
| | Notebook | You learn to… |
|:-:|---|---|
| 11 | [`11_deep_neural_networks`](course/3_deeper_and_pytorch/11_deep_neural_networks.ipynb) | add depth, and meet overfitting, vanishing gradients and L2 regularization |
| 12 | [`12_pytorch_implementation`](course/3_deeper_and_pytorch/12_pytorch_implementation.ipynb) | rebuild the same network in PyTorch and match the trained weights to within 1e-14 |

### Part 4: Evaluation and tuning
| | Notebook | You learn to… |
|:-:|---|---|
| 13 | [`13_validation_and_cross_validation`](course/4_evaluation_and_tuning/13_validation_and_cross_validation.ipynb) | split data eight ways and read underfitting and overfitting from validation scores |
| 14 | [`14_hyperparameter_tuning`](course/4_evaluation_and_tuning/14_hyperparameter_tuning.ipynb) | tune with grid and random search, tell real gains from seed noise, stop early |
| 15 | [`15_pipelines_and_data_leakage`](course/4_evaluation_and_tuning/15_pipelines_and_data_leakage.ipynb) | build a `Pipeline` from scratch and see how leakage fakes a great model |

### Part 5: Assessment
| | Notebook | What it is |
|:-:|---|---|
| 16 | [`16_student_exercises`](course/5_assessment/16_student_exercises.ipynb) | concept questions, calculations, debugging and a mini-project |

**Time.** Self-study is about 20 hours. The mini-project adds 4–6 hours.

## What makes it different

- **Calculate by hand first**, then in NumPy, then compare. One worked example (a 33 °C, 60 % humidity room) is followed through the forward pass, the loss, backpropagation and one weight update, and checked against numerical gradients and PyTorch.
- **Predict → Run → Explain.** Every experiment asks for your guess before it shows the result.
- **Interactive demos.** Sliders for weights, learning rate, depth and regularization show the effect immediately. Each widget cell is paired with a static plot, so nothing is lost if widgets fail to load.
- **Honest evaluation.** Notebooks 13–15 teach what most introductions skip: how to know whether a model really works, with cross-validation, hyperparameter search and leakage-proof pipelines, all written from scratch.
- **Self-checking.** Hand calculations are asserted in code, and every coding exercise has a check cell that says *correct* or *not done yet*.

<details>
<summary><b>Preview: eight ways to split data</b> (notebook 13)</summary>

<br>

<div align="center">
<img src="docs/images/splits.png" alt="Eight data-splitting techniques drawn as rows of coloured cells" width="85%">
</div>

Each column is one sample and each row one split. Notebook 13 draws these from code you write yourself, and shows with experiments why stratified, group and time-aware splits exist.

</details>

## The running example

| | |
|---|---|
| **Dataset** | Synthetic "comfort zone": temperature 10–38 °C, humidity 15–85 %, 500 samples |
| **Task** | Predict comfortable (1) or not (0), where the true region is an ellipse that no single line can separate |
| **Network** | `2 → 3 (ReLU) → 1 (sigmoid)`, 13 trainable parameters |
| **Extras** | XOR (why activations matter), noisy labels (overfitting), spirals (shallow vs deep), rings (the mini-project), grouped and drifting data (splitting) |

The comfort rule is an invented teaching rule, not a real comfort standard.

## Using the notebooks

The repository holds two versions of every notebook.

| Folder | For | Contents |
|---|---|---|
| [`course/`](course) | **reading along, and instructors** | Full notebooks: worked solutions, teaching notes, saved outputs |
| [`student/`](student) | **learning by doing** | Same notebooks with the exercises blank and outputs cleared |

**Learning on your own?** Work in `student/`, and open the matching notebook in `course/` to check your answers.

**Teaching it?** The instructor notebooks include whiteboard prompts, questions to ask, expected results and marking notes in cells tagged `instructor`. Hand out the `student/` folder. The live lecture is a tight 120 minutes with no break; if it runs late, shorten the XOR and learning-rate demos first and keep backpropagation whole. Design notes and minute-by-minute timing are in [`docs/course-plan.md`](docs/course-plan.md).

### Assessment

Notebook 16 combines five components. The pass mark is **60 % overall**, and you must be able to trace one sample forwards and backwards by hand.

| Component | Weight |
|---|---:|
| Concept questions | 15 % |
| Manual calculations | 20 % |
| Coding, fill-in and predict-the-output | 20 % |
| Debugging | 15 % |
| Mini-project: a NumPy network on a new nonlinear dataset | 30 % |

## Prerequisites

- **Python:** variables, loops, functions, lists, running Jupyter cells.
- **Maths:** algebra, reading function plots, exponentials and logarithms.
- **Taught here, not assumed:** matrix multiplication, derivatives and the chain rule.

An ungraded 15-question self-check with a one-page refresher is at the start of notebook 01.

## Repository layout

```text
.
├── course/                      the 17 notebooks, with solutions and teaching notes
│   ├── 0_live_lecture/
│   ├── 1_foundations/
│   ├── 2_how_networks_learn/
│   ├── 3_deeper_and_pytorch/
│   ├── 4_evaluation_and_tuning/
│   └── 5_assessment/
├── student/                     generated copies with blank exercises
├── scripts/
│   ├── make_student.py          rebuild student/ from course/
│   ├── clean_notebooks.py       strip widget state before committing
│   └── make_figures.py          redraw the images in docs/images/
├── docs/                        course design plan and README images
├── pyproject.toml               pinned dependencies (uv)
└── uv.lock                      exact lockfile
```

<details>
<summary><b>Maintaining the notebooks</b></summary>

<br>

Edit only `course/`. After changing a notebook:

```bash
uv run python scripts/clean_notebooks.py   # drop widget state so GitHub renders the notebooks
uv run python scripts/make_student.py      # regenerate student/
```

Solutions sit between `### SOLUTION` and `### END SOLUTION` markers. `make_student.py` replaces them with `pass  # TODO: your code here`, drops cells tagged `instructor` and clears all outputs.

</details>

<details>
<summary><b>Pinned versions</b></summary>

<br>

| Package | Version |
|---|---|
| Python | 3.12 |
| NumPy | 2.2.6 |
| Matplotlib | 3.10.7 |
| ipywidgets | 8.1.8 |
| JupyterLab | 4.4.10 |
| PyTorch (CPU) | 2.9.1 |

</details>

## Contributing

Found a typo, an unclear explanation or a bug? Issues and pull requests are welcome. If you change a notebook, edit the copy in `course/` and run the two maintenance scripts above before you open the pull request.

## License

Released under the [MIT License](LICENSE).

---

<div align="center">

*Understand it by building it.*

</div>
