# Deep Learning from Scratch: What Actually Happens Inside a Neural Network?

**Status: design record.** This is the plan the course was built from. The notebooks now exist in `course/`; where the build differs from the plan, the notes below say so. Notebooks 13–15 (validation, tuning, pipelines) were added after this plan was written.

## 0. Format: one 2-hour lecture

The full material is about 16 hours, so it splits in two:

- **Live, 120 minutes:** one notebook, `00_live_lecture.ipynb`, that follows the comfort problem from raw data to a trained network.
- **Self-study afterwards:** notebooks 01–15, which hold the full depth of all 13 modules plus model evaluation, tuning and pipelines (added later, see section 7).

By the end of the lecture students can **explain** each step and trace one sample forward and back. **Building and debugging** a network on their own comes from the self-study and mini-project. Two hours is not enough for that.

## 1. Roadmap

One question drives the course: **can a machine learn which room conditions are comfortable, without being told the rule?**

| Stage | Modules | Student can then |
|---|---|---|
| Represent | 1–2 | Turn a problem into tensors and state their shapes |
| Compute | 3–6 | Calculate a prediction by hand and in NumPy |
| Judge | 7 | Measure how wrong a prediction is |
| Learn | 8–10 | Derive gradients and update parameters |
| Train and generalize | 11–12 | Train, evaluate and debug a network |
| Translate | 13 | Map each PyTorch line to their own NumPy |

## 2. Prerequisites

- **Python:** variables, loops, functions, lists, running Jupyter cells.
- **Maths:** algebra, function plots, exponentials and logarithms.
- **Taught in the course, not assumed:** matrix multiplication, derivatives, chain rule.
- A 15-question ungraded self-check with a one-page refresher goes in notebook 01.

## 3. Dataset and architecture

### Main dataset: "comfort zone" (synthetic)

- Inputs: temperature (10–38 °C) and relative humidity (15–85 %).
- Label: 1 (comfortable) inside an ellipse, `((t−24)/8)² + ((h−50)/22)² < 1`; 0 outside. This is an invented teaching rule, not a comfort standard.
- 500 samples, seed 0: 400 train, 100 test. About 30 % are positive, so "always say no" already scores about 70 %. That makes accuracy versus loss a real discussion.
- Scaling uses training-set mean and standard deviation only.

**Why this one:** no single line can separate the classes, everyone understands the story, and three ReLU neurons can close off the middle region (a six-sided boundary that bends at each neuron's line), so students can *see* what each hidden unit does.

### Architecture: 2 → 3 (ReLU) → 1 (sigmoid)

13 trainable parameters: W1 (6), b1 (3), W2 (3), b2 (1).

### Pilot results (20 random initializations each, 300 epochs, lr 0.3, batch 16)

| Hidden neurons | Median test accuracy | Worst | Runs ≥ 90 % |
|---|---|---|---|
| 2 | 73 % | 64 % | 0/20 |
| **3** | **93 %** | **64 %** | **16/20** |
| 8 | 96 % | 94 % | 20/20 |

Three neurons sometimes fail. The main notebooks use a fixed seed that succeeds, and an experiment in Module 11 shows the failing ones and asks why. Capacity and successful optimization are different things.

### Secondary datasets

| Dataset | Used in | Purpose |
|---|---|---|
| Four-point XOR | Module 4 | Show that stacked linear layers fail |
| Noisy comfort zone (flipped labels) | Modules 11–12 | Overfitting |
| Two interleaved spirals or moons (NumPy-generated) | Mini-project, Module 12 | Shallow versus deep |

## 4. Notation

One sample is a row of `X`. Weight matrices are `(outputs, inputs)`, the same layout as `nn.Linear`, so weights copy into PyTorch without transposing.

| Symbol | Meaning | Shape |
|---|---|---|
| `N`, `i` | number of samples, sample index | scalar |
| `x`, `X` | one sample, a batch | (1,2), (N,2) |
| `y`, `Y` | true label(s) | (1,1), (N,1) |
| `W1`, `b1` | hidden weights and biases | (3,2), (3,) |
| `Z1 = X·W1ᵀ + b1` | hidden weighted sums | (N,3) |
| `A1 = ReLU(Z1)` | hidden activations | (N,3) |
| `W2`, `b2` | output weights and bias | (1,3), (1,) |
| `Z2 = A1·W2ᵀ + b2` | output weighted sum (logit) | (N,1) |
| `P = σ(Z2)` | predicted probability of class 1 | (N,1) |
| `L` | mean loss over the batch | scalar |
| `δ1`, `δ2` | ∂L/∂Z1, ∂L/∂Z2 | (N,3), (N,1) |
| `η` | learning rate | scalar |

Deeper networks (Module 12) generalize the index to layer `l`. Class is 1 when `P ≥ 0.5`.

## 5. Numerical examples

### The running example (verified)

The sample is 33.1 °C and 59.9 % humidity, so `x = [1.0, 0.5]` after scaling, and the true label is `y = 0` (not comfortable). Weights are hand-picked for easy arithmetic, not trained.

```
W1 = [[ 0.5, -1.0],     b1 = [0.5, -0.5, -0.25]
      [ 1.0,  0.5],     W2 = [1.0, -1.0, 0.5]
      [-0.5,  1.0]]     b2 = 0.5
```

| Step | Result |
|---|---|
| Z1 | [0.5, 0.75, −0.25] |
| A1 | [0.5, 0.75, 0] (third neuron is off) |
| Z2 | 0.25 |
| P | 0.5622, predicts "comfortable", which is wrong |
| BCE loss | 0.8259 |
| δ2 = P − y | 0.5622 |
| ∂L/∂W2, ∂L/∂b2 | [0.2811, 0.4216, 0], 0.5622 |
| δ1 | [0.5622, −0.5622, 0] |
| ∂L/∂W1 | [[0.5622, 0.2811], [−0.5622, −0.2811], [0, 0]] |
| ∂L/∂b1 | [0.5622, −0.5622, 0] |
| After one step, η = 0.5 | P = 0.1892, loss = 0.2098 |

This one example shows a wrong prediction being corrected, a switched-off ReLU receiving zero gradient, and gradients of both signs. It was checked against numerical gradients (maximum error below 1e-11) and against PyTorch autograd (identical).

### Examples by module

| Module | Hand calculation |
|---|---|
| 1 | Hand-written `if` rule scored on a few comfort points |
| 2 | Standardize three samples; read shapes of a table, image, text and audio example |
| 3 | First hidden neuron above; change one weight or the bias at a time; a positive, negative and zero weight |
| 4 | Every activation on z = [−2, −0.5, 0, 0.5, 2]; softmax on [2, 1, 0]; XOR with and without ReLU |
| 5 | Parameter count: (2×3+3) + (3×1+1) = 13 |
| 6 | Running example, then a batch of 4 |
| 7 | MSE and BCE for y = 1 with p = 0.99, 0.6, 0.4, 0.01; batch mean |
| 8 | L(w) = (w−3)², starting at w = 0, with η = 0.01, 0.3, 1.1; a two-variable bowl for partials; a double-well curve for local minima |
| 9 | Single sigmoid neuron first, then the running example |
| 10 | Running example, repeated several times on one sample, then on a batch to show that some samples can get worse |

## 6. Visualizations and interactive demos

**Conventions everywhere:** blue = class 0, orange = class 1; solid arrows = forward values, dashed red = gradients; diverging blue–white–red heatmaps centred at zero; same neuron labels (h1, h2, h3, out) in every diagram.

| # | Visual | Widget | Teaches |
|---|---|---|---|
| 1–2 | Data scatter, raw and scaled; tensor shape pictures | — | Representation |
| 3 | Neuron with its decision line | w1, w2, b sliders | What weights and bias do |
| 4 | Activations and their derivatives; XOR boundaries | activation dropdown, on/off | Nonlinearity |
| 5 | Labelled architecture diagram with shapes | layer and neuron counts | Parameter count |
| 6 | Matrix multiplication cell by cell; forward animation; input and hidden space side by side | sample selector | Data flow |
| 7 | Loss against prediction; loss against accuracy | p slider | Why BCE |
| 8 | Ball on a loss curve; 2D contour and surface | learning-rate slider | Step size |
| 9 | Computational graph; backward animation; gradient heatmaps | step-through slider | Chain rule |
| 10–11 | Loss and accuracy curves; boundary, weight and hidden-space evolution; before and after | epoch scrubber | Learning |
| 12 | Layer-by-layer transforms; gradient size per layer; train versus test curves | depth, noise, L2 | Depth and generalization |

Animations use Matplotlib's built-in HTML player, so no ffmpeg or internet is needed. Sliders use `ipywidgets`. Each widget cell also has a static output, so nothing is lost if widgets fail to load.

**Experiments:** all twelve in your list, each in the form *Predict → Run → Explain*. The expected observations are in the instructor version, filled in from real runs.

## 7. Structure of the files

| Notebook | Modules |
|---|---|
| 00_live_lecture | the 2-hour path |
| 01_introduction_to_deep_learning | 1 |
| 02_data_and_tensors | 2 |
| 03_artificial_neuron | 3 |
| 04_activation_functions | 4 |
| 05_neural_network_architecture | 5 |
| 06_forward_propagation | 6 |
| 07_loss_functions | 7 |
| 08_gradient_descent | 8 |
| 09_backpropagation | 9 |
| 10_training_from_scratch | 10, 11 |
| 11_deep_neural_networks | 12 |
| 12_pytorch_implementation | 13 |
| 13_validation_and_cross_validation | added: eight split techniques, k-fold CV, learning and validation curves |
| 14_hyperparameter_tuning | added: grid and random search, seeds, early stopping, the winner's curse |
| 15_pipelines_and_data_leakage | added: `Pipeline` from scratch, leakage, the full workflow |
| 16_student_exercises | assessment and mini-project |

```
course/        notebooks with solutions, grouped into six parts (the only copy that is edited)
student/       generated from course/ with solutions removed
scripts/       make_student.py, clean_notebooks.py, make_figures.py
docs/          this plan and the README images
pyproject.toml, uv.lock, README.md, LICENSE
```
*Not built:* the `resources/` folder (delivery plan, cheat sheet, summary) was planned but never written; instructor notes live inside the notebooks as `instructor`-tagged cells.

- Each notebook runs on its own, top to bottom, with every section you listed.
- The network code is written out where it is taught and repeated in later notebooks, so every notebook runs on its own. (The plan proposed a shared `nn_scratch.py`; this was not done.)
- CPU only, offline after install. Managed with uv: Python 3.12, versions pinned in `pyproject.toml` and locked in `uv.lock` (NumPy 2.2.6, Matplotlib 3.10.7, ipywidgets 8.1.8, PyTorch 2.9.1 CPU).

### Ways of building it

| Approach | Trade-off | Verdict |
|---|---|---|
| Edit instructor notebooks, generate student copies | One source, so the two cannot drift | **Chosen** |
| Maintain both sets by hand | No script, but they diverge quickly | No |
| Generate all notebooks from Python scripts | Easier diffs, but awkward for you to edit | No |

## 8. Timing

### Live lecture (120 minutes, no break)

| Start | Min | Segment | What happens | From modules |
|---|---|---|---|---|
| 0:00 | 10 | Why learn rules? | Comfort data; a hand-written rule fails | 1–2 |
| 0:10 | 15 | One neuron | Hand calculation; move w and b sliders | 3 |
| 0:25 | 10 | Why activations? | XOR with and without ReLU | 4 |
| 0:35 | 20 | Forward propagation | Running example by hand, then NumPy | 5–6 |
| 0:55 | 10 | Loss | BCE on the wrong prediction | 7 |
| 1:05 | 10 | Gradient descent | One curve, three learning rates | 8 |
| 1:15 | 25 | Backpropagation | Running example backwards; one update, 0.56 → 0.19 | 9–10 |
| 1:40 | 12 | Training | Train the network; watch the boundary form | 11 |
| 1:52 | 8 | Deeper and PyTorch | The same network in a few lines; recap | 12–13 |

The schedule is tight and has not been tried in a class. If it runs late, shorten XOR and the learning-rate demo first; keep backpropagation whole.

Live experiments (predict, then run): weights and bias, ReLU on or off, learning rate, number of hidden neurons. The rest are in the self-study notebooks.

### Self-study (rough estimate)

Notebooks 01–15: about 20 hours. Mini-project: 4–6 hours.

## 9. Assessment

| Component | Weight | Examples |
|---|---|---|
| Knowledge checks and concept questions | 15 % | Why does a linear stack stay linear? |
| Manual calculations | 20 % | Forward and backward pass with new weights |
| Coding, fill-in and predict-the-output | 20 % | Complete `backward()`; predict shapes |
| Debugging | 15 % | Planted bugs: shape mismatch, wrong gradient sign, unscaled input, stale gradients |
| Mini-project | 30 % | NumPy network on a new nonlinear dataset |

**Mini-project rubric (100):** correct forward pass 15, correct backward pass with gradient check 25, training loop 15, evaluation on held-out data 15, visualizations 10, one controlled experiment 10, written explanation 10. The target accuracy is set from pilot runs when the dataset is built.

**Passing standard:** 60 % overall, and the student can trace one sample forwards and backwards by hand.

## Instructor resources (planned; not written as separate files)

Time-boxed delivery plan, talking points, whiteboard calculations, live-coding steps, misconceptions, demonstration questions, expected results, troubleshooting, maths cheat sheet and final summary.

## Build order after approval

Module by module. Before moving on, each notebook is run from a clean kernel, its hand calculations are asserted against NumPy in the code, and its figures are looked at. The live lecture notebook is built first, so you can correct the style and pacing before notebooks 01–13.
