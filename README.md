# Learning Burgers' equation with a physics-informed neural network

**Amanuel Solomon** · December 2026

A small neural network learns how a moving wave turns into a steep cliff. For the main result, it never sees the true solution during training. It only knows the equation, the start and the two ends.

A standard PINN reaches **84.87%** accuracy. With three changes, the same small network reaches **99.38%**.

![The wave turns into a cliff: true solution, standard PINN and improved PINN](images/wave.gif)

[Notebook](Burgers_PINN.ipynb) · [Open in Google Colab](https://colab.research.google.com/drive/1JOMd_9Gpw2tyQ1rZLSC4bB9bBXHxRnGb) · [One-page report (PDF)](report/Burgers_PINN_report.pdf) · [Slides (PDF)](slides/Burgers_PINN_slides.pdf)

## The problem

```math
u_t + u\,u_x = \nu\,u_{xx}, \qquad u(x,0) = -\sin(\pi x), \qquad u(-1,t) = u(1,t) = 0
```

Here $`u`$ is the speed at place $`x`$ and time $`t`$, with $`-1 \le x \le 1`$ and $`0 \le t \le 1`$. The left half moves right, the right half moves left, and they crash in the middle. The slope there grows from about 3 to about 152. The smoothing is very weak ($`\nu = 0.01/\pi`$), so the cliff stays sharp. That is what makes this problem hard for a neural network.

## How it learns

1. **Guess.** The network takes a place and a time and returns a speed.
2. **Check.** The guess is put into the equation. The result should be 0.
3. **Score.** All mistakes are squared and averaged into one number.
4. **Fix.** Training changes the 2,241 parameters a little, and the loop starts again.

## Three changes

| Change | Problem it fixes | Accuracy lost without it |
|---|---|---|
| **Built-in start and ends:** $`u = -\sin(\pi x) + t(1 - x^2)\,N(x,t)`$ | The network must learn values that are already known | 1.3 points |
| **New training points** during training, half of them mostly where the equation is broken most | It learns the same 2,000 points by heart | 5.3 points |
| **Adam, then L-BFGS** | Adam gets near the best score, but cannot finish precisely | 5.2 points |

The last column is an average of 3 runs. The notebook calls the three changes Nails, Practice and Finish.

![Zoom on the cliff, and maps of the mistakes of both networks](images/standard_vs_improved.png)

| Without sensors | Standard PINN | Improved PINN |
|---|---|---|
| Accuracy (main run) | 84.87% | **99.38%** |
| Relative L2 error | 0.1513 | **0.0062** |
| RMSE | 0.0925 | **0.0038** |
| Largest mistake | 1.3409 | **0.0675** |
| Average of 3 random starts | 84.68% | **99.37%** |

Accuracy = 100 × (1 − relative L2 error). Both networks have the same size and train for about 7,000 steps.

## Noisy sensors

In real life there are also measurements, and they contain mistakes. How much should the network trust them? Here it learns the answer during training. It guesses the typical size of each mistake ($`g`$), and a bigger guess gives a smaller weight:

```math
\text{loss} = \frac{F}{g_F^2} + \log g_F^2 + \frac{D}{g_D^2} + \log g_D^2
```

$`F`$ is the mistake in the equation and $`D`$ is the mistake at the sensors. The log terms stop the network from simply ignoring one side. Nobody told it the noise: it guessed 0.0486, and the real value was 0.0492.

With one guess for each sensor, it also finds a broken sensor by itself. Sensor 7 always reads 0.5 too high, and it was found in all 3 runs.

![Left: the automatic balance keeps the mistake below 1%. Right: the broken sensor gets almost no trust](images/sensors.png)

| 100 readings from 10 sensors, average of 3 runs | Fixed weight 1 | Automatic balance |
|---|---|---|
| Small noise (0.05) | 98.45% | **99.30%** |
| Large noise (0.3) | 95.05% | **99.14%** |
| Small noise, unknown start | **75.16%** | 71.09% |

## Limits

- When the start of the wave is unknown, the automatic balance was not better than a fixed weight.
- With an unknown start and a broken sensor together, it blamed the wrong sensor.
- When the equation, the start and the ends are all known, noisy sensors add nothing.
- Only one equation was tested, and the sensors are simulated from the exact solution.

## Run it

The easiest way is the [Colab notebook](https://colab.research.google.com/drive/1JOMd_9Gpw2tyQ1rZLSC4bB9bBXHxRnGb): choose Runtime, then Run all. It takes about 15 minutes, and no GPU is needed.

On your own computer:

```bash
pip install -r requirements.txt
jupyter notebook Burgers_PINN.ipynb
```

The saved results come from my computer. Another machine rounds a little differently, so the numbers move slightly. On Colab, the improved PINN reached 98.81%.

## Files

| File | What it is |
|---|---|
| `Burgers_PINN.ipynb` | All code, pictures and results |
| `report/` | One-page report |
| `slides/` | Slides of the talk |
| `results/improvement_tests.csv` | Every combination of the three changes, with 3 random starts |
| `results/new_random_points_tests.csv` | New points chosen only at random |
| `results/sensor_tests.csv` | All sensor tests |

## Sources

The ideas behind the methods come from these papers:

- M. Raissi, P. Perdikaris, G. E. Karniadakis, *Physics-informed neural networks*, J. Comput. Phys. 378 (2019). PINNs and this test problem.
- I. E. Lagaris, A. Likas, D. I. Fotiadis, *Artificial neural networks for solving ordinary and partial differential equations*, IEEE Trans. Neural Netw. 9 (1998). Built-in conditions.
- C. Wu, M. Zhu, Q. Tan, Y. Kartha, L. Lu, *A comprehensive study of non-adaptive and residual-based adaptive sampling for physics-informed neural networks*, Comput. Methods Appl. Mech. Eng. 403 (2023). Choosing training points.
- A. Kendall, Y. Gal, R. Cipolla, *Multi-task learning using uncertainty to weigh losses for scene geometry and semantics*, CVPR (2018). Learned loss weights.
