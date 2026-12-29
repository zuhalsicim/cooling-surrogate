# cooling-surrogate

An int8 thermal surrogate passed bulk error thresholds while failing physical bounds or monotonicity checks in 749 of 1,000 test cases; this release gate blocks it automatically while serving the verified float32 surrogate (1,266 times faster than the finite-volume solver on one CPU thread, 0.055 % mean cooling-time error inside its training box).

<p align="center">
  <a href="https://huggingface.co/spaces/ZuhalSicim/cooling-surrogate">
    <img src="https://zuhalsicimkaradavut.com/thumbs/cooling-surrogate.webp" alt="Cooling surrogate physics gate and temperature profile preview" />
  </a>
</p>

**Live demo:** [Hugging Face Space](https://huggingface.co/spaces/ZuhalSicim/cooling-surrogate) · **Visual trace lab:** [PhysDeck (`v1.2.0`)](https://zuhalsicimkaradavut.com/physdeck/) · **Project page & proof:** [zuhalsicimkaradavut.com/projects/cooling-surrogate](https://zuhalsicimkaradavut.com/projects/cooling-surrogate/) · **Generalized PyTorch audit:** [sciml-precision-audit](https://github.com/zuhalsicim/sciml-precision-audit) · **Author:** [Zuhal Karadavut](https://zuhalsicimkaradavut.com)

```bash
pip install -r requirements-dev.txt
python -m cooling_surrogate.pipeline --config configs/smoke.json --results smoke-results
```

<p align="left">
  <a href="https://github.com/marketplace/actions/physics-conservation-audit-gate">
    <img src="https://img.shields.io/badge/GitHub%20Marketplace-Physics%20Conservation%20Audit%20Gate-blue?logo=github" alt="GitHub Marketplace" />
  </a>
  <a href="https://github.com/zuhalsicim/cooling-surrogate/actions/workflows/ci.yml">
    <img src="https://github.com/zuhalsicim/cooling-surrogate/actions/workflows/ci.yml/badge.svg" alt="CI" />
  </a>
  <a href="https://doi.org/10.5281/zenodo.24948715">
    <img src="https://zenodo.org/badge/DOI/10.5281/zenodo.24948715.svg" alt="DOI" />
  </a>
  <a href="https://huggingface.co/spaces/ZuhalSicim/cooling-surrogate">
    <img src="https://img.shields.io/badge/Hugging_Face-Live_Space-yellow" alt="Live HF Space" />
  </a>
  <a href="https://github.com/zuhalsicim/cooling-surrogate/releases/latest">
    <img src="https://img.shields.io/github/v/release/zuhalsicim/cooling-surrogate" alt="Latest Release" />
  </a>
  <a href="LICENSE">
    <img src="https://img.shields.io/badge/License-Apache_2.0-1B6B73.svg" alt="License: Apache-2.0" />
  </a>
  <a href="https://codecov.io/gh/zuhalsicim/cooling-surrogate"><img src="https://codecov.io/gh/zuhalsicim/cooling-surrogate/graph/badge.svg" alt="Codecov"></a>
  <a href="https://codespaces.new/zuhalsicim/cooling-surrogate"><img src="https://img.shields.io/badge/Open_in-GitHub_Codespaces-black?logo=github" alt="Open in GitHub Codespaces"></a>
</p>

Inside its training box the float32 MLP estimates the cooling time of a moulded part within 0.055 % on average (95 % interval 0.052 to 0.058 %), taking 0.271 ms per request against 0.342 s for the solver. Every figure comes from [`results/`](results/) ([`evaluation.json`](results/evaluation.json), [`speed.json`](results/speed.json), [`gate-v3.json`](results/gate-v3.json)), and CI verifies on every push that the tables below match them.

To reproduce the full benchmark: `python -m cooling_surrogate.pipeline --config configs/full.json` and `python scripts/make_tables.py` (CPU only, about 4 minutes on one 16-thread AMD CPU; see [Run it](#run-it) or [Open in Colab](https://colab.research.google.com/github/zuhalsicim/cooling-surrogate/blob/main/notebooks/quickstart.ipynb)). You can also expose this solver and surrogate over MCP via [`sim-tools-mcp`](https://github.com/zuhalsicim/sim-tools-mcp) (`pip install sim-tools-mcp`), or audit your own PyTorch surrogates with [`sciml-precision-audit`](https://github.com/zuhalsicim/sciml-precision-audit) (`pip install sciml-precision-audit`, Zenodo DOI [10.5281/zenodo.24952426](https://doi.org/10.5281/zenodo.24952426)).

<details>
<summary>Kurz auf Deutsch</summary>

**Kurz auf Deutsch.** Ein kleines, vollständiges Beispiel für die Plattform um ein neuronales Physikmodell:
Ein Finite-Volumen-Solver berechnet, wie die Wand eines Spritzgussteils im Werkzeug abkühlt (mit
Kristallisationswärme) und wann die Mitte die Entformungstemperatur erreicht. Der Solver ist gegen die
exakte Reihenlösung geprüft. Seine Läufe bilden einen per SHA-256 versionierten Datensatz; ein kleines MLP
lernt daraus Kühlzeit, Temperaturprofile und abgeführte Wärme. Jedes Training wird in MLflow erfasst und als
Modellversion registriert. Ein Gate lässt eine Version nur in Produktion, wenn Fehler und Physik-Checks
(Grenzen, monotone Abkühlung, Energiebilanz) auch am oberen Ende des 95-%-Intervalls halten. Ein
FastAPI-Dienst liefert die Produktionsversion aus und gibt Eingaben außerhalb des Trainingsbereichs oder
Antworten, die einen Physik-Check verletzen, an den Solver weiter; das Monitoring liest das Request-Log und
misst den Live-Fehler mit dem Solver nach. Alle Zahlen unten erzeugt `scripts/make_tables.py` aus den Dateien
in `results/`. Läuft komplett auf der CPU in wenigen Minuten.

</details>

---

## What it is for

- **Neural thermal and manufacturing surrogate deployment:** Block quantized or under-trained models that pass aggregate cooling-time and profile RMSE budgets while violating boundary temperatures, monotonic cooling, or enthalpy conservation (`749` of `1,000` `int8` test cases caught automatically).
- **Solver-backed online inference services:** Serve sub-millisecond surrogate predictions (`0.271 ms` vs `0.342 s`, `1,266x` faster on one CPU thread) inside the verified training box while routing out-of-distribution inputs or physics-violating predictions synchronously to the exact finite-volume solver.
- **Reproducible scientific ML model registries:** Tie every MLflow candidate version to SHA-256 content-hashed solver splits and recipe hashes so promotion gates never compare models across drifted solver parameters.
- **Stdlib-only CI rollout conservation gating:** Audit serialized surrogate trajectories for scalar conservation drift, physical bounds, and symmetry/equivariance residuals in GitHub Actions via `physics-conservation-audit` without installing PyTorch, SciPy, or NumPy.

## How it compares to existing tools

| Approach | Blocks `int8` physics violations when RMSE passes | Routes out-of-box live traffic to exact solver | Enforces 95% bootstrap & Wilson upper bounds | Runs stdlib CI rollout gate without PyTorch |
| :--- | :--- | :--- | :--- | :--- |
| Scalar RMSE / MAE promotion threshold | No (`int8` passes `1.21 %` p95 error while failing `749 / 1,000` physics cases) | No | Usually point estimates only | Yes |
| Hard output clamping inside the neural net | Hides boundary excursions without fixing energy balance or monotonicity | No (extrapolates silently outside training box) | No | No |
| Standard `pytest.approx` regression tests | Only checks fixed golden fixtures | No runtime serving fallback or shadow log audit | No | `pytest` required |
| **`cooling-surrogate`** | **Yes (5 physical invariants + lineage check)** | **Yes (FastAPI box + physics guard -> finite-volume solver)** | **Yes (percentile bootstrap + Wilson score upper bounds)** | **Yes (`cooling_surrogate.conservation_gate`)** |

## Drop into your codebase in 3 lines

```python
from cooling_surrogate.conservation_gate import audit_payload, demo_quantized_rollout, evaluate_gate

report = audit_payload(demo_quantized_rollout())
print(evaluate_gate(report, max_conservation_drift=0.01, max_bound_violations=0).summary_line())
```

Run the self-contained examples (`python examples/01_quickstart.py` and `python examples/02_custom_array_audit.py`), or combine thermal conservation checks with 21 other precision, PDE, geometry, optics, quantum, and statistical gates in [`invaria`](https://github.com/zuhalsicim/invaria) and inspect failure traces visually in [`physdeck`](https://github.com/zuhalsicim/physdeck) (`v1.2.0`).

## The question

A neural surrogate can answer a simulation question a thousand times faster than the solver it learned
from. The hard part is everything around it: knowing which data a model saw, refusing to ship a model
that is worse or that breaks physics, noticing when users ask questions the model was never trained on,
and still giving them a correct answer. This repository builds that loop end to end, small enough to read
in one sitting, around a physics problem whose exact answer is known, so every claim can be checked.

The physics: a moulded part's wall, thickness *s*, starts at melt temperature and cools against the mould.
How long until its mid-plane is cold enough to eject the part, and what do the temperature profiles look
like on the way?

## How it works

```
 physics.py ─► data.py ─────────► train.py ─► registry.py (MLflow) ─► gate.py ─► alias "production"
 solver,       dataset version     config +     run + version +          errors and           │
 exact series  = SHA-256 of the    dataset      lineage tags             physics checks       ▼
 (verify.py)   files; recipe hash  version                               on the test set   bundle ─► service.py
                                                                                                       │  inside the box and
     monitor.py ◄─ request log ◄───────────────────────────────────────────────────────────────────────┘  checks pass: surrogate
     out-of-box share, shadow re-runs with the solver, error avoided by the fallback                       otherwise: solver
```

**Solver** (`physics.py`). Half the wall is solved (symmetry at the mid-plane) with vertex-centred finite
volumes, 32 cells, Crank-Nicolson in time after four backward-Euler start-up steps. The face loses heat to
the mould through a contact coefficient *h* (a Robin condition). Latent heat of crystallisation enters as
an enthalpy *H(T)* with a Gaussian release band around 120 °C; each time step iterates on the chord
(*H(T_new) − H(T_old)) / (T_new − T_old)*, which makes the step conserve enthalpy exactly even across the
peak. All cases of a batch are one banded linear system, so the same code runs one request or thousands.
Two passes: the first finds the cooling time, the second re-runs with 400 steps up to it and records the
profiles at fixed fractions of it (5 % to 100 %).

**Verification** (`verify.py`). Without latent heat the problem has an exact series solution,
θ = Σ Cₙ cos(λₙ ξ) exp(−λₙ² Fo) with λₙ tan λₙ = Bi. The solver is refined against it (grid and time step
together) and must show second-order convergence; with latent heat it is compared with a four times finer
run, and the energy balance is checked to round-off.

**Inputs** (six): melt temperature, mould temperature, wall thickness, thermal diffusivity, part-to-mould
heat-transfer coefficient, latent heat. Density and heat capacity are fixed (a polypropylene-like
polymer); the ejection temperature is 100 °C.

**Data** (`data.py`). Training inputs come from a Latin hypercube over the training box; validation and test
are independent uniform draws from the same box; four out-of-distribution sets each move one parameter
outside it. Every array is a `.npy` file whose SHA-256 is in `manifest.json`; the dataset version is a hash
of those hashes. A recipe hash (sampling config plus the source of the solver and generator) lets the
pipeline reuse a dataset only when nothing that made it has changed. Loading for training or gating checks
every hash first.

**Surrogate** (`model.py`, `train.py`). An MLP from the six inputs to 1 + 12×33 + 12 outputs: log cooling
time, the profiles in θ = (T − T_mould)/(T_melt − T_mould), and the heat removed as a fraction of what the
wall can give off. Units come back through the inputs, so the network never learns them. The architecture
does not force physical bounds; the gate and the service check them.

**Registry** (`registry.py`). MLflow with a local SQLite store. Each training is a run (config, loss curve,
dataset version, model files); each candidate is a registered version tagged with its dataset version,
dataset content hash and the SHA-256 of its weights. Promotion is the MLflow alias `production`, and only
the gate moves it. Downloads check the weights against the registered hash.

**Gate** (`gate.py`, `checks.py`). On the in-box test set: 95th percentile of the cooling-time error and mean
profile RMSE, each judged by the upper end of its 95 % bootstrap interval; five physics checks, each judged
by the upper end of the 95 % Wilson interval of its violation rate:

| check | a case fails when |
|---|---|
| within bounds | any temperature is more than 1 K below the mould or above the melt |
| cools monotonically | any point warms by more than 1 K between two output times |
| coolest at the face | any profile rises by more than 1 K from mid-plane towards the mould |
| energy balance | heat removed and drop in stored enthalpy differ by more than 2 % of the heat the wall can give off |
| ejects at cooling time | the predicted profile at the predicted cooling time has its mid-plane more than 2 K from 100 °C |

and a lineage check: the model must have been trained on the dataset version the test set belongs to.
The thresholds were set in `configs/full.json` before the first run and not changed afterwards.

**Service** (`service.py`). FastAPI, serving the version exported from the registry (`serving/bundle/`, built
into the Docker image). Physically meaningless input gets 422. Input outside the training box, or an answer
that fails any physics check, is answered by the solver instead, and the response says so. Each request is
logged as one JSON line.

**Monitoring** (`monitor.py`). Reads the request log: share of traffic outside the box and along which
parameter, a shadow re-run of a sample of the surrogate's answers with the solver, and the error the
fallback avoided (the service logs the surrogate's answer for fallback requests too). It raises an alert when
the out-of-box share is above 5 % with confidence.

**Pipeline** (`pipeline.py`). One command runs all of it from one config: verify, data, train and register
three versions (the intended model, a deliberately weak one, an int8 copy of the first), gate them in
order, evaluate, time, export, replay traffic through the service, monitor.

## Results

Produced by `python -m cooling_surrogate.pipeline --config configs/full.json`, written to `results/*.json`,
turned into the tables below by `python scripts/make_tables.py`. CI fails if the tables and the files
disagree.

<!-- results:begin -->
### Headline

- **Solver:** cooling time within 0.025 % of the exact series at the dataset's grid; error falls at order 2.02 as the grid is refined.
- **Surrogate v1, inside the training box:** cooling time error 0.055 % [0.052, 0.058] on average, 0.138 % at the 95th percentile; profile RMSE 0.164 K.
- **Outside the box** it degrades, worst for thicker wall, 3-5 mm: 95th percentile 16.2 %. The service sends such inputs to the solver.
- **Gate:** v1 promoted, v2 blocked, v3 blocked; production is v1.
- **Speed, one CPU thread:** one request 0.271 ms against 0.342 s for the solver (1,266x); in batches 813x.

### 1. Solver against the exact solution

40 random cases from the training box, latent heat set to zero so the exact series applies. Grid and time step are refined together.

| cells across the half wall | time step (Fourier units) | cooling time error, max | order | profile error, max | order |
|---:|---:|---:|---:|---:|---:|
| 8 | 0.02000 | 0.4007 % | - | 4.536 K | - |
| 16 | 0.01000 | 0.1023 % | 1.97 | 1.048 K | 2.11 |
| 32 (dataset) | 0.00500 | 0.0253 % | 2.02 | 0.263 K | 1.99 |
| 64 | 0.00250 | 0.0065 % | 1.97 | 0.067 K | 1.97 |
| 128 | 0.00125 | 0.0015 % | 2.06 | 0.017 K | 1.99 |

With latent heat (no exact solution), the dataset setting against a run with 128 cells and a 4x smaller time step: cooling time differs by at most 0.0269 %, profiles by at most 0.403 K (largest at 5 % of the cooling time, near the mould face). Energy balance residual: at most 6.8e-10 of the heat the wall can give off.

### 2. Dataset

Version `ds-b17ba686b995` (content SHA-256 `b17ba686b9954847...`, recipe SHA-256 `151f97a71272c092...`), 6500 solver runs in 96 s.

| split | runs |
|---|---:|
| train | 4000 |
| val | 500 |
| test | 1000 |
| ood_thicker_wall | 250 |
| ood_hotter_melt | 250 |
| ood_warmer_mould | 250 |
| ood_weaker_contact | 250 |

| parameter | training box |
|---|---|
| melt_temp_c | 200 to 260 |
| mould_temp_c | 20 to 60 |
| thickness_mm | 1 to 3 |
| diffusivity_mm2_s | 0.08 to 0.12 |
| htc_w_m2k | 1500 to 4000 |
| latent_heat_kj_kg | 0 to 80 |

### 3. Gate decisions

Every registered version is gated on the in-box test set, in the order it was registered. Values are point estimates with the upper end of the 95 % interval in parentheses; the gate compares the upper end with the threshold.

| version | model | cooling time error, p95 | profile RMSE, mean | worst physics check | decision |
|---|---|---:|---:|---|---|
| 1 | mlp-256x3 | 0.14 % (0.15 %) | 0.164 K (0.168 K) | coolest_at_face: 1 of 1000 | **promote** |
| 2 | mlp-32x1-quick | 39.70 % (41.20 %) | 26.132 K (26.579 K) | cools_monotonically: 1000 of 1000 | **block** (t_cool_rel_error_p95, field_rmse_k_mean, physics:within_bounds, physics:cools_monotonically, physics:coolest_at_face, physics:energy_balance, physics:ejects_at_cooling_time) |
| 3 | mlp-256x3-int8 | 1.21 % (1.30 %) | 0.712 K (0.726 K) | coolest_at_face: 677 of 1000 | **block** (physics:within_bounds, physics:cools_monotonically, physics:coolest_at_face, physics:energy_balance, physics:ejects_at_cooling_time) |

Thresholds: cooling time error p95 at most 2.0 %, profile RMSE at most 1.5 K, each physics check violated by at most 1 % of cases (Wilson upper bound). Production after the run: version 1 (promotions in order: 1).

- v1 `mlp-256x3`: the intended model: 3 hidden layers of 256, all 4000 training runs, 400 epochs.
- v2 `mlp-32x1-quick`: a quick experiment registered by mistake: 1 hidden layer of 32, 10 % of the training runs, 50 epochs.
- v3 `mlp-256x3-int8`: version 1 with dynamic int8 quantisation of every Linear layer, no retraining.

### 4. Accuracy in and out of the training box (v1 `mlp-256x3`, the model as trained)

Error against the solver; 95 % bootstrap intervals in brackets. Out-of-box rows are what the surrogate would answer if nothing stopped it; the service sends those inputs to the solver instead.

| inputs | cases | cooling time error, mean | cooling time error, p95 | profile RMSE, mean | cases failing a physics check |
|---|---:|---:|---:|---:|---:|
| in the box (test) | 1000 | 0.055 % [0.052, 0.058] | 0.138 % [0.130, 0.153] | 0.164 K [0.160, 0.168] | 1 |
| thicker wall, 3-5 mm | 250 | 5.176 % [4.557, 5.805] | 16.175 % [13.813, 17.169] | 1.566 K [1.443, 1.696] | 204 |
| hotter melt, 260-300 C | 250 | 0.189 % [0.171, 0.209] | 0.490 % [0.464, 0.567] | 0.607 K [0.566, 0.650] | 88 |
| warmer mould, 60-80 C | 250 | 1.266 % [1.128, 1.400] | 3.376 % [3.169, 3.753] | 0.520 K [0.486, 0.560] | 24 |
| weaker contact, 600-1500 W/m2K | 250 | 3.558 % [3.126, 3.987] | 10.695 % [9.219, 11.456] | 1.724 K [1.552, 1.896] | 59 |

### 5. Speed and int8 quantisation

One CPU thread each. Single case: median over repeated calls (solver: 20 cases). Batch: all 1000 test cases in one call. Surrogate times include input scaling and the conversion back to temperatures.

| | single case | per case in a batch | speed-up, single | speed-up, batch | weights |
|---|---:|---:|---:|---:|---:|
| solver | 0.342 s | 9.391 ms | 1x | 1x | - |
| v1 mlp-256x3 | 0.271 ms | 0.012 ms | 1,266x | 813x | 935 KiB |
| v2 mlp-32x1-quick | 0.181 ms | 0.003 ms | 1,894x | 2,796x | 56 KiB |
| v3 mlp-256x3-int8 | 0.929 ms | 0.009 ms | 369x | 1,057x | 242 KiB |

int8 (v3) against float32 (v1) on the in-box test set:

| | float32 | int8 |
|---|---:|---:|
| cooling time error, mean | 0.055 % [0.052, 0.058] | 0.468 % [0.446, 0.491] |
| cooling time error, p95 | 0.138 % [0.130, 0.153] | 1.208 % [1.123, 1.301] |
| profile RMSE, mean | 0.164 K [0.160, 0.168] | 0.712 K [0.699, 0.726] |
| cases failing a physics check | 1 of 1000 | 749 of 1000 |

Other int8 options for v1, measured on the validation split (not used by the gate):

| option | cooling time error, mean / p95 | profile RMSE | cases failing a check | single case | per case in a batch | weights |
|---|---:|---:|---:|---:|---:|---:|
| float32 (no quantisation) | 0.057 % / 0.144 % | 0.158 K | 1 of 500 | 0.244 ms | 0.013 ms | 935 KiB |
| int8, all layers, per-tensor (the registered recipe) | 0.465 % / 1.134 % | 0.679 K | 359 of 500 | 0.898 ms | 0.009 ms | 242 KiB |
| int8, all layers, per-channel | 0.459 % / 1.090 % | 0.615 K | 289 of 500 | 0.938 ms | 0.012 ms | 262 KiB |
| int8, hidden layers only, per-tensor | 0.461 % / 1.131 % | 0.348 K | 32 of 500 | 0.729 ms | 0.011 ms | 548 KiB |
| int8, hidden layers only, per-channel | 0.450 % / 1.131 % | 0.335 K | 33 of 500 | 0.731 ms | 0.011 ms | 562 KiB |

### 6. Monitoring a replayed day of traffic (production v1)

400 requests: test-set inputs mixed with out-of-box inputs, sent through the service. Answered by the surrogate: 300; by the solver: 100 (out_of_box: 100).

| measure | value |
|---|---|
| out-of-box share | 25.0 % [21.0, 29.5] |
| out of box, by parameter | melt_temp_c: 30, thickness_mm: 27, mould_temp_c: 25, htc_w_m2k: 18 |
| shadow check: cooling time error on 100 answered requests, mean | 0.053 % [0.045, 0.061] |
| same, p95 | 0.138 % [0.106, 0.171] |
| error avoided by the out_of_box fallback (100 requests), mean / p95 | 2.31 % / 12.24 % |
| median latency | surrogate: 1.04 ms, solver: 335.13 ms |

Alerts raised:
- out-of-box traffic 25.0 % (95 % CI from 21.0 %) is above 5 %; most often outside: melt_temp_c (30), thickness_mm (27), mould_temp_c (25)

Whole run: 246 s (verify solver 11 s, dataset 96 s, train and register 78 s, gate 1 s, evaluate 2 s, speed 18 s, export and serve 39 s) with `configs/full.json` on AMD64 Family 25 Model 80 Stepping 0, AuthenticAMD, 16 logical cores, Python 3.12.16, torch 2.15.0+cpu, numpy 2.5.5.
<!-- results:end -->

## What the results say

- Inside the training box the surrogate is well within the gate. Its cooling-time error is measured, not
  blurred by the solver: the solver's largest cooling-time error against the exact series is below the
  surrogate's average error. For the profiles the two are of the same order. Close to the mould face, early
  in the cooling, the solver itself is off by a few tenths of a kelvin, so profile differences of that size
  say how well the surrogate copies the solver, not how well it matches the physics.
- Outside the box the error grows quickly, and it grows most for an input nobody would think unusual: a
  thicker wall. The box guard catches these by construction. The physics checks alone would catch many of
  them, but not all: an extrapolated answer can be smooth, monotone and energy-conserving and still be wrong.
- The deliberately weak version fails everything; the gate's job there is easy.
- The int8 version is the interesting one. Its error metrics are within the thresholds, so a gate that only
  looked at accuracy would have promoted it. Quantisation noise of a fraction of a kelvin is enough to push
  late temperatures at the mould face below the mould temperature and to make the flat early profiles
  wobble, and the physics checks block it. It is also slower for a single request: for a network this
  small, quantising the activations on every call costs more than the int8 matrix products save. Only in
  large batches is it somewhat faster. Keeping the output layer in float32 cuts the violations by an order of
  magnitude, but no option comes near the 1 % limit, and most of the batch speed-up goes with it. For this model,
  int8 buys a smaller file and little else.
- The fallback is what makes out-of-box traffic safe, at the solver's latency. The monitor sees the shift
  (here by construction, a quarter of the replayed traffic) and names the parameters that left the box.

## Limits

- The physics is one-dimensional, with constant conductivity and a constant contact coefficient. Latent
  heat is released in a fixed temperature band; real crystallisation depends on cooling rate, and real
  parts detach from the mould as they shrink. Cadmould solves 3D geometry; this solves a slab.
- Without latent heat the problem reduces to two dimensionless numbers and has an exact solution, so a
  surrogate is not needed physically. That is on purpose: the point is the machinery around the model, and
  an exact answer lets every number be checked.
- The surrogate is an MLP, not a transformer, and it is trained once with one seed. The intervals cover
  the spread over test cases, not over retraining.
- The out-of-box guard is a per-parameter box. It does not flag combinations that are rare inside the box,
  and it says nothing about a model that is bad inside the box; that is the gate's and the shadow check's
  job.
- The speed-up is measured against this repository's Python solver, not against a production solver, on one
  CPU thread. Batching changes the picture for both sides.
- Every version is gated on the same test set. The int8 options were compared on the validation set so
  that no choice is made on the test set. The published thresholds stay in `configs/full.json`
  (cooling-time p95 relative error 0.02, mean profile RMSE 1.5 K). `presets.PRESETS["stricter"]`
  is optional and was not used for those decisions: both error limits sit between the committed
  float32 and int8 upper bounds, so the float32 evaluation still passes and the int8 evaluation
  still fails. `tests/test_recorded_gate.py` reads `results/evaluation.json` and
  `results/gate-v3.json` and does not retrain.
- The registry is MLflow on a local SQLite file, and the service runs in a container on one machine. Moving to
  AWS means an S3 artifact store, the image in ECR and a managed endpoint; none of that is set up here.
- `torch.ao.quantization` (dynamic int8) is deprecated in favour of torchao; it still ships with torch 2.15.
- The traffic for the monitoring section is replayed, not real: a quarter of it is out of the box by
  construction.

## Run it

Python 3.12, CPU only.

```sh
python -m venv .venv
.venv/bin/pip install -r requirements-dev.txt        # Windows: .venv\Scripts\pip
.venv/bin/python -m cooling_surrogate.pipeline --config configs/full.json
.venv/bin/python scripts/make_tables.py
.venv/bin/python -m pytest -q
```

Serve the promoted version:

```sh
docker build -t cooling-surrogate .                  # needs serving/bundle from the pipeline
docker run -p 8000:8000 cooling-surrogate
curl -X POST localhost:8000/v1/cooling-time -H "content-type: application/json" -d '{"melt_temp_c": 230,
  "mould_temp_c": 40, "thickness_mm": 2.0, "diffusivity_mm2_s": 0.1, "htc_w_m2k": 2500, "latent_heat_kj_kg": 40}'
```

`GET /v1/model` shows the served version, its dataset version and hashes, and the training box;
`GET /metrics` counts requests and fallbacks. The MLflow store is in `state/` (`mlflow ui --backend-store-uri
sqlite:///state/mlflow.db` with the full `mlflow` package).

CI (`.github/workflows/ci.yml`) runs lint, the tests and the README check, then the whole pipeline on a
tiny config, builds the image from the version it promoted, and sends it one request inside and one outside
the training box.

## Conservation audit gate (CLI and GitHub Action)

`cooling_surrogate/conservation_gate.py` packages the physical gate pattern as a standalone check using only
the Python standard library (no NumPy, PyTorch, or SciPy needed at runtime). Given a JSON file of rollout
quantities, it checks three failure modes:

- `conserved`: relative drift of scalar invariants `[Q_0, Q_1, ..., Q_T]` against `Q_0`.
- `bounds`: count and worst margin of values falling outside `[min, max]` (either bound may be omitted or `null`).
- `symmetry`: relative L2 residual between `original` and `transformed` arrays for symmetry or equivariance checks.

Run the built-in quantized thermal rollout demo or audit a JSON file directly:

```sh
python3 -I cooling_surrogate/conservation_gate.py --demo
python3 -I cooling_surrogate/conservation_gate.py --audit-json rollout.json --max-conservation-drift 0.01
```

Or run it in GitHub Actions to block releases that pass RMSE while breaking conservation, bounds, or symmetry:

```yaml
- uses: zuhalsicim/cooling-surrogate@v1
  with:
    audit-json: artifacts/rollout-audit.json
    max-conservation-drift: "0.01"
    max-bound-violations: "0"
    max-symmetry-error: "0.01"
    fail-on-violation: "true"
```

## Architecture, Reproduce, and Scope/Limits

- **Architecture:** Eight-layer `import-linter` hierarchy separating the finite-volume enthalpy solver (`physics.py`), content-hashed datasets (`data.py`), dimensionless MLP (`model.py`), confidence-bound promotion gate (`gate.py`, `checks.py`, `presets.py`), decoupled FastAPI solver-fallback service (`service.py`), and pure-stdlib rollout gate (`conservation_checks.py`, `conservation_gate.py`). See [ARCHITECTURE.md](ARCHITECTURE.md) and [DECISIONS.md](DECISIONS.md) for the Mermaid dataflow diagram and design trade-offs.
- **Reproduce & Scope:** End-to-end reproduction and Docker serving commands are in [Run it](#run-it); 1D slab assumptions, single-seed intervals, and local SQLite MLflow scope are detailed in [Limits](#limits).

## Reading order

1. `cooling_surrogate/physics.py`: the solver, the enthalpy, the exact series.
2. `cooling_surrogate/verify.py` and `tests/test_physics.py`: how the solver is checked.
3. `cooling_surrogate/data.py`: dataset versions, manifest, hash checks.
4. `cooling_surrogate/checks.py` and `cooling_surrogate/gate.py`: what blocks a model.
5. `cooling_surrogate/registry.py`: versions, lineage tags, the `production` alias.
6. `cooling_surrogate/service.py` and `cooling_surrogate/monitor.py`: guards, fallback, request log.
7. `cooling_surrogate/pipeline.py`: the order in which it all runs.
8. `cooling_surrogate/model.py` and `cooling_surrogate/train.py`: the model itself, deliberately plain.

## Formal verification (Lean 4)

The discrete maximum principle for Robin cooling, a supercritical CFL positivity counterexample, and Buckingham Pi dimensional invariance (`Fo`, `Bi`, `Ste`) across all 7 SI base units are machine-checked constructively in [`Finitum/Landauer.lean`](https://github.com/Scientia-finita/proofs/blob/main/Finitum/Landauer.lean) and [`Finitum/Scaling.lean`](https://github.com/Scientia-finita/proofs/blob/main/Finitum/Scaling.lean) (0 `sorry`, 0 `Classical.choice`).

Apache-2.0 license. See [LICENSE](LICENSE) and [NOTICE](NOTICE).

## Related Verification & Scientific Computing Suites

- **Unified Gates & Visual Debugging:** [invaria](https://github.com/zuhalsicim/invaria) ([Interactive WASM Lab](https://zuhalsicimkaradavut.com/invaria/)) · [physdeck](https://github.com/zuhalsicim/physdeck) ([Live Browser Lab `v1.2.0`](https://zuhalsicimkaradavut.com/physdeck/))
- **Formal Verification (Lean 4 & Safe Rust):** [prob-consistency-guard](https://github.com/zuhalsicim/prob-consistency-guard) · [sql-rewrite-scorecard](https://github.com/zuhalsicim/sql-rewrite-scorecard) ([Interactive SQL 3VL Lab](https://zuhalsicimkaradavut.com/sql-null/)) · [clawvm-lean4-audit](https://github.com/zuhalsicim/clawvm-lean4-audit) · [when-tests-pass](https://github.com/zuhalsicim/when-tests-pass) ([Interactive WASM Mysteries](https://zuhalsicimkaradavut.com/when-tests-pass/)) · [Scientia Finita](https://scientia-finita.github.io)
- **Numerical Reliability & Physics Simulation:** [tunnel-taught](https://github.com/zuhalsicim/tunnel-taught) ([WebGPU Wind Tunnel](https://zuhalsicimkaradavut.com/tunnel-taught/)) · [sciml-precision-audit](https://github.com/zuhalsicim/sciml-precision-audit) · [mixed-precision-stencils](https://github.com/zuhalsicim/mixed-precision-stencils) ([Float32 Microscope](https://zuhalsicimkaradavut.com/float32/)) · [cooling-surrogate](https://github.com/zuhalsicim/cooling-surrogate) · [dynamics-release-gate](https://github.com/zuhalsicim/dynamics-release-gate)
- **Inverse Problems, CompBio & Scientific Imaging:** [differentiable-optics](https://github.com/zuhalsicim/differentiable-optics) · [sparse-tomography-lab](https://github.com/zuhalsicim/sparse-tomography-lab) · [inverse-uq-bench](https://github.com/zuhalsicim/inverse-uq-bench) · [geo-med-vision](https://github.com/zuhalsicim/geo-med-vision) · [esm2-precision-audit](https://github.com/zuhalsicim/esm2-precision-audit)
- **Database Security & Production Verification Gates:** [tenant-guard](https://github.com/zuhalsicim/tenant-guard) · [sim-tools-mcp](https://github.com/zuhalsicim/sim-tools-mcp) · [release-gate](https://github.com/zuhalsicim/release-gate) · [resumable-eval](https://github.com/zuhalsicim/resumable-eval) · [how-many-questions](https://github.com/zuhalsicim/how-many-questions)
