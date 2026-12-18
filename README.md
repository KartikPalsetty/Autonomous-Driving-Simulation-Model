# Autonomous Driving Simulation Model — End-to-End Steering CNN

> An NVIDIA PilotNet-style convolutional network that maps a single front-camera frame from the Udacity driving simulator straight to a steering angle — trained, evaluated and replayed frame by frame in one Colab notebook, with the limits of offline evaluation stated up front.

![Python](https://img.shields.io/badge/Python-3.x-blue)
![TensorFlow](https://img.shields.io/badge/TensorFlow%20%2F%20Keras-2.x-orange)
![OpenCV](https://img.shields.io/badge/OpenCV-4.x-green)
![License](https://img.shields.io/badge/License-MIT-brightgreen)
[![Open in Colab](https://img.shields.io/badge/Open%20in-Colab-yellow)](https://colab.research.google.com/github/KartikPalsetty/Autonomous-Driving-Simulation-Model/blob/main/Autonomous_Driving_Simulation_Model.ipynb)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/architecture-dark.png">
  <img alt="Pipeline: driving_log.csv and center-camera frames, preprocess_image and augment_image, train/val/test split, build_nvidia_model CNN, then evaluation, DrivingSimulator replay and an interactive CLI" src="assets/architecture-light.png" width="100%">
</picture>

---

## What It Does

The notebook implements **behavioural cloning**: it learns to steer by imitating a human driver. Each training example is one center-camera frame from the Udacity self-driving-car simulator paired with the steering angle the driver used at that moment. A 253K-parameter CNN, modelled on NVIDIA's end-to-end architecture, regresses that angle directly from pixels — no lane detection, no hand-written rules.

It is an offline model: it is trained and scored on recorded frames. It has not been connected back to the simulator to drive a lap (see [Honest Limitations](#honest-limitations)).

### Capabilities

| Stage | What the notebook does |
|-------|------------------------|
| Data loading | Reads `driving_log.csv` + center-camera JPGs (8,036 frames, 160×320×3); falls back through several online sources before asking for a ZIP upload |
| Preprocessing | Road-region crop, BGR→YUV, 3×3 Gaussian blur, resize to 66×200, scale to [0, 1] |
| Augmentation | Horizontal flip (steering negated), brightness jitter, small translations with steering correction |
| Model | 5 convolutional + 4 dense layers with BatchNorm and Dropout, ELU activations, single linear output |
| Training | Adam + MSE, EarlyStopping, ReduceLROnPlateau, ModelCheckpoint, 50 epochs |
| Evaluation | RMSE, MAE, R², share of frames within ±0.05 / ±0.10 / ±0.15 |
| Replay | `DrivingSimulator` steps through 200 test frames and tracks per-frame error |
| Interaction | CLI loop: `test`, `simulate`, `upload`, `stats`, `quit` |

---

## Architecture

The whole project lives in one notebook cell, organised as four stages:

**1. Data loading** — Builds `images`, `steering_angles` and `throttle_values` lists:
- Tries Sully Chen's driving dataset, then two Hugging Face datasets, then a manual ZIP upload (`google.colab.files.upload`)
- Parses `driving_log.csv` and loads the center-camera image (column 0) with its steering angle (column 3)
- In the saved run the online sources failed and the Udacity simulator sample data was uploaded: **8,036 frames**, steering range **[−0.943, 1.000]**

**2. Preprocessing and augmentation** — Turns raw frames into network input:
- `preprocess_image()` — crops rows 60–135 (drops sky and car hood), converts to YUV, blurs, resizes to 66×200, divides by 255
- `augment_image()` — 50% horizontal flip with `steering = -steering`, 50% brightness scale in [0.5, 1.5], 30% translation of up to ±20 px with `steering += tx * 0.002`
- About half of the frames get one extra augmented copy, giving **12,053 samples** split into **8,195 train / 1,447 val / 2,411 test**

**3. `build_nvidia_model()`** — Keras `Sequential` regression network (253,163 parameters):
- `Conv2D` 24 → 36 → 48 filters, 5×5, stride 2, each followed by `BatchNormalization`
- `Conv2D` 64 → 64 filters, 3×3, each followed by `BatchNormalization`
- `Flatten` (1,152) → `Dropout(0.5)` → `Dense(100)` → `Dropout(0.3)` → `Dense(50)` → `Dropout(0.2)` → `Dense(10)` → `Dense(1)`
- A frozen `MobileNetV2` alternative (`build_mobilenet_model()`) is defined but was not trained in this run

**4. Evaluation and replay** — Measures and visualises the trained model:
- Test-set RMSE, MAE, R² and tolerance accuracy
- `visualize_predictions()` — draws true (blue) vs predicted (red) steering arrows on test frames
- `DrivingSimulator` — replays test frames one at a time, keeping a 100-frame steering history
- Saves `best_driving_model.h5`, `autonomous_driving_model.h5` and `driving_model_data.pkl` to `/content/`

---

## Results

All numbers come from the saved outputs of the notebook run (CPU runtime, about 19 s per epoch). Steering angles are normalised to [−1, 1].

### Held-out test set (2,411 frames)

| Metric | Value |
|--------|-------|
| RMSE | 0.1037 |
| MAE | 0.0686 |
| R² | 0.3725 |
| Within ±0.05 | 52.1% |
| Within ±0.10 | 82.0% |
| Within ±0.15 | 89.5% |

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/tolerance-accuracy-dark.png">
  <img alt="Bar chart: 52.1% of test frames within ±0.05, 82.0% within ±0.10, 89.5% within ±0.15" src="assets/tolerance-accuracy-light.png" width="100%">
</picture>

### Frame-by-frame replay (`DrivingSimulator`, first 200 test frames)

| Metric | Value |
|--------|-------|
| Mean absolute error | 0.0730 |
| Max absolute error | 0.8520 |
| Frames with error < 0.1 | 83.0% |

### Training curves

Validation loss fell from 0.1575 (epoch 1) to **0.0095 at epoch 50**, the best epoch; it was still improving when the 50-epoch budget ran out, so EarlyStopping never triggered. ReduceLROnPlateau halved the learning rate at epochs 8 (→ 5e-4) and 18 (→ 2.5e-4). Training loss sits above validation loss because it is measured with dropout active and averaged over each epoch. The single spike at epoch 14 recovered the next epoch.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/training-loss-dark.png">
  <img alt="Line chart of train and validation MSE for epochs 2 to 50; validation MSE reaches its best value of 0.0095 at epoch 50" src="assets/training-loss-light.png" width="100%">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/training-mae-dark.png">
  <img alt="Line chart of train and validation MAE for epochs 2 to 50; validation MAE ends at 0.0645" src="assets/training-mae-light.png" width="100%">
</picture>

### Reading the numbers: low error, modest R²

RMSE, MAE and tolerance accuracy look strong, while R² is only 0.37. Both are true, and the label distribution explains why:

<img alt="Notebook histogram: steering angles are heavily concentrated at 0, with a long tail on both sides; throttle is mostly at 1.0" src="assets/notebook-steering-distribution.png" width="100%">

- More than half of the recorded frames fall in the histogram bin at 0 (straight driving). A model that stays close to zero already scores well on RMSE, MAE and "within ±0.10".
- R² compares the model's error to the variance of the labels. Because that variance is small and mostly comes from the rarer sharp-turn frames, R² is a strict measure of how well those turns are predicted.
- The notebook's true-vs-predicted scatter plot shows predictions compressed toward zero: large left and right angles are systematically under-predicted. The 0.8520 max replay error is one such frame.
- In the notebook's 50-frame interactive `simulate` run, 46 of 50 predictions fell in the STRAIGHT band (|steering| ≤ 0.1).

So the model has learned lane-keeping on gentle sections well and sharp turns only partially. Fixing that is the first item on the roadmap.

### Sample predictions

<img alt="Eight preprocessed test frames with true (blue) and predicted (red) steering arrows; all eight predictions are within 0.1 of the true angle" src="assets/notebook-steering-predictions.png" width="100%">

---

## Project Structure

```
Autonomous-Driving-Simulation-Model/
│
├── Autonomous_Driving_Simulation_Model.ipynb   # Full pipeline in one Colab cell, with saved outputs
├── requirements.txt                            # Python packages the notebook imports
├── LICENSE                                     # MIT
├── README.md                                   # This file
│
└── assets/
    ├── architecture.mmd                        # Mermaid source of the pipeline diagram
    ├── architecture-light.png / .svg           # Pipeline diagram (light theme)
    ├── architecture-dark.png / .svg            # Pipeline diagram (dark theme)
    ├── tolerance-accuracy-light.png / -dark.png
    ├── training-loss-light.png / -dark.png
    ├── training-mae-light.png / -dark.png
    ├── notebook-steering-distribution.png      # Original notebook figure
    └── notebook-steering-predictions.png       # Original notebook figure
```

---

## Quickstart — Google Colab

[![Open in Colab](https://img.shields.io/badge/Open%20in-Colab-yellow)](https://colab.research.google.com/github/KartikPalsetty/Autonomous-Driving-Simulation-Model/blob/main/Autonomous_Driving_Simulation_Model.ipynb)

**Step 1** — Open the notebook with the badge above. A GPU runtime is optional; the saved run used CPU.

**Step 2** — Get the Udacity simulator sample training data as a ZIP. The notebook prints the sources it accepts; the ZIP must contain `driving_log.csv` next to an `IMG/` folder.

**Step 3** — Run the cell. Dependencies install automatically:
```python
os.system('pip install -q tensorflow opencv-python-headless pillow matplotlib seaborn scikit-learn tqdm albumentations')
```

**Step 4** — If the online sources fail (as they did in the saved run), upload the ZIP at the `files.upload()` prompt. Check that the output prints `Found log file: .../driving_log.csv`.

**Step 5** — After training, the cell enters an interactive loop. Type `stats`, `test`, `simulate` or `upload`, and `quit` to finish.

---

## Quickstart — Local

```bash
git clone https://github.com/KartikPalsetty/Autonomous-Driving-Simulation-Model.git
cd Autonomous-Driving-Simulation-Model
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt jupyter
jupyter notebook Autonomous_Driving_Simulation_Model.ipynb
```

The notebook is written for Colab. To run it locally, replace the `files.upload()` block with a path to your extracted dataset (the loader searches `/content/driving_data/**/driving_log.csv`) and change the `/content/` output paths to a local folder.

---

## How It Works

Once the cell has run, these objects and functions are in the notebook session.

### Predict steering for one frame

```python
img       = cv2.imread("frame.jpg")                  # BGR, 160x320 like the simulator
processed = preprocess_image(img)                    # crop -> YUV -> blur -> 66x200 -> [0, 1]
pred      = nvidia_model.predict(processed.reshape(1, IMG_HEIGHT, IMG_WIDTH, IMG_CHANNELS), verbose=0)[0][0]
direction = "LEFT" if pred < -0.1 else "RIGHT" if pred > 0.1 else "STRAIGHT"
```

### Build and train the model

```python
nvidia_model = build_nvidia_model()
nvidia_model.compile(optimizer=Adam(learning_rate=1e-3), loss='mse', metrics=['mae'])

callbacks = [
    EarlyStopping(patience=10, restore_best_weights=True, monitor='val_loss'),
    ReduceLROnPlateau(patience=5, factor=0.5, min_lr=1e-6),
    ModelCheckpoint('/content/best_driving_model.h5', save_best_only=True, monitor='val_loss'),
]
history_nvidia = nvidia_model.fit(X_train, y_train, epochs=50, batch_size=64,
                                  validation_data=(X_val, y_val), callbacks=callbacks)
```

### Replay test frames through the simulator

```python
simulator = DrivingSimulator(nvidia_model, IMG_HEIGHT, IMG_WIDTH)
for i in range(200):
    predicted = simulator.predict_steering((X_test[i] * 255).astype(np.uint8))
print(simulator.get_stats())   # current, mean and std of the steering history
```

### Visualise predictions

```python
visualize_predictions(nvidia_model, X_test, y_test, num_samples=8)
```

---

## Configuration

Named constants in the notebook:

```python
IMG_HEIGHT   = 66
IMG_WIDTH    = 200
IMG_CHANNELS = 3
```

Other settings are inline literals in the code:

| Setting | Value | Where |
|---------|-------|-------|
| Road crop | rows 60–135 | `preprocess_image()` |
| Augmentation | flip p=0.5, brightness ×[0.5, 1.5] p=0.5, shift ±20 px p=0.3 | `augment_image()` |
| Test split | 20%, `random_state=42` | `train_test_split` |
| Validation split | 15% of the remainder | `train_test_split` |
| Optimizer | Adam, learning rate 1e-3 | `compile()` |
| Loss / metric | MSE / MAE | `compile()` |
| Epochs / batch size | 50 / 64 | `fit()` |
| EarlyStopping | patience 10, restore best weights | callbacks |
| ReduceLROnPlateau | patience 5, factor 0.5, min LR 1e-6 | callbacks |
| Dropout | 0.5, 0.3, 0.2 | `build_nvidia_model()` |
| Direction band | \|steering\| ≤ 0.1 → STRAIGHT | interactive CLI |

---

## Tech Stack

| Package | Purpose |
|---------|---------|
| `tensorflow` (Keras) | CNN definition, training, callbacks, `.h5` export |
| `opencv-python-headless` | Image decoding, crop, YUV conversion, blur, resize, augmentation |
| `numpy` / `pandas` | Arrays, driving-log parsing, replay statistics |
| `scikit-learn` | `train_test_split`, MSE / MAE / R² |
| `matplotlib` | Sample grids, distributions, evaluation plots (`seaborn` is imported too) |
| `datasets` | Hugging Face fallback loaders (failed in the saved run) |
| `requests`, `tqdm` | Online dataset fallback, progress bars (`Pillow` is imported but unused) |

---

## Honest Limitations

This is a **well-instrumented offline baseline**, not a driving agent:

- **No closed-loop test.** The model was never connected to the Udacity simulator to drive a lap. `DrivingSimulator` replays recorded test frames; it does not feed the model's steering back into a car. Offline error and on-track driving quality can differ a lot.
- **Optimistic split.** Augmentation happens before `train_test_split`, so a frame and its augmented copy can land in different splits. Neighbouring frames from the same recording are also near-duplicates. A split by recording segment would give a stricter estimate.
- **Under-steering on sharp turns.** The label distribution is dominated by zero-angle frames and predictions are compressed toward zero (R² 0.3725). See *Reading the numbers* under Results.
- **Single dataset, single track.** 8,036 frames from the simulator sample data, center camera only; left/right cameras and throttle are not used for training.
- **Training was budget-limited.** The best validation loss was at the last epoch, so more epochs might still help.
- **Colab-specific I/O.** Dataset upload uses `google.colab.files.upload`, and outputs go to `/content/`. If the uploaded ZIP has no log file, the loader falls back to random or synthetic labels; check the printed `Found log file` line.
- **Legacy model format.** Models are saved as `.h5`, which Keras flags as legacy.

---

## Roadmap

- [ ] Rebalance the training data (down-sample zero-angle frames) to improve sharp-turn steering and R²
- [ ] Split by recording segment and augment only the training set
- [ ] Use left/right camera frames with a steering offset for recovery examples
- [ ] Closed-loop evaluation in the Udacity simulator (autonomous mode) with a socket-based driver script
- [ ] Train and compare the `build_mobilenet_model()` transfer-learning variant
- [ ] Apply `DrivingSimulator.smooth_steering()` in the replay loop and measure its effect
- [ ] Move the pipeline into Python modules and save models in the native `.keras` format

---

## License

MIT License — see [LICENSE](LICENSE).

---

*Built as a learning project in end-to-end imitation learning. The metrics above describe offline steering prediction on recorded simulator frames, not autonomous driving performance.*
