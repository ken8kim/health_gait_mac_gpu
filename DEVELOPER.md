# Developer Documentation - Health&Gait GPU Environment

Welcome to the **Health&Gait** developer documentation. This guide is designed to help you quickly set up the repository, understand the input/output data formats, and run dataset partitioning, feature/parameter estimation, and model training pipelines.

---

## 1. Directory Structure

The repository is structured as follows:
```text
├── code/
│   ├── create_partitions/        # Stratified cross-validation splitting logic
│   ├── gait_estimation/          # Analytical parameter extraction from pose/seg
│   ├── train/                    # MLP, XGBoost, and MoviNet (regression/classification)
│   └── visualization/            # Script helpers for dataset graphs
├── configfiles/
│   ├── grid_search.json          # Search space parameters for XGBoost
│   └── train_configfile.json     # Absolute paths configuration file for models
├── partitions/                   # Pre-generated patient cross-validation lists
│   ├── Age/
│   ├── Sex/
│   └── Weight/
├── scripts/                      # Orchestration shell scripts and validations
│   ├── create_partitions.sh
│   ├── gait_parameters_estimation.sh
│   └── technical_validation.py
├── DEVELOPER.md                  # This developer guide
├── README.md                     # Main repository overview
├── requirements.txt              # Legacy Linux dependencies
├── requirements-mac.txt          # macOS-compatible dependencies
└── verify_gpu_training.py        # Diagnostic script for GPU check
```

---

## 2. Environment Setup

The repository dependencies differ between Linux and macOS. Use the guidelines below to set up your environment.

### A. macOS (Apple Silicon GPU - Metal/MPS)
macOS uses the `PluggableDevice` architecture via the `tensorflow-metal` plugin to accelerate neural networks. 

1. **Prerequisite**: Install Xcode Command Line Tools:
   ```bash
   xcode-select --install
   ```
2. **Create Python 3.11 Environment** (using `uv` or `conda`):
   ```bash
   # Using uv (recommended for speed)
   uv venv --python 3.11
   source .venv/bin/activate
   ```
3. **Install Dependencies**:
   ```bash
   # Install macOS specific requirements
   uv pip install -r requirements-mac.txt
   
   # Force setuptools compatibility for older wandb packages
   uv pip install "setuptools<=80.10.2" pycocotools tensorflow-datasets
   ```

### B. Linux (CUDA GPU)
Linux uses the standard CUDA toolkit.
```bash
conda create --name healthgait-env --file requirements.txt
conda activate healthgait-env
```

---

## 3. Input & Output Specs

Here is the exact layout of the data models passed between scripts.

### A. Patient Attributes (`participants_measures.csv`)
*   **Format**: Tabular CSV
*   **Purpose**: Ground truth labels and metadata.
*   **Attributes**:
    *   `ID` (string, e.g. `PA000` to `PA398`)
    *   `Sex` (int, `0` for female, `1` for male)
    *   `Age` (int, years)
    *   `PA_level` (string, `Active` or `Non active`)
    *   `Height` (float, cm)
    *   `Weight` (float, kg)
    *   `BMI` (float, kg/m²)
    *   `WaistC`, `HipC`, `NeckC` (float, body circumferences in cm)

### B. Pose Detections (AlphaPose Output)
*   **Format**: JSON directories (`./pose/PA000/UGS/...json`)
*   **Attributes**: List of objects containing keypoints:
    ```json
    [
      {
        "frame": 1,
        "joints": {
          "l_ankle": {"x": 342.1, "y": 482.3},
          "r_ankle": {"x": 358.4, "y": 489.1}
        }
      }
    ]
    ```

### C. Estimated Parameters (`gait_parameters_estimation.csv`)
*   **Format**: Tabular CSV
*   **Purpose**: Extracted biological features compiled by pose calculations.
*   **Attributes**:
    *   `Step_UGS` / `Step_FGS` (cm, step distance)
    *   `Stride_UGS` / `Stride_FGS` (cm, stride distance)
    *   `Cadence_UGS` / `Cadence_FGS` (steps/min, cadence rate)
    *   `Speed_UGS` / `Speed_FGS` (m/s, physical velocity)

---

## 4. Pipeline Execution Steps

### Step 1: Stratified Cross-Validation Splitting
Partitions the dataset in a stratified manner:
```bash
bash scripts/create_partitions.sh \
  -p /path/to/participants_measures.csv \
  -o ./partitions
```
*   **Output**: Creates JSON files listing patient IDs under `./partitions/Sex/partition_0.json` (to `partition_3.json`).

### Step 2: Physical Gait Estimation
Computes physical gait properties from frame-by-frame joint movements:
```bash
bash scripts/gait_parameters_estimation.sh \
  -p /path/to/participants_measures.csv \
  -s /path/to/sensors \
  -e /path/to/segmentations \
  -o ./gait_parameters_estimation.csv \
  -k 4.2 \
  -f 29.97
```
*   **Output**: A new CSV file containing calculated walking features for each participant.

### Step 3: Model Training and Validation
Trains classifiers/regressors to estimate health factors (Sex, Weight, Age):

1. Edit `configfiles/train_configfile.json` to fill in paths.
2. Run validation scripts:
   ```bash
   python scripts/technical_validation.py \
     --config configfiles/train_configfile.json \
     --targets Sex Weight Age \
     --methods MoviNet XGBoost MLP \
     --device 0
   ```
   *Note: Use `--device -1` to force CPU-only fallback.*

*   **Outputs**:
    *   Confusion matrix plots saved as `cm.svg`.
    *   Validation metrics saved as `results.csv`.
    *   Classification error analysis logs saved as `classification_fails.json`.

---

## 5. macOS PluggableDevice GPU Initialization

When calling `technical_validation.py` with `--device 0` on macOS, the backend relies on our updated `init_GPU()` hook in `code/train/`:

```python
def init_GPU(device):
    os.environ["CUDA_VISIBLE_DEVICES"] = str(device)

    # Disable GPU and fallback to CPU cleanly on macOS/Linux
    if str(device) == '-1' or (isinstance(device, int) and device < 0):
        tf.config.set_visible_devices([], 'GPU')
        print("GPU disabled, running on CPU.")
        return

    gpus = tf.config.list_physical_devices('GPU')
    if gpus:
        try:
            # Configure memory growth for Metal / CUDA
            for gpu in gpus:
                tf.config.experimental.set_memory_growth(gpu, True)
            logical_gpus = tf.config.list_logical_devices('GPU')
            print(len(gpus), "Physical GPUs,", len(logical_gpus), "Logical GPUs.")
        except RuntimeError as e:
            print("Error initializing device:", e)
```

---

## 6. Verification and Troubleshooting

### Running GPU Test
To check if your local environment is correctly mapping operations to the GPU, run the included check script:
```bash
python verify_gpu_training.py
```
If successful, you will see output confirming device placement:
```text
Metal device set to: Apple M5 Pro
Created TensorFlow device (/job:localhost/replica:0/task:0/device:GPU:0)
Plugin optimizer for device_type GPU is enabled.
Training step completed successfully!
```

### Common Issues
*   **NumPy Version Conflicts**: Older TensorFlow versions crash with NumPy 2.x. Ensure `numpy<2` is enforced (`numpy==1.26.4` is recommended).
*   **pkg_resources Not Found**: Newer versions of `setuptools` (>=82.0.0) removed `pkg_resources`. If `wandb` or other legacy modules crash with this error, downgrade setuptools:
    ```bash
    pip install "setuptools<=80.10.2"
    ```
*   **No wheels found for tensorflow-text**: `tf-models-official` requires `tensorflow-text` which does not support macOS `arm64` wheels for older versions. Install `tf-models-official` with `--no-deps` to bypass, and install requirements manually.
