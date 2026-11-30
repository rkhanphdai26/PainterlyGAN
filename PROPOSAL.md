# Track A Proposal: Reproducing and Extending CycleGAN with Data Augmentation for Monet Style Transfer

### 1. Benchmark Paper
* **Full Citation:** G. Lugo-Torres, J. E. Valdez-Rodríguez, D. A. Peralta-Rodríguez, and H. Calvo, *"Comparison of Transfer Style Using a CycleGAN Model with Data Augmentation,"* **Computación y Sistemas**, vol. 27, no. 4, pp. 941–950, 2023. DOI: `10.13053/cys-27-4-4775`.
* **Venue:** Peer-reviewed Scopus/SciELO journal (*Computación y Sistemas*, Vol. 27, No. 4, 2023).
* **Paper & Code Links:**
  * **Full Paper PDF:** https://ipn.mx
  * **Official Code Repository:** https://github.comLugo1025/Monet-CGAn

---

### 2. Result to Reproduce
* **Target Table & Figure:** **Table 2** and **Figure 3** in Lugo-Torres et al. (2023), reproducing the U-Net CycleGAN training and evaluation pipeline on the `Monet300` unpaired dataset (300 Claude Monet paintings and 7,038 real-world photographs at 256 × 256 RGB).
* **Paper's Reported Benchmark Numbers (Table 2 — `Monet300` Baseline):**
  * **100 epochs:** `48.2689` (Memorization-informed Fréchet Inception Distance, lower is better)
  * **150 epochs (best baseline):** `43.9139`
  * **Qualitative Result (Figure 3):** Visual comparison grids showing real photographs translated into Monet-style impressionist paintings.

---

### 3. Research Question
> *"Does replacing transposed convolutions with bilinear resize-convolutions and adding data augmentation reduce checkerboard artifacts and improve Fréchet Inception Distance (FID) compared to the baseline U-Net CycleGAN on the 300-image Monet dataset?"*

---

### 4. Data and Compute
* **Dataset:** The unpaired artistic style-transfer dataset used in Lugo-Torres et al. (2023), consisting of **300 authentic Claude Monet paintings** (target style domain) and **7,038 real-world photographs** (source content domain), standardized to 256 × 256 RGB resolution.
* **Compute Environment:** Local workstation equipped with an **NVIDIA GeForce RTX 5060 Laptop GPU** (8 GB VRAM, PyTorch + CUDA, ~20 seconds per epoch), with Google Colab (T4 GPU) available as a backup environment.

---

### 5. Project Plan & Fallback
* **Checkpoint (Friday, 4 December 2026):**
  * Upload and push the working **baseline `Monet300` CycleGAN model** (`dataset.py`, `models.py`, `losses.py`, `train.py`, `evaluate.py`) to GitHub along with sample visual outputs for the class check-in.
* **Final Hand-In (Friday, 18 December 2026):**
  * Compute quantitative **FID** (`pytorch-fid`) and **SSIM** scores, evaluate the Bilinear Resize-Convolution + Data Augmentation extension over 25–50 epochs, submit the 4–6 page IEEE conference paper (with 8+ real references and an LLM usage disclosure), and link the completed Python skills profile in `README.md`.
* **Fallback Plan:**
  * If multi-epoch extension runs face time constraints before December 18, compare the baseline and resize-convolution models at a matched 25-epoch budget and analyze visual artifact reduction alongside FID/SSIM trade-offs.

---

### References
1. G. Lugo-Torres, J. E. Valdez-Rodríguez, D. A. Peralta-Rodríguez, and H. Calvo, "Comparison of transfer style using a CycleGAN model with data augmentation," *Computación y Sistemas*, vol. 27, no. 4, pp. 941–950, 2023.
2. J.-Y. Zhu, T. Park, P. Isola, and A. A. Efros, "Unpaired image-to-image translation using cycle-consistent adversarial networks," in *Proc. IEEE ICCV*, 2017, pp. 2223–2232.
