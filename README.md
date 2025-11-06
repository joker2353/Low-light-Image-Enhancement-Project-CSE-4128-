🎨 Low‑Light Image Enhancement Pipeline (Streamlit)

An interactive Streamlit app for enhancing low‑light images using a two‑stage pipeline:

- **Stage 1**: Illumination estimation (FFT smoothing) + reflectance recovery + adaptive gamma
- **Stage 2**: Gaussian blur + unsharp masking for crisp details

Built with `numpy`, `opencv-python`, `scipy`, `Pillow`, and `matplotlib`. The UI lets you run the full pipeline or step through each stage with live parameter control.


🔧 Installation

Prerequisites: Python 3.9+ recommended.

```bash
pip install -r requirements_streamlit.txt
```


▶️ Run the App

Either of the following will start the Streamlit UI on `http://localhost:8501`:

```bash
python run_streamlit.py
# or
streamlit run streamlit_app.py --server.port=8501 --server.address=localhost
```


🖼️ Quick Visual Overview

Side‑by‑side comparison of an example `input.jpg` with Stage 1 and Stage 2 outputs:

<table>
  <tr>
    <th>Input</th>
    <th>Stage 1 Output</th>
    <th>Stage 2 Output</th>
  </tr>
  <tr>
    <td><img src="input.jpg" alt="Input" width="300"></td>
    <td><img src="stage1_output.png" alt="Stage 1 Output" width="300"></td>
    <td><img src="stage2_simple_output.png" alt="Stage 2 Output" width="300"></td>
  </tr>
  <tr>
    <td align="center"><em>Original low‑light image</em></td>
    <td align="center"><em>Illumination + FFT + Adaptive Gamma</em></td>
    <td align="center"><em>Gaussian Blur + Unsharp Masking</em></td>
  </tr>
  
</table>


🧭 How It Works (Sequence Diagram)

```mermaid
sequenceDiagram
    autonumber
    actor User
    participant UI as Streamlit UI (streamlit_app.py)
    participant CP as Complete Pipeline (complete_pipeline.py)
    participant S1 as Stage 1
    participant S2 as Stage 2

    User->>UI: Upload image / select mode / set parameters
    UI->>UI: If Step‑by‑Step → compute_step_by_step()
    UI->>CP: If Complete → complete_enhancement_pipeline()

    CP->>S1: stage1_enhancement(fft_sigma, block_size, epsilon, gamma_factor, min_illumination)
    S1-->>CP: stage1_result
    CP->>S2: stage2_simple_enhancement(blur_kernel, blur_sigma, sharpen_strength)
    S2-->>CP: stage2_result
    CP-->>UI: final_enhanced + metrics
    UI-->>User: Show Before/After, All Stages, and Metrics
```


🧩 Features

- **Two Modes**
  - 🚀 Complete Pipeline: One‑click full enhancement
  - 🔧 Step‑by‑Step: Explore each algorithmic stage individually
- **Live Controls**: Adjust FFT sigma, block size, gamma factor, blur kernel, sigma, sharpening strength
- **Rich Views**: Before/After, per‑stage gallery, and numeric metrics (PSNR, MSE, contrast, brightness)
- **Dark UI** with wide layout and responsive controls


⚙️ Key Parameters (defaults in UI)

- **FFT Sigma**: Controls illumination smoothing in frequency domain
- **Block Size**: Region size for adaptive gamma computation
- **Gamma Factor**: Strength of adaptive gamma correction
- **Epsilon**: Numerical stability in reflectance recovery
- **Min Illumination**: Lower bound when estimating illumination
- **Blur Kernel / Sigma**: Gaussian blur parameters for Stage 2
- **Sharpen Strength**: Unsharp masking intensity


📁 Project Structure

```
.
├─ complete_pipeline.py        # Orchestrates Stage 1 + Stage 2 + metrics
├─ stage1.py                   # Stage 1 enhancement (illumination, FFT, gamma)
├─ stage2_simple.py            # Stage 2 enhancement (blur + unsharp)
├─ streamlit_app.py            # Streamlit UI (Complete / Step‑by‑Step modes)
├─ run_streamlit.py            # Launcher for the Streamlit app
├─ requirements_streamlit.txt  # Python dependencies
├─ input.jpg                   # Example input image
├─ stage1_output.png           # Example Stage 1 output
└─ stage2_simple_output.png    # Example Stage 2 output
```


🧪 Verifying Setup

```bash
python -c "import streamlit, cv2, PIL, numpy, scipy, matplotlib; print('OK')"
```


🛠 Troubleshooting

- If Streamlit doesn’t start, ensure dependencies are installed and the correct Python is used: `where python` (Windows) / `which python` (macOS/Linux).
- For OpenCV GUI/warnings in terminal, it’s normal as the app renders in browser.
- Large images may process slowly; try smaller inputs or adjust parameters.


📜 License

MIT — feel free to use and adapt with attribution.


🙌 Acknowledgements

Thanks to the open‑source communities behind Streamlit, NumPy, SciPy, OpenCV, Pillow, and Matplotlib.


