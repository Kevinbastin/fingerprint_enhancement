# Fingerprint Enhancement using High-Pass Fourier Filtering

This project enhances fingerprint images in the frequency domain using a high-pass Fourier filtering pipeline. The implementation applies FFT-based filtering to suppress low-frequency background content and improve ridge visibility for downstream biometric tasks.

## Features

- Frequency-domain enhancement with 2D FFT and inverse FFT
- Three high-pass filter options:
  - Butterworth (default)
  - Gaussian
  - Ideal
- CLAHE-based local contrast refinement
- Automatic generation of:
  - Complete visual project report
  - Filter comparison figure
  - Enhanced output image
  - Text documentation

## Project Structure

- `fingerprint_enhancement.py`: Main enhancement and reporting pipeline
- `fingerprint.jpg`, `fingerprint1.jpg`: Sample input images
- `fingerprint_output/`: Generated outputs

## Requirements

- Python 3.10+
- OpenCV (`opencv-python`)
- NumPy
- Matplotlib

## Setup

1. Create and activate a virtual environment (optional but recommended).
2. Install dependencies:

   ```bash
   pip install opencv-python numpy matplotlib
   ```

## Run

Execute the script from the project root:

```bash
python fingerprint_enhancement.py
```

## Generated Output Files

After execution, the following files are written to `fingerprint_output/`:

- `complete_project_report.png`
- `filter_comparison.png`
- `enhanced_final.jpg`
- `documentation.txt`

## Method Summary

Let the input image be $f(x,y)$.

1. Compute FFT: $F(u,v)=\mathcal{F}\{f(x,y)\}$
2. Build high-pass filter $H(u,v)$
3. Filter in frequency domain: $G(u,v)=F(u,v)\cdot H(u,v)$
4. Reconstruct with inverse FFT: $g(x,y)=\mathcal{F}^{-1}\{G(u,v)\}$
5. Apply blending and CLAHE for final enhancement

This approach improves ridge detail while reducing slowly varying background components.

## Notes

- If `fingerprint1.jpg` is missing, the script can generate a synthetic sample image.
- Default configuration uses a Butterworth high-pass filter with cutoff frequency 30.

## License

Add your preferred license before public distribution.
