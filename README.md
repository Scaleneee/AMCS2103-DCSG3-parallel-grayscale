# RGB-to-Grayscale Image Conversion with OpenMP, MPI and CUDA
 
Group assignment for **AMCS2103 Parallel and Distributed Computing**, TAR UMT (Group 3).
 
This project converts large RGB images to grayscale using a sequential C++ program and three parallel versions (OpenMP, MPI and CUDA), and compares their performance on 10 image sizes from 10 to 302.5 million pixels.
 
Every version uses the same integer formula, so all outputs can be checked with the same checksum:
 
```
gray = (299 * R + 587 * G + 114 * B + 500) / 1000
```
 
## Team
 
| Member | Part |
|---|---|
| Lee Ying Fang | OpenMP |
| Ong Yue Xin | MPI |
| Brian Chew Qi Heng | CUDA |
 
## Folder Structure
 
```
amcs2103-parallel-grayscale/
├── README.md
├── third_party/stb/        stb_image.h, stb_image_write.h
├── images/                 panorama.jpg, make_panorama_tests.py
├── sequential/             grayscale_seq.cpp
├── openmp/                 OpenMP source code
├── mpi/                    MPI source code
├── cuda/                   grayscale_cuda.cu, Grayscale_CUDA.ipynb
└── results/                full_results.csv, figures/
```
 
## Test Images
 
The test images are not included because of their size (6.7 to 70.9 MB each). Generate them from the source image:
 
```bash
cd images
python make_panorama_tests.py panorama.jpg test_images
```
 
This creates 10 images with a 10:1 ratio, from 10,000 x 1,000 to 55,000 x 5,500 pixels.
 
Source image: AOiF. (n.d.). *[Colourful abstract painting of swirling galaxies and stars]* [Pin]. Pinterest. https://pin.it/6ZFlT7T80
 
## Results
 
The results used in the report are in `results/full_results.csv` (3 iterations x 5 runs for each image size).
 
- CUDA total speedup: about **4.0x to 5.5x** over the sequential program
- CUDA kernel-only speedup: about **60x to 95x**
- Data transfer between CPU and GPU takes more than **92%** of the CUDA execution time
- The output checksums of the sequential and CUDA programs match for all 30 runs
 
## Acknowledgements
 
Image loading and saving use [stb_image and stb_image_write](https://github.com/nothings/stb) by Sean Barrett (public domain / MIT).
 
