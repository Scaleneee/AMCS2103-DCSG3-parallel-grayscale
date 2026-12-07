// ============================================================================
//  grayscale_cuda.cu
//  CUDA (GPU) RGB-to-grayscale image conversion
//
//  Usage (run from inside the cuda/ folder):
//      ./grayscale_cuda <input> <output.png | none> [runs] [threadsPerBlock | sweep]
//                       [pixel | stride] [results.csv]
//
//      results.csv : where to append the result row
//                    (default ../results/results_cuda.csv)
//
//  Compile (from inside the cuda/ folder; T4 GPU = sm_75):
//      nvcc -O3 -arch=sm_75 -I../third_party/stb grayscale_cuda.cu -o grayscale_cuda
// ============================================================================

#define STB_IMAGE_IMPLEMENTATION
#include "stb_image.h"
#define STB_IMAGE_WRITE_IMPLEMENTATION
#include "stb_image_write.h"

#include <cuda_runtime.h>

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

// ---------------------------------------------------------------------
// CUDA_CHECK: wraps every CUDA API call. If the call fails, print the
// error with the file and line number, then stop the program.
// ---------------------------------------------------------------------
#define CUDA_CHECK(call)                                                   \
    do {                                                                   \
        cudaError_t err_ = (call);                                         \
        if (err_ != cudaSuccess) {                                         \
            fprintf(stderr, "CUDA error: %s\n  at %s:%d\n  call: %s\n",    \
                    cudaGetErrorString(err_), __FILE__, __LINE__, #call);  \
            exit(EXIT_FAILURE);                                            \
        }                                                                  \
    } while (0)

// ---------------------------------------------------------------------
// The grayscale formula for ONE pixel.
// __host__ __device__ = this function can run on the CPU (host) AND the
// GPU (device), so both versions use exactly the same calculation.
// ---------------------------------------------------------------------
__host__ __device__ inline unsigned char grayPixel(unsigned char r,
                                                   unsigned char g,
                                                   unsigned char b)
{
    return static_cast<unsigned char>((299 * r + 587 * g + 114 * b + 500) / 1000);
}

// =====================================================================
//  GPU KERNELS
//  __global__ = a kernel: a function that runs on the GPU and is
//  started from the CPU. Thousands of threads run it at the same time.
// =====================================================================

// ---------------------------------------------------------------------
// Kernel 1: ONE THREAD PER PIXEL
// Each thread works out which pixel it owns from its position:
//   blockIdx.x  = which block this thread is in
//   blockDim.x  = how many threads are in one block
//   threadIdx.x = this thread's position inside its block
// Pixels are independent, so threads never need to talk to each other.
// ---------------------------------------------------------------------
__global__ void rgbToGrayPerPixel(const unsigned char* __restrict__ rgb,
                                  unsigned char* __restrict__ gray,
                                  long long numPixels)
{
    // 64-bit index: the largest image has 302.5 million pixels
    long long i = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;

    // Boundary check: the last block may have more threads than pixels left
    if (i < numPixels) {
        gray[i] = grayPixel(rgb[3 * i], rgb[3 * i + 1], rgb[3 * i + 2]);
    }
}

// ---------------------------------------------------------------------
// Kernel 2: GRID-STRIDE LOOP (thread coarsening)
// Launch a fixed, smaller number of threads. Each thread converts pixel
// i, then jumps forward by the total number of threads (the "stride")
// and converts the next one, until the image is finished.
// ---------------------------------------------------------------------
__global__ void rgbToGrayGridStride(const unsigned char* __restrict__ rgb,
                                    unsigned char* __restrict__ gray,
                                    long long numPixels)
{
    // blockDim.x = the size of the block (how many threads)
    // gridDim.x = the size of the grid (how many blocks)
    long long stride = static_cast<long long>(blockDim.x) * gridDim.x;
    for (long long i = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < numPixels; i += stride) {
        gray[i] = grayPixel(rgb[3 * i], rgb[3 * i + 1], rgb[3 * i + 2]);
    }
}

// =====================================================================
//  CPU HELPERS
// =====================================================================

// Sequential version (same as grayscale_seq.cpp) - gives Ts and the
// reference image used to verify the GPU result.
void rgbToGraySequential(const unsigned char* rgb, unsigned char* gray, long long numPixels)
{
    for (long long i = 0; i < numPixels; i++) {
        gray[i] = grayPixel(rgb[3 * i], rgb[3 * i + 1], rgb[3 * i + 2]);
    }
}

unsigned long long checksum(const unsigned char* data, long long n)
{
    unsigned long long sum = 0;
    for (long long i = 0; i < n; i++) sum += data[i];
    return sum;
}

bool endsWith(const std::string& s, const std::string& suffix)
{
    return s.size() >= suffix.size() &&
           s.compare(s.size() - suffix.size(), suffix.size(), suffix) == 0;
}

// Number of blocks to launch for the chosen kernel
unsigned int blocksFor(const std::string& kernel, long long numPixels,
                       int threadsPerBlock, const cudaDeviceProp& prop)
{
    long long needed = (numPixels + threadsPerBlock - 1) / threadsPerBlock;  // round up
    if (kernel == "stride") {
        // Enough blocks to fill every SM several times, but no more
        long long perSM = prop.maxThreadsPerMultiProcessor / threadsPerBlock;
        if (perSM < 1) perSM = 1;
        long long target = static_cast<long long>(prop.multiProcessorCount) * perSM * 4;
        if (target < needed) needed = target;
    }
    return static_cast<unsigned int>(needed);
}

// Launch the chosen kernel, then check that the launch succeeded
void launchKernel(const std::string& kernel, unsigned int blocks, int threadsPerBlock,
                  const unsigned char* d_rgb, unsigned char* d_gray, long long numPixels)
{
    // <<<blocks, threadsPerBlock>>> = the "execution configuration":
    // how many blocks, and how many threads in each block
    if (kernel == "stride")
        rgbToGrayGridStride<<<blocks, threadsPerBlock>>>(d_rgb, d_gray, numPixels);
    else
        rgbToGrayPerPixel<<<blocks, threadsPerBlock>>>(d_rgb, d_gray, numPixels);
    CUDA_CHECK(cudaGetLastError());   // catches bad launch settings
}

void printGpuInfo(const cudaDeviceProp& prop)
{
    printf("===== GPU Information =====\n");
    printf("GPU name              : %s\n", prop.name);
    printf("Compute capability    : %d.%d\n", prop.major, prop.minor);
    printf("Streaming MPs (SMs)   : %d\n", prop.multiProcessorCount);
    printf("Max threads per block : %d\n", prop.maxThreadsPerBlock);
    printf("Max threads per SM    : %d\n", prop.maxThreadsPerMultiProcessor);
    printf("Max resident threads  : %d\n",
           prop.multiProcessorCount * prop.maxThreadsPerMultiProcessor);
    printf("Global memory         : %.2f GB\n\n",
           prop.totalGlobalMem / (1024.0 * 1024.0 * 1024.0));
}

// =====================================================================
//  MAIN
// =====================================================================
int main(int argc, char* argv[])
{
    // ---------------- 0. Read command-line arguments ----------------
    if (argc < 3) {
        fprintf(stderr, "Usage: %s <input> <output.png | none> [runs] "
                        "[threadsPerBlock | sweep] [pixel | stride] [results.csv]\n", argv[0]);
        return 1;
    }
    const std::string inputPath  = argv[1];
    const std::string outputPath = argv[2];
    int runs = (argc >= 4) ? std::atoi(argv[3]) : 5;
    std::string tpbArg = (argc >= 5) ? argv[4] : "256";
    std::string kernel = (argc >= 6) ? argv[5] : "pixel";
    const std::string csvPath = (argc >= 7) ? argv[6] : "../results/results_cuda.csv";

    if (runs < 1) { fprintf(stderr, "Error: runs must be a positive number.\n"); return 1; }
    if (kernel != "pixel" && kernel != "stride") {
        fprintf(stderr, "Error: kernel must be 'pixel' or 'stride'.\n"); return 1;
    }
    const bool sweep = (tpbArg == "sweep");
    int threadsPerBlock = sweep ? 256 : std::atoi(tpbArg.c_str());

    // ---------------- 1. Check the GPU ----------------
    int deviceCount = 0;
    if (cudaGetDeviceCount(&deviceCount) != cudaSuccess || deviceCount == 0) {
        fprintf(stderr, "Error: no NVIDIA GPU found. In Colab: Runtime > Change runtime type > T4 GPU.\n");
        return 1;
    }
    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    printGpuInfo(prop);

    if (threadsPerBlock < 1 || threadsPerBlock > prop.maxThreadsPerBlock) {
        fprintf(stderr, "Error: threadsPerBlock must be 1..%d.\n", prop.maxThreadsPerBlock);
        return 1;
    }

    // ---------------- 2. Load the image (CPU) ----------------
    int width = 0, height = 0, channels = 0;
    unsigned char* h_rgb = stbi_load(inputPath.c_str(), &width, &height, &channels, 3);
    if (h_rgb == nullptr) {
        fprintf(stderr, "Error: cannot load image '%s': %s\n",
                inputPath.c_str(), stbi_failure_reason());
        return 1;
    }
    const long long numPixels = static_cast<long long>(width) * height;
    const size_t rgbBytes  = static_cast<size_t>(numPixels) * 3;
    const size_t grayBytes = static_cast<size_t>(numPixels);

    // ---------------- 3. Sequential CPU run -> Ts + reference ----------------
    std::vector<unsigned char> h_grayCPU;
    try { h_grayCPU.resize(grayBytes); }
    catch (const std::bad_alloc&) {
        fprintf(stderr, "Error: not enough CPU memory.\n"); stbi_image_free(h_rgb); return 1;
    }
    double seqTotal = 0.0;
    for (int r = 0; r < runs; r++) {
        auto t0 = std::chrono::high_resolution_clock::now();
        rgbToGraySequential(h_rgb, h_grayCPU.data(), numPixels);
        auto t1 = std::chrono::high_resolution_clock::now();
        seqTotal += std::chrono::duration<double, std::milli>(t1 - t0).count();
    }
    const double Ts = seqTotal / runs;

    // ---------------- 4. Pinned (page-locked) host memory ----------------
    // Normal memory can be moved around by the OS, so the GPU must copy it
    // through a hidden temporary buffer. Pinned memory stays in place, so
    // the GPU copies it directly -> faster transfers.
    bool rgbPinned = (cudaHostRegister(h_rgb, rgbBytes, cudaHostRegisterDefault) == cudaSuccess);
    if (!rgbPinned) {
        cudaGetLastError();   // clear the error and continue with normal memory
        printf("Note: could not pin input memory, using normal (pageable) memory.\n");
    }
    unsigned char* h_grayGPU = nullptr;
    bool grayPinned = (cudaMallocHost(&h_grayGPU, grayBytes) == cudaSuccess);
    if (!grayPinned) {
        cudaGetLastError();
        h_grayGPU = static_cast<unsigned char*>(malloc(grayBytes));
        if (h_grayGPU == nullptr) {
            fprintf(stderr, "Error: not enough CPU memory.\n"); stbi_image_free(h_rgb); return 1;
        }
    }

    // ---------------- 5. Allocate GPU (device) memory ----------------
    size_t freeMem = 0, totalMem = 0;
    CUDA_CHECK(cudaMemGetInfo(&freeMem, &totalMem));
    if (rgbBytes + grayBytes > freeMem) {
        fprintf(stderr, "Error: image needs %.2f GB on the GPU, only %.2f GB free.\n",
                (rgbBytes + grayBytes) / 1e9, freeMem / 1e9);
        return 1;
    }
    unsigned char *d_rgb = nullptr, *d_gray = nullptr;   // d_ = device (GPU) pointer
    CUDA_CHECK(cudaMalloc(&d_rgb, rgbBytes));
    CUDA_CHECK(cudaMalloc(&d_gray, grayBytes));

    // CUDA events = GPU timestamps. Kernel launches return to the CPU
    // immediately, so CPU timers would be wrong; events are recorded on
    // the GPU itself.
    cudaEvent_t evStart, evAfterH2D, evAfterKernel, evAfterD2H;
    CUDA_CHECK(cudaEventCreate(&evStart));
    CUDA_CHECK(cudaEventCreate(&evAfterH2D));
    CUDA_CHECK(cudaEventCreate(&evAfterKernel));
    CUDA_CHECK(cudaEventCreate(&evAfterD2H));

    // ---------------- 6. Warm-up (not timed) ----------------
    // The first CUDA work includes one-time start-up cost. Run once first
    // so it does not distort the measured times.
    CUDA_CHECK(cudaMemcpy(d_rgb, h_rgb, rgbBytes, cudaMemcpyHostToDevice));
    launchKernel(kernel, blocksFor(kernel, numPixels, threadsPerBlock, prop),
                 threadsPerBlock, d_rgb, d_gray, numPixels);
    CUDA_CHECK(cudaDeviceSynchronize());

    // ---------------- 7a. Block-size sweep mode ----------------
    if (sweep) {
        printf("===== Block Size Sweep (%s kernel, %d x %d, %lld pixels) =====\n",
               kernel.c_str(), width, height, numPixels);
        printf("Sequential Ts: %.3f ms\n", Ts);
        printf("%-16s %-12s %-18s %-14s\n", "ThreadsPerBlock", "Blocks", "Kernel time (ms)", "Kernel speedup");
        const int sizes[] = {64, 128, 256, 512, 1024};
        for (int tpb : sizes) {
            if (tpb > prop.maxThreadsPerBlock) continue;
            unsigned int blocks = blocksFor(kernel, numPixels, tpb, prop);
            launchKernel(kernel, blocks, tpb, d_rgb, d_gray, numPixels);   // warm-up
            CUDA_CHECK(cudaDeviceSynchronize());
            float total = 0.0f;
            for (int r = 0; r < runs; r++) {
                CUDA_CHECK(cudaEventRecord(evStart));
                launchKernel(kernel, blocks, tpb, d_rgb, d_gray, numPixels);
                CUDA_CHECK(cudaEventRecord(evAfterKernel));
                CUDA_CHECK(cudaEventSynchronize(evAfterKernel));
                float ms = 0.0f;
                CUDA_CHECK(cudaEventElapsedTime(&ms, evStart, evAfterKernel));
                total += ms;
            }
            float avg = total / runs;
            printf("%-16d %-12u %-18.3f %-14.2f\n", tpb, blocks, avg, Ts / avg);
        }
        // (cleanup below)
    }

    // ---------------- 7b. Normal timed run ----------------
    double sumH2D = 0, sumKernel = 0, sumD2H = 0;
    unsigned int blocks = blocksFor(kernel, numPixels, threadsPerBlock, prop);
    if (!sweep) {
        for (int r = 0; r < runs; r++) {
            CUDA_CHECK(cudaEventRecord(evStart));

            // Host -> Device: copy RGB pixels from CPU memory to GPU memory
            CUDA_CHECK(cudaMemcpy(d_rgb, h_rgb, rgbBytes, cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaEventRecord(evAfterH2D));

            // Run the kernel on the GPU
            launchKernel(kernel, blocks, threadsPerBlock, d_rgb, d_gray, numPixels);
            CUDA_CHECK(cudaEventRecord(evAfterKernel));

            // Device -> Host: copy gray pixels back to CPU memory
            CUDA_CHECK(cudaMemcpy(h_grayGPU, d_gray, grayBytes, cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaEventRecord(evAfterD2H));

            CUDA_CHECK(cudaEventSynchronize(evAfterD2H));   // wait for the GPU to finish

            float h2d = 0, ker = 0, d2h = 0;
            CUDA_CHECK(cudaEventElapsedTime(&h2d, evStart, evAfterH2D));
            CUDA_CHECK(cudaEventElapsedTime(&ker, evAfterH2D, evAfterKernel));
            CUDA_CHECK(cudaEventElapsedTime(&d2h, evAfterKernel, evAfterD2H));
            sumH2D += h2d; sumKernel += ker; sumD2H += d2h;
        }

        const double tH2D = sumH2D / runs, tKernel = sumKernel / runs, tD2H = sumD2H / runs;
        const double tTotal = tH2D + tKernel + tD2H;

        // ---------------- 8. Verify: compare every pixel ----------------
        long long firstBad = -1;
        if (memcmp(h_grayCPU.data(), h_grayGPU, grayBytes) != 0) {
            for (long long i = 0; i < numPixels; i++) {
                if (h_grayCPU[i] != h_grayGPU[i]) { firstBad = i; break; }
            }
        }
        const unsigned long long sumGPU = checksum(h_grayGPU, numPixels);
        const unsigned long long sumCPU = checksum(h_grayCPU.data(), numPixels);
        const std::string verification = (firstBad < 0) ? "MATCH" : "MISMATCH";

        // ---------------- 9. Save output image ----------------
        if (outputPath != "none") {
            int ok;
            if (endsWith(outputPath, ".jpg") || endsWith(outputPath, ".jpeg"))
                ok = stbi_write_jpg(outputPath.c_str(), width, height, 1, h_grayGPU, 95);
            else
                ok = stbi_write_png(outputPath.c_str(), width, height, 1, h_grayGPU, width);
            if (!ok) fprintf(stderr, "Warning: cannot save image '%s'.\n", outputPath.c_str());
        }

        // ---------------- 10. Report ----------------
        printf("===== CUDA Grayscale Conversion =====\n");
        printf("Input image        : %s\n", inputPath.c_str());
        printf("Resolution         : %d x %d (%lld pixels)\n", width, height, numPixels);
        printf("Kernel             : %s\n", kernel == "pixel" ? "one thread per pixel" : "grid-stride loop");
        printf("Launch config      : %u blocks x %d threads\n", blocks, threadsPerBlock);
        printf("Pinned memory      : %s\n", (rgbPinned && grayPinned) ? "yes" : "partly/no");
        printf("Runs (average)     : %d\n\n", runs);
        printf("Sequential Ts      : %10.3f ms\n", Ts);
        printf("H2D copy           : %10.3f ms\n", tH2D);
        printf("Kernel             : %10.3f ms\n", tKernel);
        printf("D2H copy           : %10.3f ms\n", tD2H);
        printf("Total GPU time     : %10.3f ms\n\n", tTotal);
        printf("Speedup (kernel)   : %10.2f x\n", Ts / tKernel);
        printf("Speedup (total)    : %10.2f x\n\n", Ts / tTotal);
        printf("Checksum CPU / GPU : %llu / %llu\n", sumCPU, sumGPU);
        if (firstBad < 0) printf("VERIFICATION       : MATCH (all pixels identical)\n");
        else printf("VERIFICATION       : MISMATCH at pixel %lld\n", firstBad);

        // ---------------- 11. Append to the results CSV ----------------
        FILE* test = fopen(csvPath.c_str(), "r");
        bool newFile = (test == nullptr);
        if (test) fclose(test);
        FILE* csv = fopen(csvPath.c_str(), "a");
        if (csv == nullptr) {
            fprintf(stderr, "Warning: cannot write results file '%s' "
                            "(does the folder exist?).\n", csvPath.c_str());
        } else {
            printf("Results appended   : %s\n", csvPath.c_str());
            if (newFile)
                fprintf(csv, "Width,Height,Pixels,Kernel,ThreadsPerBlock,Ts (ms),H2D (ms),"
                             "Kernel (ms),D2H (ms),Total GPU (ms),Speedup (Kernel only),"
                             "Speedup (Total),Checksum,Verification\n");
            fprintf(csv, "%d,%d,%lld,%s,%d,%.3f,%.3f,%.3f,%.3f,%.3f,%.2f,%.2f,%llu,%s\n",
                    width, height, numPixels, kernel.c_str(), threadsPerBlock, Ts, tH2D,
                    tKernel, tD2H, tTotal, Ts / tKernel, Ts / tTotal, sumGPU,
                    verification.c_str());
            fclose(csv);
        }
    }

    // ---------------- 12. Free all memory ----------------
    CUDA_CHECK(cudaEventDestroy(evStart));
    CUDA_CHECK(cudaEventDestroy(evAfterH2D));
    CUDA_CHECK(cudaEventDestroy(evAfterKernel));
    CUDA_CHECK(cudaEventDestroy(evAfterD2H));
    CUDA_CHECK(cudaFree(d_rgb));
    CUDA_CHECK(cudaFree(d_gray));
    if (grayPinned) CUDA_CHECK(cudaFreeHost(h_grayGPU)); else free(h_grayGPU);
    if (rgbPinned) CUDA_CHECK(cudaHostUnregister(h_rgb));
    stbi_image_free(h_rgb);
    return 0;
}
