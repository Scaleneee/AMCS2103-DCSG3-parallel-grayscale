// Method 2: Dynamic Master-Worker Scheduling
// Timing: Grayscale conversion only
// C++17

#ifdef _MSC_VER
#ifndef _CRT_SECURE_NO_WARNINGS
#define _CRT_SECURE_NO_WARNINGS
#endif
#endif

#ifndef NOMINMAX
#define NOMINMAX
#endif

#include <mpi.h>
#include <cstdio>
#include <cstdlib>
#include <cerrno>
#include <climits>
#include <new>
#include <numeric>
#include <string>
#include <vector>
#include <algorithm>

#define STB_IMAGE_IMPLEMENTATION
#include "stb_image.h"

#define STB_IMAGE_WRITE_IMPLEMENTATION
#include "stb_image_write.h"

const int RGB_CHANNELS = 3;
const int GRAY_CHANNELS = 1;
const int DEFAULT_RUNS = 5;
const int MAX_RUNS = 10000;

const int CHUNK_PIXELS = 262144;

const int TAG_TASK = 10;
const int TAG_RGB = 11;
const int TAG_RESULT = 12;
const int TAG_GRAY = 13;

// ------------------------------------------------------------
// Convert RGB pixels into grayscale pixels
// ------------------------------------------------------------
void rgbToGray(const unsigned char* rgb,
    unsigned char* gray,
    long long numPixels)
{
    for (long long i = 0; i < numPixels; ++i) {

        int red = rgb[3 * i + 0];
        int green = rgb[3 * i + 1];
        int blue = rgb[3 * i + 2];

        gray[i] = static_cast<unsigned char>(
            (299 * red + 587 * green + 114 * blue + 500)
            / 1000
            );
    }
}

// ------------------------------------------------------------
// Calculate checksum
// ------------------------------------------------------------
long long computeChecksum(const unsigned char* gray,
    long long numPixels)
{
    long long sum = 0;

    for (long long i = 0; i < numPixels; ++i) {
        sum += gray[i];
    }

    return sum;
}

// ------------------------------------------------------------
// Calculate image aspect ratio
// ------------------------------------------------------------
std::string aspectRatioText(int width, int height)
{
    int divisor = std::gcd(width, height);

    return std::to_string(width / divisor) + ":" +
        std::to_string(height / divisor);
}

// ------------------------------------------------------------
// Validate number of runs
// ------------------------------------------------------------
bool parseRuns(const char* text, int& runs)
{
    char* end = nullptr;
    errno = 0;

    long value = std::strtol(text, &end, 10);

    bool noDigits = (end == text);
    bool extraChars = (*end != '\0');

    bool outOfRange =
        (errno == ERANGE ||
            value < 1 ||
            value > MAX_RUNS);

    if (noDigits || extraChars || outOfRange) {
        return false;
    }

    runs = static_cast<int>(value);

    return true;
}

// ------------------------------------------------------------
// Display command usage
// ------------------------------------------------------------
void printUsage(const char* programName)
{
    std::fprintf(stderr,
        "Usage: %s <input image> <output.png> "
        "[runs] [results.csv]\n"
        "  input image : colour PNG or JPG file\n"
        "  output.png  : grayscale PNG output\n"
        "  runs        : number of timed repetitions, "
        "1..%d (default %d)\n"
        "  results.csv : optional CSV output file\n",
        programName, MAX_RUNS, DEFAULT_RUNS);
}

// ------------------------------------------------------------
// Master sends a task to a worker
// ------------------------------------------------------------
void sendTask(int worker,
    long long& next,
    long long total,
    const unsigned char* rgb)
{
    int count = static_cast<int>(
        std::min<long long>(
            CHUNK_PIXELS, total - next
        )
        );

    // Header contains global pixel offset and pixel count.
    // Count = 0 indicates no remaining task.

    int header[2] = {
        static_cast<int>(next),
        count
    };

    MPI_Send(
        header,
        2,
        MPI_INT,
        worker,
        TAG_TASK,
        MPI_COMM_WORLD
    );

    if (count > 0) {

        MPI_Send(
            rgb + next * RGB_CHANNELS,
            count * RGB_CHANNELS,
            MPI_UNSIGNED_CHAR,
            worker,
            TAG_RGB,
            MPI_COMM_WORLD
        );

        next += count;
    }
}

// ------------------------------------------------------------
// Dynamic Master-Worker Scheduling
// Returns accumulated grayscale conversion time only
// ------------------------------------------------------------
double dynamicPass(
    int rank,
    int processes,
    long long total,
    const unsigned char* rgb,
    unsigned char* gray,
    unsigned char* localRGB,
    unsigned char* localGray)
{
    double computeMs = 0.0;

    // Single-process fallback
    if (processes == 1) {

        double start = MPI_Wtime();

        rgbToGray(rgb, gray, total);

        double end = MPI_Wtime();

        return (end - start) * 1000.0;
    }

    // --------------------------------------------------------
    // Master process (Rank 0)
    // --------------------------------------------------------
    if (rank == 0) {

        long long next = 0;
        long long completed = 0;

        // Distribute initial tasks to workers.
        for (int worker = 1;
            worker < processes;
            ++worker) {

            sendTask(worker, next, total, rgb);
        }

        // Collect results and distribute new tasks.
        while (completed < total) {

            int header[2];
            MPI_Status status;

            // Receive result from any available worker.
            MPI_Recv(
                header,
                2,
                MPI_INT,
                MPI_ANY_SOURCE,
                TAG_RESULT,
                MPI_COMM_WORLD,
                &status
            );

            int worker = status.MPI_SOURCE;
            int offset = header[0];
            int count = header[1];

            // Receive converted grayscale pixels.
            MPI_Recv(
                gray + offset,
                count,
                MPI_UNSIGNED_CHAR,
                worker,
                TAG_GRAY,
                MPI_COMM_WORLD,
                MPI_STATUS_IGNORE
            );

            completed += count;

            // Assign another task to the available worker.
            sendTask(worker, next, total, rgb);
        }
    }

    // --------------------------------------------------------
    // Worker processes
    // --------------------------------------------------------
    else {

        while (true) {

            int header[2];

            // Receive task information.
            // Communication time is excluded.

            MPI_Recv(
                header,
                2,
                MPI_INT,
                0,
                TAG_TASK,
                MPI_COMM_WORLD,
                MPI_STATUS_IGNORE
            );

            int count = header[1];

            // Stop when no more tasks are available.
            if (count == 0) {
                break;
            }

            // Receive RGB pixels.
            // Communication time is excluded.

            MPI_Recv(
                localRGB,
                count * RGB_CHANNELS,
                MPI_UNSIGNED_CHAR,
                0,
                TAG_RGB,
                MPI_COMM_WORLD,
                MPI_STATUS_IGNORE
            );

            // ================================================
            // START TIMER: GRAYSCALE CONVERSION ONLY
            // ================================================

            double start = MPI_Wtime();

            rgbToGray(localRGB, localGray, count);

            double end = MPI_Wtime();

            computeMs += (end - start) * 1000.0;

            // ================================================
            // END TIMER
            // ================================================

            // Send result information to master.
            // Communication time is excluded.

            MPI_Send(
                header,
                2,
                MPI_INT,
                0,
                TAG_RESULT,
                MPI_COMM_WORLD
            );

            // Send grayscale pixels to master.
            // Communication time is excluded.

            MPI_Send(
                localGray,
                count,
                MPI_UNSIGNED_CHAR,
                0,
                TAG_GRAY,
                MPI_COMM_WORLD
            );
        }
    }

    return computeMs;
}

// ------------------------------------------------------------
// Main program
// ------------------------------------------------------------
int main(int argc, char* argv[])
{
    // 1. Initialise MPI.

    MPI_Init(&argc, &argv);

    int rank = 0;
    int numProcesses = 0;

    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &numProcesses);

    const int ROOT = 0;

    int runs = DEFAULT_RUNS;
    int valid = 1;

    int width = 0;
    int height = 0;
    int originalChannels = 0;

    unsigned char* rgbImage = nullptr;

    // --------------------------------------------------------
    // 2. Validate arguments and read original image.
    // Image reading time is excluded.
    // --------------------------------------------------------
    if (rank == ROOT) {

        if (argc < 3 || argc > 5) {

            std::fprintf(
                stderr,
                "Error: wrong number of arguments.\n"
            );

            printUsage(argv[0]);

            valid = 0;
        }

        else if (argc >= 4 &&
            !parseRuns(argv[3], runs)) {

            std::fprintf(
                stderr,
                "Error: invalid runs value. Use 1..%d.\n",
                MAX_RUNS
            );

            valid = 0;
        }

        if (valid) {

            rgbImage = stbi_load(
                argv[1],
                &width,
                &height,
                &originalChannels,
                RGB_CHANNELS
            );

            if (!rgbImage) {

                std::fprintf(
                    stderr,
                    "Error: could not load image '%s' (%s).\n",
                    argv[1],
                    stbi_failure_reason()
                );

                valid = 0;
            }

            else if (
                static_cast<long long>(width) * height
        > INT_MAX / RGB_CHANNELS
                ) {

                std::fprintf(
                    stderr,
                    "Error: image exceeds supported "
                    "MPI int count limit.\n"
                );

                valid = 0;
            }
        }
    }

    // Inform all processes whether input is valid.

    MPI_Bcast(
        &valid, 1, MPI_INT, ROOT, MPI_COMM_WORLD
    );

    if (!valid) {

        if (rank == ROOT) {
            stbi_image_free(rgbImage);
        }

        MPI_Finalize();

        return 1;
    }

    // Broadcast image information.

    MPI_Bcast(
        &width, 1, MPI_INT, ROOT, MPI_COMM_WORLD
    );

    MPI_Bcast(
        &height, 1, MPI_INT, ROOT, MPI_COMM_WORLD
    );

    MPI_Bcast(
        &runs, 1, MPI_INT, ROOT, MPI_COMM_WORLD
    );

    long long numPixels =
        static_cast<long long>(width) * height;

    // --------------------------------------------------------
    // 3. Allocate memory.
    // Memory allocation time is excluded.
    // --------------------------------------------------------
    unsigned char* grayImage = nullptr;
    unsigned char* localRGB = nullptr;
    unsigned char* localGray = nullptr;

    if (rank == ROOT) {

        grayImage =
            new (std::nothrow) unsigned char[numPixels];
    }

    else {

        localRGB =
            new (std::nothrow) unsigned char[
                CHUNK_PIXELS * RGB_CHANNELS
            ];

        localGray =
            new (std::nothrow) unsigned char[
                CHUNK_PIXELS
            ];
    }

    int allocationOk =
        (rank == ROOT
            ? grayImage != nullptr
            : localRGB != nullptr &&
            localGray != nullptr)
        ? 1 : 0;

    int allOk = 0;

    MPI_Allreduce(
        &allocationOk,
        &allOk,
        1,
        MPI_INT,
        MPI_MIN,
        MPI_COMM_WORLD
    );

    if (!allOk) {

        if (rank == ROOT) {
            std::fprintf(
                stderr,
                "Error: not enough memory.\n"
            );
        }

        stbi_image_free(rgbImage);

        delete[] grayImage;
        delete[] localRGB;
        delete[] localGray;

        MPI_Finalize();

        return 1;
    }

    // Display experiment information.

    if (rank == ROOT) {

        std::printf(
            "Method     : Dynamic Master-Worker Scheduling\n"
        );

        std::printf(
            "Timing     : Grayscale conversion only\n"
        );

        std::printf(
            "Chunk size : %d pixels\n",
            CHUNK_PIXELS
        );

        std::printf(
            "Workers    : %d%s\n",
            numProcesses > 1 ? numProcesses - 1 : 1,
            numProcesses == 1
            ? " (single-process fallback)" : ""
        );

        std::printf(
            "Image      : %s\n",
            argv[1]
        );

        std::printf(
            "Size       : %d x %d (%lld pixels, ratio %s)\n",
            width,
            height,
            numPixels,
            aspectRatioText(width, height).c_str()
        );

        std::printf(
            "Processes  : %d\n",
            numProcesses
        );

        std::printf(
            "Runs       : %d\n",
            runs
        );
    }

    // Function for executing one complete scheduling pass.

    auto pass = [&]() {

        return dynamicPass(
            rank,
            numProcesses,
            numPixels,
            rgbImage,
            grayImage,
            localRGB,
            localGray
        );
        };

    // --------------------------------------------------------
    // 4. Warm-up.
    // Warm-up time is excluded from benchmark results.
    // --------------------------------------------------------

    MPI_Barrier(MPI_COMM_WORLD);

    pass();

    // --------------------------------------------------------
    // 5. Measure grayscale conversion time only.
    // --------------------------------------------------------

    double totalMs = 0.0;
    double bestMs = 0.0;

    for (int run = 1; run <= runs; ++run) {

        // Synchronise processes before each run.

        MPI_Barrier(MPI_COMM_WORLD);

        // Perform dynamic scheduling and obtain
        // accumulated conversion time on each worker.

        double localMs = pass();

        MPI_Barrier(MPI_COMM_WORLD);

        // Obtain the maximum accumulated conversion time
        // among all processes.

        double elapsedMs = 0.0;

        MPI_Reduce(
            &localMs,
            &elapsedMs,
            1,
            MPI_DOUBLE,
            MPI_MAX,
            ROOT,
            MPI_COMM_WORLD
        );

        if (rank == ROOT) {

            totalMs += elapsedMs;

            if (run == 1 || elapsedMs < bestMs) {
                bestMs = elapsedMs;
            }

            std::printf(
                "  Run %3d  : %10.3f ms\n",
                run,
                elapsedMs
            );
        }
    }

    // Release input image and temporary buffers.

    stbi_image_free(rgbImage);

    delete[] localRGB;
    delete[] localGray;

    // --------------------------------------------------------
    // 6. Calculate average time and save results.
    // Checksum and image saving time are excluded.
    // --------------------------------------------------------

    int exitCode = 0;

    if (rank == ROOT) {

        double averageMs = totalMs / runs;

        long long checksum =
            computeChecksum(grayImage, numPixels);

        std::printf(
            "Average    : %.3f ms\n",
            averageMs
        );

        std::printf(
            "Best       : %.3f ms\n",
            bestMs
        );

        std::printf(
            "Checksum   : %lld\n",
            checksum
        );

        // Save grayscale image.

        if (!stbi_write_png(
            argv[2],
            width,
            height,
            GRAY_CHANNELS,
            grayImage,
            width * GRAY_CHANNELS
        )) {

            std::fprintf(
                stderr,
                "Error: could not save '%s'.\n",
                argv[2]
            );

            exitCode = 1;
        }

        else {

            std::printf(
                "Saved      : %s\n",
                argv[2]
            );
        }

        // Optionally save results into CSV.

        if (exitCode == 0 && argc == 5) {

            std::FILE* csv =
                std::fopen(argv[4], "a");

            if (!csv) {

                std::fprintf(
                    stderr,
                    "Error: could not open results CSV.\n"
                );

                exitCode = 1;
            }

            else {

                int written = std::fprintf(
                    csv,
                    "%d,%d,%s,%lld,%.3f,%.3f,%lld\n",
                    width,
                    height,
                    aspectRatioText(width, height).c_str(),
                    numPixels,
                    averageMs,
                    bestMs,
                    checksum
                );

                int closed = std::fclose(csv);

                if (written < 0 || closed != 0) {
                    exitCode = 1;
                }
            }
        }

        delete[] grayImage;
    }

    // --------------------------------------------------------
    // 7. Finalise MPI.
    // --------------------------------------------------------

    MPI_Bcast(
        &exitCode,
        1,
        MPI_INT,
        ROOT,
        MPI_COMM_WORLD
    );

    MPI_Finalize();

    return exitCode;
}