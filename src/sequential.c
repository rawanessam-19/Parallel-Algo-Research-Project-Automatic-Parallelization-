
#include <opencv2/opencv.hpp>
#include <iostream>
#include <vector>
#include <filesystem>
#include <algorithm>
#include <chrono>
#include <cmath>

namespace fs = std::filesystem;
using namespace std;
using namespace cv;

int main(int argc, char* argv[]) {

    if (argc != 5) {
        cout << "Usage: program <sequence_folder> <output_folder> "
             << "<training_frames> <threshold>\n";
        return 1;
    }

    fs::path sequencePath = argv[1];
    fs::path outputPath = argv[2];

    int M = stoi(argv[3]);
    int threshold = stoi(argv[4]);

    fs::path inputPath = sequencePath / "input";

    if (!fs::exists(inputPath)) {
        cerr << "Input folder not found: " << inputPath << endl;
        return 1;
    }

    fs::create_directories(outputPath);

    vector<fs::path> files;

    for (const auto& entry : fs::directory_iterator(inputPath)) {
        if (!entry.is_regular_file()) continue;

        string ext = entry.path().extension().string();
        transform(ext.begin(), ext.end(), ext.begin(), ::tolower);

        if (ext == ".jpg" || ext == ".jpeg" ||
            ext == ".png" || ext == ".bmp") {
            files.push_back(entry.path());
        }
    }

    sort(files.begin(), files.end());

    if (files.size() <= M || M <= 0) {
        cerr << "Invalid training frame count." << endl;
        return 1;
    }

    cout << "Total frames: " << files.size() << endl;
    cout << "Training frames: " << M << endl;
    cout << "Threshold: " << threshold << endl;

    vector<Mat> trainingFrames;

    for (int i = 0; i < M; i++) {
        Mat frame = imread(files[i].string(), IMREAD_GRAYSCALE);

        if (frame.empty()) {
            cerr << "Cannot read: " << files[i] << endl;
            return 1;
        }

        trainingFrames.push_back(frame);
    }

    int rows = trainingFrames[0].rows;
    int cols = trainingFrames[0].cols;

    for (const Mat& frame : trainingFrames) {
        if (frame.rows != rows || frame.cols != cols) {
            cerr << "Inconsistent image dimensions." << endl;
            return 1;
        }
    }

    double computeTime = 0.0;

    Mat background(rows, cols, CV_32F);

    auto start = chrono::high_resolution_clock::now();

    // Background estimation
    for (int y = 0; y < rows; y++) {

        float* bg = background.ptr<float>(y);

        for (int x = 0; x < cols; x++) {

            float sum = 0.0f;

            for (int k = 0; k < M; k++) {
                sum += trainingFrames[k].ptr<uchar>(y)[x];
            }

            bg[x] = sum / M;
        }
    }

    auto stop = chrono::high_resolution_clock::now();

    computeTime += chrono::duration<double>(stop - start).count();

    int processed = 0;

    // Foreground classification
    for (size_t i = M; i < files.size(); i++) {

        Mat current = imread(files[i].string(), IMREAD_GRAYSCALE);

        if (current.empty()) continue;

        if (current.rows != rows || current.cols != cols) {
            cerr << "Dimension mismatch: " << files[i] << endl;
            return 1;
        }

        Mat mask(rows, cols, CV_8U);

        start = chrono::high_resolution_clock::now();

        for (int y = 0; y < rows; y++) {

            const uchar* currentRow = current.ptr<uchar>(y);
            const float* bg = background.ptr<float>(y);
            uchar* outputRow = mask.ptr<uchar>(y);

            for (int x = 0; x < cols; x++) {

                float difference = abs(currentRow[x] - bg[x]);

                outputRow[x] =
                    (difference > threshold) ? 255 : 0;
            }
        }

        stop = chrono::high_resolution_clock::now();

        computeTime += chrono::duration<double>(stop - start).count();

        fs::path outputFile =
            outputPath / (files[i].stem().string() + ".png");

        imwrite(outputFile.string(), mask);

        processed++;
    }

    cout << "\nSequential execution completed.\n";
    cout << "Processed frames: " << processed << endl;
    cout << "Computation time: " << computeTime << " seconds\n";

    return 0;
}
