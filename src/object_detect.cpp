#include <opencv2/opencv.hpp>
#include <iostream>
#include <tuple>
#include <vector>

// ---------------- SETTINGS ----------------
static std::string video_file = "video.mp4";
static std::string obj1_file  = "yellow_base.jpg";
static std::string obj2_file  = "red_cap.jpg";

static int screenshot_every = 30;     // save every N frames
static int max_shots        = 7;      // max screenshots
static float thresh_obj1    = 0.60f;  // yellow threshold
static float thresh_obj2    = 0.48f;  // red threshold (lower)

static std::vector<double> scales     = {1.0, 0.9, 0.8, 1.1, 1.2};
static std::vector<double> red_scales = {0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 1.2, 1.3};
static bool use_hsv_mask_for_red      = true;

static int method = cv::TM_CCOEFF_NORMED;

// ---------------- Helper Struct ----------------
struct MatchResult {
    double score = -1.0;
    cv::Point top_left;
    int w = 0;
    int h = 0;
    bool found = false;
};

// ---------------- Multiscale Template Matching ----------------
MatchResult best_match_multiscale(const cv::Mat& frame, const cv::Mat& templ,
                                  const std::vector<double>& scales, int method)
{
    MatchResult best;
    for (double s : scales) {
        int new_w = std::max(8, int(templ.cols * s));
        int new_h = std::max(8, int(templ.rows * s));
        cv::Mat resized;
        cv::resize(templ, resized, cv::Size(new_w, new_h), 0, 0, cv::INTER_AREA);

        if (resized.cols > frame.cols || resized.rows > frame.rows) continue;

        cv::Mat res;
        cv::matchTemplate(frame, resized, res, method);
        double min_val, max_val;
        cv::Point min_loc, max_loc;
        cv::minMaxLoc(res, &min_val, &max_val, &min_loc, &max_loc);

        double score;
        cv::Point loc;
        if (method == cv::TM_CCORR_NORMED || method == cv::TM_CCOEFF_NORMED || method == cv::TM_CCOEFF) {
            score = max_val; loc = max_loc;
        } else {
            score = -min_val; loc = min_loc;
        }

        if (score > best.score) {
            best.score = score;
            best.top_left = loc;
            best.w = resized.cols;
            best.h = resized.rows;
            best.found = true;
        }
    }
    return best;
}

// ---------------- Draw Box ----------------
void draw_labeled_box(cv::Mat& frame, const cv::Point& top_left, int w, int h,
                      const std::string& label, const cv::Scalar& color)
{
    cv::rectangle(frame, top_left, cv::Point(top_left.x + w, top_left.y + h), color, 2);
    cv::putText(frame, label, cv::Point(top_left.x, top_left.y - 8),
                cv::FONT_HERSHEY_SIMPLEX, 0.6, color, 2);
}

// ---------------- MAIN ----------------
int main(int argc, char** argv) {
    if (argc >= 5) {
        video_file = argv[1];
        obj1_file  = argv[2];
        obj2_file  = argv[3];
        screenshot_every = std::stoi(argv[4]);
        if (argc >= 6) max_shots = std::stoi(argv[5]);
    }

    cv::VideoCapture cap(video_file);
    if (!cap.isOpened()) {
        std::cerr << "Cannot open video: " << video_file << std::endl;
        return -1;
    }

    cv::Mat obj1 = cv::imread(obj1_file);
    cv::Mat obj2 = cv::imread(obj2_file);
    if (obj1.empty() || obj2.empty()) {
        std::cerr << "Could not load template images." << std::endl;
        return -1;
    }

    // --- Yellow template (grayscale)
    cv::Mat obj1_gray;
    cv::cvtColor(obj1, obj1_gray, cv::COLOR_BGR2GRAY);
    cv::GaussianBlur(obj1_gray, obj1_gray, cv::Size(3,3), 0);

    // --- Red template (R channel)
    std::vector<cv::Mat> obj2_channels;
    cv::split(obj2, obj2_channels);
    cv::Mat obj2_R = obj2_channels[2].clone();
    cv::GaussianBlur(obj2_R, obj2_R, cv::Size(3,3), 0);

    int frame_count = 0;
    int saved = 0;
    cv::Mat frame;

    while (true) {
        if (!cap.read(frame) || frame.empty()) break;
        frame_count++;

        // --- Grayscale for yellow ---
        cv::Mat gray;
        cv::cvtColor(frame, gray, cv::COLOR_BGR2GRAY);
        cv::GaussianBlur(gray, gray, cv::Size(3,3), 0);

        // --- Red channel for red cap ---
        std::vector<cv::Mat> frame_channels;
        cv::split(frame, frame_channels);
        cv::Mat frame_R = frame_channels[2].clone();
        cv::GaussianBlur(frame_R, frame_R, cv::Size(3,3), 0);

        if (use_hsv_mask_for_red) {
            cv::Mat hsv, m1, m2, redMask;
            cv::cvtColor(frame, hsv, cv::COLOR_BGR2HSV);
            cv::inRange(hsv, cv::Scalar(0, 80, 60),  cv::Scalar(10, 255, 255), m1);
            cv::inRange(hsv, cv::Scalar(170, 80, 60), cv::Scalar(180, 255, 255), m2);
            redMask = m1 | m2;
            frame_R.setTo(0, ~redMask);
        }

        // --- Detect object 1 (yellow) ---
        MatchResult r1 = best_match_multiscale(gray, obj1_gray, scales, method);
        if (frame_count % 60 == 0)
            std::cout << "[Debug] f" << frame_count << " Obj1 score: " << r1.score << std::endl;
        if (r1.found && r1.score >= thresh_obj1)
            draw_labeled_box(frame, r1.top_left, r1.w, r1.h,
                             "yellow_base (" + cv::format("%.2f", r1.score) + ")",
                             cv::Scalar(0,255,0));

        // --- Detect object 2 (red) ---
        MatchResult r2 = best_match_multiscale(frame_R, obj2_R, red_scales, method);
        if (frame_count % 60 == 0)
            std::cout << "[Debug] f" << frame_count << " Obj2 score: " << r2.score << std::endl;
        if (r2.found && r2.score >= thresh_obj2)
            draw_labeled_box(frame, r2.top_left, r2.w, r2.h,
                             "red_cap (" + cv::format("%.2f", r2.score) + ")",
                             cv::Scalar(255,0,0));

        // --- Save screenshots ---
        if (frame_count % screenshot_every == 0 && saved < max_shots) {
            std::string fname = "screenshot_" + std::to_string(saved+1) + ".jpg";
            cv::imwrite(fname, frame);
            saved++;
        }

        cv::imshow("Detection", frame);
        if ((cv::waitKey(1) & 0xFF) == 'q') break;
    }

    cap.release();
    cv::destroyAllWindows();
    return 0;
}
