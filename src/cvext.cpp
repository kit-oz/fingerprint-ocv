/*
Copyright (C) 2022  pom@vro.life

This program is free software: you can redistribute it and/or modify
it under the terms of the GNU Affero General Public License as published
by the Free Software Foundation, either version 3 of the License, or
(at your option) any later version.

This program is distributed in the hope that it will be useful,
but WITHOUT ANY WARRANTY; without even the implied warranty of
MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
GNU Affero General Public License for more details.

You should have received a copy of the GNU Affero General Public License
along with this program.  If not, see <https://www.gnu.org/licenses/>.
*/
#include <algorithm>
#include <cmath>
#include <cstring>
#include <iostream>
#include <limits>

#include <opencv2/features2d.hpp>
#include <opencv2/calib3d.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/highgui.hpp>

#include "cvext.hpp"

namespace cvext {

namespace {

constexpr int kMinFeatureMatches = 6;
constexpr double kRansacThreshold = 3.0;
constexpr double kMinMergeOverlapRatio = 0.25;
constexpr double kMinMergeNewAreaRatio = 0.01;
constexpr double kMinMergeScore = 0.35;
constexpr double kMinMatchOverlapRatio = 0.20;

struct FeatureAttempt {
    double contrast_threshold;
    double ratio;
    bool fallback;
};

// First try the conservative SIFT settings, then fall back to a denser
// feature set for low-resolution / low-contrast frames.  The geometric
// validation and MSSIM checks below still reject bad transforms.
constexpr FeatureAttempt kMergeAttempts[] {
    {0.04, 0.75, false},
    {0.02, 0.85, true},
};

constexpr FeatureAttempt kMatchAttempts[] {
    {0.04, 0.75, false},
    {0.02, 0.85, true},
    {0.02, 0.95, true},
};

cv::Mat mask_to_8u(const cv::Mat& mask)
{
    if (mask.empty()) {
        return cv::Mat{};
    }
    cv::Mat result{};
    if (mask.type() == CV_8UC1) {
        cv::compare(mask, 0, result, cv::CMP_GT);
        return result;
    }
    cv::Mat as_float{};
    if (mask.type() == CV_32FC1) {
        as_float = mask;
    } else {
        mask.convertTo(as_float, CV_32F);
    }
    cv::compare(as_float, 0.5F, result, cv::CMP_GT);
    return result;
}

bool finite_matrix(const cv::Mat& m)
{
    for (int row = 0; row < m.rows; ++row) {
        for (int col = 0; col < m.cols; ++col) {
            if (not std::isfinite(m.at<double>(row, col))) {
                return false;
            }
        }
    }
    return true;
}

bool valid_homography(const cv::Mat& matrix, const cv::Size& src_size)
{
    if (matrix.rows != 3 or matrix.cols != 3) {
        return false;
    }
    cv::Mat h{};
    matrix.convertTo(h, CV_64F);
    if (not finite_matrix(h)) {
        return false;
    }

    const double width = static_cast<double>(src_size.width);
    const double height = static_cast<double>(src_size.height);
    if (width <= 0.0 or height <= 0.0) {
        return false;
    }

    std::vector<cv::Point2d> src_points{
        {0.0, 0.0},
        {width, 0.0},
        {width, height},
        {0.0, height}
    };

    double min_w = std::numeric_limits<double>::max();
    double max_w = 0.0;
    double sign = 0.0;
    for (const auto& p : src_points) {
        double wi = h.at<double>(2, 0) * p.x + h.at<double>(2, 1) * p.y + h.at<double>(2, 2);
        if (not std::isfinite(wi)) {
            return false;
        }
        double abs_w = std::abs(wi);
        if (abs_w < 1e-9) {
            return false;
        }
        double current_sign = wi > 0.0 ? 1.0 : -1.0;
        if (sign == 0.0) {
            sign = current_sign;
        } else if (current_sign != sign) {
            // The line at infinity crosses the source quadrilateral.
            return false;
        }
        min_w = std::min(min_w, abs_w);
        max_w = std::max(max_w, abs_w);
    }
    if (min_w < max_w * 0.05) {
        return false;
    }

    std::vector<cv::Point2d> dst_points{};
    cv::perspectiveTransform(src_points, dst_points, h);
    for (const auto& p : dst_points) {
        if (not std::isfinite(p.x) or not std::isfinite(p.y)) {
            return false;
        }
    }

    auto edge = [&](int a, int b) { return dst_points[b] - dst_points[a]; };
    auto cross = [](const cv::Point2d& a, const cv::Point2d& b) { return a.x * b.y - a.y * b.x; };
    auto dot = [](const cv::Point2d& a, const cv::Point2d& b) { return a.x * b.x + a.y * b.y; };
    auto norm2 = [](const cv::Point2d& a) { return a.x * a.x + a.y * a.y; };

    auto e0 = edge(0, 1);
    auto e1 = edge(1, 2);
    auto e2 = edge(2, 3);
    auto e3 = edge(3, 0);

    // Reject reflections, folds and strongly non-convex mappings.
    if (cross(e0, e1) <= 0.0 or cross(e1, e2) <= 0.0
        or cross(e2, e3) <= 0.0 or cross(e3, e0) <= 0.0)
    {
        return false;
    }

    double len0 = std::sqrt(norm2(e0));
    double len1 = std::sqrt(norm2(e1));
    double len2 = std::sqrt(norm2(e2));
    double len3 = std::sqrt(norm2(e3));
    if (len0 <= 1e-6 or len1 <= 1e-6 or len2 <= 1e-6 or len3 <= 1e-6) {
        return false;
    }

    // Frames from the same sensor have the same pixel scale.  Allow small
    // pressure/skin deformation, but reject wild homographies.
    double sx = len0 / width;
    double sy = len3 / height;
    if (sx < 0.55 or sx > 1.8 or sy < 0.55 or sy > 1.8) {
        return false;
    }
    if (std::max(sx, sy) / std::min(sx, sy) > 1.8) {
        return false;
    }
    if (len0 / len2 > 2.2 or len2 / len0 > 2.2) {
        return false;
    }
    if (len1 / len3 > 2.2 or len3 / len1 > 2.2) {
        return false;
    }
    if (std::abs(dot(e0, e3)) / (len0 * len3) > 0.65) {
        return false;
    }

    return true;
}

cv::Mat affine_to_homography(const cv::Mat& affine)
{
    if (affine.rows != 2 or affine.cols != 3) {
        return cv::Mat{};
    }
    cv::Mat matrix = cv::Mat::eye(3, 3, CV_64F);
    cv::Mat affine64{};
    affine.convertTo(affine64, CV_64F);
    for (int row = 0; row < 2; ++row) {
        for (int col = 0; col < 3; ++col) {
            matrix.at<double>(row, col) = affine64.at<double>(row, col);
        }
    }
    return matrix;
}

bool match_features(
    const cv::Mat& img1,
    const cv::Mat& img2,
    const cv::Mat& mask1,
    const cv::Mat& mask2,
    const cv::Point2f& offset,
    int min_good_matches,
    const FeatureAttempt& attempt,
    std::vector<cv::Point2f>& dst_points,
    std::vector<cv::Point2f>& src_points,
    TransformStats& stats)
{
    stats = TransformStats{};
    stats.fallback = attempt.fallback;

    if (img1.empty() or img2.empty() or img1.type() != CV_8UC1 or img2.type() != CV_8UC1) {
        stats.failure = "unsupported image";
        return false;
    }

    int required = std::max(min_good_matches, 4);

    cv::Mat mask1_8u = mask_to_8u(mask1);
    if (not mask1.empty()) {
        if (mask1_8u.size() != img1.size() or cv::countNonZero(mask1_8u) == 0) {
            stats.failure = "invalid mask";
            return false;
        }
    }
    cv::Mat mask2_8u = mask_to_8u(mask2);
    if (not mask2.empty()) {
        if (mask2_8u.size() != img2.size() or cv::countNonZero(mask2_8u) == 0) {
            stats.failure = "invalid mask";
            return false;
        }
    }

    auto sift = cv::SIFT::create(0, 3, attempt.contrast_threshold, 10, 1.6);

    std::vector<cv::KeyPoint> keypoints1{};
    std::vector<cv::KeyPoint> keypoints2{};
    cv::Mat descriptors1{};
    cv::Mat descriptors2{};

    sift->detectAndCompute(img1, mask1_8u, keypoints1, descriptors1);
    sift->detectAndCompute(img2, mask2_8u, keypoints2, descriptors2);

    stats.keypoints1 = static_cast<int>(keypoints1.size());
    stats.keypoints2 = static_cast<int>(keypoints2.size());

    if (descriptors1.empty() or descriptors2.empty()
        or static_cast<int>(keypoints1.size()) < required
        or static_cast<int>(keypoints2.size()) < required)
    {
        stats.failure = "few keypoints";
        return false;
    }

    auto bf_matcher = cv::BFMatcher::create(cv::NORM_L2);
    std::vector<std::vector<cv::DMatch>> matches{};
    bf_matcher->knnMatch(descriptors1, descriptors2, matches, 2);

    std::vector<cv::DMatch> good_matches{};
    good_matches.reserve(matches.size());

    for (const auto& vpair : matches) {
        if (vpair.size() < 2) {
            continue;
        }
        const auto& first = vpair[0];
        const auto& second = vpair[1];
        if (first.queryIdx < 0 or first.trainIdx < 0
            or first.queryIdx >= static_cast<int>(keypoints1.size())
            or first.trainIdx >= static_cast<int>(keypoints2.size()))
        {
            continue;
        }
        if (first.distance < attempt.ratio * second.distance) {
            good_matches.push_back(first);
        }
    }

    stats.good_matches = static_cast<int>(good_matches.size());
    if (static_cast<int>(good_matches.size()) < required) {
        stats.failure = "few good matches";
        return false;
    }

    dst_points.clear();
    src_points.clear();
    dst_points.reserve(good_matches.size());
    src_points.reserve(good_matches.size());

    for (const auto& match : good_matches) {
        dst_points.push_back(keypoints1[match.queryIdx].pt + offset);
        src_points.push_back(keypoints2[match.trainIdx].pt);
    }

    return true;
}

bool estimate_homography_transform(
    const std::vector<cv::Point2f>& src_points,
    const std::vector<cv::Point2f>& dst_points,
    const cv::Size& src_size,
    int required_inliers,
    cv::Mat& matrix,
    TransformStats& stats)
{
    stats.model = "homography";
    if (static_cast<int>(src_points.size()) < required_inliers) {
        stats.failure = "few good matches";
        return false;
    }

    cv::Mat inlier_mask{};
    cv::Mat homography = cv::findHomography(
        src_points,
        dst_points,
        cv::RANSAC,
        kRansacThreshold,
        inlier_mask,
        2000,
        0.995);

    if (homography.empty() or inlier_mask.empty()) {
        stats.failure = "homography failed";
        return false;
    }

    stats.inliers = cv::countNonZero(inlier_mask);
    if (stats.inliers < required_inliers) {
        stats.failure = "few inliers";
        return false;
    }
    if (not valid_homography(homography, src_size)) {
        stats.failure = "implausible transform";
        return false;
    }

    matrix = homography;
    stats.failure = nullptr;
    return true;
}

bool estimate_similarity_transform(
    const std::vector<cv::Point2f>& src_points,
    const std::vector<cv::Point2f>& dst_points,
    const cv::Size& src_size,
    int required_inliers,
    cv::Mat& matrix,
    TransformStats& stats)
{
    stats.model = "similarity";
    if (static_cast<int>(src_points.size()) < required_inliers or src_points.size() < 2) {
        stats.failure = "few good matches";
        return false;
    }

    cv::Mat inlier_mask{};
    cv::Mat affine = cv::estimateAffinePartial2D(
        src_points,
        dst_points,
        inlier_mask,
        cv::RANSAC,
        kRansacThreshold,
        2000,
        0.995,
        10);

    if (affine.empty() or inlier_mask.empty()) {
        stats.failure = "similarity failed";
        return false;
    }

    stats.inliers = cv::countNonZero(inlier_mask);
    if (stats.inliers < required_inliers) {
        stats.failure = "few inliers";
        return false;
    }

    cv::Mat homography = affine_to_homography(affine);
    if (homography.empty() or not valid_homography(homography, src_size)) {
        stats.failure = "implausible transform";
        return false;
    }

    matrix = homography;
    stats.failure = nullptr;
    return true;
}

bool estimate_affine_transform(
    const std::vector<cv::Point2f>& src_points,
    const std::vector<cv::Point2f>& dst_points,
    const cv::Size& src_size,
    int required_inliers,
    cv::Mat& matrix,
    TransformStats& stats)
{
    stats.model = "affine";
    if (static_cast<int>(src_points.size()) < required_inliers or src_points.size() < 3) {
        stats.failure = "few good matches";
        return false;
    }

    cv::Mat inlier_mask{};
    cv::Mat affine = cv::estimateAffine2D(
        src_points,
        dst_points,
        inlier_mask,
        cv::RANSAC,
        kRansacThreshold,
        2000,
        0.995,
        10);

    if (affine.empty() or inlier_mask.empty()) {
        stats.failure = "affine failed";
        return false;
    }

    stats.inliers = cv::countNonZero(inlier_mask);
    if (stats.inliers < required_inliers) {
        stats.failure = "few inliers";
        return false;
    }

    cv::Mat homography = affine_to_homography(affine);
    if (homography.empty() or not valid_homography(homography, src_size)) {
        stats.failure = "implausible transform";
        return false;
    }

    matrix = homography;
    stats.failure = nullptr;
    return true;
}

bool estimate_transform(
    const cv::Mat& img1,
    const cv::Mat& img2,
    const cv::Mat& mask1,
    const cv::Mat& mask2,
    const cv::Point2f& offset,
    int min_match,
    const FeatureAttempt& attempt,
    cv::Mat& matrix,
    TransformStats& stats)
{
    int required = std::max(min_match, kMinFeatureMatches);
    std::vector<cv::Point2f> dst_points{};
    std::vector<cv::Point2f> src_points{};
    TransformStats feature_stats{};

    if (not match_features(
            img1,
            img2,
            mask1,
            mask2,
            offset,
            required,
            attempt,
            dst_points,
            src_points,
            feature_stats))
    {
        stats = feature_stats;
        return false;
    }

    stats = feature_stats;
    return estimate_homography_transform(
        src_points,
        dst_points,
        img2.size(),
        required,
        matrix,
        stats);
}

} // namespace

cv::Mat garbor_filter(
    cv::Mat& img, 
    size_t ksize=16, 
    double sigma=3.0, 
    size_t filter_max=8, 
    double lambd=10.0, 
    double gamma=0.5)
{
    std::array<cv::Mat, 8> filters{};
    double theta = 0.0;
    for (auto& mat : filters) {
        auto kernel = cv::getGaborKernel(cv::Size(ksize, ksize), sigma, theta, lambd, gamma, 0, CV_32F);
        cv::divide(kernel, cv::sum(kernel), mat);
        theta += CV_PI / filters.size();
    }

    cv::Mat output = cv::Mat::zeros(img.size(), img.type());

    for (auto& mat : filters) {
        cv::Mat new_image;
        cv::filter2D(img, new_image, -1, mat);
        cv::max(output, new_image, output);
    }
    return output;
}

void get_orientation(cv::Mat& img, cv::Mat& magnitude, cv::Mat& angle)
{
    cv::Mat grad1{};
    cv::Mat grad2{};

    cv::Sobel(img, grad1, CV_32F, 1, 0);
    cv::Sobel(img, grad2, CV_32F, 0, 1);

    cv::cartToPolar(grad1, grad2, magnitude, angle);
}

cv::Mat garbor_filter_orientation(
    cv::Mat& img,
    double sigma=3.5, 
    size_t filter_max=8, 
    double lambd=10.0, 
    double gamma=0.5)
{
    cv::Mat magnitude{};
    cv::Mat angle{};

    get_orientation(img, magnitude, angle);

    cv::subtract(angle, CV_PI, angle, angle>=CV_PI);

    auto mid = cv::mean(magnitude);
    auto theta = cv::mean(angle, magnitude > mid)[0];

    auto kernel = cv::getGaborKernel(img.size(), sigma, theta, lambd, gamma, 0, CV_32F);
    cv::divide(kernel, cv::sum(kernel), kernel);

    cv::Mat new_image;
    cv::filter2D(img, new_image, -1, kernel);
    return new_image;
}

cv::Mat garbor_filter_block_wise(
    cv::Mat& img,
    size_t block_size,
    size_t overlap,
    double sigma=3.5, 
    size_t filter_max=8, 
    double lambd=10.0, 
    double gamma=0.5
) {
    auto size = img.size();
    auto width = ((size.width + block_size - 1) / block_size) * block_size;
    auto height = ((size.height + block_size - 1) / block_size) * block_size;
    cv::Mat new_img{img.size(), img.type()};

    for (size_t row = 0; row < height; row += overlap) {
        size_t row2 = (row + block_size) > size.height ? size.height - block_size : row;
        for (size_t col = 0; col < width; col += overlap) {
            size_t col2 = (col + block_size) > size.width ? size.width - block_size : col;
            auto block = img(cv::Range(row2, row2 + block_size), cv::Range(col2, col2 + block_size));
            cv::Mat block_eq{};
            cv::equalizeHist(block, block_eq);
            auto block_g = garbor_filter_orientation(block, sigma, filter_max, lambd, gamma);
            block_g.copyTo(new_img(cv::Range(row2, row2 + block_size), cv::Range(col2, col2 + block_size)));
        }
    }
    return new_img;
}

// see https://docs.opencv.org/4.x/d5/dc4/tutorial_video_input_psnr_ssim.html
cv::Scalar MSSIM(cv::Mat& img1, cv::Mat& img2, cv::InputArray mask)
{
    const double C1 = 6.5025;
    const double C2 = 58.5225;

    cv::Mat img1_32f{};
    cv::Mat img2_32f{};

    img1.convertTo(img1_32f, CV_32F);
    img2.convertTo(img2_32f, CV_32F);

    cv::Mat img1_2 = img1_32f.mul(img1_32f);
    cv::Mat img2_2 = img2_32f.mul(img2_32f);
    cv::Mat img12 = img1_32f.mul(img2_32f);

    cv::Mat mu1{};
    cv::Mat mu2{};

    cv::GaussianBlur(img1_32f, mu1, { 11, 11 }, 1.5);
    cv::GaussianBlur(img2_32f, mu2, { 11, 11 }, 1.5);

    cv::Mat mu1_2 = mu1.mul(mu1);
    cv::Mat mu2_2 = mu2.mul(mu2);
    cv::Mat mu12 = mu1.mul(mu2);

    cv::Mat sigma1_2{};
    cv::Mat sigma2_2{};
    cv::Mat sigma12{};

    cv::GaussianBlur(img1_2, sigma1_2, { 11, 11 }, 1.5);
    cv::GaussianBlur(img2_2, sigma2_2, { 11, 11 }, 1.5);
    cv::GaussianBlur(img12, sigma12, { 11, 11 }, 1.5);

    sigma1_2 -= mu1_2;
    sigma2_2 -= mu2_2;
    sigma12 -= mu12;

    auto t1 = 2.0 * img12 + C1;
    auto t2 = 2.0 * sigma12 + C2;
    auto t3 = t1.mul(t2);

    t1 = img1_2 + img2_2 + C1;
    t2 = sigma1_2 + sigma2_2 + C2;
    t1 = t1.mul(t2);

    cv::Mat ssim_map{};
    cv::divide(t3, t1, ssim_map);

    return cv::mean(ssim_map, mask);
}

bool match(
    const cv::Mat& fingerprint,
    const cv::Mat& fp_mask,
    const cv::Mat& partial,
    int min_match,
    double min_score,
    bool filter,
    MatchStats* stats)
{
    MatchStats result{};
    bool have_best = false;
    cv::Mat fp_mask8 = mask_to_8u(fp_mask);
    bool valid_fp_mask = (not fp_mask8.empty() and fp_mask8.size() == fingerprint.size());

    auto evaluate_candidate = [&](const cv::Mat& matrix, const TransformStats& transform_stats) {
        AttemptStats attempt{};
        attempt.transform = transform_stats;

        if (not valid_fp_mask) {
            attempt.failure = "invalid mask";
            return attempt;
        }

        cv::Mat shadow{partial.size(), CV_32FC1};
        shadow.setTo(1.0F);

        cv::Mat transformed_mask{};
        cv::warpPerspective(shadow, transformed_mask, matrix, fingerprint.size());
        transformed_mask.setTo(0.0F, transformed_mask < 0.999F);

        cv::Mat partial_mask8{};
        cv::compare(transformed_mask, 0.5F, partial_mask8, cv::CMP_GT);
        int partial_area = cv::countNonZero(partial_mask8);
        if (partial_area == 0) {
            attempt.failure = "empty overlap";
            return attempt;
        }

        cv::Mat valid_mask{};
        cv::bitwise_and(fp_mask8, partial_mask8, valid_mask);
        int overlap_area = cv::countNonZero(valid_mask);
        attempt.overlap_ratio = static_cast<double>(overlap_area) / static_cast<double>(partial_area);

        if (overlap_area == 0 or attempt.overlap_ratio < kMinMatchOverlapRatio) {
            attempt.failure = "too little overlap";
            return attempt;
        }

        cv::Mat dst_img{};
        cv::warpPerspective(partial, dst_img, matrix, fingerprint.size());

        cv::Mat fpr{fingerprint.size(), fingerprint.type(), cv::Scalar(0)};
        fingerprint.copyTo(fpr, valid_mask);

        cv::Scalar score{};
        if (filter) {
            auto fpr_g = garbor_filter_block_wise(fpr, 32, 24);
            auto dst_g = garbor_filter_block_wise(dst_img, 32, 24);
            score = MSSIM(fpr_g, dst_g, valid_mask);
        } else {
            score = MSSIM(fpr, dst_img, valid_mask);
        }

        attempt.score = score[0];
        attempt.failure = attempt.score >= min_score ? nullptr : "low score";
        return attempt;
    };

    auto failure_rank = [](const char* failure) {
        if (failure == nullptr) {
            return 10;
        }
        if (std::strcmp(failure, "low score") == 0) {
            return 9;
        }
        if (std::strcmp(failure, "too little overlap") == 0) {
            return 8;
        }
        if (std::strcmp(failure, "empty overlap") == 0) {
            return 7;
        }
        if (std::strcmp(failure, "few inliers") == 0) {
            return 6;
        }
        if (std::strcmp(failure, "implausible transform") == 0) {
            return 5;
        }
        if (std::strcmp(failure, "homography failed") == 0
            or std::strcmp(failure, "similarity failed") == 0
            or std::strcmp(failure, "affine failed") == 0)
        {
            return 4;
        }
        return 3;
    };

    auto better_attempt = [&](const AttemptStats& candidate, const AttemptStats& current) {
        if (candidate.score != current.score) {
            return candidate.score > current.score;
        }
        return failure_rank(candidate.failure) >= failure_rank(current.failure);
    };

    for (const auto& feature_attempt : kMatchAttempts) {
        if (result.attempt_count >= static_cast<int>(result.attempts.size())) {
            break;
        }
        int attempt_index = result.attempt_count++;

        std::vector<cv::Point2f> dst_points{};
        std::vector<cv::Point2f> src_points{};
        TransformStats base_stats{};

        if (not match_features(
                fingerprint,
                partial,
                fp_mask,
                cv::Mat{},
                cv::Point2f{0.0F, 0.0F},
                4,
                feature_attempt,
                dst_points,
                src_points,
                base_stats))
        {
            AttemptStats attempt{};
            attempt.transform = base_stats;
            attempt.failure = base_stats.failure != nullptr ? base_stats.failure : "no transform";
            result.attempts[attempt_index] = attempt;

            if (not have_best) {
                result.transform = base_stats;
                result.failure = attempt.failure;
                have_best = true;
            }
            continue;
        }

        AttemptStats best_local{};
        bool have_local = false;

        auto consider = [&](bool estimated, const cv::Mat& matrix, const TransformStats& model_stats) {
            AttemptStats attempt{};
            if (estimated) {
                attempt = evaluate_candidate(matrix, model_stats);
            } else {
                attempt.transform = model_stats;
                attempt.failure = model_stats.failure != nullptr ? model_stats.failure : "no transform";
            }

            if (attempt.failure == nullptr) {
                result.attempts[attempt_index] = attempt;
                result.transform = attempt.transform;
                result.score = attempt.score;
                result.overlap_ratio = attempt.overlap_ratio;
                result.failure = nullptr;
                if (stats != nullptr) {
                    *stats = result;
                }
                return true;
            }

            if (not have_local or better_attempt(attempt, best_local)) {
                best_local = attempt;
                have_local = true;
            }
            return false;
        };

        cv::Mat matrix{};

        if (static_cast<int>(src_points.size()) >= std::max(min_match, kMinFeatureMatches)) {
            TransformStats model_stats = base_stats;
            bool estimated = estimate_homography_transform(
                src_points,
                dst_points,
                partial.size(),
                std::max(min_match, kMinFeatureMatches),
                matrix,
                model_stats);
            if (consider(estimated, matrix, model_stats)) {
                return true;
            }
        }

        if (static_cast<int>(src_points.size()) >= 4) {
            TransformStats model_stats = base_stats;
            matrix.release();
            bool estimated = estimate_similarity_transform(
                src_points,
                dst_points,
                partial.size(),
                4,
                matrix,
                model_stats);
            if (consider(estimated, matrix, model_stats)) {
                return true;
            }
        }

        if (static_cast<int>(src_points.size()) >= 5) {
            TransformStats model_stats = base_stats;
            matrix.release();
            bool estimated = estimate_affine_transform(
                src_points,
                dst_points,
                partial.size(),
                5,
                matrix,
                model_stats);
            if (consider(estimated, matrix, model_stats)) {
                return true;
            }
        }

        if (have_local) {
            result.attempts[attempt_index] = best_local;
            if (not have_best or better_attempt(best_local, AttemptStats{
                    result.transform, result.score, result.overlap_ratio, result.failure}))
            {
                result.transform = best_local.transform;
                result.score = best_local.score;
                result.overlap_ratio = best_local.overlap_ratio;
                result.failure = best_local.failure;
                have_best = true;
            }
        }
    }

    if (stats != nullptr) {
        *stats = result;
    }
    return false;
}

bool merge(
    const cv::Mat& img1,
    const cv::Mat& mask1,
    const cv::Mat& img2,
    cv::Mat& output,
    cv::Mat& output_mask,
    MergeStats* stats)
{
    MergeStats best{};
    bool have_best = false;

    if (img1.empty() or img2.empty() or img1.type() != CV_8UC1 or img2.type() != CV_8UC1) {
        best.failure = "unsupported image";
        if (stats != nullptr) {
            *stats = best;
        }
        return false;
    }

    cv::Mat mask1_8u = mask_to_8u(mask1);
    if (mask1_8u.empty() or mask1_8u.size() != img1.size() or cv::countNonZero(mask1_8u) == 0) {
        best.failure = "invalid mask";
        if (stats != nullptr) {
            *stats = best;
        }
        return false;
    }

    const cv::Point offset{img2.cols, img2.rows};
    const cv::Point2f offset_f{static_cast<float>(offset.x), static_cast<float>(offset.y)};

    for (const auto& attempt : kMergeAttempts) {
        cv::Mat matrix{};
        TransformStats transform_stats{};

        if (not estimate_transform(
                img1,
                img2,
                mask1,
                cv::Mat{},
                offset_f,
                kMinFeatureMatches,
                attempt,
                matrix,
                transform_stats))
        {
            if (not have_best) {
                best = MergeStats{};
                best.transform = transform_stats;
                best.failure = transform_stats.failure != nullptr ? transform_stats.failure : "no transform";
                have_best = true;
            }
            continue;
        }

        MergeStats current{};
        current.transform = transform_stats;

        cv::Size dst_size{
            img1.cols + img2.cols * 2,
            img1.rows + img2.rows * 2
        };

        cv::Mat new_img1 = cv::Mat::zeros(dst_size, img1.type());
        cv::Mat existing_mask8 = cv::Mat::zeros(dst_size, CV_8UC1);
        cv::Rect existing_roi{offset.x, offset.y, img1.cols, img1.rows};
        img1.copyTo(new_img1(existing_roi));
        mask1_8u.copyTo(existing_mask8(existing_roi));

        cv::Mat img2_shadow{img2.size(), CV_32FC1};
        img2_shadow.setTo(1.0F);
        cv::Mat transformed_mask{};
        cv::warpPerspective(img2_shadow, transformed_mask, matrix, dst_size);
        transformed_mask.setTo(0.0F, transformed_mask < 0.999F);

        cv::Mat transformed_mask8{};
        cv::compare(transformed_mask, 0.5F, transformed_mask8, cv::CMP_GT);
        int transformed_area = cv::countNonZero(transformed_mask8);
        if (transformed_area == 0) {
            current.failure = "empty transform";
            if (not have_best or current.overlap_score > best.overlap_score) {
                best = current;
                have_best = true;
            }
            continue;
        }

        cv::Mat overlap8{};
        cv::bitwise_and(existing_mask8, transformed_mask8, overlap8);
        int overlap_area = cv::countNonZero(overlap8);
        current.overlap_ratio = static_cast<double>(overlap_area) / static_cast<double>(transformed_area);

        if (overlap_area == 0 or current.overlap_ratio < kMinMergeOverlapRatio) {
            current.failure = "too little overlap";
            if (not have_best or current.overlap_score > best.overlap_score) {
                best = current;
                have_best = true;
            }
            continue;
        }

        cv::Mat existing_not8{};
        cv::bitwise_not(existing_mask8, existing_not8);
        cv::Mat new_only8{};
        cv::bitwise_and(existing_not8, transformed_mask8, new_only8);
        int new_area = cv::countNonZero(new_only8);
        current.new_area_ratio = static_cast<double>(new_area) / static_cast<double>(transformed_area);

        if (new_area == 0 or current.new_area_ratio < kMinMergeNewAreaRatio) {
            current.failure = "no new area";
            if (not have_best or current.overlap_score > best.overlap_score) {
                best = current;
                have_best = true;
            }
            continue;
        }

        cv::Mat new_img2{};
        cv::warpPerspective(img2, new_img2, matrix, dst_size);

        double overlap_score = MSSIM(new_img1, new_img2, overlap8)[0];
        current.overlap_score = overlap_score;
        if (overlap_score < kMinMergeScore) {
            current.failure = "low overlap score";
            if (not have_best or current.overlap_score > best.overlap_score) {
                best = current;
                have_best = true;
            }
            continue;
        }

        cv::Mat output_canvas = cv::Mat::zeros(dst_size, img1.type());
        new_img1.copyTo(output_canvas, existing_mask8);
        new_img2.copyTo(output_canvas, new_only8);

        double new_weight = std::clamp(
            (overlap_score - kMinMergeScore) / (0.75 - kMinMergeScore) * 0.5,
            0.15,
            0.5);

        cv::Mat overlap_blend{};
        cv::addWeighted(new_img1, 1.0 - new_weight, new_img2, new_weight, 0.0, overlap_blend);
        overlap_blend.copyTo(output_canvas, overlap8);

        cv::Mat union8{};
        cv::bitwise_or(existing_mask8, transformed_mask8, union8);
        cv::Rect roi = cv::boundingRect(union8);
        if (roi.width <= 0 or roi.height <= 0) {
            current.failure = "empty result";
            if (not have_best or current.overlap_score > best.overlap_score) {
                best = current;
                have_best = true;
            }
            continue;
        }

        cv::Mat output_mask_full = cv::Mat::zeros(dst_size, CV_32FC1);
        output_mask_full.setTo(1.0F, union8);

        output = output_canvas(roi).clone();
        output_mask = output_mask_full(roi).clone();
        current.failure = nullptr;

        if (stats != nullptr) {
            *stats = current;
        }
        return true;
    }

    if (stats != nullptr) {
        *stats = best;
    }
    return false;
}

}
