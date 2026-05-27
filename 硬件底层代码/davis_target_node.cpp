#include "track_controller.hpp"
#include "yolov5_trt.hpp"

#include <dv-processing/io/camera/discovery.hpp>
#include <dv-processing/visualization/event_visualizer.hpp>
#include <geometry_msgs/msg/twist.hpp>
#include <opencv2/highgui.hpp>
#include <opencv2/imgproc.hpp>
#include <rclcpp/rclcpp.hpp>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <iostream>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace tracksystem {
namespace {

using SteadyClock = std::chrono::steady_clock;

constexpr auto kControlTimerPeriod = std::chrono::milliseconds(10);

struct SharedFrame {
  cv::Mat image;
  std::mutex mutex;
  bool has_new{false};
};

double boxSize(const cv::Rect &box) {
  return static_cast<double>(std::max(box.width, box.height));
}

double boxArea(const cv::Rect &box) {
  return static_cast<double>(box.width) * static_cast<double>(box.height);
}

class AsyncImageViewer {
public:
  AsyncImageViewer(std::string window_name, int display_hz)
  : window_name_(std::move(window_name)),
    frame_interval_(std::chrono::milliseconds(std::max(1, 1000 / std::max(1, display_hz)))) {}

  ~AsyncImageViewer() {
    stop();
  }

  AsyncImageViewer(const AsyncImageViewer &) = delete;
  AsyncImageViewer &operator=(const AsyncImageViewer &) = delete;

  void start() {
    running_.store(true);
    thread_ = std::thread([this]() {
      run();
    });
  }

  void update(const cv::Mat &image) {
    if (image.empty()) {
      return;
    }
    std::lock_guard<std::mutex> lock(mutex_);
    latest_image_ = image.clone();
    has_image_ = true;
  }

  bool stopRequested() const {
    return stop_requested_.load();
  }

  void stop() {
    running_.store(false);
    if (thread_.joinable()) {
      thread_.join();
    }
  }

private:
  void run() {
    try {
      cv::namedWindow(window_name_, cv::WINDOW_NORMAL);
      while (running_.load()) {
        cv::Mat image;
        {
          std::lock_guard<std::mutex> lock(mutex_);
          if (has_image_) {
            image = latest_image_.clone();
          }
        }

        if (!image.empty()) {
          cv::imshow(window_name_, image);
        }

        const int key = cv::waitKey(1);
        if (key == 'q' || key == 'Q') {
          stop_requested_.store(true);
          running_.store(false);
          break;
        }

        std::this_thread::sleep_for(frame_interval_);
      }
      cv::destroyWindow(window_name_);
    } catch (const std::exception &e) {
      std::cerr << "AsyncImageViewer failed: " << e.what() << std::endl;
      stop_requested_.store(true);
      running_.store(false);
    } catch (...) {
      std::cerr << "AsyncImageViewer failed with an unknown error." << std::endl;
      stop_requested_.store(true);
      running_.store(false);
    }
  }

  std::string window_name_;
  std::chrono::milliseconds frame_interval_;
  std::atomic<bool> running_{false};
  std::atomic<bool> stop_requested_{false};
  std::thread thread_;
  std::mutex mutex_;
  cv::Mat latest_image_;
  bool has_image_{false};
};

}  // namespace

class DavisTargetNode : public rclcpp::Node {
public:
  DavisTargetNode()
  : Node("davis_target_node") {
    engine_path_ = declare_parameter<std::string>(
      "engine_path",
      "/home/wheeltec/Desktop/AUTO_DRIVE_2/tracksystem/engine/inOutAndDark_fp16.engine");
    cmd_vel_topic_ = declare_parameter<std::string>("cmd_vel_topic", "/cmd_vel");
    conf_threshold_ = static_cast<float>(declare_parameter<double>("conf_threshold", 0.65));
    nms_threshold_ = static_cast<float>(declare_parameter<double>("nms_threshold", 0.45));
    min_box_size_px_ = declare_parameter<double>("min_box_size_px", 3.0);
    slice_ms_ = declare_parameter<int>("slice_ms", 15);
    choose_largest_ = declare_parameter<bool>("choose_largest", false);
    debug_view_ = declare_parameter<bool>("debug_view", true);
    window_name_ = declare_parameter<std::string>("window_name", "tracksystem_davis");
    display_hz_ = declare_parameter<int>("display_hz", 30);

    controller_.setConfig(loadControlConfig());

    cmd_pub_ = create_publisher<geometry_msgs::msg::Twist>(cmd_vel_topic_, 10);
    detector_ = std::make_unique<YoloDetector>(engine_path_);

    last_control_time_ = SteadyClock::now();
    last_frame_time_ = last_control_time_;
    RCLCPP_INFO(get_logger(), "Publishing chassis commands on %s", cmd_vel_topic_.c_str());
  }

  int run() {
    using namespace std::chrono_literals;

    auto capture = dv::io::camera::open();
    RCLCPP_INFO(get_logger(), "Connected DAVIS camera: %s", capture->getCameraName().c_str());

    if (!capture->isEventStreamAvailable()) {
      RCLCPP_ERROR(get_logger(), "The camera does not provide an event stream.");
      return 1;
    }

    const cv::Size event_resolution = capture->getEventResolution().value();
    RCLCPP_INFO(
      get_logger(),
      "DAVIS event resolution: %dx%d",
      event_resolution.width,
      event_resolution.height);

    dv::visualization::EventVisualizer visualizer(event_resolution);
    visualizer.setBackgroundColor(dv::visualization::colors::white);
    visualizer.setPositiveColor(dv::visualization::colors::iniBlue);
    visualizer.setNegativeColor(dv::visualization::colors::darkGray);

    SharedFrame shared_frame;
    std::atomic<bool> running{true};

    std::unique_ptr<AsyncImageViewer> viewer;
    if (debug_view_) {
      viewer = std::make_unique<AsyncImageViewer>(window_name_, display_hz_);
      viewer->start();
      RCLCPP_INFO(get_logger(), "Async DAVIS image viewer started. Press q in the image window to stop.");
    }

    std::thread watchdog_thread([this, &running]() {
      runWatchdog(running);
    });

    dv::EventStreamSlicer slicer;
    AsyncImageViewer *viewer_ptr = viewer.get();
    slicer.doEveryTimeInterval(
      std::chrono::milliseconds(std::max(1, slice_ms_)),
      [&visualizer, &shared_frame, viewer_ptr](const dv::EventStore &events) {
        cv::Mat image = visualizer.generateImage(events);
        std::lock_guard<std::mutex> lock(shared_frame.mutex);
        shared_frame.image = image.clone();
        shared_frame.has_new = true;
        if (viewer_ptr != nullptr) {
          viewer_ptr->update(image);
        }
      });

    std::thread capture_thread([&]() {
      try {
        while (running.load() && rclcpp::ok() && capture->isRunning()) {
          if (const auto events = capture->getNextEventBatch();
            events.has_value() && !events->isEmpty())
          {
            slicer.accept(*events);
          } else {
            std::this_thread::sleep_for(1ms);
          }
        }
      } catch (const std::exception &e) {
        RCLCPP_ERROR(get_logger(), "DAVIS capture thread failed: %s", e.what());
        running.store(false);
      } catch (...) {
        RCLCPP_ERROR(get_logger(), "DAVIS capture thread failed with an unknown error.");
        running.store(false);
      }
    });

    auto stopThreads = [&]() {
      running.store(false);
      if (capture_thread.joinable()) {
        capture_thread.join();
      }
      if (watchdog_thread.joinable()) {
        watchdog_thread.join();
      }
      if (viewer) {
        viewer->stop();
      }
    };

    try {
      while (rclcpp::ok() && running.load() && !(viewer && viewer->stopRequested())) {
        cv::Mat frame;
        {
          std::lock_guard<std::mutex> lock(shared_frame.mutex);
          if (shared_frame.has_new) {
            frame = shared_frame.image.clone();
            shared_frame.has_new = false;
          }
        }

        if (!frame.empty()) {
          processFrame(frame, viewer.get());
        } else {
          std::this_thread::sleep_for(1ms);
        }
      }
    } catch (const std::exception &e) {
      RCLCPP_ERROR(get_logger(), "DAVIS target processing failed: %s", e.what());
      stopThreads();
      publishStop();
      return 1;
    } catch (...) {
      RCLCPP_ERROR(get_logger(), "DAVIS target processing failed with an unknown error.");
      stopThreads();
      publishStop();
      return 1;
    }

    stopThreads();
    publishStop();
    RCLCPP_INFO(get_logger(), "DAVIS target node stopped.");
    return 0;
  }

private:
  ControlConfig loadControlConfig() {
    ControlConfig config;
    config.image_width = declare_parameter<double>("image_width", 346.0);
    config.kp_yaw = declare_parameter<double>("kp_yaw", 1.9);
    config.kp_yaw_max = declare_parameter<double>("kp_yaw_max", 8.0);
    config.far_yaw_box_size_px = declare_parameter<double>("far_yaw_box_size_px", 36.0);
    config.far_kp_yaw = declare_parameter<double>("far_kp_yaw", 0.5);
    config.kp_ramp_start_error = declare_parameter<double>("kp_ramp_start_error", 0.12);
    config.kp_ramp_end_error = declare_parameter<double>("kp_ramp_end_error", 0.45);
    config.max_angular_z = declare_parameter<double>("max_angular_z", 100.0);
    config.yaw_deadband = declare_parameter<double>("yaw_deadband", 0.03);
    config.track_speed = declare_parameter<double>("track_speed", 0.8);
    config.min_track_speed = declare_parameter<double>("min_track_speed", 0.2);
    config.slow_down_error = declare_parameter<double>("slow_down_error", 0.18);
    config.stop_turn_error = declare_parameter<double>("stop_turn_error", 0.55);
    config.turn_in_place_box_size_px = declare_parameter<double>("turn_in_place_box_size_px", 36.0);
    config.hold_last_ms = declare_parameter<int>("hold_last_ms", 150);
    config.recover_timeout_ms = declare_parameter<int>("recover_timeout_ms", 300);
    return config;
  }

  void processFrame(cv::Mat &frame, AsyncImageViewer *viewer) {
    const auto frame_time = SteadyClock::now();
    {
      std::lock_guard<std::mutex> lock(control_mutex_);
      last_frame_time_ = frame_time;
    }

    const auto detections = detector_->detect(frame, conf_threshold_, nms_threshold_);
    const auto best = chooseBestDetection(detections);

    if (best.has_value()) {
      const auto &box = best->box;
      const TargetSample target{
        box.x + box.width * 0.5,
        box.y + box.height * 0.5,
        boxSize(box)
      };
      applyControl(target, best->confidence, frame_time);
    } else {
      applyControl(std::nullopt, std::nullopt, std::nullopt);
    }

    if (debug_view_) {
      drawDebug(frame, detections, best);
      if (viewer != nullptr) {
        viewer->update(frame);
      }
    }
  }

  std::optional<Detection> chooseBestDetection(const std::vector<Detection> &detections) const {
    std::optional<Detection> best;
    double best_score = -1.0;

    for (const auto &detection : detections) {
      const auto &box = detection.box;
      if (boxSize(box) < min_box_size_px_) {
        continue;
      }

      const double score = choose_largest_ ? boxArea(box) : static_cast<double>(detection.confidence);
      if (score > best_score) {
        best = detection;
        best_score = score;
      }
    }

    return best;
  }

  void applyControl(
    const std::optional<TargetSample> &target,
    const std::optional<float> &confidence,
    const std::optional<SteadyClock::time_point> &observation_time) {
    std::lock_guard<std::mutex> lock(control_mutex_);
    if (target.has_value()) {
      last_target_time_ = observation_time.value_or(SteadyClock::now());
      has_target_ = true;
    }
    const int64_t target_age_ms = target.has_value()
      ? 0
      : (has_target_ ? targetAgeMs() : controller_.config().recover_timeout_ms + 1);
    const ControlOutput output = controller_.update(target, target_age_ms, controlDtMs());

    geometry_msgs::msg::Twist cmd;
    cmd.linear.x = output.linear_x;
    cmd.angular.z = output.angular_z;
    cmd_pub_->publish(cmd);

    if (target.has_value() && confidence.has_value()) {
      RCLCPP_INFO_THROTTLE(
        get_logger(),
        *get_clock(),
        500,
        "target x=%.0f y=%.0f s=%.0f c=%.2f | ctrl %s e=%.2f kp=%.2f v=%.2f w=%.2f",
        target->x,
        target->y,
        target->box_size,
        *confidence,
        toString(output.state),
        output.error_x,
        output.kp_yaw_used,
        output.linear_x,
        output.angular_z);
    } else {
      RCLCPP_INFO_THROTTLE(
        get_logger(),
        *get_clock(),
        500,
        "ctrl %s age=%lld e=%.2f kp=%.2f v=%.2f w=%.2f",
        toString(output.state),
        static_cast<long long>(target_age_ms),
        output.error_x,
        output.kp_yaw_used,
        output.linear_x,
        output.angular_z);
    }
  }

  void runWatchdog(const std::atomic<bool> &running) {
    using namespace std::chrono_literals;

    while (running.load() && rclcpp::ok()) {
      bool should_apply = false;
      {
        std::lock_guard<std::mutex> lock(control_mutex_);
        const auto idle_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
          SteadyClock::now() - last_frame_time_).count();
        should_apply = idle_ms > kControlTimerPeriod.count();
      }

      if (should_apply) {
        applyControl(std::nullopt, std::nullopt, std::nullopt);
      }

      std::this_thread::sleep_for(kControlTimerPeriod);
    }
  }

  int64_t targetAgeMs() const {
    if (!has_target_) {
      return std::numeric_limits<int64_t>::max();
    }

    return std::chrono::duration_cast<std::chrono::milliseconds>(
      SteadyClock::now() - last_target_time_).count();
  }

  int64_t controlDtMs() {
    const auto now = SteadyClock::now();
    const auto dt_ms = std::max<int64_t>(
      1,
      std::chrono::duration_cast<std::chrono::milliseconds>(now - last_control_time_).count());
    last_control_time_ = now;
    return dt_ms;
  }

  void publishStop() {
    geometry_msgs::msg::Twist stop;
    cmd_pub_->publish(stop);
  }

  void drawDebug(
    cv::Mat &frame,
    const std::vector<Detection> &detections,
    const std::optional<Detection> &best) const {
    for (const auto &detection : detections) {
      cv::rectangle(frame, detection.box, cv::Scalar(0, 180, 255), 1);
    }

    if (!best.has_value()) {
      return;
    }

    const auto &box = best->box;
    const cv::Point center(box.x + box.width / 2, box.y + box.height / 2);

    cv::rectangle(frame, box, cv::Scalar(0, 255, 0), 2);
    cv::circle(frame, center, 4, cv::Scalar(0, 0, 255), -1);
    cv::drawMarker(frame, center, cv::Scalar(0, 0, 255), cv::MARKER_CROSS, 14, 2);
    cv::putText(
      frame,
      "Target",
      cv::Point(box.x, std::max(0, box.y - 6)),
      cv::FONT_HERSHEY_SIMPLEX,
      0.5,
      cv::Scalar(0, 255, 0),
      1);
    cv::putText(
      frame,
      "C(" + std::to_string(center.x) + "," + std::to_string(center.y) + ")",
      cv::Point(center.x + 6, std::max(12, center.y - 6)),
      cv::FONT_HERSHEY_SIMPLEX,
      0.45,
      cv::Scalar(0, 0, 255),
      1);
  }

  std::string engine_path_;
  std::string cmd_vel_topic_;
  std::string window_name_;
  float conf_threshold_{0.65F};
  float nms_threshold_{0.45F};
  double min_box_size_px_{3.0};
  int slice_ms_{10};
  int display_hz_{30};
  bool choose_largest_{true};
  bool debug_view_{true};
  bool has_target_{false};

  TrackController controller_;
  std::mutex control_mutex_;
  SteadyClock::time_point last_target_time_{SteadyClock::now()};
  SteadyClock::time_point last_control_time_{SteadyClock::now()};
  SteadyClock::time_point last_frame_time_{SteadyClock::now()};

  rclcpp::Publisher<geometry_msgs::msg::Twist>::SharedPtr cmd_pub_;
  std::unique_ptr<YoloDetector> detector_;
};

}  // namespace tracksystem

int main(int argc, char **argv) {
  rclcpp::init(argc, argv);

  int result = 0;
  try {
    auto node = std::make_shared<tracksystem::DavisTargetNode>();
    result = node->run();
  } catch (const std::exception &e) {
    std::cerr << "davis_target_node failed: " << e.what() << std::endl;
    result = 1;
  }

  rclcpp::shutdown();
  return result;
}
