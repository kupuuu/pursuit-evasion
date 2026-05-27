#ifndef TRACKSYSTEM_TRACK_CONTROLLER_HPP_
#define TRACKSYSTEM_TRACK_CONTROLLER_HPP_

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <optional>

namespace tracksystem {

enum class TrackState {
  kTrackCentered,
  kTrackEdge,
  kHoldLast,
  kRecover,
  kLost
};

inline const char *toString(TrackState state) {
  switch (state) {
    case TrackState::kTrackCentered:
      return "TRACK_CENTERED";
    case TrackState::kTrackEdge:
      return "TRACK_EDGE";
    case TrackState::kHoldLast:
      return "HOLD_LAST";
    case TrackState::kRecover:
      return "RECOVER";
    case TrackState::kLost:
      return "LOST";
  }
  return "UNKNOWN";
}

struct TargetSample {
  double x{0.0};
  double y{0.0};
  double box_size{0.0};

  bool valid() const {
    return std::isfinite(x) && std::isfinite(y);
  }
};

struct ControlConfig {
  double image_width{346.0};
  double kp_yaw{1.9};
  double kp_yaw_max{8.0};
  double far_yaw_box_size_px{36.0};
  double far_kp_yaw{0.5};
  double kp_ramp_start_error{0.10};
  double kp_ramp_end_error{0.45};
  double max_angular_z{100.0};
  double yaw_deadband{0.03};
  double track_speed{0.8};
  double min_track_speed{0.2};
  double slow_down_error{0.18};
  double stop_turn_error{0.55};
  double turn_in_place_box_size_px{36.0};
  int64_t hold_last_ms{150};
  int64_t recover_timeout_ms{300};
};

struct ControlOutput {
  double linear_x{0.0};
  double angular_z{0.0};
  double error_x{0.0};
  double kp_yaw_used{0.0};
  bool target_fresh{false};
  TrackState state{TrackState::kLost};
};

class TrackController {
public:
  TrackController() = default;
  explicit TrackController(ControlConfig config) : config_(config) {}

  void setConfig(const ControlConfig &config) {
    config_ = config;
  }

  const ControlConfig &config() const {
    return config_;
  }

  ControlOutput update(
    const std::optional<TargetSample> &target,
    int64_t target_age_ms,
    int64_t /*dt_ms*/) {
    const bool fresh = target.has_value() && target->valid();

    if (fresh) {
      return updateTrack(*target);
    }

    if (target_age_ms <= config_.hold_last_ms) {
      state_ = TrackState::kHoldLast;
      return ControlOutput{
        last_linear_x_,
        last_angular_z_,
        last_error_x_,
        0.0,
        false,
        state_
      };
    }

    if (target_age_ms <= config_.recover_timeout_ms) {
      state_ = TrackState::kRecover;
      return ControlOutput{
        0.0,
        last_angular_z_,
        last_error_x_,
        0.0,
        false,
        state_
      };
    }

    state_ = TrackState::kLost;
    return ControlOutput{0.0, 0.0, last_error_x_, 0.0, false, state_};
  }

private:
  ControlOutput updateTrack(const TargetSample &target) {
    const double error_x = normalizedHorizontalError(target.x);
    const double abs_error = std::abs(error_x);
    const double kp_yaw_used = scheduledYawGain(abs_error, target.box_size);
    double angular_z = clamp(-kp_yaw_used * error_x, -config_.max_angular_z, config_.max_angular_z);
    if (std::abs(error_x) < config_.yaw_deadband) {
      angular_z = 0.0;
    }

    last_error_x_ = error_x;
    last_box_size_ = target.box_size;
    state_ = abs_error <= config_.slow_down_error ? TrackState::kTrackCentered : TrackState::kTrackEdge;
    const double linear_x = computeTrackSpeed(abs_error, target.box_size);
    last_linear_x_ = linear_x;
    last_angular_z_ = angular_z;

    return ControlOutput{
      linear_x,
      angular_z,
      error_x,
      kp_yaw_used,
      true,
      state_
    };
  }

  double scheduledYawGain(double abs_error, double box_size) const {
    const double far_yaw_box_size = std::max(0.0, config_.far_yaw_box_size_px);
    if (box_size < far_yaw_box_size) {
      return std::max(0.0, config_.far_kp_yaw);
    }

    const double kp_near = std::max(0.0, config_.kp_yaw);
    const double kp_far = std::max(kp_near, config_.kp_yaw_max);
    const double start_error = std::max(0.0, config_.kp_ramp_start_error);
    const double end_error = std::max(start_error, config_.kp_ramp_end_error);

    if (abs_error <= start_error || end_error <= start_error) {
      return kp_near;
    }

    if (abs_error >= end_error) {
      return kp_far;
    }

    const double t = (abs_error - start_error) / (end_error - start_error);
    return kp_near + (kp_far - kp_near) * t;
  }

  double computeTrackSpeed(double abs_error, double box_size) const {
    const double cruise_speed = std::max(0.0, config_.track_speed);
    const double min_speed = clamp(config_.min_track_speed, 0.0, cruise_speed);
    const double slow_error = std::max(0.0, config_.slow_down_error);
    const double stop_error = std::max(slow_error, config_.stop_turn_error);
    const double turn_in_place_box_size = std::max(0.0, config_.turn_in_place_box_size_px);

    if (box_size < turn_in_place_box_size) {
      return cruise_speed;
    }

    if (abs_error >= stop_error) {
      return 0.0;
    }

    if (abs_error <= slow_error || stop_error <= slow_error) {
      return cruise_speed;
    }

    const double t = (abs_error - slow_error) / (stop_error - slow_error);
    return clamp(cruise_speed + (min_speed - cruise_speed) * t, min_speed, cruise_speed);
  }

  double normalizedHorizontalError(double target_x) const {
    const double half_width = std::max(1.0, config_.image_width * 0.5);
    return clamp((target_x - half_width) / half_width, -1.0, 1.0);
  }

  static double clamp(double value, double min_value, double max_value) {
    return std::max(min_value, std::min(max_value, value));
  }

  ControlConfig config_;
  TrackState state_{TrackState::kLost};
  double last_error_x_{0.0};
  double last_box_size_{0.0};
  double last_linear_x_{0.0};
  double last_angular_z_{0.0};
};

}  // namespace tracksystem

#endif  // TRACKSYSTEM_TRACK_CONTROLLER_HPP_
