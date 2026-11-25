#pragma once
// Logging-only compatibility for the unmodified official numerical wrapper.
// There is no ROS node, middleware, clock, parameter server or publisher here.
#include <cstdio>
#define ROS_ERROR(...) do { std::fprintf(stderr, __VA_ARGS__); std::fputc('\n', stderr); } while (0)
#define ROS_WARN(...) do {} while (0)
#define ROS_WARN_THROTTLE(...) do {} while (0)
