// SPDX-License-Identifier: GPL-3.0-only
// ROS-free bearing-only extraction of HOLYNOTBAD/ISB-NMPC at
// 77d0d8f70cfd1f167f607c6fbbb4ef08e725b534. The generated solver and
// So3MpcWrapper are compiled unchanged. State setup, command safeguards and
// retry ordering follow so3_mpc_controller.cpp; see third_party/isb_nmpc.
#include "isb_nmpc/so3_mpc_wrapper.h"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <exception>
#include <mutex>
#include <stdexcept>
#include <string>
#include <omp.h>

// The generated integrator reuses its two stages across calls. They live
// outside ACADOworkspace and can retain NaNs after a failed integration.
extern "C" isb_nmpc::real_t rk_kkk[2 * ACADO_NX];
#pragma omp threadprivate(rk_kkk)

namespace {
using namespace isb_nmpc;
using State = Eigen::Matrix<float, kStateSize, 1>;
using States = Eigen::Matrix<float, kStateSize, kSamples+1>;
using Inputs = Eigen::Matrix<float, kInputSize, kSamples>;
std::mutex solver_mutex;
thread_local std::string last_error;

class Bridge {
 public:
  So3MpcWrapper<float> solver;
  // ACADO uses global buffers. Save/restore them per handle so independent
  // GUI sessions and interleaved simulations cannot contaminate each other.
  ACADOvariables variables;
  ACADOworkspace workspace;
  real_t integrator_stages[2 * ACADO_NX];
  Eigen::Matrix<float, 9, 9> Q;
  Eigen::Matrix<float, 7, 7> R;
  Eigen::Quaternionf camera;
  float cfg[18];
  bool cold = true, has_valid = false;
  int invalid = 0, zero_retries = 0;
  float speed = 0;
  States states = States::Zero(), last_states = States::Zero();
  Inputs inputs = Inputs::Zero(), last_inputs = Inputs::Zero();
  Eigen::Vector4f last_command = Eigen::Vector4f::Zero();

  Bridge(const float* weights, const float* settings, const float* cam) {
    std::copy(settings, settings+18, cfg);
    Q = Eigen::Map<const Eigen::Matrix<float, 9, 1>>(weights).asDiagonal();
    R = Eigen::Map<const Eigen::Matrix<float, 7, 1>>(weights+9).asDiagonal();
    camera = Eigen::Quaternionf(cam[0],cam[1],cam[2],cam[3]).normalized();
    configure();
    store();
  }
  void restore() {
    std::memcpy(&acadoVariables, &variables, sizeof(variables));
    std::memcpy(&acadoWorkspace, &workspace, sizeof(workspace));
    std::memcpy(rk_kkk, integrator_stages, sizeof(integrator_stages));
  }
  void store() {
    std::memcpy(&variables, &acadoVariables, sizeof(variables));
    std::memcpy(&workspace, &acadoWorkspace, sizeof(workspace));
    std::memcpy(integrator_stages, rk_kkk, sizeof(integrator_stages));
  }
  void configure() {
    solver.setCosts(Q,R,cfg[15]);
    solver.setLimits(cfg[0],cfg[1],cfg[2],cfg[3],cfg[4]);
    constexpr float rad = 3.14159265358979323846f/180.f;
    solver.setMaxRollAngle(std::min(89.f,cfg[5]+10.f)*rad);
    solver.setInterceptSpeedLimits(cfg[6],cfg[7],cfg[8],cfg[9],cfg[10]);
    solver.setImagePlaneParameters(0,0,cfg[16],cfg[17]);
    solver.setCameraParameters(camera);
    solver.setTargetVelocity(Eigen::Vector3f::Zero());
    solver.setTimeScale(1.f);
  }
  void reset() {
    restore();
    reset_workspace();
    cold = true; has_valid = false; invalid = zero_retries = 0; speed = 0;
    states.setZero(); inputs.setZero();
    store();
  }
  void reset_workspace() {
    std::fill_n(rk_kkk, 2 * ACADO_NX, 0.f);
    solver.resetSolverWorkspace();
    configure();
  }
  Eigen::Vector4f command(const State& x, const Eigen::Matrix<float,7,1>& u) {
    Eigen::Vector4f cmd;
    cmd << std::clamp(u(0),cfg[0],cfg[1]),
      std::clamp(u(1),-cfg[2],cfg[2]),
      std::clamp(u(2),-cfg[3],cfg[3]),
      std::clamp(u(3),-cfg[4],cfg[4]);
    // Upstream updateControlCommand() 12-degree roll safety boundary layer.
    Eigen::Quaternionf q(x(3),x(4),x(5),x(6)); q.normalize();
    const float qw=q.w(), qx=q.x(), qy=q.y(), qz=q.z();
    const float roll=std::atan2(2*(qw*qx+qy*qz),1-2*(qx*qx+qy*qy));
    const float sp=std::clamp(2*(qw*qy-qz*qx),-.98f,.98f);
    const float tp=sp/std::sqrt(std::max(1e-4f,1-sp*sp));
    const float coupling=std::sin(roll)*tp*cmd(2)+std::cos(roll)*tp*cmd(3);
    const float sign=roll>=0 ? 1.f : -1.f;
    constexpr float rad=3.14159265358979323846f/180.f;
    const float remaining=cfg[5]*rad-std::abs(roll);
    float allowed=cfg[2];
    if(remaining<12*rad) allowed=cfg[2]*std::max(0.f,remaining/(12*rad));
    if(remaining<=0) allowed=-std::min(cfg[2],.25f+2*std::abs(remaining));
    if(sign*(cmd(1)+coupling)>allowed)
      cmd(1)=std::clamp(sign*allowed-coupling,-cfg[2],cfg[2]);
    return cmd;
  }
  int step(const float* own, const float* focus, float* out, float* diag,
           float* prediction, float* controls, float* initial) {
    restore();
    omp_set_num_threads(1);
    State x=State::Zero(); // upstream always rebuilds all 18 states
    Eigen::Quaternionf q(own[0],own[1],own[2],own[3]); q.normalize();
    if(q.w()<0) q.coeffs()*=-1;
    Eigen::Quaternionf f(focus[0],focus[1],focus[2],focus[3]); f.normalize();
    if(f.w()<0) f.coeffs()*=-1;
    x.segment<4>(3) << q.w(),q.x(),q.y(),q.z();
    x.segment<3>(7)=Eigen::Map<const Eigen::Vector3f>(own+4);
    x.segment<4>(10) << f.w(),f.x(),f.y(),f.z();
    x(14)=std::max(cfg[11],cfg[12]);
    x(15)=std::clamp(speed,0.f,cfg[6]);
    const Eigen::Vector3f los=(q*(camera*(f*Eigen::Vector3f::UnitZ()))).normalized();
    solver.setTerminalLine(Eigen::Vector3f::Zero(),los);
    solver.setInterceptSpeedReference(f);
    bool ok=cold ? solver.solve(x) : solver.update(x);
    cold=false;
    solver.getStates(states); solver.getInputs(inputs);
    diag[0]=static_cast<float>(solver.getLastFeedbackStatus());
    diag[1]=solver.getLastPreparationOk() ? 1.f : 0.f;
    diag[2]=solver.getLastKkt();
    diag[3]=solver.getScheduledInterceptSpeed();
    Eigen::Vector4f cmd;
    int status=0;
    if(ok && states.allFinite() && inputs.allFinite()) {
      speed=std::max(0.f,states(15,1));
      cmd=command(x,inputs.col(0));
      invalid=zero_retries=0; has_valid=true;
      last_states=states; last_inputs=inputs; last_command=cmd;
    } else {
      ++invalid;
      if(has_valid && invalid<=static_cast<int>(cfg[13]) && solver.setWarmStart(last_states,last_inputs)) {
        cmd=last_command; status=1; // official: repeat the last validated command
      } else {
        cold=true; speed=0; has_valid=false;
        reset_workspace();
        ++zero_retries;
        cmd << 9.8066f,0,0,0; // mass-normalized hover thrust
        status=zero_retries<=static_cast<int>(cfg[14]) ? 2 : 3;
      }
    }
    diag[4]=static_cast<float>(invalid); diag[5]=static_cast<float>(zero_retries);
    Eigen::Map<Eigen::Vector4f> mapped_output(out); mapped_output=cmd;
    std::copy(states.data(),states.data()+states.size(),prediction);
    std::copy(inputs.data(),inputs.data()+inputs.size(),controls);
    std::copy(x.data(),x.data()+x.size(),initial);
    store();
    return status;
  }
};
}

extern "C" {
const char* isb_error() { return last_error.c_str(); }
void* isb_create(const float* weights,const float* settings,const float* camera) {
  std::lock_guard<std::mutex> guard(solver_mutex);
  omp_set_num_threads(1);
  std::fill_n(rk_kkk, 2 * ACADO_NX, 0.f);
  try { return new Bridge(weights,settings,camera); }
  catch(const std::exception& e) { last_error=e.what(); return nullptr; }
}
void isb_destroy(void* handle) {
  std::lock_guard<std::mutex> guard(solver_mutex);
  delete static_cast<Bridge*>(handle);
}
void isb_reset(void* handle) {
  std::lock_guard<std::mutex> guard(solver_mutex);
  static_cast<Bridge*>(handle)->reset();
}
int isb_step(void* handle,const float* own,const float* focus,float* out,
             float* diag,float* prediction,float* controls,float* initial) {
  std::lock_guard<std::mutex> guard(solver_mutex);
  try { return static_cast<Bridge*>(handle)->step(own,focus,out,diag,prediction,controls,initial); }
  catch(const std::exception& e) { last_error=e.what(); return -1; }
}
}
