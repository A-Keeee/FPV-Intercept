// SPDX-License-Identifier: GPL-3.0-only
// Independent Scale-Aware extension of the pinned ISB model. No upstream file
// is patched. Physical dynamics match upstream; auxiliary states 16/17 are
// instantaneous slack, controls 5/6 are its rates, terminal residual size is 5.
#include <Eigen/Eigen>
#include <Eigen/Geometry>
#include <algorithm>
#include <cmath>
#include <cstring>
#include <mutex>
#include <string>
#include <exception>
#include <omp.h>
extern "C" {
#include "acado_common.h"
#include "acado_auxiliary_functions.h"
ACADOvariables acadoVariables;
ACADOworkspace acadoWorkspace;
}
// Generated .c units are compiled as C++ by the shared-library build.
void acado_evaluatePointConstraint10(const real_t*,real_t*);
static_assert(ACADO_N==10 && ACADO_NX==18 && ACADO_NU==7,"Unexpected generated state/control layout");
static_assert(ACADO_NOD==29 && ACADO_NY==16 && ACADO_NYN==5,"Unexpected generated online/cost layout");
namespace {
constexpr float g=9.8066f,dt=.05f,max_slack=1000.f;
using State=Eigen::Matrix<float,18,1>;
using States=Eigen::Matrix<float,18,11>;
using Inputs=Eigen::Matrix<float,7,10>;
std::mutex mutex;
thread_local std::string error;
class ScaleBridge {
 public:
  ACADOvariables variables;
  ACADOworkspace workspace;
  float weights[16],cfg[18],camera[4];
  bool cold=true,has_valid=false;
  int invalid=0,zero_retries=0;
  float speed=0;
  States last_states=States::Zero();
  Inputs last_inputs=Inputs::Zero();
  Eigen::Vector4f last_command=Eigen::Vector4f::Zero();
  ScaleBridge(const float* w,const float* c,const float* cam) {
    omp_set_num_threads(1);
    std::copy(w,w+16,weights);std::copy(c,c+18,cfg);std::copy(cam,cam+4,camera);
    std::memset(&acadoVariables,0,sizeof(acadoVariables));
    std::memset(&acadoWorkspace,0,sizeof(acadoWorkspace));
    acado_initializeSolver();store();
  }
  void restore() {
    std::memcpy(&acadoVariables,&variables,sizeof(variables));
    std::memcpy(&acadoWorkspace,&workspace,sizeof(workspace));
  }
  void store() {
    std::memcpy(&variables,&acadoVariables,sizeof(variables));
    std::memcpy(&workspace,&acadoWorkspace,sizeof(workspace));
  }
  void reset() {
    std::memset(&acadoVariables,0,sizeof(acadoVariables));
    std::memset(&acadoWorkspace,0,sizeof(acadoWorkspace));
    acado_initializeSolver();cold=true;has_valid=false;
    last_states.setZero();last_inputs.setZero();last_command.setZero();
    invalid=zero_retries=0;speed=0;store();
  }
  void configure(const Eigen::Vector3f& los,const float* horizon,float reference,bool box) {
    constexpr float rad=3.14159265358979323846f/180.f;
    for(int i=0;i<11;++i) {
      float* od=acadoVariables.od+i*29;
      std::fill(od,od+29,0.f);std::copy(camera,camera+4,od);
      od[7]=cfg[6];od[8]=cfg[10];od[9]=cfg[0];od[10]=cfg[1];
      od[11]=cfg[2];od[12]=cfg[3];od[13]=cfg[4];
      for(int j=0;j<3;++j) od[17+j]=los(j);
      od[20]=1;od[23]=horizon[4*i+2];od[24]=horizon[4*i+3];
      od[25]=std::tan(std::min(89.f,cfg[5]+10.f)*rad);
      od[26]=cfg[16]-(box ? horizon[4*i] : 0.f);
      od[27]=cfg[17]-(box ? horizon[4*i+1] : 0.f);
      od[28]=box ? 1.f : 0.f;
      if(i<10) {
        float* w=acadoVariables.W+256*i;
        std::fill(w,w+256,0.f);
        for(int j=0;j<16;++j) w[17*j]=weights[j];
        std::fill(acadoVariables.y+16*i,acadoVariables.y+16*(i+1),0.f);
        acadoVariables.y[16*i+8]=reference;
        float lower[7]={cfg[0],-cfg[2],-cfg[3],-cfg[4],-cfg[10],-max_slack/dt,-max_slack/dt};
        float upper[7]={cfg[1],cfg[2],cfg[3],cfg[4],cfg[10],max_slack/dt,max_slack/dt};
        if(!box && i==9) lower[5]=lower[6]=upper[5]=upper[6]=0;
        std::copy(lower,lower+7,acadoVariables.lbValues+7*i);
        std::copy(upper,upper+7,acadoVariables.ubValues+7*i);
      }
    }
    std::fill(acadoVariables.WN,acadoVariables.WN+25,0.f);
    std::fill(acadoVariables.yN,acadoVariables.yN+5,0.f);
    acadoVariables.WN[0]=cfg[15];acadoVariables.WN[6]=weights[3];acadoVariables.WN[12]=weights[4];
    acadoVariables.WN[18]=box ? weights[14] : 0.f;
    acadoVariables.WN[24]=box ? weights[15] : 0.f;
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
  int step(const float* own,const float* focus,const float* horizon,float reference,int box,
           float* output,float* diag,float* prediction,float* controls,float* initial) {
    restore();omp_set_num_threads(1);
    State x=State::Zero();
    Eigen::Quaternionf q(own[0],own[1],own[2],own[3]);q.normalize();if(q.w()<0)q.coeffs()*=-1;
    Eigen::Quaternionf f(focus[0],focus[1],focus[2],focus[3]);f.normalize();if(f.w()<0)f.coeffs()*=-1;
    Eigen::Quaternionf qc(camera[0],camera[1],camera[2],camera[3]);qc.normalize();
    x.segment<4>(3)<<q.w(),q.x(),q.y(),q.z();
    x.segment<3>(7)=Eigen::Map<const Eigen::Vector3f>(own+4);
    x.segment<4>(10)<<f.w(),f.x(),f.y(),f.z();
    x(14)=std::max(cfg[11],cfg[12]);x(15)=std::clamp(speed,0.f,cfg[6]);
    const Eigen::Vector3f n=f*Eigen::Vector3f::UnitZ();
    const float pu=n.x()/(n.z()+.01f),pv=n.y()/(n.z()+.01f);
    const Eigen::Vector3f los=(q*(qc*n)).normalized();
    configure(los,horizon,reference,box!=0);
    // Fixed initial slack must be the minimum currently required, not history.
    x(16)=std::max(0.f,std::abs(pu)-acadoVariables.od[26]);
    x(17)=std::max(0.f,std::abs(pv)-acadoVariables.od[27]);
    std::copy(x.data(),x.data()+18,acadoVariables.x0);
    bool within=x(16)<=max_slack && x(17)<=max_slack;
    if(cold) {
      for(int i=0;i<11;++i) std::copy(x.data(),x.data()+18,acadoVariables.x+18*i);
      std::fill(acadoVariables.u,acadoVariables.u+70,0.f);
      for(int i=0;i<10;++i) acadoVariables.u[7*i]=g;
      if(within) acado_initializeNodesByForwardSimulation();
    }
    int preparation=within ? acado_preparationStep() : -101;
    int feedback=preparation==0 ? acado_feedbackStep() : -101;
    cold=false;
    States states=Eigen::Map<States>(acadoVariables.x);
    Inputs inputs=Eigen::Map<Inputs>(acadoVariables.u);
    diag[0]=static_cast<float>(feedback);diag[1]=preparation==0 ? 1.f : 0.f;
    diag[2]=within ? acado_getKKT() : 0.f;diag[3]=reference;
    Eigen::Vector4f cmd;
    int status=0;
    if(preparation==0 && feedback==0 && states.allFinite() && inputs.allFinite()) {
      speed=std::max(0.f,states(15,1));cmd=command(x,inputs.col(0));
      invalid=zero_retries=0;has_valid=true;
      last_states=states;last_inputs=inputs;last_command=cmd;
    } else {
      ++invalid;
      if(has_valid && invalid<=static_cast<int>(cfg[13])) {
        cmd=last_command;status=1;
        acado_initializeSolver();
        std::copy(last_states.data(),last_states.data()+198,acadoVariables.x);
        std::copy(last_inputs.data(),last_inputs.data()+70,acadoVariables.u);
      } else {
        acado_initializeSolver();cold=true;has_valid=false;speed=0;
        ++zero_retries;cmd<<g,0,0,0;
        status=zero_retries<=static_cast<int>(cfg[14]) ? 2 : 3;
      }
    }
    diag[4]=static_cast<float>(invalid);diag[5]=static_cast<float>(zero_retries);
    std::copy(cmd.data(),cmd.data()+4,output);
    std::copy(states.data(),states.data()+198,prediction);
    std::copy(inputs.data(),inputs.data()+70,controls);
    std::copy(x.data(),x.data()+18,initial);
    store();return status;
  }
};
}
extern "C" {
const char* scale_error() {return error.c_str();}
void scale_evaluate_terminal(const float* input,float* output) {
  std::lock_guard<std::mutex> lock(mutex);
  acado_evaluatePointConstraint10(input,output);
}
void* scale_create(const float* weights,const float* cfg,const float* camera) {
  std::lock_guard<std::mutex> lock(mutex);
  try {return new ScaleBridge(weights,cfg,camera);}catch(const std::exception& e) {error=e.what();return nullptr;}
}
void scale_destroy(void* handle) {std::lock_guard<std::mutex> lock(mutex);delete static_cast<ScaleBridge*>(handle);}
void scale_reset(void* handle) {std::lock_guard<std::mutex> lock(mutex);static_cast<ScaleBridge*>(handle)->reset();}
int scale_step(void* handle,const float* own,const float* focus,const float* horizon,float reference,int box,
               float* output,float* diag,float* prediction,float* controls,float* initial) {
  std::lock_guard<std::mutex> lock(mutex);
  try {return static_cast<ScaleBridge*>(handle)->step(own,focus,horizon,reference,box,output,diag,prediction,controls,initial);}
  catch(const std::exception& e) {error=e.what();return -1;}
}
}
