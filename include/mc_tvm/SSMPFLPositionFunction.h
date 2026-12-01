#pragma once

#include <mc_tvm/api.h>

#include <tvm/Variable.h>
#include <tvm/function/abstract/Function.h>

#include <Eigen/Core>
#include <RBDyn/FD.h>
#include <RBDyn/Jacobian.h>

#include <map>
#include <string>
#include <utility>
#include <vector>

namespace mc_rbdyn
{
struct Robot;
}

namespace mc_tvm
{

/** Sampled distance function for fixed human-region and robot-link pairs.
 *
 * Holds the measured witness geometry and human velocity fixed for one QP step.
 * Submit a complete snapshot with setMeasurements() before evaluating the function.
 */
class MC_TVM_DLLAPI SSMPFLPositionFunction final : public tvm::function::abstract::Function
{
public:
  struct RegionParameters
  {
    double forceMaxN = 0;
    double stiffnessNPerM = 0;
    double distanceMarginM = 0;
  };

  struct Measurement
  {
    std::string region;
    std::string link;
    std::string robotBody;
    Eigen::Vector3d robotPointBodyLocal = Eigen::Vector3d::Zero();
    /** Unit direction from the robot witness toward the human witness. */
    Eigen::Vector3d normal = Eigen::Vector3d::Zero();
    Eigen::Vector3d humanVelocity = Eigen::Vector3d::Zero();
    double distance = 0;
    Eigen::Vector3d robotPointWorld = Eigen::Vector3d::Zero();
    Eigen::Vector3d humanPointWorld = Eigen::Vector3d::Zero();
    bool witnessesValid = false;
  };

  struct RowData
  {
    Eigen::RowVectorXd directionalJacobian;
    double robotApproach = 0;
    double jacobianDrift = 0;
    double robotSpeedBudget = 0;
    double accelerationBound = 0;
  };

  SET_OUTPUTS(SSMPFLPositionFunction, Budget)
  SET_UPDATES(SSMPFLPositionFunction, Value, Velocity, Jacobian, NormalAcceleration, Budget)

  SSMPFLPositionFunction(const mc_rbdyn::Robot & robot,
                         std::vector<std::string> links,
                         double dt,
                         std::map<std::string, RegionParameters> regions,
                         double stoppingTime,
                         double minMobility,
                         double minMassEigenvalue,
                         tvm::VariablePtr slackRoot = nullptr);

  /** Replace the current snapshot after validating every pair. */
  void setMeasurements(const std::vector<Measurement> & batch);

  /** Deactivate all rows and clear the current snapshot. */
  void clear();

  /** Speed budget updated by the TVM Budget output, in m/s. */
  const Eigen::VectorXd & budget() const { return publishedBudget_; }
  const Eigen::MatrixXd & directionalJacobian() const { return J_; }
  const Eigen::VectorXd & drift() const { return drift_; }
  const Eigen::VectorXd & humanSpeed() const { return human_; }
  const std::vector<Measurement> & measurements() const { return measurements_; }
  const auto & pairs() const { return pairs_; }
  const auto & regions() const { return regions_; }
  const auto & rowData() const { return rowData_; }
  const Eigen::MatrixXd & rows() const { return rawA_; }
  const Eigen::VectorXd & bounds() const { return rawUpper_; }
  bool active() const { return active_; }
  double dt() const { return dt_; }

private:
  void updateValue();
  void updateVelocity();
  void updateJacobian();
  void updateNormalAcceleration();
  void updateBudget();

  const mc_rbdyn::Robot & robot_;
  tvm::VariablePtr q_, slackRoot_;
  double dt_, stoppingTime_, minMobility_, minMassEigenvalue_;
  std::map<std::string, RegionParameters> regions_;
  std::vector<std::pair<std::string, std::string>> pairs_;
  std::map<std::pair<std::string, std::string>, size_t> indices_;
  std::vector<Measurement> measurements_;
  rbd::ForwardDynamics inertia_;
  std::map<std::string, rbd::Jacobian> jacobians_;
  Eigen::MatrixXd fullJ_, fullJdot_, nextJ_, J_;
  Eigen::VectorXd nextDrift_, drift_, nextBudget_, budget_, nextHuman_, human_;
  Eigen::VectorXd nextDistance_, distance_, publishedBudget_;
  std::vector<RowData> rowData_, nextRows_;
  Eigen::MatrixXd rawA_, nextRawA_;
  Eigen::VectorXd rawUpper_, nextRawUpper_;
  bool active_ = false;
};

} // namespace mc_tvm
