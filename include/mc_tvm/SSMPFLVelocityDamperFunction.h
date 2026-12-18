#pragma once

#include <mc_tvm/api.h>

#include <tvm/Variable.h>
#include <tvm/function/abstract/Function.h>

#include <RBDyn/FD.h>
#include <RBDyn/Jacobian.h>
#include <Eigen/Core>

#include <map>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace mc_rbdyn
{
struct Robot;
}

namespace mc_tvm
{

/** Sampled velocity-damper input for fixed human-region and robot-link pairs.
 *
 * Holds the measured witness geometry and human velocity fixed for one QP step.
 * Submit a complete snapshot with setMeasurements() before evaluating the function.
 */
class MC_TVM_DLLAPI SSMPFLVelocityDamperFunction final : public tvm::function::abstract::Function
{
public:
  /** Robot effective mass model used in the PFL speed budget. */
  enum class MassFormulation
  {
    Directional,
    CRB
  };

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

  using Output = tvm::function::abstract::Function::Output;
  SET_UPDATES(SSMPFLVelocityDamperFunction, Jacobian, Margin)

  SSMPFLVelocityDamperFunction(const mc_rbdyn::Robot & robot,
                               std::vector<std::string> links,
                               double dt,
                               std::map<std::string, RegionParameters> regions,
                               double stoppingTime,
                               double minMobility,
                               double minMassEigenvalue,
                               std::optional<double> alpha = std::nullopt,
                               MassFormulation massFormulation = MassFormulation::Directional);

  double alpha() const { return alpha_; }
  const Eigen::VectorXd & negativeDrift() const { return negativeDrift_; }

  /** Replace the current snapshot after validating every pair. */
  void setMeasurements(const std::vector<Measurement> & batch);

  /** Deactivate all rows and clear the current snapshot. */
  void clear();

  const std::vector<Measurement> & measurements() const { return measurements_; }
  const auto & pairs() const { return pairs_; }
  const auto & regions() const { return regions_; }
  const auto & rowData() const { return rowData_; }
  const Eigen::MatrixXd & rows() const { return rawA_; }
  const Eigen::VectorXd & bounds() const { return rawUpper_; }
  bool active() const { return active_; }
  double dt() const { return dt_; }

private:
  void updateJacobian();
  void updateMargin();

  const mc_rbdyn::Robot & robot_;
  tvm::VariablePtr qdot_;
  Eigen::VectorXd negativeDrift_;
  double dt_, alpha_, stoppingTime_, minMobility_, minMassEigenvalue_;
  MassFormulation massFormulation_;
  std::map<std::string, RegionParameters> regions_;
  std::vector<std::pair<std::string, std::string>> pairs_;
  std::map<std::pair<std::string, std::string>, size_t> indices_;
  std::vector<Measurement> measurements_;
  rbd::ForwardDynamics inertia_;
  std::map<std::string, rbd::Jacobian> jacobians_;
  Eigen::MatrixXd fullJ_, fullJdot_, nextJ_;
  Eigen::VectorXd nextDrift_, nextBudget_, nextHuman_;
  std::vector<RowData> rowData_, nextRows_;
  Eigen::MatrixXd rawA_, nextRawA_;
  Eigen::VectorXd rawUpper_, nextRawUpper_;
  bool active_ = false;
};

} // namespace mc_tvm
