#pragma once

#include <mc_solver/ConstraintSet.h>
#include <mc_tvm/SSMPFLPositionFunction.h>

#include <mc_rtc/gui/StateBuilder.h>
#include <mc_rtc/log/Logger.h>
#include <tvm/ControlProblem.h>

namespace sch
{
class CD_Pair;
}

namespace mc_solver
{

/** TVM SSM + PFL speed constraint with a fixed number of region/link pairs.
 *
 * Each measured distance is represented by a sampled position-level function;
 * an order-two task dynamic limits next-step robot approach speed. The local
 * model holds the measured witness, normal and human velocity fixed during a
 * controller step. A moving human can reduce the robot approach budget to zero.
 * This directional model does not bound tangential point velocity or contact
 * force. The solver enforces hard speed rows.
 */
struct MC_SOLVER_DLLAPI SSMPFLConstraint : public ConstraintSet
{
  using RegionParameters = mc_tvm::SSMPFLPositionFunction::RegionParameters;
  using Measurement = mc_tvm::SSMPFLPositionFunction::Measurement;
  using RowData = mc_tvm::SSMPFLPositionFunction::RowData;

  SSMPFLConstraint(const mc_rbdyn::Robot & robot,
                   std::vector<std::string> links,
                   double dt,
                   std::map<std::string, RegionParameters> regions,
                   double stoppingTime,
                   double minMobility = 1e-12,
                   double minMassEigenvalue = 1e-9);

  /** Bind the tracked robot and cache the collision pairs once. */
  void configureGeometry(const mc_rbdyn::Robot & human, const mc_rtc::Configuration & config);

  struct GeometryUpdate
  {
    bool canSolve;
    std::string reason;
  };

  /** Update rows from current kinematics and the supplied tracking status.
   * A failed update clears the rows. The controller must skip the solve when canSolve is false.
   */
  GeometryUpdate updateGeometry(const mc_rtc::Configuration * tracking);
  const std::string & humanRobot() const noexcept { return humanName_; }
  const std::vector<Measurement> & measurements() const noexcept;
  double sampleAge() const noexcept { return sampleAge_; }
  /** Deactivate all fixed pair rows as 0 <= 0. */
  void clear();

  const std::vector<std::pair<std::string, std::string>> & pairs() const noexcept;
  const std::map<std::string, RegionParameters> & regions() const noexcept;
  const std::vector<RowData> & rowData() const noexcept;
  const Eigen::MatrixXd & rows() const noexcept;
  const Eigen::VectorXd & bounds() const noexcept;

  void addToSolverImpl(QPSolver & solver) override;
  void removeFromSolverImpl(QPSolver & solver) override;

private:
  friend struct SSMPFLConstraintTestAccess;
  void setMeasurements(const std::vector<Measurement> & measurements);
  void measureGeometry(bool useHumanVelocity);

  struct ConvexPair
  {
    std::string robotGeometry;
    std::shared_ptr<sch::CD_Pair> query;
    Eigen::Vector3d lastNormal = Eigen::Vector3d::Zero();
  };

  const mc_rbdyn::Robot & robot_;
  const mc_rbdyn::Robot * human_ = nullptr;
  std::string humanName_;
  std::vector<std::string> humanGeometry_;
  std::vector<std::vector<ConvexPair>> convexPairs_;
  std::vector<Measurement> geometryMeasurements_;
  double maxSampleAge_ = 0.1;
  double sampleAge_ = 0.;
  bool clearWhenMissingOrStale_ = false;
  bool useLastPose_ = true;

  void addPairDiagnostics(QPSolver & solver);
  void removePairDiagnostics();
  void toggleMonitor(size_t row);
  double pairValue(size_t row, bool budget) const;
  std::shared_ptr<mc_tvm::SSMPFLPositionFunction> function_;
  tvm::TaskWithRequirementsPtr task_;
  std::shared_ptr<mc_rtc::gui::StateBuilder> gui_;
  std::shared_ptr<mc_rtc::Logger> logger_;
  std::vector<std::string> pairLogKeys_;
  std::vector<bool> monitored_;
  std::vector<Eigen::Vector3d> monitorRobotPoints_;
  std::vector<Eigen::Vector3d> monitorHumanPoints_;
};

} // namespace mc_solver
