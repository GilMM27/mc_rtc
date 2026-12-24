#pragma once

#include <mc_solver/ConstraintSet.h>
#include <mc_tvm/SSMPFLVelocityDamperFunction.h>

#include <mc_rtc/gui/StateBuilder.h>
#include <mc_rtc/log/Logger.h>
#include <tvm/ControlProblem.h>

namespace mc_solver
{

/** TVM SSM + PFL speed constraint with a fixed number of region/link pairs.
 *
 * With h = speedBudget - Jn*qdot, Eqs. (7)-(8) of Safe Execution of RL Policies
 * give h_dot + alpha*h >= 0 for a frozen budget. The resulting hard inequality
 * Jn*qddot <= alpha*h - jacobianDrift uses alpha in 1/s (default 1/dt).
 * rows() and bounds() scale this inequality by dt. The local
 * model holds the measured witness, normal and human velocity fixed during a
 * controller step. A moving human can reduce the robot approach budget to zero.
 * This directional model does not bound tangential point velocity or contact
 * force. The solver enforces hard speed rows.
 */
struct MC_SOLVER_DLLAPI SSMPFLConstraint : public ConstraintSet
{
  using MassFormulation = mc_tvm::SSMPFLVelocityDamperFunction::MassFormulation;
  using RegionParameters = mc_tvm::SSMPFLVelocityDamperFunction::RegionParameters;
  using Measurement = mc_tvm::SSMPFLVelocityDamperFunction::Measurement;
  using RowData = mc_tvm::SSMPFLVelocityDamperFunction::RowData;

  SSMPFLConstraint(const mc_rbdyn::Robot & robot,
                   std::vector<std::string> links,
                   double dt,
                   std::map<std::string, RegionParameters> regions,
                   double stoppingTime,
                   double minMobility = 1e-12,
                   double minMassEigenvalue = 1e-9,
                   std::optional<double> alpha = std::nullopt,
                   MassFormulation massFormulation = MassFormulation::Directional);

  /** Validate and replace a complete batch atomically.
   * An exception leaves the previous batch active. The caller must clear the
   * constraint and skip the QP when a measurement batch is invalid or stale.
   */
  void setMeasurements(const std::vector<Measurement> & measurements);
  struct ConvexMeasurement
  {
    Measurement measurement;
    Eigen::Vector3d robotVelocity;
  };

  /** Cache SCH pairs for the configured links and the human's named region convexes. */
  void configureConvexPairs(const mc_rbdyn::Robot & human);
  void configureConvexPairs(const mc_rbdyn::Robot & human,
                            const std::map<std::string, std::vector<std::string>> & regionConvexes);
  /** Measure the current geometry. Valid overlap uses zero clearance. */
  std::vector<ConvexMeasurement> measureConvexPairs(bool useHumanVelocity);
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
  void addPairDiagnostics(QPSolver & solver);
  void removePairDiagnostics();
  void toggleMonitor(size_t row);
  double pairValue(size_t row, bool budget) const;
  struct ConvexGeometry;
  const mc_rbdyn::Robot & robot_;
  std::shared_ptr<ConvexGeometry> convexGeometry_;
  std::shared_ptr<mc_tvm::SSMPFLVelocityDamperFunction> function_;
  tvm::TaskWithRequirementsPtr task_;
  std::shared_ptr<mc_rtc::gui::StateBuilder> gui_;
  std::shared_ptr<mc_rtc::Logger> logger_;
  std::vector<std::string> pairLogKeys_;
  std::vector<bool> monitored_;
  std::vector<Eigen::Vector3d> monitorRobotPoints_;
  std::vector<Eigen::Vector3d> monitorHumanPoints_;
};

} // namespace mc_solver
