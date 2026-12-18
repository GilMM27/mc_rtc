#include <mc_tvm/SSMPFLVelocityDamperFunction.h>

#include <mc_rbdyn/Robot.h>
#include <mc_tvm/Robot.h>

#include <RBDyn/MultiBodyConfig.h>
#include <Eigen/Cholesky>

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <utility>

namespace mc_tvm
{

SSMPFLVelocityDamperFunction::SSMPFLVelocityDamperFunction(const mc_rbdyn::Robot & robot,
                                                           std::vector<std::string> links,
                                                           double dt,
                                                           std::map<std::string, RegionParameters> regions,
                                                           double stoppingTime,
                                                           double minMobility,
                                                           double minMassEigenvalue,
                                                           std::optional<double> alpha,
                                                           MassFormulation massFormulation)
: Function(static_cast<int>(links.size() * regions.size())), robot_(robot), qdot_(tvm::dot(robot.tvmRobot().q())),
  negativeDrift_(Eigen::VectorXd::Zero(size())), dt_(dt), alpha_(alpha.value_or(1. / dt)), stoppingTime_(stoppingTime),
  minMobility_(minMobility), minMassEigenvalue_(minMassEigenvalue), massFormulation_(massFormulation),
  regions_(std::move(regions)), inertia_(robot.mb()),
  fullJ_(6, robot.mb().nrDof()), fullJdot_(6, robot.mb().nrDof()),
  nextJ_(Eigen::MatrixXd::Zero(size(), robot.mb().nrDof())), nextDrift_(Eigen::VectorXd::Zero(size())),
  nextBudget_(Eigen::VectorXd::Zero(size())), nextHuman_(Eigen::VectorXd::Zero(size()))
{
  if(!std::isfinite(alpha_) || alpha_ <= 0 || links.empty() || regions_.empty() || !std::isfinite(dt_) || dt_ <= 0
     || !std::isfinite(1.0 / dt_) || !std::isfinite(stoppingTime_) || stoppingTime_ <= 0 || !std::isfinite(minMobility_)
     || minMobility_ < 0 || !std::isfinite(minMassEigenvalue_) || minMassEigenvalue_ <= 0)
    throw std::invalid_argument("invalid SSM+PFL function settings");
  if(massFormulation_ != MassFormulation::Directional && massFormulation_ != MassFormulation::CRB)
    throw std::invalid_argument("invalid SSM+PFL mass formulation");
  for(const auto & [region, p] : regions_)
  {
    if(region.empty() || !std::isfinite(p.forceMaxN) || p.forceMaxN < 0 || !std::isfinite(p.stiffnessNPerM)
       || p.stiffnessNPerM <= 0 || !std::isfinite(p.distanceMarginM) || p.distanceMarginM < 0)
      throw std::invalid_argument("invalid region parameters");
    for(const auto & link : links)
    {
      if(link.empty() || !indices_.emplace(std::make_pair(region, link), pairs_.size()).second)
        throw std::invalid_argument("duplicate or empty pair");
      pairs_.emplace_back(region, link);
    }
  }
  rawA_.setZero(size(), robot_.mb().nrDof());
  nextRawA_.setZero(size(), robot_.mb().nrDof());
  rawUpper_.setZero(size());
  nextRawUpper_.setZero(size());
  rowData_.reserve(size());
  nextRows_.reserve(size());
  registerUpdates(Update::Jacobian, &SSMPFLVelocityDamperFunction::updateJacobian, Update::Margin,
                  &SSMPFLVelocityDamperFunction::updateMargin);
  addOutputDependency<SSMPFLVelocityDamperFunction>(Output::Jacobian, Update::Jacobian);
  addOutputDependency<SSMPFLVelocityDamperFunction>(Output::Value, Update::Margin);
  addVariable(qdot_, false);
}

void SSMPFLVelocityDamperFunction::setMeasurements(const std::vector<Measurement> & batch)
{
  if(batch.size() != pairs_.size()) throw std::invalid_argument("incomplete measurement batch");
  std::vector<Measurement> ordered(batch.size());
  std::vector<bool> seen(batch.size(), false);
  for(const auto & m : batch)
  {
    const auto it = indices_.find({m.region, m.link});
    if(it == indices_.end() || seen[it->second]) throw std::domain_error("unknown or duplicate pair");
    seen[it->second] = true;
    ordered[it->second] = m;
  }
  const auto & mb = robot_.mb();
  const auto & mbc = robot_.mbc();
  const Eigen::VectorXd qdot = rbd::dofToVector(mb, robot_.alpha());
  if(qdot.size() != mb.nrDof() || !qdot.allFinite()) throw std::domain_error("invalid velocity");
  Eigen::LDLT<Eigen::MatrixXd> factor;
  Eigen::LDLT<Eigen::Matrix3d> centroidalFactor;
  Eigen::Vector3d com = Eigen::Vector3d::Zero();
  double totalMass = 0.;
  if(massFormulation_ == MassFormulation::Directional)
  {
    inertia_.computeH(mb, mbc);
    const auto & mass = inertia_.H();
    if(mass.rows() != mb.nrDof() || mass.cols() != mb.nrDof() || !mass.allFinite())
      throw std::domain_error("invalid mass matrix");
    factor.compute(mass);
    if(factor.info() != Eigen::Success || factor.vectorD().minCoeff() < minMassEigenvalue_)
      throw std::domain_error("mass matrix is not positive definite");
  }
  else
  {
    for(const auto & body : mb.bodies())
    {
      const auto & inertia = body.inertia();
      if(!std::isfinite(inertia.mass()) || inertia.mass() < 0. || !inertia.momentum().allFinite()
         || !inertia.inertia().allFinite())
        throw std::domain_error("invalid body inertia");
      totalMass += inertia.mass();
    }
    if(!std::isfinite(totalMass) || totalMass <= 0.)
      throw std::domain_error("invalid composite rigid body mass");
    com = robot_.com();
    if(!com.allFinite()) throw std::domain_error("invalid center of mass");

    // Express each body inertia at the center of mass, in world-aligned axes.
    // SVA stores angular components first; inertia() is the rotational block.
    sva::RBInertiad composite(0., Eigen::Vector3d::Zero(), Eigen::Matrix3d::Zero().eval());
    const sva::PTransformd X_com_0((-com).eval());
    for(int i = 0; i < mb.nrBodies(); ++i)
    {
      composite += (mbc.bodyPosW[i] * X_com_0).transMul(mb.body(i).inertia());
    }
    const Eigen::Matrix3d centroidalInertia = composite.inertia();
    if(!centroidalInertia.allFinite())
      throw std::domain_error("invalid composite rigid body inertia");
    centroidalFactor.compute(centroidalInertia);
    if(centroidalFactor.info() != Eigen::Success || !centroidalFactor.vectorD().allFinite()
       || centroidalFactor.vectorD().minCoeff() < minMassEigenvalue_)
      throw std::domain_error("composite rigid body inertia is not positive definite");
  }
  for(size_t i = 0; i < ordered.size(); ++i)
  {
    const auto & m = ordered[i];
    if(m.robotBody.empty() || !std::isfinite(m.distance) || m.distance < 0 || !m.robotPointBodyLocal.allFinite()
       || !m.normal.allFinite() || !m.humanVelocity.allFinite()
       || (m.witnessesValid && (!m.robotPointWorld.allFinite() || !m.humanPointWorld.allFinite())))
      throw std::domain_error("invalid measurement");
    const double norm = m.normal.norm();
    if(!std::isfinite(norm) || norm < 1e-9) throw std::domain_error("invalid normal");
    const Eigen::Vector3d n = m.normal / norm;
    auto it = jacobians_.find(m.robotBody);
    if(it == jacobians_.end()) it = jacobians_.try_emplace(m.robotBody, mb, m.robotBody).first;
    auto & jac = it->second;
    jac.point(m.robotPointBodyLocal);
    jac.fullJacobian(mb, jac.jacobian(mb, mbc), fullJ_);
    jac.fullJacobian(mb, jac.jacobianDot(mb, mbc), fullJdot_);
    if(!fullJ_.allFinite() || !fullJdot_.allFinite()) throw std::domain_error("invalid Jacobian");
    nextJ_.row(static_cast<int>(i)) = n.transpose() * fullJ_.bottomRows(3);
    nextDrift_[static_cast<int>(i)] = (n.transpose() * fullJdot_.bottomRows(3) * qdot).value();
    double mobility;
    if(massFormulation_ == MassFormulation::Directional)
    {
      mobility = nextJ_.row(static_cast<int>(i)).dot(factor.solve(nextJ_.row(static_cast<int>(i)).transpose()));
    }
    else
    {
      // Wang, Dehio and Kheddar, Eq. (17): project the CRB inverse inertia along n.
      // Use the same current-model witness as the point Jacobian.
      const auto & pose = robot_.bodyPosW(m.robotBody);
      const Eigen::Vector3d r = pose.rotation().transpose() * m.robotPointBodyLocal + pose.translation() - com;
      const Eigen::Vector3d moment = r.cross(n);
      mobility = 1. / totalMass + moment.dot(centroidalFactor.solve(moment));
    }
    if(!std::isfinite(mobility) || mobility < -minMobility_)
      throw std::domain_error("invalid robot inverse mass");
    const auto & p = regions_.at(m.region);
    const double pfl = p.forceMaxN / std::sqrt(p.stiffnessNPerM) * std::sqrt(std::max(0.0, mobility));
    const double ssm = std::max(m.distance - p.distanceMarginM, 0.0) / stoppingTime_;
    nextHuman_[static_cast<int>(i)] = n.dot(m.humanVelocity);
    if(!std::isfinite(pfl) || !std::isfinite(ssm) || !std::isfinite(nextHuman_[static_cast<int>(i)]))
      throw std::domain_error("nonfinite SSM+PFL budget inputs");
    const double combined = ssm + pfl + nextHuman_[static_cast<int>(i)];
    if(!std::isfinite(combined)) throw std::domain_error("nonfinite SSM+PFL budget");
    nextBudget_[static_cast<int>(i)] = std::max(0.0, combined);
    if(!std::isfinite(nextDrift_[static_cast<int>(i)]) || !std::isfinite(nextBudget_[static_cast<int>(i)]))
      throw std::domain_error("nonfinite local model");
  }
  nextRows_.resize(ordered.size());
  nextRawA_ = dt_ * nextJ_;
  if(!nextRawA_.allFinite()) throw std::domain_error("nonfinite SSM+PFL Jacobian row");
  for(int i = 0; i < size(); ++i)
  {
    auto & row = nextRows_[static_cast<size_t>(i)];
    row.directionalJacobian = nextJ_.row(i);
    row.robotApproach = row.directionalJacobian.dot(qdot);
    row.jacobianDrift = nextDrift_[i];
    row.robotSpeedBudget = nextBudget_[i];
    // Keep the public diagnostic rows in speed units for every gain.
    const double target = alpha_ * (row.robotSpeedBudget - row.robotApproach);
    row.accelerationBound = dt_ * (target - row.jacobianDrift);
    if(!std::isfinite(row.robotApproach) || !std::isfinite(row.accelerationBound) || !std::isfinite(target))
      throw std::domain_error("nonfinite SSM+PFL row");
    nextRawUpper_[i] = row.accelerationBound;
  }
  measurements_.swap(ordered);
  rowData_.swap(nextRows_);
  rawA_.swap(nextRawA_);
  rawUpper_.swap(nextRawUpper_);
  active_ = true;
}

void SSMPFLVelocityDamperFunction::clear()
{
  measurements_.clear();
  rowData_.clear();
  rawA_.setZero(size(), robot_.mb().nrDof());
  rawUpper_.setZero(size());
  active_ = false;
}

void SSMPFLVelocityDamperFunction::updateJacobian()
{
  auto & J = jacobian_[qdot_.get()];
  J.setZero();
  for(size_t i = 0; i < rowData_.size(); ++i) J.row(i) = rowData_[i].directionalJacobian;
}

void SSMPFLVelocityDamperFunction::updateMargin()
{
  value_.setZero();
  negativeDrift_.setZero();
  for(size_t i = 0; i < rowData_.size(); ++i)
  {
    const auto & row = rowData_[i];
    value_[i] = row.robotApproach - row.robotSpeedBudget;
    negativeDrift_[i] = -row.jacobianDrift;
  }
}

} // namespace mc_tvm
