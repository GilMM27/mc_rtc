#include <mc_solver/SSMPFLConstraint.h>

#include <mc_solver/ConstraintSetLoader.h>
#include <mc_solver/TVMQPSolver.h>

#include <mc_rbdyn/Robot.h>
#include <mc_rbdyn/SCHAddon.h>
#include <mc_rtc/gui/Arrow.h>
#include <mc_rtc/gui/Checkbox.h>
#include <mc_rtc/gui/Label.h>
#include <mc_rtc/logging.h>
#include <mc_tvm/SSMPFLVelocityDamperFunction.h>

#include <tvm/task_dynamics/FeedForward.h>

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace mc_solver
{

SSMPFLConstraint::SSMPFLConstraint(const mc_rbdyn::Robot & robot,
                                   std::vector<std::string> links,
                                   double dt,
                                   std::map<std::string, RegionParameters> regions,
                                   double stoppingTime,
                                   double minMobility,
                                   double minMassEigenvalue,
                                   std::optional<double> alpha,
                                   MassFormulation massFormulation)
: robot_(robot), function_(std::make_shared<mc_tvm::SSMPFLVelocityDamperFunction>(robot,
                                                                                  std::move(links),
                                                                                  dt,
                                                                                  std::move(regions),
                                                                                  stoppingTime,
                                                                                  minMobility,
                                                                                  minMassEigenvalue,
                                                                                  alpha,
                                                                                  massFormulation)),
  monitored_(function_->pairs().size(), false), monitorRobotPoints_(function_->pairs().size(), Eigen::Vector3d::Zero()),
  monitorHumanPoints_(function_->pairs().size(), Eigen::Vector3d::Zero())
{
  if(backend_ != QPSolver::Backend::TVM) { throw std::invalid_argument("SSMPFLConstraint requires TVM backend"); }
}

const std::vector<std::pair<std::string, std::string>> & SSMPFLConstraint::pairs() const noexcept { return function_->pairs(); }
const std::map<std::string, SSMPFLConstraint::RegionParameters> & SSMPFLConstraint::regions() const noexcept { return function_->regions(); }
const std::vector<SSMPFLConstraint::RowData> & SSMPFLConstraint::rowData() const noexcept { return function_->rowData(); }
const Eigen::MatrixXd & SSMPFLConstraint::rows() const noexcept { return function_->rows(); }
const Eigen::VectorXd & SSMPFLConstraint::bounds() const noexcept { return function_->bounds(); }

void SSMPFLConstraint::setMeasurements(const std::vector<Measurement> & measurements)
{
  function_->setMeasurements(measurements);
  const auto & ordered = function_->measurements();
  for(size_t i = 0; i < ordered.size(); ++i)
  {
    monitorRobotPoints_[i] = ordered[i].robotPointWorld;
    monitorHumanPoints_[i] = ordered[i].humanPointWorld;
  }
}

struct SSMPFLConstraint::ConvexGeometry
{
  struct Candidate
  {
    std::string robotBody;
    std::string humanBody;
    std::unique_ptr<sch::CD_Pair> query;
  };

  const mc_rbdyn::Robot * human = nullptr;
  std::vector<std::vector<Candidate>> candidates;
};

void SSMPFLConstraint::configureConvexPairs(const mc_rbdyn::Robot & human)
{
  configureConvexPairs(human, {});
}

void SSMPFLConstraint::configureConvexPairs(
    const mc_rbdyn::Robot & human, const std::map<std::string, std::vector<std::string>> & regionConvexes)
{
  std::map<std::string, std::vector<std::string>> linkGeometry;
  for(const auto & pair : pairs()) { linkGeometry.try_emplace(pair.second); }
  const auto & mb = robot_.mb();
  for(const auto & [name, convex] : robot_.convexes())
  {
    int body = robot_.bodyIndexByName(convex.first);
    while(body >= 0)
    {
      const auto & joint = mb.joint(body);
      auto link = linkGeometry.find(joint.name());
      if(link != linkGeometry.end())
      {
        link->second.push_back(name);
        break;
      }
      if(joint.dof() != 0) { break; }
      body = mb.parent(body);
    }
  }

  auto geometry = std::make_shared<ConvexGeometry>();
  geometry->human = &human;
  geometry->candidates.reserve(pairs().size());
  for(const auto & [region, link] : pairs())
  {
    const auto humanNames = regionConvexes.empty() ? std::vector<std::string>{region} : regionConvexes.at(region);
    if(humanNames.empty()) { throw std::invalid_argument("No human collision convex for region " + region); }
    const auto & names = linkGeometry.at(link);
    if(names.empty()) { throw std::invalid_argument("No collision convex for link " + link); }
    auto & candidates = geometry->candidates.emplace_back();
    for(const auto & name : names)
    {
      const auto & convex = robot_.convex(name);
      for(const auto & humanName : humanNames)
      {
        const auto & humanConvex = human.convex(humanName);
        candidates.push_back({convex.first, humanConvex.first,
                              std::make_unique<sch::CD_Pair>(convex.second.get(), humanConvex.second.get())});
      }
    }
  }
  convexGeometry_ = std::move(geometry);
}

std::vector<SSMPFLConstraint::ConvexMeasurement> SSMPFLConstraint::measureConvexPairs(bool useHumanVelocity)
{
  if(!convexGeometry_) { throw std::logic_error("SSM+PFL convex pairs are not configured"); }
  const auto & human = *convexGeometry_->human;
  const auto updateConvexes = [](const mc_rbdyn::Robot & robot)
  {
    for(const auto & [name, convex] : robot.convexes())
    {
      sch::mc_rbdyn::transform(*convex.second, robot.collisionTransform(name) * robot.bodyPosW(convex.first));
    }
  };
  updateConvexes(robot_);
  updateConvexes(human);

  const auto localPoint = [](const mc_rbdyn::Robot & robot, const std::string & body, const Eigen::Vector3d & point)
  {
    return (sva::PTransformd(point) * robot.bodyPosW(body).inv()).translation().eval();
  };

  std::vector<ConvexMeasurement> batch;
  batch.reserve(pairs().size());
  for(size_t i = 0; i < pairs().size(); ++i)
  {
    const auto & [region, link] = pairs()[i];
    auto & sample = batch.emplace_back();
    auto & measurement = sample.measurement;
    measurement.region = region;
    measurement.link = link;
    measurement.distance = std::numeric_limits<double>::infinity();
    const std::string * humanBody = nullptr;
    for(const auto & candidate : convexGeometry_->candidates[i])
    {
      Eigen::Vector3d robotPoint, humanPoint;
      const double signedSquared = sch::mc_rbdyn::distance(*candidate.query, robotPoint, humanPoint);
      if(!std::isfinite(signedSquared) || !robotPoint.allFinite() || !humanPoint.allFinite())
      {
        throw std::runtime_error("Invalid SCH witness at " + region + "/" + link);
      }
      const double distance = std::copysign(std::sqrt(std::abs(signedSquared)), signedSquared);
      if(distance < measurement.distance)
      {
        measurement.distance = distance;
        measurement.robotBody = candidate.robotBody;
        humanBody = &candidate.humanBody;
        measurement.robotPointWorld = robotPoint;
        measurement.humanPointWorld = humanPoint;
      }
    }
    const Eigen::Vector3d separation = measurement.humanPointWorld - measurement.robotPointWorld;
    const double witnessDistance = separation.norm();
    if(!std::isfinite(witnessDistance) || witnessDistance < 1e-9)
    {
      throw std::runtime_error("Degenerate SCH witness at " + region + "/" + link);
    }
    // Penetration witnesses reverse order. Keep the approach direction consistent.
    measurement.normal = separation / std::copysign(witnessDistance, measurement.distance);
    // Overlap has zero clearance for the SSM speed budget.
    measurement.distance = std::max(0., measurement.distance);
    measurement.robotPointBodyLocal = localPoint(robot_, measurement.robotBody, measurement.robotPointWorld);
    measurement.witnessesValid = true;
    if(useHumanVelocity)
    {
      const auto & body = *humanBody;
      rbd::Jacobian jacobian(human.mb(), body, localPoint(human, body, measurement.humanPointWorld));
      measurement.humanVelocity = jacobian.velocity(human.mb(), human.mbc()).linear();
    }
    rbd::Jacobian jacobian(robot_.mb(), measurement.robotBody, measurement.robotPointBodyLocal);
    sample.robotVelocity = jacobian.velocity(robot_.mb(), robot_.mbc()).linear();
  }
  return batch;
}

void SSMPFLConstraint::clear()
{
  function_->clear();
  std::fill(monitorRobotPoints_.begin(), monitorRobotPoints_.end(), Eigen::Vector3d::Zero());
  std::fill(monitorHumanPoints_.begin(), monitorHumanPoints_.end(), Eigen::Vector3d::Zero());
}

void SSMPFLConstraint::addToSolverImpl(QPSolver & solver)
{
  auto & problem = TVMQPSolver::from_solver(solver).problem();
  gui_ = solver.gui();
  logger_ = solver.logger();
  using Function = mc_tvm::SSMPFLVelocityDamperFunction;
  using Dynamics = tvm::task_dynamics::FeedForwardP;
  // First-order TVM dynamics add the feedforward signal to -alpha * (approach - budget).
  Dynamics dynamics(function_, &Function::negativeDrift, Function::Output::Value, function_->alpha());
  task_ = problem.add(function_ <= 0., dynamics, {tvm::requirements::PriorityLevel(0)});
  addPairDiagnostics(solver);
}

void SSMPFLConstraint::removeFromSolverImpl(QPSolver & solver)
{
  removePairDiagnostics();
  auto & problem = TVMQPSolver::from_solver(solver).problem();
  if(task_)
  {
    problem.remove(*task_);
    task_.reset();
  }
}

double SSMPFLConstraint::pairValue(size_t row, bool budget) const
{
  if(row >= function_->rowData().size()) return std::numeric_limits<double>::quiet_NaN();
  return budget ? function_->rowData()[row].robotSpeedBudget : function_->measurements()[row].distance;
}

void SSMPFLConstraint::addPairDiagnostics(QPSolver &)
{
  for(size_t i = 0; i < pairs().size(); ++i)
  {
    const auto & [region, link] = pairs()[i];
    const auto prefix = "SSMPFLPair_" + region + "_" + link + "_";
    if(logger_)
    {
      const auto budgetKey = prefix + "robot_speed_budget_mps";
      const auto distanceKey = prefix + "distance_m";
      logger_->addLogEntry(budgetKey, [this, i]() { return pairValue(i, true); });
      logger_->addLogEntry(distanceKey, [this, i]() { return pairValue(i, false); });
      pairLogKeys_.insert(pairLogKeys_.end(), {budgetKey, distanceKey});
    }
    if(gui_)
    {
      gui_->addElement(
          {"SSM+PFL", "Pairs", region},
          mc_rtc::gui::Checkbox(link, [this, i]() { return monitored_[i]; }, [this, i]() { toggleMonitor(i); }));
    }
  }
}

void SSMPFLConstraint::toggleMonitor(size_t row)
{
  if(!gui_) return;
  const auto & [region, link] = pairs()[row];
  const std::vector<std::string> category = {"SSM+PFL", "Pair monitors", region};
  if(monitored_[row])
  {
    gui_->removeElement(category, link);
    gui_->removeElement({"SSM+PFL", "Pair arrows", region}, link);
  }
  else
  {
    gui_->addElement(category, mc_rtc::gui::Label(link,
                                                  [this, row]()
                                                  {
                                                    const auto distance = pairValue(row, false);
                                                    return std::isfinite(distance) ? std::to_string(distance) + " m"
                                                                                   : std::string("unavailable");
                                                  }));
    gui_->addElement({"SSM+PFL", "Pair arrows", region},
                     mc_rtc::gui::Arrow(
                         link, [this, row]() -> const Eigen::Vector3d & { return monitorRobotPoints_[row]; },
                         [this, row]() -> const Eigen::Vector3d & { return monitorHumanPoints_[row]; }));
  }
  monitored_[row] = !monitored_[row];
}

void SSMPFLConstraint::removePairDiagnostics()
{
  if(gui_) gui_->removeCategory({"SSM+PFL", "Pairs"});
  if(gui_) gui_->removeCategory({"SSM+PFL", "Pair monitors"});
  if(gui_) gui_->removeCategory({"SSM+PFL", "Pair arrows"});
  if(logger_)
    for(const auto & key : pairLogKeys_) logger_->removeLogEntry(key);
  pairLogKeys_.clear();
  std::fill(monitored_.begin(), monitored_.end(), false);
  gui_.reset();
  logger_.reset();
}

} // namespace mc_solver

namespace
{

static auto registered = mc_solver::ConstraintSetLoader::register_load_function(
    "ssmPfl",
    [](mc_solver::QPSolver & solver, const mc_rtc::Configuration & config)
    {
      if(solver.backend() != mc_solver::QPSolver::Backend::TVM)
        mc_rtc::log::error_and_throw("SSM+PFL requires the TVM solver backend");
      const unsigned int robotIndex =
          robotIndexFromConfig(config, solver.robots(), "ssmPfl", false, "robotIndex", "robot", "");
      if(config.has("capacity"))
        mc_rtc::log::error_and_throw("SSM+PFL capacity is no longer supported; configure Links");
      const std::vector<std::string> links = config("Links");
      const double stoppingTime = config("StoppingTimeSeconds");
      const double minMobility = config("MinDirectionalInverseMass", 1e-12);
      const double minMassEigenvalue = config("MinMassEigenvalue", 1e-9);
      using MassFormulation = mc_solver::SSMPFLConstraint::MassFormulation;
      const std::string formulation = config.has("MassFormulation") ? static_cast<std::string>(config("MassFormulation"))
                                                                    : "directional";
      MassFormulation massFormulation;
      if(formulation == "directional") { massFormulation = MassFormulation::Directional; }
      else if(formulation == "crb") { massFormulation = MassFormulation::CRB; }
      else { throw std::invalid_argument("SSM+PFL MassFormulation must be directional or crb"); }
      const auto regionConfig = config("Regions");
      std::map<std::string, mc_solver::SSMPFLConstraint::RegionParameters> regions;
      for(const auto & name : regionConfig.keys())
      {
        const auto entry = regionConfig(name);
        mc_solver::SSMPFLConstraint::RegionParameters p;
        p.forceMaxN = entry("ForceMaxN");
        p.stiffnessNPerM = entry("StiffnessNPerM");
        p.distanceMarginM = entry("DistanceMarginM", 0.0);
        regions.emplace(name, p);
      }
      return std::make_shared<mc_solver::SSMPFLConstraint>(solver.robot(robotIndex), links, solver.dt(),
                                                           std::move(regions), stoppingTime, minMobility,
                                                           minMassEigenvalue, config("Alpha", 1. / solver.dt()),
                                                           massFormulation);
    });

} // namespace
