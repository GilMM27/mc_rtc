#include <mc_solver/SSMPFLConstraint.h>

#include <mc_solver/ConstraintSetLoader.h>
#include <mc_solver/TVMQPSolver.h>

#include <mc_rbdyn/Robot.h>
#include <mc_rbdyn/SCHAddon.h>
#include <RBDyn/Jacobian.h>
#include <sch/CD/CD_Pair.h>
#include <mc_rtc/gui/Arrow.h>
#include <mc_rtc/gui/Checkbox.h>
#include <mc_rtc/gui/Label.h>
#include <mc_rtc/logging.h>
#include <mc_tvm/SSMPFLPositionFunction.h>

#include <tvm/task_dynamics/VelocityDamper.h>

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
                                   double minMassEigenvalue)
: robot_(robot), function_(std::make_shared<mc_tvm::SSMPFLPositionFunction>(robot,
                                                     std::move(links),
                                                     dt,
                                                     std::move(regions),
                                                     stoppingTime,
                                                     minMobility,
                                                     minMassEigenvalue)),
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

const std::vector<SSMPFLConstraint::Measurement> & SSMPFLConstraint::measurements() const noexcept
{
  return function_->measurements();
}

void SSMPFLConstraint::configureGeometry(const mc_rbdyn::Robot & human, const mc_rtc::Configuration & config)
{
  const double maxAge = config("MaxSampleAgeSeconds", 0.1);
  const auto missing = config("MissingOrStale", std::string("hold"));
  if(!std::isfinite(maxAge) || maxAge <= 0. || (missing != "hold" && missing != "clear"))
  {
    throw std::invalid_argument("Invalid ssmPfl geometry tracking policy");
  }
  const auto humanConvexes = config("HumanConvexes", std::map<std::string, std::string>{});
  for(const auto & [region, convex] : humanConvexes)
  {
    if(!regions().count(region)) { throw std::invalid_argument("Unknown ssmPfl region " + region); }
  }

  // Associate fixed descendants' convexes with the joint that drives them.
  std::map<std::string, std::vector<std::string>> linkGeometry;
  for(const auto & pair : pairs()) { linkGeometry.try_emplace(pair.second); }
  const auto & mb = robot_.mb();
  for(const auto & [name, convex] : robot_.convexes())
  {
    for(int body = robot_.bodyIndexByName(convex.first); body >= 0; body = mb.parent(body))
    {
      const auto & joint = mb.joint(body);
      const auto monitored = linkGeometry.find(joint.name());
      if(monitored != linkGeometry.end())
      {
        monitored->second.push_back(name);
        break;
      }
      if(joint.dof() != 0) { break; }
    }
  }

  std::vector<std::string> humanGeometry;
  std::vector<std::vector<ConvexPair>> convexPairs;
  for(const auto & [region, link] : pairs())
  {
    const auto mapping = humanConvexes.find(region);
    const auto & humanName = mapping == humanConvexes.end() ? region : mapping->second;
    const auto & humanConvex = human.convex(humanName);
    const auto & names = linkGeometry.at(link);
    if(names.empty()) { throw std::invalid_argument("No robot collision convex for ssmPfl link " + link); }
    humanGeometry.push_back(humanName);
    auto & candidates = convexPairs.emplace_back();
    for(const auto & name : names)
    {
      candidates.push_back({name, std::make_shared<sch::CD_Pair>(
          robot_.convex(name).second.get(), humanConvex.second.get())});
    }
  }

  useLastPose_ = config("UseLastPose", true);
  maxSampleAge_ = maxAge;
  clearWhenMissingOrStale_ = missing == "clear";
  human_ = &human;
  humanName_ = human.name();
  humanGeometry_ = std::move(humanGeometry);
  convexPairs_ = std::move(convexPairs);
  geometryMeasurements_.reserve(pairs().size());
  clear();
}

SSMPFLConstraint::GeometryUpdate SSMPFLConstraint::updateGeometry(const mc_rtc::Configuration * tracking)
{
  sampleAge_ = std::numeric_limits<double>::quiet_NaN();
  auto stop = [this](bool canSolve, const char * reason) -> GeometryUpdate
  {
    clear();
    return {canSolve, reason};
  };
  if(!human_) { return stop(false, "SSM+PFL human geometry is not configured"); }
  if(!tracking) { return stop(false, "tracking status unavailable"); }
  try
  {
    if(!(*tracking)("acquired", false)) { return stop(clearWhenMissingOrStale_, "human pose not acquired"); }
    sampleAge_ = (*tracking)("age", -1.);
    if(!std::isfinite(sampleAge_) || sampleAge_ < 0.) { return stop(false, "invalid human pose age"); }
    const bool fresh = (*tracking)("fresh", false);
    if(sampleAge_ > maxSampleAge_ || (!fresh && !useLastPose_))
    {
      return stop(clearWhenMissingOrStale_, "human pose stale");
    }
    measureGeometry(fresh && (*tracking)("velocityValid", false));
    return {true, {}};
  }
  catch(const std::exception & e)
  {
    clear();
    return {false, e.what()};
  }
}

void SSMPFLConstraint::measureGeometry(bool useHumanVelocity)
{
  auto updateConvexes = [](const mc_rbdyn::Robot & robot)
  {
    for(const auto & [name, convex] : robot.convexes())
    {
      sch::mc_rbdyn::transform(*convex.second, robot.collisionTransform(name) * robot.bodyPosW(convex.first));
    }
  };
  auto localPoint = [](const mc_rbdyn::Robot & robot, const std::string & body, const Eigen::Vector3d & point)
  {
    return (sva::PTransformd(point) * robot.bodyPosW(body).inv()).translation().eval();
  };
  updateConvexes(robot_);
  updateConvexes(*human_);
  geometryMeasurements_.clear();
  for(size_t i = 0; i < pairs().size(); ++i)
  {
    const auto & [region, link] = pairs()[i];
    auto & measurement = geometryMeasurements_.emplace_back();
    measurement.region = region;
    measurement.link = link;
    measurement.distance = std::numeric_limits<double>::infinity();
    for(auto & candidate : convexPairs_[i])
    {
      Eigen::Vector3d robotPoint, humanPoint;
      const double squared = sch::mc_rbdyn::distance(*candidate.query, robotPoint, humanPoint);
      if(!std::isfinite(squared) || !robotPoint.allFinite() || !humanPoint.allFinite())
      {
        throw std::domain_error("invalid SCH witness at " + region + "/" + link);
      }
      const double distance = std::copysign(std::sqrt(std::abs(squared)), squared);
      Eigen::Vector3d direction = humanPoint - robotPoint;
      // The witness difference reverses when SCH reports penetration.
      if(squared < 0.) { direction = -direction; }
      const double norm = direction.norm();
      if(std::isfinite(norm) && norm >= 1e-9)
      {
        candidate.lastNormal = direction / norm;
      }
      else if(!std::isfinite(norm) || std::abs(distance) >= 1e-9)
      {
        candidate.lastNormal.setZero();
      }
      if(distance < measurement.distance)
      {
        measurement.distance = distance;
        measurement.normal = candidate.lastNormal;
        measurement.robotBody = robot_.convex(candidate.robotGeometry).first;
        measurement.robotPointWorld = robotPoint;
        measurement.humanPointWorld = humanPoint;
      }
    }
    if(measurement.normal.squaredNorm() < 0.5)
    {
      throw std::domain_error("invalid SCH normal at " + region + "/" + link);
    }
    measurement.distance = std::max(0., measurement.distance);
    measurement.robotPointBodyLocal = localPoint(robot_, measurement.robotBody, measurement.robotPointWorld);
    if(useHumanVelocity)
    {
      const auto & body = human_->convex(humanGeometry_[i]).first;
      rbd::Jacobian jacobian(human_->mb(), body, localPoint(*human_, body, measurement.humanPointWorld));
      measurement.humanVelocity = jacobian.velocity(human_->mb(), human_->mbc()).linear();
    }
    measurement.witnessesValid = true;
  }
  setMeasurements(geometryMeasurements_);
}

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

void SSMPFLConstraint::clear()
{
  function_->clear();
  for(auto & candidates : convexPairs_)
  {
    for(auto & candidate : candidates) { candidate.lastNormal.setZero(); }
  }
  std::fill(monitorRobotPoints_.begin(), monitorRobotPoints_.end(), Eigen::Vector3d::Zero());
  std::fill(monitorHumanPoints_.begin(), monitorHumanPoints_.end(), Eigen::Vector3d::Zero());
}

void SSMPFLConstraint::addToSolverImpl(QPSolver & solver)
{
  auto & problem = TVMQPSolver::from_solver(solver).problem();
  gui_ = solver.gui();
  logger_ = solver.logger();
  // The damper receives the unscaled speed budget. Above this budget it releases the row.
  constexpr double interactionSpeedBudget = 100.;
  const tvm::task_dynamics::VelocityDamper::Config damper(interactionSpeedBudget, 0., interactionSpeedBudget);
  task_ = problem.add(function_ >= 0., tvm::task_dynamics::VelocityDamper(solver.dt(), damper),
                      {tvm::requirements::PriorityLevel(0)});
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
      auto constraint = std::make_shared<mc_solver::SSMPFLConstraint>(
          solver.robot(robotIndex), links, solver.dt(), std::move(regions), stoppingTime, minMobility,
          minMassEigenvalue);
      if(config.has("Geometry"))
      {
        const auto geometry = config("Geometry");
        const std::string human = geometry("HumanRobot");
        constraint->configureGeometry(solver.robots().robot(human), geometry);
      }
      return constraint;
    });

} // namespace
