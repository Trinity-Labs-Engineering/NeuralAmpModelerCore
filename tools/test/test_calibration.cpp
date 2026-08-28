#include <cassert>
#include <cmath>
#include <limits>
#include <stdexcept>

#include "NAM/calibration.h"
#include "NAM/dsp.h"

namespace test_calibration
{

void test_calculates_input_and_output_trims()
{
  nam::DSP model(1, 1, 48000.0);
  model.SetInputLevel(18.3);
  model.SetOutputLevel(12.3);

  const auto calibration = nam::GetLevelCalibration(model, 12.0);
  assert(calibration.input_trim_db.has_value());
  assert(calibration.output_trim_db.has_value());
  assert(std::abs(calibration.input_trim_db.value() - -6.3) < 1e-6);
  assert(std::abs(calibration.output_trim_db.value() - 0.3) < 1e-6);
}

void test_missing_metadata_is_a_noop()
{
  nam::DSP model(1, 1, 48000.0);
  const auto calibration = nam::GetLevelCalibration(model, 12.0);
  assert(!calibration.input_trim_db.has_value());
  assert(!calibration.output_trim_db.has_value());
}

void test_partial_metadata_is_applied_independently()
{
  nam::DSP model(1, 1, 48000.0);
  model.SetOutputLevel(4.0);
  const auto calibration = nam::GetLevelCalibration(model, 12.0);
  assert(!calibration.input_trim_db.has_value());
  assert(calibration.output_trim_db.has_value());
  assert(std::abs(calibration.output_trim_db.value() - -8.0) < 1e-6);
}

void test_non_finite_metadata_is_ignored()
{
  nam::DSP model(1, 1, 48000.0);
  model.SetInputLevel(std::numeric_limits<double>::quiet_NaN());
  const auto calibration = nam::GetLevelCalibration(model, 12.0);
  assert(!calibration.input_trim_db.has_value());
}

void test_non_finite_reference_throws()
{
  nam::DSP model(1, 1, 48000.0);
  bool threw = false;
  try
  {
    (void)nam::GetLevelCalibration(model, std::numeric_limits<double>::infinity());
  }
  catch (const std::invalid_argument&)
  {
    threw = true;
  }
  assert(threw);
}

} // namespace test_calibration
