#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <functional>
#include <stdexcept>
#include <vector>

namespace gemma4 {
// Forecast the probability of reaching each rank. One score for the
// first rank, a shared intercept for the rest and zero for missing IDs.
class RankForecast {
  std::vector<double> weights;

public:
  int count;
  explicit RankForecast(int k, const std::vector<double> &parameters) : weights(parameters), count(k) {
    if (k != 6 && k != 16)
      throw std::invalid_argument("Invalid number of forecast ranks");
    const size_t simple = k == 6 ? 47 : 57;
    if (weights.size() != simple)
      throw std::invalid_argument("Wrong coefficient count for rank forecast");
    for (double x : weights)
      if (!std::isfinite(x) || std::abs(x) > 32.)
        throw std::invalid_argument("Invalid forecast coefficient");
  }

  std::array<double, 16> probabilities(const std::vector<double> &x, int depth, bool alternate) const {
#pragma clang fp contract(off)
    if (int(x.size()) != count)
      throw std::logic_error("Invalid rank block");
    double top = x[0], level = std::clamp((top - 24.) / 9., -2., 2.);
    double gap[16];
    for (int i = 0; i < count; i++)
      gap[i] = std::min(20., top - x[i]);
    double a = std::min(gap[1] / 5., 2.), b = std::min(gap[2] / 7., 2.), c = std::min(gap[5] / 8., 2.);
    double mid = depth > 0, later = depth > 1, alt = alternate;
    double feature[28]{1.,
                       level,
                       a,
                       b,
                       c,
                       std::min(1., gap[1]),
                       std::min(.55, c),
                       std::max(level, 0.),
                       level * c,
                       c * c,
                       mid,
                       later,
                       alt,
                       mid * a,
                       later * a,
                       alt * a,
                       mid * c,
                       later * c,
                       alt * c};
    int used = 19;
    if (count == 16) {
      double t = gap[15] / 10.;
      for (double v : {t, t * t, t * c, t * mid, t * alt})
        feature[used++] = v;
    }
    double lead = 0., other = 0.;
    for (int i = 0; i < used; ++i) {
      lead += feature[i] * weights[i * 2];
      other += feature[i] * weights[i * 2 + 1];
    }
    const double *w = weights.data() + used * 2;
    std::array<double, 16> row{};
    double peak = 0.;
    for (int i = 0; i < count; ++i) {
      auto u = std::min(gap[i], 5.) / 5.;
      double x = (i ? other : lead) + w[0] * (i == 1) + w[1] * (i == 2) + w[2] * (i == 3) +
                 w[3] * std::log(1. + i) + w[4] * (std::min(gap[i], 2.) / 2.) +
                 w[5] * (std::min(gap[i], 7.) / 7.) + w[6] * (gap[i] / 12.) + w[7] * c * u +
                 w[8] * alt * u;
      row[i] = x;
      peak = std::max(peak, x);
    }
    double sum = std::exp(-peak);
    for (int i = 0; i < count; ++i) {
      row[i] = std::exp(row[i] - peak);
      sum += row[i];
    }
    for (int i = 0; i < count; ++i)
      row[i] /= sum;
    return row;
  }
};

// Price an additional batch relative to the best currently available
// tree. New candidates must earn more than the displaced old leaves,
// the extra target rows and the marginal draft wall time.
class PathBudget {
  using Real = std::vector<double>;
  using Values = std::array<double, 15>;
  // Marginal target and draft time penalties used by the calibrated tree.
  static constexpr double row_price = .100, draft_price = .120;
  double history;
  Real costs;
  Real batch_ms;
  RankForecast small, wide;

  double net(Values a, int cap) const {
    double best = -1.e20, score = 0.;
    for (int i = 0; i < cap - 1; i++) {
      score += a[i];
      if (i >= 6)
        best = std::max(best, score - cost(i + 2));
    }
    return best;
  }

  // Four draft-confidence quartiles, estimated by reach on synthetic
  // development prefixes. Each later call adds at most three rows.
  // Insert each candidate's possible successors into four independent
  // copies of the current ranking. Never consult target logits here.
  int scenarios(int cap, const Values &best, const Real &candidates, int main_branch, int width) const {
    constexpr double leading[4][4] = {{.260, .166, .077, .045},
                                      {.782, .094, .027, .014},
                                      {.979, .005, .002, .002},
                                      {.996, .001, 0., 0.}};
    constexpr double other[4][4] = {{.144, .116, .071, .048},
                                    {.335, .183, .078, .044},
                                    {.646, .124, .042, .021},
                                    {.939, .015, .007, .004}};
    Values table[4]{best, best, best, best};
    int count = 0;
    const double base = net(best, cap);
    double margin = 0.;
    for (int j = 0; j < width; ++j) {
      double expected = 0.;
      for (int sample = 0; sample < 4; ++sample) {
        auto &scores = table[sample];
        const auto &mass = (main_branch == j ? leading : other)[sample];
        for (int c = 0; c < 4; ++c) {
          double next = mass[c] * candidates[j];
          int end = cap - 2;
          if (next <= scores[end])
            break;
          while (end && scores[end - 1] < next) {
            scores[end] = scores[end - 1];
            --end;
          }
          scores[end] = next;
        }
        expected += .25 * net(scores, cap);
      }
      double gain = expected - base + history - draft_price * batch_ms[j];
      if (gain > margin) {
        margin = gain;
        count = j + 1;
      }
    }
    return count;
  }

public:
  PathBudget(const Real &six, const Real &sixteen, const Real &prices, const Real &batches,
             double feedback)
      : history(feedback), costs(prices), batch_ms(batches), small(6, six), wide(16, sixteen) {
    if (prices.size() != 9 || prices[0] != 0. || !std::is_sorted(prices.begin(), prices.end()) ||
        !(std::abs(feedback) <= 1.) || batches.size() != 3)
      throw std::invalid_argument("Invalid tree charges");
    for (double value : prices)
      if (!std::isfinite(value))
        throw std::invalid_argument("Invalid target cost");
    for (double value : batches)
      if (!(value > 0. && value <= 10.))
        throw std::invalid_argument("Invalid draft cost");
  }

  const RankForecast &curve(int stage) const { return stage < 2 ? wide : small; }
  double cost(int n) const { return row_price * costs.at(n - 8); }
  int parents() const { return int(batch_ms.size()); }

  int expand(int cap, const Real &ranked, const Real &candidates, int main_branch) const {
    int width = std::min(parents(), int(candidates.size()));
    Values best{};
    for (size_t i = 0; i < std::min(ranked.size(), best.size()); ++i)
      best[i] = ranked[i];
    return scenarios(cap, best, candidates, main_branch, width);
  }
};
} // namespace gemma4
