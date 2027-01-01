#pragma once
#include "suffix.h"
#include "path_budget.h"
#include <optional>
#include <array>
#include <cmath>
#include <map>
#include <tuple>

// All paths are proposals. Only ConfirmedSuffix is allowed to contribute
// a continuation. There is no target distribution or RNG input here.
namespace gemma4 {
class LeanTree {
  using Path = std::vector<int>;
  using Batch = std::vector<Path>;
  using Choice = std::pair<Path, int>;
  using Stage = std::vector<Choice>;
  using Real = std::vector<double>;
  using Matrix = std::vector<Real>;
  struct Entry {
    Path path;
    double value;
    int row;
    bool expanded = false;
  };
  int capacity, depth = 0, queries = 0;
  double delta, first, later, price, narrow;
  Real costs;
  Batch current{{}};
  Path greedy;
  std::vector<Entry> nodes;
  std::map<Path, size_t> positions;
  bool done = false;
  std::optional<PathBudget> budget;
  static constexpr int siblings = 3;

  // Compensated ordered sum, as in the reference runtime.
  struct Total {
    double hi = 0, lo = 0;
    void add(double x) {
      double t = hi + x;
      lo += std::abs(hi) >= std::abs(x) ? (hi - t) + x : (x - t) + hi;
      hi = t;
    }
    double value() const { return hi + lo; }
  };

  static std::array<double, 6> forecast(const Real &r, int level, bool other) {
#pragma clang fp contract(off)
    const double top = r[0];
    double a = std::clamp((top - 23.) / 11., -1.5, 2.);
    double b = std::min(2., (top - r[1]) / 7.);
    double c = std::min(2., (top - r[5]) / 9.);
    double d = std::min(level, 4) / 4.;
    double base =
        -1.660 - .191 * a - .400 * b + 3.526 * c - .423 * (level != 0) - .010 * other - .205 * d;
    double lead = -.568 - .890 * a + .802 * b + .624 * c + .053 * (level != 0) - .089 * other + .061 * d;
    Total total;
    std::array<double, 6> p;
    for (int j = 0; j < 6; ++j) {
      double gap = std::min(top - r[j], 18.), near = std::min(gap, 4.);
      double bias = !j ? lead : j == 1 ? .026 : j > 2 ? -.182 : 0.;
      p[j] = std::exp(base + bias - .367 * j / 5 - 1.273 * near / 4 - 2.967 * (gap - near) / 10);
      total.add(p[j]);
    }
    for (auto &x : p)
      x /= 1. + total.value();
    return p;
  }

  static bool shorter(const Path &a, const Path &b) {
    if (a.size() != b.size())
      return a.size() < b.size();
    return a < b;
  }

  // Extend the top eight paths and the trunk. Read the parent's score
  // after prior votes on shorter prefixes, including when this is a tie.
  void extend(const ConfirmedSuffix &history) {
#pragma clang fp contract(off)
    std::vector<size_t> order;
    order.reserve(nodes.size());
    for (size_t i = 0; i < nodes.size(); ++i)
      order.push_back(i);
    std::partial_sort(order.begin(), order.begin() + 8, order.end(), [&](size_t i, size_t j) {
      auto x = nodes[i].value, y = nodes[j].value;
      return x != y ? x > y : i < j;
    });
    Batch paths{greedy};
    for (int i = 0; i < 8; ++i)
      if (nodes[order[i]].path != greedy)
        paths.push_back(nodes[order[i]].path);
    std::sort(paths.begin(), paths.end(), shorter);
    for (const Path &path : paths) {
      auto [length, followers] = history.recent(path);
      if (followers.empty())
        continue;
      double mass = 0;
      std::map<Path, double> weights;
      int n = int(followers.size());
      for (int j = 0; j < n; ++j) {
        double w = 1. / std::sqrt(double(1 + j));
        mass += w;
        Path tail = path;
        for (int t : followers[j]) {
          tail.push_back(t);
          weights[tail] += w;
        }
      }
      double parent = nodes[positions.at(path)].value;
      double support = length < 4 ? .45 + .55 * std::min(1., (n - 1) / 2.) : 1.;
      double factor = std::min(.95, (.15 + .105 * (length - 2)) * .8);
      for (auto &[key, weight] : weights) {
        double bonus =
            parent * (weight / mass) * support * std::pow(factor, double(key.size() - path.size()));
        auto [where, fresh] = positions.emplace(key, nodes.size());
        if (fresh)
          nodes.push_back({key, bonus, -1});
        else {
          double &priority = nodes[where->second].value;
          priority = std::max(priority, bonus);
        }
      }
    }
  }

public:
  LeanTree(int cap, const Real &cost, double feedback, const Real &prices)
      : capacity(cap), delta(feedback), costs(cost) {
    if (cap < 8 || cap > 16 || cost.size() != 5 || prices.size() != 4 || !std::isfinite(delta))
      throw std::invalid_argument("Invalid lean scheduling rule");
    for (auto &group : {cost, prices})
      for (double x : group)
        if (!std::isfinite(x))
          throw std::invalid_argument("Non-finite cost");
    first = prices[0];
    later = prices[1];
    price = prices[2];
    narrow = prices[3];
    nodes.reserve(72);
  }

  void plan(const PathBudget &b) {
    if (done || depth || budget)
      throw std::logic_error("Set the rule once before expanding");
    budget = b;
    nodes.reserve(16 * (1 + 6 + 6 * b.parents()));
  }

  int ranks(int stage) const { return budget ? budget->curve(stage).count : 6; }

  int second() const { return siblings; }
  bool pooled() const { return budget.has_value(); }

  Stage expand(const Batch &paths, const Batch &ids, const Matrix &logits) {
#pragma clang fp contract(off)
    if (done || current.empty() || paths != current || ids.size() != paths.size() ||
        logits.size() != ids.size())
      throw std::invalid_argument("Unexpected draft batch");
    int count = ranks(depth);
    for (size_t i = 0; i < paths.size(); ++i) {
      auto &row = ids[i];
      auto &r = logits[i];
      if (int(row.size()) != count || int(r.size()) != count)
        throw std::invalid_argument("Unexpected number of draft candidates");
      for (int j = 0; j < count; ++j)
        if (row[j] < 0 || row[j] >= 262144 || !std::isfinite(r[j]) || (j > 0 && r[j] > r[j - 1]) ||
            std::find(row.begin(), row.begin() + j, row[j]) != row.begin() + j)
          throw std::invalid_argument("Invalid draft rank");
    }
    std::vector<size_t> active;
    for (size_t i = 0; i < paths.size(); ++i) {
      auto &path = paths[i];
      bool main = path == greedy;
      std::array<double, 16> prob{};
      if (budget) {
        prob = budget->curve(depth).probabilities(logits[i], int(path.size()), !main);
      } else {
        auto p = forecast(logits[i], int(path.size()), !main);
        std::copy(p.begin(), p.end(), prob.begin());
      }
      if (main)
        greedy.push_back(ids[i][0]);
      double scale = depth ? nodes[positions.at(path)].value : 1.;
      if (pooled() && depth)
        nodes[positions.at(path)].expanded = true;
      for (int j = 0; j < count; ++j) {
        int t = ids[i][j];
        double value = t == 1 || t == 50 || t == 106 ? 0. : scale * prob[j];
        Path key = path;
        key.push_back(t);
        if (!budget && value > 0)
          active.push_back(nodes.size());
        positions.emplace(key, nodes.size());
        nodes.push_back({std::move(key), value, int(i) + (pooled() ? queries : 0)});
      }
    }
    current.clear();
    ++depth;
    queries += int(ids.size());
    Stage next;
    if (depth == 1) {
      for (int j = 0; j < siblings; ++j)
        next.push_back({{ids[0][j]}, 0});
    } else if (budget) {
      if (depth < std::min(8, capacity - 1)) {
        // A retained parent's post-projection is indexed by global draft
        // query number. All rows attend the same pre-verification KV.
        Real best;
        for (size_t i = 0; i < nodes.size(); i++) {
          const auto &entry = nodes[i];
          if (entry.value > 0. && !entry.expanded)
            active.push_back(i);
          best.push_back(entry.value);
        }
        size_t k = std::min<size_t>(active.size(), budget->parents());
        std::partial_sort(active.begin(), active.begin() + k, active.end(), [&](size_t i, size_t j) {
          double a = nodes[i].value, b = nodes[j].value;
          return a != b ? a > b : i < j;
        });
        Real scores;
        int main_branch = -1;
        for (size_t i = 0; i < k; ++i) {
          const auto &entry = nodes[active[i]];
          if (entry.path == greedy)
            main_branch = int(i);
          scores.push_back(entry.value);
        }
        std::partial_sort(best.begin(), best.begin() + capacity - 1, best.end(), std::greater<double>());
        int selected = budget->expand(capacity, best, scores, main_branch);
        for (int i = 0; i < selected; ++i) {
          const auto &e = nodes[active[i]];
          next.emplace_back(e.path, e.row);
        }
      }
    } else if (depth < std::min(8, capacity - 1)) {
      std::stable_sort(active.begin(), active.end(),
                       [&](size_t i, size_t j) { return nodes[i].value > nodes[j].value; });
      Total total;
      for (auto i : active) {
        const auto &item = nodes[i];
        if (next.size() == 3 || (!next.empty() && item.value < narrow))
          break;
        next.emplace_back(item.path, item.row);
        total.add(item.value);
      }
      if (total.value() + delta < (depth == 2 ? first : later))
        next.clear();
    }
    for (auto &[path, row] : next)
      current.push_back(path);
    return next;
  }

  auto finish(const ConfirmedSuffix &history) {
#pragma clang fp contract(off)
    if (done || !current.empty() || depth < 2)
      throw std::invalid_argument("Incomplete or reused draft block");
    done = true;
    size_t initial = nodes.size();
    extend(history);
    std::vector<size_t> order;
    for (size_t i = 0; i < nodes.size(); ++i)
      order.push_back(i);
    std::partial_sort(order.begin(), order.begin() + capacity - 1, order.end(), [&](size_t i, size_t j) {
      const auto &a = nodes[i];
      const auto &b = nodes[j];
      return a.value != b.value ? a.value > b.value : shorter(a.path, b.path);
    });
    Total sum;
    int rows = 8;
    double best = -1.e100;
    for (int i = 0; i < capacity - 1; ++i) {
      sum.add(nodes[order[i]].value);
      int n = i + 2;
      if (n >= 8 && (budget || n % 2 == 0)) {
        double net = sum.value() - (budget ? budget->cost(n) : price * costs[(n - 8) / 2]);
        if (net > best) {
          rows = n;
          best = net;
        }
      }
    }
    order.resize(rows - 1);
    auto spine = std::stable_partition(order.begin(), order.end(), [&](size_t i) {
      auto &path = nodes[i].path;
      return path.size() <= greedy.size() && std::equal(path.begin(), path.end(), greedy.begin());
    });
    int votes = 0;
    Path parents{-1}, words;
    std::map<Path, int> table{{{}, 0}};
    for (auto i : order) {
      const Path &path = nodes[i].path;
      parents.push_back(table.at(Path(path.begin(), path.end() - 1)));
      words.push_back(path.back());
      table.emplace(path, int(words.size()));
      votes += i >= initial;
    }
    return std::make_tuple(words, parents, int(spine - order.begin()), queries, depth, votes);
  }
};
} // namespace gemma4
