// Four-layer W4 Assistant with the target's original embedding and
// a single confirmed context. No mutable history or sampling state.
struct AssistantCore {
  static constexpr int bits = 4, group = 64;
  bool reach, tuned;
  static array early_local(const array &q, const array &k, const array &v, const array &weight,
                           int position, int mode) {
    if ((mode != 13 && mode != 15) || q.ndim() != 2 || q.shape(0) < 1 || q.shape(0) > 4 ||
        q.shape(1) != 8192 || k.shape() != mx::Shape{1, 16, 1024, 256} || v.shape() != k.shape() ||
        k.dtype() != mx::bfloat16 || q.dtype() != k.dtype() || v.dtype() != k.dtype() || position < 0 ||
        position >= kLimit)
      throw std::invalid_argument("Expected local Q and full chronological K/V");
    vector(weight, 256);
    int m = q.shape(0), merge = (mode - 11) % 3 + 1, groups = 1 << merge, parts = 32 / groups;
    std::vector<int> args{1024, m, position, parts, 256, 512};
    auto y = dispatch("g4_early_query_" + std::to_string(mode),
                      {mx::contiguous(q), k, v, mx::contiguous(weight)},
                      {{parts, m, 32, 256}, {parts, m, 32, 2}}, {mx::float32, mx::float32},
                      MTL::Size(parts, 16, 1), 32 * groups, args);
    return dispatch("g4_draft_window_merge_" + std::to_string(merge), y, {{m, 8192}}, {mx::bfloat16},
                    MTL::Size(m * 32, 1, 1), 64, {m * 32})[0];
  }
  Arrays kernels;
  std::vector<Arrays> layers;

  static void vector(const array &a, int n) {
    if (a.dtype() != mx::bfloat16 || a.shape() != mx::Shape{n})
      throw std::invalid_argument("Bad Assistant vector");
  }
  void check(const Arrays &data, int at, int out, int k) const {
    const auto &w = data.at(at);
    const auto &s = data.at(at + 1);
    const auto &b = data.at(at + 2);
    if (w.dtype() != mx::uint32 || w.shape() != mx::Shape{out, k * bits / 32} ||
        s.dtype() != mx::bfloat16 || s.shape() != mx::Shape{out, k / group} || b.dtype() != s.dtype() ||
        b.shape() != s.shape())
      throw std::invalid_argument("Bad Assistant projection");
  }

  AssistantCore(Arrays kernels, std::vector<Arrays> layers, bool reach, bool tuned)
      : reach(reach), tuned(tuned), kernels(std::move(kernels)), layers(std::move(layers)) {
    if ((tuned && !reach) || this->kernels.size() != 4 || this->layers.size() != 4)
      throw std::invalid_argument("Expected four affine Assistant layers");
    check(this->kernels, 0, 1024, 2 * kHidden);
    vector(this->kernels[3], 1024);
    for (int i = 0; i < 4; ++i) {
      const Arrays &d = this->layers[i];
      if (d.size() != 18)
        throw std::invalid_argument("Incomplete Assistant layer");
      int head = i == 3 ? 512 : 256;
      check(d, 0, head * 32, 1024);
      check(d, 3, 1024, head * 32);
      check(d, 6, 16384, 1024);
      check(d, 9, 1024, 8192);
      for (int j = 12; j < 16; ++j)
        vector(d[j], 1024);
      vector(d[16], 1);
      vector(d[17], head);
    }
  }

  array project(const array &x, const Arrays &data, int at) const {

    // Thin products with a large reduction axis. The two schedules differ
    // in FP32 summation order. Keep the original path for the first draft.
    if (reach && x.shape(1) != 1024) {
      int n = data[at].shape(0), k = x.shape(1);
      if (n % 64 || n < 64 || n > 16384 || k % 512)
        throw std::invalid_argument("Invalid draft reduction");
      bool single = x.shape(0) == 1;
      std::string entry = single            ? "g4_draft_vector_122"
                          : x.shape(0) == 2 ? "g4_draft_vector_210"
                                            : "g4_draft_vector_310";
      int grid = single ? n / 2 : n;
      return dispatch(entry,
                      {mx::contiguous(x), mx::contiguous(data[at]), mx::contiguous(data[at + 1]),
                       mx::contiguous(data[at + 2])},
                      {{x.shape(0), n}}, {mx::bfloat16}, MTL::Size(grid, 1, 1), 32, {k, n})[0];
    }
    if (x.shape(0) == 2 && x.shape(1) != 1024)
      return draft_pair(x, data[at], data[at + 1], data[at + 2]);
    return mx::quantized_matmul(x, data[at], data[at + 1], data[at + 2], true, group, bits);
  }

  static Arrays pair(const array &x, const array &y, const array &post, const array &pre,
                     const array &scale, bool apply) {
    return dispatch(
        "g4_draft_bridge",
        {mx::contiguous(x), mx::contiguous(y), mx::contiguous(post), mx::contiguous(pre), scale},
        {x.shape(), x.shape()}, {mx::bfloat16, mx::bfloat16}, MTL::Size(x.shape(0), 1, 1), 256,
        {int(apply)});
  }

  static array query(const array &q, const array &weight, const array &freqs, int pos) {
    int d = weight.size();
    if (q.ndim() != 2 || q.shape(0) < 1 || q.shape(0) > 6 || (d != 256 && d != 512) ||
        q.shape(1) != 32 * d || q.dtype() != mx::bfloat16 || freqs.shape() != mx::Shape{256} ||
        freqs.dtype() != mx::float32 || pos < 0 || pos >= kLimit)
      throw std::invalid_argument("Invalid draft query or position");
    vector(weight, d);
    int m = q.shape(0);
    auto shape = mx::Shape{1, 32, m, d};
    auto y = dispatch("g4_draft_rope_" + std::to_string(d) + "1",
                      {mx::contiguous(q), mx::contiguous(weight), mx::contiguous(freqs)}, {shape},
                      {mx::bfloat16}, MTL::Size(32, m, 1), d / 8, {pos, m})[0];
    return y;
  }

  static array activate_pair(const array &x) {
    if (x.ndim() != 2 || x.shape(0) < 1 || x.shape(0) > 6 || x.shape(1) != 16384 ||
        x.dtype() != mx::bfloat16)
      throw std::invalid_argument("Expected 1-6 Gate/Up projections for the draft");
    return dispatch("g4_draft_geglu", {mx::contiguous(x)}, {{x.shape(0), 8192}}, {mx::bfloat16},
                    MTL::Size(x.shape(0) * 16, 1, 1), 128)[0];
  }

  // Plan using draft ranks and past commits. No target draw is visible.
  void propose(Engine &e, LeanTree &tree, int token, const array &previous, int offset, const Arrays &kv,
               const Arrays &post, const Arrays &head, const array &table) const {
    if (!reach || !tree.pooled() || post.size() != 3 || head.size() != 3 || token < 0 ||
        token >= 262144)
      throw std::invalid_argument("Invalid draft header or pending token");
    check(post, 0, kHidden, 1024);
    constexpr int rows = 32768, width = 8;
    if (table.dtype() != mx::int32 || table.shape() != mx::Shape{rows} ||
        head[0].shape() != mx::Shape{rows, 1024 * width / 32} || head[0].dtype() != mx::uint32 ||
        head[1].dtype() != mx::bfloat16 || head[1].shape() != mx::Shape{rows, 16} ||
        head[2].dtype() != head[1].dtype() || head[2].shape() != head[1].shape())
      throw std::invalid_argument("Invalid shortlist projection");
    struct Stage {
      array features, ids, scores;
    };
    int stage = 0;
    auto batch = [&](const array &ids, const array &input) {
      auto hidden = step(e, ids, input, offset, kv);
      auto logits = mx::quantized_matmul(hidden, head[0], head[1], head[2], true, 64, width);
      bool wide = tree.ranks(stage++) == 16;
      auto best = rank_subset(logits, wide);
      array words = mx::take(table, best[0], 0);
      Stage info{hidden, mx::contiguous(words), best[1]};
      return info;
    };
    using Path = std::vector<int>;
    using Paths = std::vector<Path>;
    auto advance = [&](const Stage &batch, const Paths &paths) {
      const auto n = int(paths.size());
      int count = batch.ids.shape(1);
      if ((count != 6 && count != 16) || batch.ids.shape() != mx::Shape{n, count} ||
          batch.ids.dtype() != mx::int32 || batch.scores.shape() != batch.ids.shape() ||
          batch.scores.dtype() != mx::float32 || !batch.ids.flags().row_contiguous ||
          !batch.scores.flags().row_contiguous)
        throw std::logic_error("Unexpected draft rank storage");
      auto words = batch.ids.data<int32_t>();
      auto scores = batch.scores.data<float>();
      Paths from;
      std::vector<std::vector<double>> raw;
      for (int i = 0; i < n; ++i) {
        from.emplace_back(words + i * count, words + (i + 1) * count);
        raw.emplace_back(scores + i * count, scores + (i + 1) * count);
      }
      return tree.expand(paths, from, raw);
    };
    constexpr int state_size = kHidden;
    auto bridge = [&](const array &x) {
      return mx::quantized_matmul(x, post[0], post[1], post[2], true, 64, bits);
    };
    auto root = batch(array({token}, mx::int32), previous);
    int siblings = tree.second();
    auto next = mx::reshape(mx::slice(root.ids, {0, 0}, {1, siblings}), {siblings});
    auto initial = bridge(root.features);
    auto current = batch(next, mx::broadcast_to(initial, {siblings, state_size}));
    Arrays stored{initial};
    mx::eval({root.ids, root.scores, current.ids, current.scores});
    Paths paths;
    for (auto &child : advance(root, {{}}))
      paths.push_back(child.first);
    while (true) {
      auto selected = advance(current, paths);
      if (selected.empty())
        return;
      auto prior = bridge(current.features);
      bool same = selected.size() == paths.size(), first = true, older = false;
      paths.clear();
      Path parents, words;
      int base = int(stored.size());
      for (auto &[path, index] : selected) {
        int parent = index - base;
        if (index < 0 || parent >= prior.shape(0) || path.empty())
          throw std::logic_error("Invalid selected parent");
        older |= parent < 0;
        same &= parent == int(words.size());
        first &= parent == 0;
        paths.push_back(path);
        parents.push_back(parent);
        words.push_back(path.back());
      }
      // Preserve the actual projections. Re-projecting one row with a
      // different batch width can change its rounding.
      for (int i = 0; i < prior.shape(0); ++i)
        stored.push_back(mx::slice(prior, {i, 0}, {i + 1, state_size}));
      int n = int(words.size());
      if (older) {
        Arrays rows;
        for (int parent : parents)
          rows.push_back(stored.at(base + parent));
        prior = n == 1 ? rows[0] : mx::concatenate(rows, 0);
      } else if (!same && first)
        prior = mx::broadcast_to(mx::slice(prior, {0, 0}, {1, state_size}), {n, state_size});
      else if (!same)
        prior = mx::take(prior, array(parents.begin(), {n}, mx::int32), 0);
      current = batch(array(words.begin(), {n}, mx::int32), prior);
      mx::eval({current.ids, current.scores});
    }
  }

  array step(Engine &e, const array &ids, const array &previous, int offset, const Arrays &kv) const {
    if (ids.ndim() != 1 || ids.shape(0) < 1 || ids.shape(0) > 3 || ids.dtype() != mx::int32 ||
        previous.dtype() != mx::bfloat16 || previous.shape() != mx::Shape{ids.shape(0), kHidden} ||
        offset < 1 || offset >= 262144 || kv.size() != 8 || !e.policy.accelerated)
      throw std::invalid_argument("Invalid shared draft rows or sealed KV");
    int m = ids.shape(0);
    if (kv[0].ndim() != 4 || kv[0].shape(0) != 1 || kv[0].shape(1) != 16 || kv[0].shape(3) != 256 ||
        kv[0].shape(2) < 1 || kv[0].shape(2) > kWindow || kv[0].dtype() != mx::bfloat16 ||
        kv[1].shape() != kv[0].shape() || kv[1].dtype() != mx::bfloat16)
      throw std::invalid_argument("Invalid local Assistant KV");
    auto x = project(mx::concatenate({e.embedding.lookup(ids), previous}, 1), kernels, 0);
    auto prepared = norm(x, layers[0][12]);
    for (int i = 0; i < 4; ++i) {
      auto &d = layers[i];
      int head = i == 3 ? 512 : 256;
      auto q = project(prepared, d, 0);
      bool inline_query = tuned && i < 3 && kv[0].shape(2) == 1024;
      int code = m == 1 ? 13 : 15;
      if (!inline_query)
        q = query(q, d[17], e.freqs, offset);
      auto att =
          inline_query ? early_local(q, kv[0], kv[1], d[17], offset, code)
          : i < 3
              ? mx::reshape(mx::transpose(mx::fast::scaled_dot_product_attention(q, kv[0], kv[1], 1.f),
                                          {2, 1, 0, 3}),
                            {m, 32 * head})
              : mx::reshape(stored_attention(q, kv[2], kv[3], kv[4], kv[5], kv[6], kv[7], {},
                                             tuned ? Reader::TurboAssistant : Reader::Assistant),
                            {m, 32 * head});
      auto o = project(att, d, 3);
      {
        auto both = pair(x, o, d[13], d[14], d[16], false);
        x = both[0];
        prepared = both[1];
      }
      auto paired = activate_pair(project(prepared, d, 6));
      auto y = project(paired, d, 9);
      if (i == 0)
        mx::async_eval(y);
      const auto &next = i == 3 ? kernels[3] : layers[i + 1][12];
      {
        auto both = pair(x, y, d[15], next, d[16], true);
        x = both[0];
        prepared = both[1];
      }
    }
    return prepared;
  }
};
