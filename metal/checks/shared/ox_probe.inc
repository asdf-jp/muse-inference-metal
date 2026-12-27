namespace probe {
inline void sample(const char* tag) {
  using executorch::backends::mlx::MLXBatchedCache;
  namespace mx = ::mlx::core;
  static FILE* out = [] {
    const auto* dest = std::getenv("OX_EVENTS");
    if (!dest) std::abort();
    auto* f = std::fopen((std::string(dest)+"/alloc.csv").c_str(),"wx");
    if (!f) std::abort();
    std::setvbuf(f,nullptr,_IOLBF,0);
    std::fprintf(f,"us,tag,rows,drows,position,full,local,draft,views,missing,active,cache,peak,metal,recommended\n");
    return f;
  }();
  KV kv[2];
  for (int i = 0; i < 2; ++i)
    if (auto* p = MLXBatchedCache::probe_owners[i]) p->measure(kv[i]);
  auto* dev = mx::metal::device(mx::Device::gpu).mtl_device();
  const auto now = std::chrono::steady_clock::now().time_since_epoch();
  const auto t = std::chrono::duration_cast<std::chrono::microseconds>(now).count();
  const auto active = mx::get_active_memory();
  std::fprintf(out, "%lld,%s,%zu,%zu,%zu,%zu,%zu,%zu,%zu,%zu,%zu,%zu,%zu,%zu,%zu\n",
      static_cast<long long>(t), tag, kv[0].rows, kv[1].rows, kv[0].hi,
      kv[0].full, kv[0].ring, kv[1].full + kv[1].ring,
      kv[0].logical + kv[1].logical, kv[0].missing + kv[1].missing,
      active, mx::get_cache_memory(), std::max(active, mx::get_peak_memory()),
      size_t(dev->currentAllocatedSize()), size_t(dev->recommendedMaxWorkingSetSize()));
  mx::reset_peak_memory();
}
} // namespace probe
