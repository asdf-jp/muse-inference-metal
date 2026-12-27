// @shared hardware.inc
// Device selection is fixed before the first invocation. Retain upstream
// cache layout, storage type and control flow on unsupported hardware.
// @shared qualify.inc
    std::fprintf(stderr,"Exact GPU %s %s cores=%d Apple10=%d NAX=%d route=%s\n",
        p.name.c_str(),p.architecture.c_str(),p.cores,p.apple10,p.nax,
        p.enabled?"validated-shapes":"upstream");
    return p;
  }();
  return result;
}
} // namespace ox
