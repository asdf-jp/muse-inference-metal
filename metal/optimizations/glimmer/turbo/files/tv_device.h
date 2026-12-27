// @shared hardware.inc
// Device selection is fixed before the first invocation. Report upstream
// capabilities. Turbo requires the validated device.
// @shared qualify.inc
    std::fprintf(stderr,"Turbo GPU %s %s cores=%d Apple10=%d NAX=%d route=%s\n",
        p.name.c_str(),p.architecture.c_str(),p.cores,p.apple10,p.nax,
        p.enabled?"validated-shapes":"unsupported");
    return p;
  }();
  return result;
}
} // namespace ox
